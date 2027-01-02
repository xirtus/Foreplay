// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! GPU Deformation, 2-Byte/Vertex Separable SSS Skin Optics, and Hair Card
//! Rendering for `foreplay-persona` (`MPL-2.0`).
//!
//! Implements Phase 2 of the Foreplay Persona pipeline on `wgpu` 30:
//! - [`PERSONA_DEFORM_COMPUTE_WGSL`]: `@compute @workgroup_size(64)` shader
//!   performing `NeuralMorphDeformer` 2-layer MLP latent/morph evaluation plus
//!   morph-offset accumulation and selectable Linear Blend Skinning (LBS) or
//!   Dual-Quaternion Skinning (DQS).
//! - [`PERSONA_SKIN_SSS_WGSL`]: vertex/fragment shaders consuming
//!   [`SkinWgslUniforms`] and 2-byte [`SkinOpticsVertex`] payloads unpacked from
//!   `u32` words via bitmasks for Separable SSS diffusion, dermal hemoglobin
//!   flush, epidermal melanin absorption, and procedural micro-pore/oil relief.
//! - [`PERSONA_HAIR_CARD_WGSL`]: vertex/fragment shader expanding
//!   [`HairCardQuad`] records with Kajiya-Kay dual-lobe specular sheen
//!   ([`HairOpticsSheen`]).
//! - [`PersonaLodBudget`]: monotonic LOD triangle, strand, bone, morph, and SSS
//!   tap budgets mapped from [`PersonaLodTier`].
//! - [`PersonaGpuFrameDispatch`]: CPU-to-GPU frame staging for packed 2B/vertex
//!   skin optics, LOD budgets, complexion uniforms, hair cards, and WGSL sources.

use bytemuck::{Pod, Zeroable};
use foreplay_persona::{
    HairCardQuad, HairOpticsSheen, HairStrand, HairVolumeVoxelGrid, PersonaLodTier,
    RAW_EXPRESSION_COUNT, SkinComplexionParams, SkinOpticsVertex, SkinWgslUniforms,
    TOTAL_PSD_CHANNELS,
};
use serde::{Deserialize, Serialize};

use crate::fabric_optics::{FabricMaterialUniforms, FabricWeavePreset, GarmentStencilLayerSpec};
use crate::lumen_vsm_hair_volumes::MarschnerHairParams;
use crate::persona_hair_gpu::{HeroStrandUniformsGpu, PersonaGroomGpu, PersonaHeroStrandPass};
use crate::persona_skin_eye_gpu::{PersonaEyeGpuPass, PersonaEyeUniforms, PersonaEyeVertexLayout};

#[path = "persona_material_mips.rs"]
mod material_mips;

/// Skinning mode selector for [`PersonaDeformUniforms::skinning_mode`].
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PersonaSkinningMode {
    /// Dual-quaternion skinning with antipodal hemisphere alignment and DLB normalization.
    #[default]
    DualQuaternion = 0,
    /// Linear blend skinning over 4-bone `mat4x4<f32>` matrices.
    LinearBlend = 1,
}

/// 16-byte aligned uniform block for [`PERSONA_DEFORM_COMPUTE_WGSL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct PersonaDeformUniforms {
    pub vertex_count: u32,
    pub bone_count: u32,
    pub morph_count: u32,
    pub skinning_mode: u32,
    pub neural_input_dim: u32,
    pub neural_hidden_dim: u32,
    pub neural_output_dim: u32,
    pub neural_activation: u32,
}

/// 16-byte aligned frame & lighting uniform block for [`PERSONA_SKIN_SSS_WGSL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct PersonaSkinFrameUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub model: [[f32; 4]; 4],
    /// `[camera_x, camera_y, camera_z, time_seconds]`.
    pub camera_pos_time: [f32; 4],
    /// `[light_dir_x, light_dir_y, light_dir_z, light_intensity]`.
    pub light_dir_intensity: [f32; 4],
    /// `[light_r, light_g, light_b, sss_strength]`.
    pub light_color_sss_scale: [f32; 4],
    /// `[inv_viewport_w, inv_viewport_h, blur_dir_x, blur_dir_y]`.
    pub inv_viewport_blur_dir: [f32; 4],
}

impl Default for PersonaSkinFrameUniforms {
    fn default() -> Self {
        Self {
            view_proj: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            model: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            camera_pos_time: [0.0, 1.6, 2.0, 0.0],
            light_dir_intensity: [0.4, 0.8, 0.45, 2.5],
            light_color_sss_scale: [1.0, 0.98, 0.95, 1.0],
            inv_viewport_blur_dir: [1.0 / 1920.0, 1.0 / 1080.0, 1.0, 0.0],
        }
    }
}

/// 16-byte aligned uniform block for [`PERSONA_HAIR_CARD_WGSL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct PersonaHairUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub model: [[f32; 4]; 4],
    /// `[camera_x, camera_y, camera_z, alpha_cutoff]`.
    pub camera_pos_alpha_cutoff: [f32; 4],
    /// `[key_dir_x, key_dir_y, key_dir_z, key_intensity]`.
    pub light_dir_intensity: [f32; 4],
    /// `[key_r, key_g, key_b, ambient_lift]`.
    pub light_color_pad: [f32; 4],
    /// `[base_r, base_g, base_b, melanin]`.
    pub base_color_melanin: [f32; 4],
    /// `[roughness_longitudinal, roughness_azimuthal, shift_angle_rad, dual_lobe_gain]`.
    pub optics_params: [f32; 4],
    /// `[fill_dir_x, fill_dir_y, fill_dir_z, fill_intensity]`.
    pub fill_dir_intensity: [f32; 4],
    /// `[fill_r, fill_g, fill_b, pheomelanin_redness]`.
    pub fill_color_redness: [f32; 4],
    /// `[rim_dir_x, rim_dir_y, rim_dir_z, rim_intensity]`.
    pub rim_dir_intensity: [f32; 4],
    /// `[rim_r, rim_g, rim_b, backlit]`.
    pub rim_color_backlit: [f32; 4],
    /// `[atlas_cols, atlas_rows, opaque_alpha_flag, dual_scatter_weight]`.
    pub atlas_dims: [f32; 4],
    /// `[has_atlas_tex, inv_atlas_w, inv_atlas_h, dither_strength]`.
    pub atlas_flags: [f32; 4],
    /// `[head_center_x, head_center_y, head_center_z, head_radius]` for spherical/crown AO & self-shadowing.
    pub head_sphere_ao: [f32; 4],
}

impl PersonaHairUniforms {
    /// Packs [`HairOpticsSheen`] with default camera/lighting transforms for GPU upload.
    #[must_use]
    pub fn from_sheen(sheen: &HairOpticsSheen) -> Self {
        let redness = ((sheen.base_color.x - sheen.base_color.z) * 2.2).clamp(0.08, 0.85);
        Self {
            view_proj: PersonaSkinFrameUniforms::default().view_proj,
            model: PersonaSkinFrameUniforms::default().model,
            camera_pos_alpha_cutoff: [0.0, 1.6, 2.0, 0.35],
            light_dir_intensity: [0.4, 0.8, 0.45, 2.5],
            light_color_pad: [1.0, 0.98, 0.95, 0.08],
            base_color_melanin: [
                sheen.base_color.x,
                sheen.base_color.y,
                sheen.base_color.z,
                sheen.melanin,
            ],
            optics_params: [
                sheen.roughness_longitudinal,
                sheen.roughness_azimuthal,
                sheen.shift_angle_rad,
                sheen.dual_lobe_gain,
            ],
            fill_dir_intensity: [-0.55, 0.25, 0.72, 0.45],
            fill_color_redness: [0.68, 0.82, 1.0, redness],
            rim_dir_intensity: [-0.45, 0.55, -0.70, 0.85],
            rim_color_backlit: [0.66, 0.84, 1.0, 1.1],
            atlas_dims: [1.0, 1.0, 0.0, 0.70],
            atlas_flags: [0.0, 1.0, 1.0, 0.0],
            head_sphere_ao: [0.0, 1.55, 0.0, 0.14],
        }
    }
}

impl Default for PersonaHairUniforms {
    fn default() -> Self {
        Self::from_sheen(&HairOpticsSheen::default())
    }
}

/// GPU-ready storage layout mirroring [`HairCardQuad`] (112 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct PersonaHairCardQuadGpu {
    pub p0: [f32; 4],
    pub p1: [f32; 4],
    pub p2: [f32; 4],
    pub p3: [f32; 4],
    pub uv01: [f32; 4],
    pub uv23: [f32; 4],
    pub tangent: [f32; 3],
    pub lock_id: u32,
}

impl From<&HairCardQuad> for PersonaHairCardQuadGpu {
    fn from(quad: &HairCardQuad) -> Self {
        Self {
            p0: [
                quad.positions[0].x,
                quad.positions[0].y,
                quad.positions[0].z,
                1.0,
            ],
            p1: [
                quad.positions[1].x,
                quad.positions[1].y,
                quad.positions[1].z,
                1.0,
            ],
            p2: [
                quad.positions[2].x,
                quad.positions[2].y,
                quad.positions[2].z,
                1.0,
            ],
            p3: [
                quad.positions[3].x,
                quad.positions[3].y,
                quad.positions[3].z,
                1.0,
            ],
            uv01: [quad.uvs[0].x, quad.uvs[0].y, quad.uvs[1].x, quad.uvs[1].y],
            uv23: [quad.uvs[2].x, quad.uvs[2].y, quad.uvs[3].x, quad.uvs[3].y],
            tangent: [quad.tangent.x, quad.tangent.y, quad.tangent.z],
            lock_id: quad.lock_id,
        }
    }
}

/// Compute shader (`@compute @workgroup_size(64)`) performing:
/// 1. `cs_persona_neural_morph`: `NeuralMorphDeformer` 2-layer MLP evaluation
///    (`joint_angles -> hidden_latent -> morph_weights`) over flat `f32` storage.
/// 2. `cs_persona_deform`: morph/latent offset accumulation + selectable
///    Dual-Quaternion Skinning (antipodal hemisphere alignment + DLB) or
///    Linear Blend Skinning (`mat4x4<f32>`).
pub const PERSONA_DEFORM_COMPUTE_WGSL: &str = r#"
struct PersonaDeformUniforms {
    vertex_count: u32,
    bone_count: u32,
    morph_count: u32,
    skinning_mode: u32,
    neural_input_dim: u32,
    neural_hidden_dim: u32,
    neural_output_dim: u32,
    neural_activation: u32,
};

struct PersonaBoneTransform {
    lbs_matrix: mat4x4<f32>,
    dq_real: vec4<f32>,
    dq_dual: vec4<f32>,
};

struct PersonaVertexIn {
    position: vec4<f32>,
    normal: vec4<f32>,
    tangent: vec4<f32>,
    joints: vec4<u32>,
    weights: vec4<f32>,
};

struct PersonaMorphDelta {
    delta_pos: vec4<f32>,
    delta_norm: vec4<f32>,
};

struct PersonaVertexOut {
    position: vec4<f32>,
    normal: vec4<f32>,
    tangent: vec4<f32>,
};

struct DualQuat {
    real: vec4<f32>,
    dual: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_deform: PersonaDeformUniforms;
@group(0) @binding(1) var<storage, read> b_vertices_in: array<PersonaVertexIn>;
@group(0) @binding(2) var<storage, read> b_bones: array<PersonaBoneTransform>;
@group(0) @binding(3) var<storage, read> b_neural_params: array<f32>;
@group(0) @binding(4) var<storage, read> b_joint_angles: array<f32>;
@group(0) @binding(5) var<storage, read_write> b_morph_weights: array<f32>;
@group(0) @binding(6) var<storage, read> b_morph_deltas: array<PersonaMorphDelta>;
@group(0) @binding(7) var<storage, read_write> b_vertices_out: array<PersonaVertexOut>;

fn quat_mul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
    );
}

fn quat_conj(q: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(-q.x, -q.y, -q.z, q.w);
}

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn dq_blend_4(joints: vec4<u32>, weights: vec4<f32>, bone_count: u32) -> DualQuat {
    var sum_r = vec4<f32>(0.0);
    var sum_d = vec4<f32>(0.0);
    var has_ref = false;
    var ref_r = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    var total_w = 0.0;

    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        let w = weights[i];
        let j = joints[i];
        if (w > 1e-7 && j < bone_count) {
            let bone = b_bones[j];
            if (!has_ref) {
                ref_r = bone.dq_real;
                has_ref = true;
            }
            let sign = select(1.0, -1.0, dot(ref_r, bone.dq_real) < 0.0);
            let sw = w * sign;
            sum_r = sum_r + bone.dq_real * sw;
            sum_d = sum_d + bone.dq_dual * sw;
            total_w = total_w + w;
        }
    }

    if (total_w <= 1e-7) {
        return DualQuat(vec4<f32>(0.0, 0.0, 0.0, 1.0), vec4<f32>(0.0));
    }

    let inv_len = inverseSqrt(max(dot(sum_r, sum_r), 1e-12));
    let qr = sum_r * inv_len;
    let qd_raw = sum_d * inv_len;
    let qd = qd_raw - qr * dot(qr, qd_raw);
    return DualQuat(qr, qd);
}

fn lbs_blend_4(joints: vec4<u32>, weights: vec4<f32>, bone_count: u32) -> mat4x4<f32> {
    var acc = mat4x4<f32>(
        vec4<f32>(0.0),
        vec4<f32>(0.0),
        vec4<f32>(0.0),
        vec4<f32>(0.0),
    );
    var total_w = 0.0;

    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        let w = weights[i];
        let j = joints[i];
        if (w > 1e-7 && j < bone_count) {
            acc = acc + b_bones[j].lbs_matrix * w;
            total_w = total_w + w;
        }
    }

    if (total_w <= 1e-7) {
        return mat4x4<f32>(
            vec4<f32>(1.0, 0.0, 0.0, 0.0),
            vec4<f32>(0.0, 1.0, 0.0, 0.0),
            vec4<f32>(0.0, 0.0, 1.0, 0.0),
            vec4<f32>(0.0, 0.0, 0.0, 1.0),
        );
    }

    return acc * (1.0 / total_w);
}

fn safe_normalize(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let len = length(v);
    if (len > 1e-6) {
        return v / len;
    }
    return fallback;
}

@compute @workgroup_size(64)
fn cs_persona_neural_morph(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_idx = gid.x;
    let in_dim = u_deform.neural_input_dim;
    let hid_dim = u_deform.neural_hidden_dim;
    let out_dim = u_deform.neural_output_dim;
    if (out_idx >= out_dim || in_dim == 0u || hid_dim == 0u) {
        return;
    }

    let means_off: u32 = 4u;
    let stds_off: u32 = means_off + in_dim;
    let wh_off: u32 = stds_off + in_dim;
    let bh_off: u32 = wh_off + hid_dim * in_dim;
    let wo_off: u32 = bh_off + hid_dim;
    let bo_off: u32 = wo_off + out_dim * hid_dim;

    var out_sum: f32 = b_neural_params[bo_off + out_idx];
    for (var h: u32 = 0u; h < hid_dim; h = h + 1u) {
        var hid_sum: f32 = b_neural_params[bh_off + h];
        let row_base = wh_off + h * in_dim;
        for (var i: u32 = 0u; i < in_dim; i = i + 1u) {
            let diff = b_joint_angles[i] - b_neural_params[means_off + i];
            let std_v = b_neural_params[stds_off + i];
            let norm_in = select(diff, diff / std_v, abs(std_v) > 1e-6);
            hid_sum = hid_sum + b_neural_params[row_base + i] * norm_in;
        }
        let relu_val = max(hid_sum, 0.0);
        let silu_val = hid_sum / (1.0 + exp(-clamp(hid_sum, -40.0, 40.0)));
        let h_act = select(relu_val, silu_val, u_deform.neural_activation == 1u);
        out_sum = out_sum + b_neural_params[wo_off + out_idx * hid_dim + h] * h_act;
    }

    b_morph_weights[out_idx] = out_sum;
}

@compute @workgroup_size(64)
fn cs_persona_deform(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= u_deform.vertex_count) {
        return;
    }

    let vin = b_vertices_in[idx];
    var pos = vin.position.xyz;
    var norm = vin.normal.xyz;
    let tan = vin.tangent.xyz;

    let morph_count = u_deform.morph_count;
    for (var m: u32 = 0u; m < morph_count; m = m + 1u) {
        let w = b_morph_weights[m];
        if (abs(w) > 1e-6) {
            let delta = b_morph_deltas[m * u_deform.vertex_count + idx];
            pos = pos + delta.delta_pos.xyz * w;
            norm = norm + delta.delta_norm.xyz * w;
        }
    }
    norm = safe_normalize(norm, vec3<f32>(0.0, 1.0, 0.0));

    var out_pos = pos;
    var out_norm = norm;
    var out_tan = tan;

    if (u_deform.skinning_mode == 0u) {
        let dq = dq_blend_4(vin.joints, vin.weights, u_deform.bone_count);
        let trans = 2.0 * quat_mul(dq.dual, quat_conj(dq.real)).xyz;
        out_pos = quat_rotate(dq.real, pos) + trans;
        out_norm = safe_normalize(quat_rotate(dq.real, norm), vec3<f32>(0.0, 1.0, 0.0));
        out_tan = safe_normalize(quat_rotate(dq.real, tan), vec3<f32>(1.0, 0.0, 0.0));
    } else {
        let skin_mat = lbs_blend_4(vin.joints, vin.weights, u_deform.bone_count);
        let rot_mat = mat3x3<f32>(
            skin_mat[0].xyz,
            skin_mat[1].xyz,
            skin_mat[2].xyz,
        );
        out_pos = (skin_mat * vec4<f32>(pos, 1.0)).xyz;
        out_norm = safe_normalize(rot_mat * norm, vec3<f32>(0.0, 1.0, 0.0));
        out_tan = safe_normalize(rot_mat * tan, vec3<f32>(1.0, 0.0, 0.0));
    }

    b_vertices_out[idx] = PersonaVertexOut(
        vec4<f32>(out_pos, 1.0),
        vec4<f32>(out_norm, 0.0),
        vec4<f32>(out_tan, vin.tangent.w),
    );
}
"#;

/// Vertex/fragment shader consuming [`SkinWgslUniforms`] and 2-byte
/// [`SkinOpticsVertex`] payloads unpacked from `u32` via bitmasks for:
/// - 6-tap Separable Subsurface Scattering (SSS) diffusion (`fs_persona_skin` +
///   `fs_persona_sss_separable`),
/// - dermal hemoglobin flush,
/// - epidermal melanin pigment absorption & freckle modulation,
/// - procedural micro-pore normal relief and dual-lobe sebum/oil specular sheen.
pub const PERSONA_SKIN_SSS_WGSL: &str = r#"
struct PersonaSkinFrameUniforms {
    view_proj: mat4x4<f32>,
    model: mat4x4<f32>,
    camera_pos_time: vec4<f32>,
    light_dir_intensity: vec4<f32>,
    light_color_sss_scale: vec4<f32>,
    inv_viewport_blur_dir: vec4<f32>,
};

struct SkinWgslUniforms {
    pigment_scatter: vec4<f32>,
    surface_optics: vec4<f32>,
    separable_sss_weights: array<vec4<f32>, 6>,
};

@group(0) @binding(0) var<uniform> u_frame: PersonaSkinFrameUniforms;
@group(0) @binding(1) var<uniform> u_skin: SkinWgslUniforms;
@group(0) @binding(2) var<storage, read> b_skin_optics: array<u32>;

@group(1) @binding(0) var t_skin_irradiance: texture_2d<f32>;
@group(1) @binding(1) var t_skin_depth_optics: texture_2d<f32>;
@group(1) @binding(2) var s_skin_linear: sampler;
@group(1) @binding(3) var t_skin_specular: texture_2d<f32>;

struct SkinVertexIn {
    @builtin(vertex_index) vid: u32,
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) tangent: vec4<f32>,
};

struct SkinVertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) world_tangent: vec3<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) scatter_thickness: vec2<f32>,
    @location(5) tangent_sign: f32,
};

struct SkinMrtOut {
    @location(0) diffuse_hdr: vec4<f32>,
    @location(1) spec_hdr: vec4<f32>,
    @location(2) depth_optics: vec4<f32>,
};

struct SssQuadOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

fn unpack_skin_optics_word(packed_word: u32, vertex_idx: u32) -> vec2<f32> {
    let half_shift: u32 = (vertex_idx & 1u) * 16u;
    let half_u16: u32 = (packed_word >> half_shift) & 0xFFFFu;
    let scatter_u8: u32 = half_u16 & 0xFFu;
    let thickness_u8: u32 = (half_u16 >> 8u) & 0xFFu;
    return vec2<f32>(f32(scatter_u8) / 255.0, f32(thickness_u8) / 255.0);
}

fn fract_f32(x: f32) -> f32 {
    return x - floor(x);
}

fn hash21_skin(p: vec2<f32>) -> f32 {
    let h = dot(p, vec2<f32>(127.1, 311.7));
    return fract_f32(sin(h) * 43758.547);
}

fn value_noise_2d(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21_skin(i);
    let b = hash21_skin(i + vec2<f32>(1.0, 0.0));
    let c = hash21_skin(i + vec2<f32>(0.0, 1.0));
    let d = hash21_skin(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn eval_pore_relief(uv: vec2<f32>, pore_scale: f32) -> vec3<f32> {
    let freq = max(pore_scale, 0.05) * 140.0;
    let q = uv * freq;
    let eps = 0.25;
    let h0 = value_noise_2d(q) * 0.65 + value_noise_2d(q * 2.3 + vec2<f32>(7.1, 3.7)) * 0.35;
    let hx = value_noise_2d(q + vec2<f32>(eps, 0.0)) * 0.65
        + value_noise_2d((q + vec2<f32>(eps, 0.0)) * 2.3 + vec2<f32>(7.1, 3.7)) * 0.35;
    let hy = value_noise_2d(q + vec2<f32>(0.0, eps)) * 0.65
        + value_noise_2d((q + vec2<f32>(0.0, eps)) * 2.3 + vec2<f32>(7.1, 3.7)) * 0.35;
    let dx = (hx - h0) / eps;
    let dy = (hy - h0) / eps;
    return vec3<f32>(dx * 0.14, dy * 0.14, h0);
}

fn fresnel_schlick_skin(cos_theta: f32, f0: f32) -> f32 {
    let om = 1.0 - clamp(cos_theta, 0.0, 1.0);
    let om2 = om * om;
    return f0 + (1.0 - f0) * (om2 * om2 * om);
}

fn ggx_ndf(n_dot_h: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(3.14159265 * denom * denom, 1e-5);
}

@vertex
fn vs_persona_skin(in: SkinVertexIn) -> SkinVertexOut {
    let world_pos4 = u_frame.model * vec4<f32>(in.position, 1.0);
    let model_mat3 = mat3x3<f32>(
        u_frame.model[0].xyz,
        u_frame.model[1].xyz,
        u_frame.model[2].xyz,
    );
    let world_n = normalize(model_mat3 * in.normal);
    let world_t = normalize(model_mat3 * in.tangent.xyz);

    let optics_count = arrayLength(&b_skin_optics);
    var optics = vec2<f32>(0.5, 0.5);
    let word_idx = in.vid >> 1u;
    if (word_idx < optics_count) {
        optics = unpack_skin_optics_word(b_skin_optics[word_idx], in.vid);
    }

    var out: SkinVertexOut;
    out.clip_pos = u_frame.view_proj * world_pos4;
    out.world_pos = world_pos4.xyz;
    out.world_normal = world_n;
    out.world_tangent = world_t;
    out.uv = in.uv;
    out.scatter_thickness = optics;
    out.tangent_sign = in.tangent.w;
    return out;
}

fn pack_oct_normal(n: vec3<f32>) -> vec2<f32> {
    let denom = max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    var p = n.xy / denom;
    if (n.z < 0.0) {
        p = (vec2<f32>(1.0) - abs(p.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), p >= vec2<f32>(0.0));
    }
    return p;
}

fn unpack_oct_normal(e: vec2<f32>) -> vec3<f32> {
    var v = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) {
        let t = max(-v.z, 0.0);
        v.x = v.x + select(t, -t, v.x >= 0.0);
        v.y = v.y + select(t, -t, v.y >= 0.0);
    }
    let l2 = dot(v, v);
    if (l2 > 1e-8) {
        return v * inverseSqrt(l2);
    }
    return vec3<f32>(0.0, 0.0, 1.0);
}

@fragment
fn fs_persona_skin(in: SkinVertexOut) -> SkinMrtOut {
    let melanin = clamp(u_skin.pigment_scatter.x, 0.0, 1.0);
    let hemoglobin_flush = clamp(u_skin.pigment_scatter.y, 0.0, 1.0);
    let scatter_radius_mm = max(u_skin.pigment_scatter.z, 0.05);
    let pore_scale = max(u_skin.pigment_scatter.w, 0.05);

    let oil_sheen = clamp(u_skin.surface_optics.x, 0.0, 1.0);
    let sweat_amount = clamp(u_skin.surface_optics.y, 0.0, 1.0);
    let freckle_density = clamp(u_skin.surface_optics.z, 0.0, 1.0);
    let ior = max(u_skin.surface_optics.w, 1.01);

    let local_scatter = clamp(in.scatter_thickness.x, 0.0, 1.0);
    let local_thickness = clamp(in.scatter_thickness.y, 0.0, 1.0);

    // Optional 8-band spectral skin optics packed into separable_sss_weights[0..6].w
    // (0.0 on all .w lanes preserves legacy zero-padded shading identically).
    let burley_mfp = vec3<f32>(
        max(u_skin.separable_sss_weights[0].w, 0.0),
        max(u_skin.separable_sss_weights[1].w, 0.0),
        max(u_skin.separable_sss_weights[2].w, 0.0),
    );
    let cyanosis = clamp(u_skin.separable_sss_weights[3].w, 0.0, 1.0);
    let erythema = clamp(u_skin.separable_sss_weights[4].w, 0.0, 1.0);
    let spec_rough = clamp(u_skin.separable_sss_weights[5].w, 0.0, 1.0);
    let has_spectral = (burley_mfp.x > 0.0) || (spec_rough > 0.0);

    // Procedural micro-pore relief + tangent-space normal perturbation.
    let pore = eval_pore_relief(in.uv, pore_scale);
    let n_base = normalize(in.world_normal);
    let t_base = normalize(in.world_tangent - n_base * dot(n_base, in.world_tangent));
    let b_base = cross(n_base, t_base) * select(1.0, -1.0, in.tangent_sign < 0.0);
    let n_perturbed = normalize(n_base - t_base * pore.x - b_base * pore.y);

    let view_dir = normalize(u_frame.camera_pos_time.xyz - in.world_pos);
    let light_dir = normalize(u_frame.light_dir_intensity.xyz);
    let light_radiance = u_frame.light_color_sss_scale.xyz * u_frame.light_dir_intensity.w;

    // Epidermal melanin absorption gain + freckle melanin pockets.
    let freckle_noise = value_noise_2d(in.uv * 48.0);
    let freckle_mask = smoothstep(1.0 - freckle_density * 0.55, 1.0, freckle_noise);
    let effective_melanin = clamp(melanin + freckle_mask * 0.35 * freckle_density, 0.0, 1.0);
    let melanin_gain = exp(-effective_melanin * vec3<f32>(0.95, 1.75, 2.85));

    // Dermal hemoglobin flush modulated by local thickness & subsurface translucency,
    // shifted toward oxygenated erythema and deoxygenated hypoxic blue-violet cyanosis
    // when live 8-band spectral lanes are populated.
    let thinness = 1.0 - local_thickness;
    let vascular_color = vec3<f32>(0.88, 0.19, 0.16);
    let dermal_base = vec3<f32>(0.76, 0.56, 0.48) * melanin_gain;
    var albedo = mix(dermal_base, vascular_color * melanin_gain, hemoglobin_flush * (0.25 + 0.55 * thinness));
    if (has_spectral) {
        let erythema_tint = vec3<f32>(0.90, 0.21, 0.18) * melanin_gain;
        let cyanosis_tint = vec3<f32>(0.34, 0.28, 0.58) * melanin_gain;
        albedo = mix(albedo, erythema_tint, erythema * (0.18 + 0.32 * thinness));
        albedo = mix(albedo, cyanosis_tint, cyanosis * (0.28 + 0.42 * thinness));
    }

    // 6-tap Separable SSS diffusion profile weighted by local scatter radius & Burley MFP.
    let n_dot_l = dot(n_perturbed, light_dir);
    let wrap_base = clamp((n_dot_l + 0.35 * local_scatter) / (1.0 + 0.35 * local_scatter), 0.0, 1.0);
    let has_burley = burley_mfp.x > 0.0;
    let effective_scatter_mm = select(scatter_radius_mm, burley_mfp.x, has_burley);
    let sss_norm = clamp(effective_scatter_mm / 3.0, 0.15, 2.0) * local_scatter;
    let spectral_wrap_rgb = select(
        vec3<f32>(1.0),
        clamp(burley_mfp / max(burley_mfp.x, 1e-4), vec3<f32>(0.20), vec3<f32>(1.0)),
        has_burley,
    );
    var sss_irradiance = vec3<f32>(0.0);
    for (var k: u32 = 0u; k < 6u; k = k + 1u) {
        let tap_w = u_skin.separable_sss_weights[k].rgb;
        let tap_wrap = clamp(
            vec3<f32>(n_dot_l) + vec3<f32>(0.08 * f32(k + 1u) * sss_norm) * spectral_wrap_rgb,
            vec3<f32>(0.0),
            vec3<f32>(1.0),
        );
        sss_irradiance = sss_irradiance + tap_w * mix(vec3<f32>(max(n_dot_l, 0.0)), tap_wrap, 0.72);
    }

    // Back-scattering dermal translucency through thin regions (ears, nostrils).
    let back_dot = clamp(dot(view_dir, -light_dir + n_base * 0.45), 0.0, 1.0);
    let back_sss = pow(max(back_dot, 1e-5), 2.5) * thinness * hemoglobin_flush * 0.45;
    let back_tint_base = vec3<f32>(0.85, 0.22, 0.14);
    let back_tint = select(
        back_tint_base,
        mix(back_tint_base * (1.0 + 0.35 * erythema), vec3<f32>(0.38, 0.24, 0.62), cyanosis * 0.65),
        has_spectral,
    );
    let diffuse_sss = albedo * (sss_irradiance + back_tint * back_sss + vec3<f32>(0.04) * wrap_base);

    // Dual-lobe specular: skin epidermis + sebum/oil/sweat relief lobe.
    let h_vec = normalize(light_dir + view_dir);
    let n_dot_h = clamp(dot(n_perturbed, h_vec), 0.0, 1.0);
    let n_dot_v = clamp(dot(n_perturbed, view_dir), 1e-4, 1.0);
    let h_dot_v = clamp(dot(h_vec, view_dir), 0.0, 1.0);
    let f0 = pow((1.0 - ior) / (1.0 + ior), 2.0);
    let fresnel = fresnel_schlick_skin(h_dot_v, f0);

    let rough_base_legacy = clamp(0.46 - 0.18 * sweat_amount + 0.10 * (pore.z - 0.5), 0.10, 0.85);
    let rough_oil_legacy = clamp(0.16 - 0.08 * sweat_amount, 0.04, 0.45);
    let has_spec_rough = spec_rough > 0.0;
    let rough_base = select(
        rough_base_legacy,
        clamp(mix(rough_base_legacy, spec_rough + 0.08 * (pore.z - 0.5), 0.75), 0.08, 0.85),
        has_spec_rough,
    );
    let rough_oil = select(
        rough_oil_legacy,
        clamp(mix(rough_oil_legacy, spec_rough * 0.35, 0.65), 0.04, 0.45),
        has_spec_rough,
    );
    let spec_base = ggx_ndf(n_dot_h, rough_base) * fresnel * 0.35;
    let spec_oil = ggx_ndf(n_dot_h, rough_oil) * fresnel * (oil_sheen * 0.65 + sweat_amount * 0.85);
    let specular = vec3<f32>(spec_base + spec_oil) * clamp(n_dot_l, 0.0, 1.0) / max(4.0 * n_dot_v, 0.1);

    let diffuse_hdr = max(diffuse_sss * light_radiance, vec3<f32>(0.0));
    let spec_hdr = max(specular * light_radiance, vec3<f32>(0.0));
    let linear_view_dist_m = clamp(length(u_frame.camera_pos_time.xyz - in.world_pos), 1e-4, 60000.0);

    var out: SkinMrtOut;
    out.diffuse_hdr = vec4<f32>(diffuse_hdr, local_scatter);
    out.spec_hdr = vec4<f32>(spec_hdr, 1.0);
    let oct_n = pack_oct_normal(n_base);
    out.depth_optics = vec4<f32>(linear_view_dist_m, local_scatter, oct_n.x, oct_n.y);
    return out;
}

@vertex
fn vs_persona_sss_quad(@builtin(vertex_index) vid: u32) -> SssQuadOut {
    var out: SssQuadOut;
    let x = f32((vid << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(vid & 2u) * 2.0 - 1.0;
    out.clip_pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 1.0 - (y * 0.5 + 0.5));
    return out;
}

fn unpack_depth_optics_normal(optics: vec4<f32>) -> vec3<f32> {
    return unpack_oct_normal(optics.zw);
}

@fragment
fn fs_persona_sss_separable(in: SssQuadOut) -> @location(0) vec4<f32> {
    let dims = textureDimensions(t_skin_irradiance);
    let max_coord = vec2<i32>(i32(dims.x) - 1, i32(dims.y) - 1);
    let center_px = clamp(vec2<i32>(in.clip_pos.xy), vec2<i32>(0, 0), max_coord);

    let center = textureLoad(t_skin_irradiance, center_px, 0);
    let is_vert_pass = u_frame.inv_viewport_blur_dir.w > 0.5;
    let spec = select(
        vec3<f32>(0.0),
        textureLoad(t_skin_specular, center_px, 0).rgb,
        is_vert_pass,
    );
    let center_optics = textureLoad(t_skin_depth_optics, center_px, 0);
    if (center_optics.g <= 0.001 || center_optics.r <= 0.0001) {
        return vec4<f32>(center.rgb + spec, center.a);
    }

    let center_z = center_optics.r;
    let center_n = unpack_depth_optics_normal(center_optics);
    let dist_scale = clamp(0.65 / max(center_z, 0.12), 0.25, 2.5);
    let scatter_scale = clamp(u_skin.pigment_scatter.z * 0.5, 0.0, 4.0)
        * center_optics.g
        * dist_scale;
    let blur_dir = u_frame.inv_viewport_blur_dir.zw;
    // Reject cross-edge bleeding across >= 8-12 mm geometric discontinuities (5 cm -> ~1.2e-4).
    let depth_sharpness = 180.0;

    var accum = center.rgb * u_skin.separable_sss_weights[0].rgb;
    var weight_sum = u_skin.separable_sss_weights[0].rgb;

    var offsets = array<f32, 5>(0.75, 1.5, 2.5, 3.75, 5.25);
    for (var k: u32 = 1u; k < 6u; k = k + 1u) {
        let w = u_skin.separable_sss_weights[k].rgb;
        let off_f = blur_dir * (offsets[k - 1u] * scatter_scale);
        let step_px = vec2<i32>(round(off_f));
        if (step_px.x == 0 && step_px.y == 0) {
            continue;
        }

        let pos_px = center_px + step_px;
        if (pos_px.x >= 0 && pos_px.y >= 0 && pos_px.x <= max_coord.x && pos_px.y <= max_coord.y) {
            let pos_optics = textureLoad(t_skin_depth_optics, pos_px, 0);
            let pos_mask = step(0.001, pos_optics.g) * step(0.0001, pos_optics.r);
            let pos_dz = exp(-abs(pos_optics.r - center_z) * depth_sharpness);
            let pos_n = unpack_depth_optics_normal(pos_optics);
            let pos_ndot = max(dot(pos_n, center_n), 0.0);
            let w_pos = w * (0.5 * pos_mask * pos_dz * pos_ndot * pos_ndot);
            let s_pos = textureLoad(t_skin_irradiance, pos_px, 0).rgb;
            accum = accum + s_pos * w_pos;
            weight_sum = weight_sum + w_pos;
        }

        let neg_px = center_px - step_px;
        if (neg_px.x >= 0 && neg_px.y >= 0 && neg_px.x <= max_coord.x && neg_px.y <= max_coord.y) {
            let neg_optics = textureLoad(t_skin_depth_optics, neg_px, 0);
            let neg_mask = step(0.001, neg_optics.g) * step(0.0001, neg_optics.r);
            let neg_dz = exp(-abs(neg_optics.r - center_z) * depth_sharpness);
            let neg_n = unpack_depth_optics_normal(neg_optics);
            let neg_ndot = max(dot(neg_n, center_n), 0.0);
            let w_neg = w * (0.5 * neg_mask * neg_dz * neg_ndot * neg_ndot);
            let s_neg = textureLoad(t_skin_irradiance, neg_px, 0).rgb;
            accum = accum + s_neg * w_neg;
            weight_sum = weight_sum + w_neg;
        }
    }

    let diffused = accum / max(weight_sum, vec3<f32>(1e-4));
    let blended = mix(center.rgb, diffused, clamp(u_frame.light_color_sss_scale.w, 0.0, 1.0));
    return vec4<f32>(blended + spec, center.a);
}
"#;

/// Vertex/fragment shader rendering [`HairCardQuad`] cards in linear HDR with
/// bilinear-filtered `t_hair_atlas` strand coverage/ID/root-to-tip/tangent sampling
/// (plus a hashed procedural fallback when unbound), stochastic `R2` blue-noise
/// alpha-dithering, spherical/crown ambient occlusion & deep self-shadowing, and
/// energy-conserving Marschner `R + TT + TRT` dual-scattering (plus legacy
/// [`eval_kajiya_kay_sheen`] helper).
pub const PERSONA_HAIR_CARD_WGSL: &str = r#"
struct PersonaHairUniforms {
    view_proj: mat4x4<f32>,
    model: mat4x4<f32>,
    camera_pos_alpha_cutoff: vec4<f32>,
    light_dir_intensity: vec4<f32>,
    light_color_pad: vec4<f32>,
    base_color_melanin: vec4<f32>,
    optics_params: vec4<f32>,
    fill_dir_intensity: vec4<f32>,
    fill_color_redness: vec4<f32>,
    rim_dir_intensity: vec4<f32>,
    rim_color_backlit: vec4<f32>,
    atlas_dims: vec4<f32>,
    atlas_flags: vec4<f32>,
    head_sphere_ao: vec4<f32>,
};

struct HairCardQuadGpu {
    p0: vec4<f32>,
    p1: vec4<f32>,
    p2: vec4<f32>,
    p3: vec4<f32>,
    uv01: vec4<f32>,
    uv23: vec4<f32>,
    tangent: vec3<f32>,
    lock_id: u32,
};

@group(0) @binding(0) var<uniform> u_hair: PersonaHairUniforms;
@group(0) @binding(1) var<storage, read> b_hair_quads: array<HairCardQuadGpu>;
@group(0) @binding(2) var t_hair_atlas: texture_2d<f32>;
@group(0) @binding(3) var s_hair_atlas: sampler;

struct HairCardVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_tangent: vec3<f32>,
    @location(2) world_normal: vec3<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) @interpolate(flat) lock_id: u32,
    @location(5) local_uv: vec2<f32>,
    @location(6) @interpolate(flat) cell_bounds: vec4<f32>,
};

fn safe_norm_hc(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    if (l2 > 1e-10) {
        return v * inverseSqrt(l2);
    }
    return fallback;
}

fn fract_hc(x: f32) -> f32 {
    return x - floor(x);
}

fn hash_lock_strand(uv: vec2<f32>, lock_id: u32) -> f32 {
    let strand_coord = floor(uv.x * 64.0) + f32(lock_id) * 13.7;
    let h = sin(strand_coord * 12.9898) * 43758.5453;
    return h - floor(h);
}

// Low-discrepancy R2 blue-noise threshold (plastic constant phi_2) in [0, 1)
// with per-lock phase decorrelation so overlapping cards feather cleanly without moire.
fn r2_dither_threshold(frag_xy: vec2<f32>, layer_salt: f32) -> f32 {
    let g = 1.324717957;
    let a1 = 1.0 / g;
    let a2 = 1.0 / (g * g);
    let p = floor(frag_xy) + vec2<f32>(0.5, 0.5);
    let r2 = fract_hc(0.5 + a1 * p.x + a2 * p.y + layer_salt * 0.61803399);
    let jitter = fract_hc(sin(dot(p, vec2<f32>(12.9898, 78.233)) + layer_salt * 17.3) * 43758.5453);
    return fract_hc(r2 + (jitter - 0.5) * 0.16);
}

// Crisp hashed multi-strand procedural fallback matching t_hair_atlas RGBA channel packing:
// (R = coverage, G = strand_id, B = root_to_tip_u, A = tangent_x_encoded).
fn sample_procedural_hair_fallback(u: f32, v: f32, lock_seed: f32, lock_id: u32) -> vec4<f32> {
    let sway_deriv = cos(v * 6.5 + lock_seed * 6.2831853) * 0.11;
    let sway = sin(v * 6.5 + lock_seed * 6.2831853) * 0.022 * smoothstep(0.0, 0.30, v);
    let uc = clamp(u + sway, 0.0, 1.0);

    let lane_count = 42.0;
    let lane_pos = uc * lane_count + (v * 1.4) * (lock_seed - 0.5);
    let lane_id = floor(lane_pos);
    let lane_f = lane_pos - lane_id;

    let h0 = fract_hc(sin(lane_id * 12.9898 + f32(lock_id) * 4.1414) * 43758.5453);
    let h1 = fract_hc(sin(lane_id * 78.233 + f32(lock_id) * 17.31) * 24634.6345);
    let strand_center = 0.5 + (h0 - 0.5) * 0.36;
    let half_w = mix(0.46, 0.18, smoothstep(0.15, 0.96, v)) * (0.72 + 0.55 * h1);
    let dist = abs(lane_f - strand_center);
    let fine_cov = 1.0 - smoothstep(half_w * 0.45, half_w + 0.18, dist);

    // Underlying dense lock core prevents bald gaps near the scalp root.
    let edge_u = smoothstep(0.0, 0.14, uc) * (1.0 - smoothstep(0.86, 1.0, uc));
    let root_core = (1.0 - smoothstep(0.08, 0.68, v)) * 0.88;
    let tip_end = 0.66 + 0.33 * h1;
    let tip_fade = 1.0 - smoothstep(tip_end - 0.28, tip_end, v);
    let edge_v = smoothstep(0.0, 0.02, v) * (1.0 - smoothstep(0.84, 1.0, v));

    let cov = clamp(max(root_core, fine_cov) * edge_u * edge_v * tip_fade, 0.0, 1.0);
    let strand_id_g = clamp(0.18 + 0.72 * h0 + (h1 - 0.5) * 0.16, 0.0, 1.0);
    let tan_x_enc = clamp(0.5 + (sway_deriv + (h0 - 0.5) * 0.22) * 0.5, 0.0, 1.0);
    return vec4<f32>(cov, strand_id_g, clamp(v, 0.0, 1.0), tan_x_enc);
}

fn hair_card_gaussian(variance_b: f32, x: f32) -> f32 {
    let b = max(variance_b, 0.01);
    return exp(-0.5 * (x * x) / (b * b)) / (2.50662827 * b);
}

fn hair_card_schlick(cos_x: f32, eta: f32) -> f32 {
    let f0_root = (1.0 - eta) / (1.0 + eta);
    let f0 = f0_root * f0_root;
    let c = pow(1.0 - clamp(cos_x, 0.0, 1.0), 5.0);
    return f0 + (1.0 - f0) * c;
}

fn hair_card_melanin_sigma(melanin: f32, redness: f32) -> vec3<f32> {
    let m = clamp(melanin, 0.0, 0.9999);
    let r = clamp(redness, 0.0, 1.0);
    let density = -log(1.0 - m);
    let eumelanin = density * (1.0 - r);
    let pheomelanin = density * r;
    return vec3<f32>(
        eumelanin * 0.506 + pheomelanin * 0.343,
        eumelanin * 0.841 + pheomelanin * 0.733,
        eumelanin * 1.653 + pheomelanin * 1.924,
    );
}

// Energy-conserving Marschner R (-2*alpha) + TT (+alpha) + TRT (+3*alpha) dual-scattering.
fn eval_marschner_hair_card_dual_scatter(
    tangent: vec3<f32>,
    light_dir: vec3<f32>,
    view_dir: vec3<f32>,
    melanin: f32,
    redness: f32,
    beta_l: f32,
    beta_n: f32,
    alpha: f32,
    eta: f32,
    backlit: f32,
    spec_scale: f32,
    base_tint: vec3<f32>,
    dual_scatter_weight: f32,
) -> vec3<f32> {
    let t = safe_norm_hc(tangent, vec3<f32>(0.0, -1.0, 0.0));
    let l = safe_norm_hc(light_dir, vec3<f32>(0.0, 1.0, 0.0));
    let v = safe_norm_hc(view_dir, vec3<f32>(0.0, 0.0, 1.0));

    let v_dot_l = clamp(dot(v, l), -1.0, 1.0);
    let sin_theta_l = clamp(dot(l, t), -1.0, 1.0);
    let sin_theta_v = clamp(dot(v, t), -1.0, 1.0);
    let theta_l = asin(sin_theta_l);
    let theta_v = asin(sin_theta_v);
    let theta_h = 0.5 * (theta_l + theta_v);
    let theta_d = 0.5 * abs(theta_v - theta_l);
    let cos_theta_d = max(cos(theta_d), 0.05);

    let lp = l - t * sin_theta_l;
    let vp = v - t * sin_theta_v;
    let norm_prod = sqrt(max(dot(lp, lp) * dot(vp, vp), 0.0));
    var cos_phi = 1.0;
    if (norm_prod > 1e-6) {
        cos_phi = clamp(dot(lp, vp) / norm_prod, -1.0, 1.0);
    }
    let cos_half_phi = sqrt(max(0.5 + 0.5 * cos_phi, 0.0));
    let n_prime = sqrt(max(eta * eta - 1.0 + cos_theta_d * cos_theta_d, 0.01)) / cos_theta_d;
    let sigma_a = hair_card_melanin_sigma(melanin, redness);

    // 1. Primary cuticle reflection R (-2 * alpha) — silky satin sheen without flat-card white flashes.
    let b_r = max(beta_l * 0.58, 0.11);
    let mp_r = hair_card_gaussian(b_r, sin(theta_h + 2.0 * alpha)) * 0.075;
    let np_r = 0.35 + 0.65 * cos_half_phi;
    let f_r = hair_card_schlick(sqrt(max(0.5 + 0.5 * v_dot_l, 0.0)), eta);
    let r_lobe = vec3<f32>(0.96, 0.91, 0.87) * (mp_r * np_r * f_r * spec_scale);

    // 2. Transmitted TT backlight halo (+alpha) with Fresnel complement (1 - F)^2.
    let b_tt = max(beta_l * 0.34, 0.065);
    let mp_tt = hair_card_gaussian(b_tt, sin(theta_h - alpha)) * 0.11;
    let a_inv = 1.0 / max(n_prime, 1.0);
    let h_tt = clamp(cos_half_phi * (1.0 + a_inv * (0.6 - 0.8 * cos_phi)), -0.99, 0.99);
    let f_tt_i = hair_card_schlick(cos_theta_d * sqrt(max(1.0 - h_tt * h_tt, 0.0)), eta);
    let f_tt = (1.0 - f_tt_i) * (1.0 - f_tt_i);
    let path_tt = sqrt(max(1.0 - (h_tt * a_inv) * (h_tt * a_inv), 0.01)) / cos_theta_d;
    let t_tt = exp(-2.0 * sigma_a * path_tt);
    let phi_tt_sharp = clamp(3.65 / (beta_n * 3.3), 1.2, 6.0);
    let np_tt = exp(-phi_tt_sharp * cos_phi - (phi_tt_sharp + 0.33));
    let tt_lobe = t_tt * (mp_tt * np_tt * f_tt * backlit * 0.38);

    // 3. Internal reflection TRT (+3 * alpha) with Fresnel split (1 - F)^2 * F.
    let b_trt = max(beta_l * 0.65, 0.11);
    let mp_trt = hair_card_gaussian(b_trt, sin(theta_h - 3.0 * alpha)) * 0.16;
    let f_trt_i = hair_card_schlick(cos_theta_d * 0.5, eta);
    let f_trt = (1.0 - f_trt_i) * (1.0 - f_trt_i) * f_trt_i;
    let path_trt = 2.0 / cos_theta_d;
    let t_trt = exp(-2.0 * sigma_a * path_trt);
    let trt_sharp = clamp(4.0 / beta_n, 4.0, 20.0);
    let np_trt = exp(trt_sharp * cos_phi - trt_sharp + 0.22);
    let trt_lobe = t_trt * (mp_trt * np_trt * f_trt * 0.85);

    // 4. Dual-scattering multiple-bounce wrap bounded by fiber single-scattering albedo.
    let base_albedo = exp(-sqrt(sigma_a) * 2.65) * base_tint;
    let sin_tl = sqrt(max(1.0 - sin_theta_l * sin_theta_l, 0.0));
    let dual_scatter = base_albedo * (0.30 + 0.70 * sin_tl)
        * clamp(dual_scatter_weight, 0.0, 1.0)
        * 0.16;

    let tint_color = mix(vec3<f32>(1.0), clamp(base_tint, vec3<f32>(0.0), vec3<f32>(1.0)), 0.72);
    let direct_bsdf = r_lobe + (tt_lobe + trt_lobe) * tint_color;
    return min(direct_bsdf + dual_scatter, vec3<f32>(1.6));
}

fn eval_kajiya_kay_sheen(tangent: vec3<f32>, view_dir: vec3<f32>, light_dir: vec3<f32>, lock_jitter: f32) -> vec3<f32> {
    let t = safe_norm_hc(tangent, vec3<f32>(0.0, -1.0, 0.0));
    let v = safe_norm_hc(view_dir, vec3<f32>(0.0, 0.0, 1.0));
    let l = safe_norm_hc(light_dir, vec3<f32>(0.0, 1.0, 0.0));

    let t_dot_l = clamp(dot(t, l), -1.0, 1.0);
    let t_dot_v = clamp(dot(t, v), -1.0, 1.0);
    let sin_tl = sqrt(max(1.0 - t_dot_l * t_dot_l, 0.0));

    let h_raw = l + v;
    let h_len = length(h_raw);
    let h = select(v, h_raw / max(h_len, 1e-6), h_len > 1e-6);
    let t_dot_h = clamp(dot(t, h), -0.99999, 0.99999);
    let theta_h = asin(t_dot_h);

    let r_long = clamp(u_hair.optics_params.x, 0.02, 1.0);
    let r_azim = clamp(u_hair.optics_params.y, 0.05, 1.0);
    let shift = u_hair.optics_params.z;
    let gain = max(u_hair.optics_params.w, 0.0);

    let diff_primary = theta_h - shift;
    let diff_secondary = theta_h + 1.5 * shift;
    let lobe_primary = exp(-(diff_primary * diff_primary) / (2.0 * r_long * r_long));
    let lobe_secondary = exp(-(diff_secondary * diff_secondary) / (8.0 * r_long * r_long));

    let l_perp_raw = l - t * t_dot_l;
    let v_perp_raw = v - t * t_dot_v;
    let l_perp_len = length(l_perp_raw);
    let v_perp_len = length(v_perp_raw);
    let l_perp = select(vec3<f32>(0.0), l_perp_raw / max(l_perp_len, 1e-6), l_perp_len > 1e-6);
    let v_perp = select(vec3<f32>(0.0), v_perp_raw / max(v_perp_len, 1e-6), v_perp_len > 1e-6);

    let cos_phi = clamp(dot(l_perp, v_perp), -1.0, 1.0);
    let azim_power = min(1.0 / r_azim, 32.0);
    let azim = pow(max(0.5 + 0.5 * cos_phi, 1e-5), azim_power);

    let melanin = clamp(u_hair.base_color_melanin.w, 0.0, 1.0);
    let melanin_tx = exp(-melanin * 1.6);
    let base_tint = clamp(u_hair.base_color_melanin.xyz, vec3<f32>(0.0), vec3<f32>(1.0))
        * (0.85 + 0.30 * lock_jitter);
    let albedo = base_tint * (0.25 + 0.75 * melanin_tx);

    let diffuse = albedo * sin_tl;
    let primary_spec = vec3<f32>(lobe_primary * 0.25 * gain);
    let secondary_spec = albedo * (lobe_secondary * azim * 0.5 * gain);

    return clamp(diffuse + primary_spec + secondary_spec, vec3<f32>(0.0), vec3<f32>(4.0));
}

@vertex
fn vs_persona_hair_card(@builtin(vertex_index) vid: u32) -> HairCardVsOut {
    return eval_hair_card_vs(vid);
}

@vertex
fn vs_persona_hair_card_shadow(@builtin(vertex_index) vid: u32) -> HairCardVsOut {
    return eval_hair_card_vs(vid);
}

fn eval_hair_card_vs(vid: u32) -> HairCardVsOut {
    let quad_idx = vid / 6u;
    let tri_corner = vid % 6u;
    var corner_lut = array<u32, 6>(0u, 1u, 2u, 0u, 2u, 3u);
    let corner = corner_lut[tri_corner];

    let q = b_hair_quads[quad_idx];
    var pos_arr = array<vec3<f32>, 4>(q.p0.xyz, q.p1.xyz, q.p2.xyz, q.p3.xyz);
    var uv_arr = array<vec2<f32>, 4>(q.uv01.xy, q.uv01.zw, q.uv23.xy, q.uv23.zw);
    var local_u_arr = array<f32, 4>(0.0, 1.0, 1.0, 0.0);

    let local_pos = pos_arr[corner];
    let uv = uv_arr[corner];
    let local_u = local_u_arr[corner];
    let cols = max(u_hair.atlas_dims.x, 1.0);
    let rows = max(u_hair.atlas_dims.y, 1.0);
    let min_u = min(min(q.uv01.x, q.uv01.z), min(q.uv23.x, q.uv23.z));
    let min_v = min(min(q.uv01.y, q.uv01.w), min(q.uv23.y, q.uv23.w));
    let cell_col = floor(min_u * cols + 1e-4);
    let cell_row = floor(min_v * rows + 1e-4);
    let strand_v = clamp(uv.y * rows - cell_row, 0.0, 1.0);
    let cell_bounds = vec4<f32>(
        cell_col / cols,
        cell_row / rows,
        (cell_col + 1.0) / cols,
        (cell_row + 1.0) / rows,
    );

    let raw_n = cross(q.p1.xyz - q.p0.xyz, q.p3.xyz - q.p0.xyz);
    let local_normal = safe_norm_hc(raw_n, vec3<f32>(0.0, 0.0, 1.0));

    let world_pos4 = u_hair.model * vec4<f32>(local_pos, 1.0);
    let model_mat3 = mat3x3<f32>(
        u_hair.model[0].xyz,
        u_hair.model[1].xyz,
        u_hair.model[2].xyz,
    );
    let world_tangent = safe_norm_hc(model_mat3 * q.tangent, vec3<f32>(0.0, -1.0, 0.0));
    let world_normal = safe_norm_hc(model_mat3 * local_normal, vec3<f32>(0.0, 0.0, 1.0));

    var out: HairCardVsOut;
    out.clip_pos = u_hair.view_proj * world_pos4;
    out.world_pos = world_pos4.xyz;
    out.world_tangent = world_tangent;
    out.world_normal = world_normal;
    out.uv = uv;
    out.lock_id = q.lock_id;
    out.local_uv = vec2<f32>(local_u, strand_v);
    out.cell_bounds = cell_bounds;
    return out;
}

@fragment
fn fs_persona_hair_card(in: HairCardVsOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    let u = in.local_uv.x;
    let v = in.local_uv.y;
    let lock_seed = fract_hc(sin(f32(in.lock_id) * 19.37 + 0.71) * 43758.5453);

    // Sample baked RGBA8 strand texture atlas (bilinearly filtered, clamped inside cell
    // bounds to prevent cross-cell seam bleed) with a crisp hashed fallback when unbound.
    let half_texel = 0.5 * u_hair.atlas_flags.yz;
    let cell_lo = in.cell_bounds.xy + half_texel;
    let cell_hi = max(in.cell_bounds.zw - half_texel, cell_lo);
    let sample_uv = clamp(in.uv, cell_lo, cell_hi);
    let atlas_tex = textureSampleLevel(t_hair_atlas, s_hair_atlas, sample_uv, 0.0);
    let proc_tex = sample_procedural_hair_fallback(u, v, lock_seed, in.lock_id);
    let strand_sample = select(proc_tex, atlas_tex, u_hair.atlas_flags.x > 0.5);

    let alpha = clamp(strand_sample.r, 0.0, 1.0);
    let strand_id_g = clamp(strand_sample.g, 0.0, 1.0);
    let strand_root_u = clamp(strand_sample.b, 0.0, 1.0);
    let atlas_tan_x = strand_sample.a * 2.0 - 1.0;

    // Stochastic R2 blue-noise alpha-dithering on depth-writing core pass eliminates
    // jagged binary 0.48 cutout stair-stepping while keeping dense opaque cores solid.
    let cutoff = u_hair.camera_pos_alpha_cutoff.w;
    if (u_hair.atlas_flags.w > 0.5) {
        let r2 = r2_dither_threshold(in.clip_pos.xy, f32(in.lock_id) * 0.137);
        let dither_band = smoothstep(0.0, 0.85, alpha);
        let pass_prob = clamp(dither_band * 1.15 - cutoff * 0.30, 0.0, 1.0);
        if (alpha < 0.04 || (alpha < 0.88 && pass_prob <= r2)) {
            discard;
        }
    } else if (alpha < cutoff) {
        discard;
    }

    let n_geom = select(-normalize(in.world_normal), normalize(in.world_normal), front_facing);
    let view_dir = safe_norm_hc(u_hair.camera_pos_alpha_cutoff.xyz - in.world_pos, vec3<f32>(0.0, 0.0, 1.0));
    let key_dir = safe_norm_hc(u_hair.light_dir_intensity.xyz, vec3<f32>(0.4, 0.8, 0.45));
    let key_rad = u_hair.light_color_pad.xyz * u_hair.light_dir_intensity.w;
    let fill_dir = safe_norm_hc(u_hair.fill_dir_intensity.xyz, vec3<f32>(-0.5, 0.2, 0.6));
    let fill_rad = u_hair.fill_color_redness.xyz * u_hair.fill_dir_intensity.w;
    let rim_dir = safe_norm_hc(u_hair.rim_dir_intensity.xyz, vec3<f32>(-0.4, 0.5, -0.7));
    let rim_rad = u_hair.rim_color_backlit.xyz * u_hair.rim_dir_intensity.w;

    // Bend shading tangent along the baked atlas tangent X (A channel) & subtle per-strand tilt
    // so curved/coiled locks catch anisotropic Marschner highlights following actual strand flow.
    let card_side = safe_norm_hc(cross(n_geom, in.world_tangent), vec3<f32>(1.0, 0.0, 0.0));
    let t_shaded = safe_norm_hc(
        in.world_tangent + card_side * (atlas_tan_x * 0.55) + n_geom * ((strand_id_g - 0.5) * 0.08),
        in.world_tangent,
    );

    // Spherical / crown ambient occlusion & deep self-shadowing across the hair volume:
    // inner scalp and lower nape strands darken naturally while outer crown locks catch sheen.
    let from_head = in.world_pos - u_hair.head_sphere_ao.xyz;
    let head_dist = length(from_head);
    let head_dir = safe_norm_hc(from_head, n_geom);
    let radial_norm = head_dist / max(u_hair.head_sphere_ao.w, 0.05);

    let crown_elev = smoothstep(-0.45, 0.65, head_dir.y);
    let shell_depth = smoothstep(0.76, 1.14, radial_norm);
    let nape_ao = mix(0.42, 1.0, smoothstep(-0.75, 0.25, head_dir.y));

    let root_ao = mix(0.28, 1.0, smoothstep(0.0, 0.30, strand_root_u));
    let tip_open = mix(0.92, 1.08, smoothstep(0.65, 1.0, strand_root_u));
    let sphere_ao = mix(0.34, 1.0, shell_depth * 0.62 + crown_elev * 0.38) * nape_ao;
    let combined_ao = clamp(root_ao * sphere_ao * tip_open, 0.16, 1.05);

    let melanin = clamp(
        u_hair.base_color_melanin.w + (strand_id_g - 0.5) * 0.22 + (lock_seed - 0.5) * 0.08,
        0.06,
        0.97,
    );
    let redness = clamp(u_hair.fill_color_redness.w, 0.0, 1.0);
    let beta_l = clamp(u_hair.optics_params.x, 0.08, 0.85);
    let beta_n = clamp(u_hair.optics_params.y, 0.08, 0.95);
    let alpha_shift = clamp(u_hair.optics_params.z, -0.25, 0.25);
    let spec_scale = max(u_hair.optics_params.w, 0.0);
    let backlit = max(u_hair.rim_color_backlit.w, 0.0);
    let dual_w = clamp(u_hair.atlas_dims.w, 0.0, 1.0);

    // Rich per-strand melanin variation (G), exact root-to-tip AO (B), and sun-warmed tips.
    let strand_tone = (0.72 + 0.56 * strand_id_g) * (0.86 + 0.28 * lock_seed);
    let tip_warmth = mix(vec3<f32>(1.0), vec3<f32>(1.07, 1.02, 0.94), smoothstep(0.55, 1.0, strand_root_u));
    let base_tint = clamp(u_hair.base_color_melanin.xyz, vec3<f32>(0.02), vec3<f32>(0.96))
        * strand_tone * tip_warmth * combined_ao;

    let spec_crown_boost = mix(0.42, 1.18, crown_elev * 0.55 + shell_depth * 0.45);
    let bsdf_key = eval_marschner_hair_card_dual_scatter(
        t_shaded, key_dir, view_dir, melanin, redness, beta_l, beta_n, alpha_shift, 1.55, backlit, spec_scale * 0.58 * spec_crown_boost, base_tint, dual_w,
    );
    let bsdf_fill = eval_marschner_hair_card_dual_scatter(
        t_shaded, fill_dir, view_dir, melanin, redness, beta_l * 1.15, beta_n, alpha_shift, 1.55, backlit * 0.7, spec_scale * 0.40 * spec_crown_boost, base_tint, dual_w,
    );
    let bsdf_rim = eval_marschner_hair_card_dual_scatter(
        t_shaded, rim_dir, view_dir, melanin, redness, beta_l * 0.95, beta_n, -alpha_shift * 0.5, 1.55, backlit * 0.88, spec_scale * 0.52 * spec_crown_boost, base_tint, dual_w,
    );

    // Volumetric spherical self-shadowing with warm melanin absorption on occluded strands.
    let macro_n_dot_key = dot(head_dir, key_dir);
    let key_shadow = mix(0.24, 1.0, smoothstep(-0.35, 0.55, macro_n_dot_key)) * mix(0.48, 1.0, shell_depth);
    let key_occ = key_shadow * mix(0.55, 1.0, clamp(dot(n_geom, key_dir) * 0.5 + 0.5, 0.0, 1.0));
    let fill_occ = mix(0.45, 1.0, shell_depth) * mix(0.65, 1.0, crown_elev);
    let rim_occ = mix(0.52, 1.0, smoothstep(-0.25, 0.65, dot(head_dir, rim_dir) * 0.5 + 0.5));

    let sigma = hair_card_melanin_sigma(melanin, redness);
    let shadow_chroma = exp(-sigma * (1.0 - key_shadow) * 0.45);
    let fiber_albedo = exp(-sqrt(sigma) * 2.65) * base_tint;
    let hemi = n_geom.y * 0.5 + 0.5;
    let ambient = fiber_albedo * u_hair.light_color_pad.w * mix(0.32, 1.22, hemi) * sphere_ao;

    let lit = max(
        ambient
            + bsdf_key * key_rad * key_occ * shadow_chroma
            + bsdf_fill * fill_rad * fill_occ
            + bsdf_rim * rim_rad * (0.78 * rim_occ),
        vec3<f32>(0.0),
    );
    let out_alpha = select(alpha, 1.0, u_hair.atlas_dims.z > 0.5);
    return vec4<f32>(lit, out_alpha);
}

@fragment
fn fs_persona_hair_card_shadow(in: HairCardVsOut) {
    let u = in.local_uv.x;
    let v = in.local_uv.y;
    let lock_seed = fract_hc(sin(f32(in.lock_id) * 19.37 + 0.71) * 43758.5453);

    let half_texel = 0.5 * u_hair.atlas_flags.yz;
    let cell_lo = in.cell_bounds.xy + half_texel;
    let cell_hi = max(in.cell_bounds.zw - half_texel, cell_lo);
    let sample_uv = clamp(in.uv, cell_lo, cell_hi);
    let atlas_tex = textureSampleLevel(t_hair_atlas, s_hair_atlas, sample_uv, 0.0);
    let proc_tex = sample_procedural_hair_fallback(u, v, lock_seed, in.lock_id);
    let strand_sample = select(proc_tex, atlas_tex, u_hair.atlas_flags.x > 0.5);

    let alpha = clamp(strand_sample.r, 0.0, 1.0);
    let cutoff = u_hair.camera_pos_alpha_cutoff.w;
    if (u_hair.atlas_flags.w > 0.5) {
        let r2 = r2_dither_threshold(in.clip_pos.xy, f32(in.lock_id) * 0.137);
        let dither_band = smoothstep(0.0, 0.85, alpha);
        let pass_prob = clamp(dither_band * 1.15 - cutoff * 0.30, 0.0, 1.0);
        if (alpha < 0.04 || (alpha < 0.88 && pass_prob <= r2)) {
            discard;
        }
    } else if (alpha < cutoff) {
        discard;
    }
}
"#;

/// Per-tier GPU rendering budgets mapped from [`PersonaLodTier`].
///
/// Budgets decrease strictly monotonically across tiers
/// (`HeroLod0 > NearLod1 > CrowdLod2 > ImpostorLod3`) for triangles, hair
/// strands, Separable SSS taps, active bones, and facial morph channels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PersonaLodBudget {
    /// Source LOD tier.
    pub tier: PersonaLodTier,
    /// Maximum triangle count per character draw.
    pub max_triangles: u32,
    /// Maximum hair strand / card-guide elements.
    pub max_hair_strands: u32,
    /// Number of Separable Subsurface Scattering diffusion taps (`0..=6`).
    pub sss_taps: u32,
    /// Maximum active skeletal bone matrices / dual quaternions.
    pub max_bones: u32,
    /// Maximum active PSD / neural morph channels.
    pub max_morph_channels: u32,
    /// Whether baked hair cards are substituted for full strand geometry.
    pub use_hair_cards: bool,
    /// Whether `NeuralMorphDeformer` compute inference is enabled.
    pub neural_morph_enabled: bool,
}

impl PersonaLodBudget {
    /// Maps a [`PersonaLodTier`] into its concrete GPU budget.
    #[must_use]
    pub const fn from_tier(tier: PersonaLodTier) -> Self {
        match tier {
            PersonaLodTier::HeroLod0 => Self {
                tier,
                max_triangles: 65_000,
                max_hair_strands: 32_768,
                sss_taps: 6,
                max_bones: 256,
                max_morph_channels: TOTAL_PSD_CHANNELS as u32,
                use_hair_cards: false,
                neural_morph_enabled: true,
            },
            PersonaLodTier::NearLod1 => Self {
                tier,
                max_triangles: 24_000,
                max_hair_strands: 4_096,
                sss_taps: 4,
                max_bones: 128,
                max_morph_channels: RAW_EXPRESSION_COUNT as u32,
                use_hair_cards: true,
                neural_morph_enabled: true,
            },
            PersonaLodTier::CrowdLod2 => Self {
                tier,
                max_triangles: 6_000,
                max_hair_strands: 512,
                sss_taps: 2,
                max_bones: 48,
                max_morph_channels: 32,
                use_hair_cards: true,
                neural_morph_enabled: false,
            },
            PersonaLodTier::ImpostorLod3 => Self {
                tier,
                max_triangles: 2,
                max_hair_strands: 0,
                sss_taps: 0,
                max_bones: 0,
                max_morph_channels: 0,
                use_hair_cards: false,
                neural_morph_enabled: false,
            },
        }
    }
}

impl From<PersonaLodTier> for PersonaLodBudget {
    fn from(tier: PersonaLodTier) -> Self {
        Self::from_tier(tier)
    }
}

/// Resolution (width and height in texels) of the key-light `Depth32Float` PCF shadow map.
pub const PERSONA_SHADOW_MAP_SIZE: u32 = 2048;

/// Neutral 1×1 linear `SRMF` fallback texel (`R`=spec 0.50, `G`=rough 0.59, `B`=cavity 1.0, `A`=flush 0.50).
const DEFAULT_SRMF_PIXEL: [u8; 4] = [128, 150, 255, 128];

/// Optional authored skin channel planes from the mhpkg `SRMF Baked` / `Scatter Baked` path.
///
/// Every field is optional; `None` (or a `None` entry) keeps the legacy Persona preview
/// shading unchanged. The authored planes are *linear data* (never sRGB-decoded):
/// - `metallic_rgba`: R = authored metallic (`SRMF Baked` channel B); 0 is the
///   authored dielectric value (`T_Body_SRMF.B = 0`) and is actually consumed.
/// - `fuzz_rgba`: R = authored fuzz (`SRMF Baked` channel A).
/// - `mean_free_path_rgba`: RGB = scatter mean free path (`Scatter Baked` RGB),
///   whose luminance scales the scalar SSS scatter weight.
#[derive(Clone, Copy, Debug, Default)]
pub struct PersonaAuthoredSkinChannels<'a> {
    pub metallic_rgba: Option<(&'a [u8], u32, u32)>,
    pub fuzz_rgba: Option<(&'a [u8], u32, u32)>,
    pub mean_free_path_rgba: Option<(&'a [u8], u32, u32)>,
}

/// Input geometry and optional textures for [`WgpuRenderDevice::render_persona_mesh_offscreen_rgba`].
#[derive(Clone, Copy, Debug)]
pub struct PersonaMeshInput<'a> {
    /// Vertex positions in mesh local space.
    pub positions: &'a [bevy_math::Vec3],
    /// Per-vertex unit normals aligned 1:1 with `positions`.
    pub normals: &'a [bevy_math::Vec3],
    /// Per-vertex texture coordinates aligned 1:1 with `positions` (top-left origin `[0, 0]`).
    pub uvs: &'a [bevy_math::Vec2],
    /// Triangle list indices into `positions` (`indices.len()` must be a multiple of 3).
    pub indices: &'a [u32],
    /// Optional tightly-packed sRGB RGBA8 albedo texture `(bytes, width, height)`.
    pub albedo_rgba: Option<(&'a [u8], u32, u32)>,
    /// Optional tightly-packed linear RGBA8 OpenGL tangent-space normal map `(bytes, width, height)`.
    pub normal_rgba: Option<(&'a [u8], u32, u32)>,
    /// Optional tightly-packed linear RGBA8 `SRMF` texture `(bytes, width, height)`:
    /// `R` = specular intensity, `G` = roughness, `B` = micro-cavity/AO, `A` = vascular flush mask.
    pub srmf_rgba: Option<(&'a [u8], u32, u32)>,
    /// Optional authored mhpkg skin channels (metallic, fuzz, mean free path).
    /// `None` keeps the legacy preview shading exactly unchanged.
    pub authored_skin: Option<PersonaAuthoredSkinChannels<'a>>,
}

/// A single submesh belonging to a multi-mesh character rendered via
/// [`WgpuRenderDevice::render_persona_character_offscreen_rgba`].
#[derive(Clone, Debug)]
pub struct PersonaCharacterSubmesh<'a> {
    pub mesh: PersonaMeshInput<'a>,
    pub base_color_tint: [f32; 4],
    /// `0.0` for opaque skin/body/eyes, `0.35` for alpha-masked hair/brows/lashes.
    pub alpha_cutoff: f32,
    pub is_hair_or_eyelash: bool,
    /// When `true`, primes depth + edge color in Pass 1 and re-shades cleanly after SSS in Pass 2c
    /// with the dedicated corneal-gloss eye shader (`fs_persona_mesh_eye`).
    pub is_eye: bool,
}

/// Source material data for the imported portrait path. Procedural characters
/// keep their existing material and groom inputs.
#[derive(Clone, Copy, Debug)]
pub struct PersonaImportedSurface<'a> {
    pub alpha_blend: bool,
    pub double_sided: bool,
    pub roughness: f32,
    pub tangents: &'a [[f32; 4]],
    pub anisotropy: [f32; 2],
    pub anisotropy_rgba: Option<(&'a [u8], u32, u32)>,
}

/// One independent character (or prop) entry in a shared-camera lineup rendered via
/// [`WgpuRenderDevice::render_persona_lineup_offscreen_rgba`].
#[derive(Clone, Copy, Debug)]
pub struct PersonaLineupEntry<'a> {
    pub dispatch: &'a PersonaGpuFrameDispatch,
    pub submeshes: &'a [PersonaCharacterSubmesh<'a>],
}

/// Diagnostic-only studio lighting override for
/// [`WgpuRenderDevice::render_persona_comparison_with_lighting_rgba`].
///
/// All directions are in Persona world space and point **from the subject
/// toward the light** (they are the `L` in `N·L`). The default comparison
/// renderer keeps its camera-anchored three-point studio rig; this struct is
/// only consulted by the explicit parity entry point. `ambient_scale`
/// multiplies the existing hemisphere ambient, `exposure` replaces the
/// comparison tone-map exposure, and `black_background` selects black instead
/// of the Studio Obsidian gradient backdrop.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PersonaStudioLightingOverride {
    pub key_direction: [f32; 3],
    pub key_intensity: f32,
    pub key_color: [f32; 3],
    pub fill_direction: [f32; 3],
    pub fill_intensity: f32,
    pub fill_color: [f32; 3],
    pub rim_direction: [f32; 3],
    pub rim_intensity: f32,
    pub rim_color: [f32; 3],
    pub ambient_scale: f32,
    pub exposure: f32,
    pub black_background: bool,
}

/// Optional camera framing override for Persona offscreen renders.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PersonaCameraOverride {
    /// Vertical field of view in degrees (clamped to `10.0..=90.0`).
    pub fov_y_deg: f32,
    /// Horizontal orbit angle around the subject in degrees (`0.0` = straight-on `+Z`).
    pub yaw_deg: f32,
    /// Vertical elevation angle in degrees (`0.0` = level horizon).
    pub pitch_deg: f32,
    /// Distance multiplier (`dist /= zoom`, clamped to `0.25..=4.0`).
    pub zoom: f32,
    /// Fraction of bounding-box height added to the look-at target Y.
    pub target_y_bias: f32,
}

impl Default for PersonaCameraOverride {
    fn default() -> Self {
        Self {
            fov_y_deg: 35.0,
            yaw_deg: 0.0,
            pitch_deg: 0.0,
            zoom: 1.0,
            target_y_bias: 0.0,
        }
    }
}

impl PersonaCameraOverride {
    /// Computes vertical FOV matching a 35mm full-frame sensor (24 mm height)
    /// for the given focal length in millimetres (`2 * atan(12 / focal_mm)`).
    #[must_use]
    pub fn from_focal_mm(focal_mm: f32) -> Self {
        let focal = if focal_mm.is_finite() {
            focal_mm.max(10.0)
        } else {
            50.0
        };
        let fov_y_deg = (2.0 * (12.0 / focal).atan().to_degrees()).clamp(10.0, 90.0);
        Self {
            fov_y_deg,
            ..Default::default()
        }
    }
}

/// Round 40: authored MetaHuman iris material numbers. These are the raw
/// authored values (not a generated map); the shader applies a documented
/// procedural interpretation. `primary_color_uv` and `secondary_color_uv` are
/// UE iris-picker coordinates and have no RGB meaning without the unavailable
/// Iris006 lookup/palette; the shader keeps them in the uniform for receipts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PersonaEyeIrisAuthored {
    /// `[primary_color_u, primary_color_v]`.
    pub primary_color_uv: [f32; 2],
    /// `[secondary_color_u, secondary_color_v]`.
    pub secondary_color_uv: [f32; 2],
    /// Authored radial colour blend amount in `[0,1]`.
    pub color_blend: f32,
    /// Authored colour blend softness in `[0,1]`.
    pub color_blend_softness: f32,
    /// Authored iris pattern rotation.
    pub rotation: f32,
    /// Authored iris shadow detail / fibre contrast.
    pub shadow_details: f32,
    /// Authored limbal-ring size.
    pub limbal_ring_size: f32,
    /// Authored limbal-ring softness.
    pub limbal_ring_softness: f32,
    /// Authored limbal-ring multiply colour RGBA.
    pub limbal_ring_color: [f32; 4],
    /// Authored global iris saturation.
    pub global_saturation: f32,
    /// Authored global iris tint RGBA.
    pub global_tint: [f32; 4],
    /// Numeric pattern label (Iris006 -> 6); no pattern atlas is available.
    pub pattern_id: u32,
    /// `true` for the authored `Radial` blend, `false` for structural.
    pub radial_blend: bool,
}

/// Optional authored eye-look parameters for the procedural corneal eye pass.
///
/// `MhpkgLookSpec::eyes_settings` carries per-eye pupil dilation, limbal ring
/// size, iris shadow detail and sclera tint. The diagnostic eye comparator
/// historically fell back to fixed clay values whenever `eye_iris_rgb` was
/// set (`pupil_dilation = 0.22`, `limbus_darkening = 0.28`,
/// `sclera_tint = [0.71, 0.68, 0.63]`, `iris_fiber_contrast = 0.35`). This
/// override applies sourced values on top of that path without changing the
/// behaviour of dispatches that leave it `None` (all existing callers).
///
/// - `pupil_dilation`: authored `FMetaHumanCharacterEyePupilProperties.dilation`.
/// - `limbus_darkening`: authored iris `limbal_ring_size` (the closest
///   authored driver of the procedural limbal darkening).
/// - `sclera_tint_rgb`: authored `EyeScleraProperties.tint` RGB when
///   `use_custom_tint` is on.
/// - `iris_fiber_contrast`: authored iris `shadow_details`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PersonaEyeLookOverride {
    pub pupil_dilation: f32,
    pub limbus_darkening: f32,
    pub sclera_tint_rgb: [f32; 3],
    pub iris_fiber_contrast: f32,
    /// Eye-local eyelid opening `[upper_y, lower_y, upper_arch, lower_arch_ratio]`
    /// in eyeball-radius units. Legacy/None uses `[0.62, -0.54, 0.24, 0.65]`.
    /// The MC Tina neutral head aperture envelope measures about
    /// `[0.302, -0.470, 0.387, 0.42]`; calibrating it makes the existing
    /// upper-lid shadow, orbital AO and corner darkening appear on the visible
    /// eyeball instead of above the mesh opening.
    pub eyelid_aperture: [f32; 4],
    /// Procedural iris radial rim darkening in `[0, 1]` (`0` = legacy flat iris).
    pub iris_rim_darkening: f32,
    /// Amber collarette mix strength (legacy/None default is `0.44`).
    pub iris_collarette: f32,
    /// Corneal specular + environment reflection gain (`1.0` = legacy).
    pub cornea_specular_gain: f32,
    /// Analytic socket AO gain in `[0, 1]` (`0.0` = legacy). Applied as an
    /// extra `upper_ao * corner_ao` factor over the existing eye shadow
    /// (`iris_shape.w`), darkening the sclera under the lid without changing
    /// the catchlight or geometry.
    pub socket_ao: f32,
    /// Round 14: strength in `[0, 1]` of real key-light shadow-map occlusion
    /// for the procedural eye pass (`0.0` = legacy, byte-identical round-13).
    /// The eye pass multiplies direct sclera/iris irradiance and specular by
    /// the 16-tap PCF visibility from the scene's 2048² depth shadow map.
    pub shadow_occlusion: f32,
    /// Round 18: owned procedural iris-detail strength in `[0, 1]` (`0.0` =
    /// legacy pattern, byte-identical). Adds finer ciliary-zone fibres and
    /// irregular stromal crypts; no authored iris texture is required.
    pub iris_detail: f32,
    /// Round 40: authored iris material numbers from the MetaHuman look.
    /// `None` leaves every prior tile byte-identical.
    pub iris_authored: Option<PersonaEyeIrisAuthored>,
    /// Round 55: strength in `[0, 1]` for the optional eye normal map bound
    /// through `PersonaMeshInput.normal_rgba`. `0.0` keeps legacy output;
    /// only tiles that bind a real eye normal map set this.
    pub eye_normal_strength: f32,
}

/// 16-byte aligned frame and 3-point studio lighting uniform block for [`PERSONA_MESH_SSS_WGSL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct PersonaMeshFrameUniforms {
    view_proj: [[f32; 4]; 4],
    model: [[f32; 4]; 4],
    light_view_proj: [[f32; 4]; 4],
    /// `[camera_x, camera_y, camera_z, time_seconds]`.
    camera_pos_time: [f32; 4],
    /// `[key_dir_x, key_dir_y, key_dir_z, key_intensity]`.
    key_dir_intensity: [f32; 4],
    /// `[key_r, key_g, key_b, sss_strength]`.
    key_color_sss_scale: [f32; 4],
    /// `[fill_dir_x, fill_dir_y, fill_dir_z, fill_intensity]`.
    fill_dir_intensity: [f32; 4],
    /// `[fill_r, fill_g, fill_b, exposure]`.
    fill_color_exposure: [f32; 4],
    /// `[rim_dir_x, rim_dir_y, rim_dir_z, rim_intensity]`.
    rim_dir_intensity: [f32; 4],
    /// `[rim_r, rim_g, rim_b, has_albedo_tex]`.
    rim_color_pad: [f32; 4],
    /// Linear RGBA tint multiplied against the sampled base-color texture.
    base_color_tint: [f32; 4],
    /// `[alpha_cutoff, is_hair_or_eyelash (0.0/1.0), is_double_sided, has_srmf_tex]`.
    submesh_params: [f32; 4],
    /// `[inv_shadow_res, shadow_world_texel, normal_offset_world, shadow_depth_bias]`.
    shadow_params: [f32; 4],
    /// `[optics_vertex_offset, is_eye (0/1), 0, 0]`.
    optics_meta: [u32; 4],
    /// Blend flag, imported roughness (negative for legacy), anisotropy strength and rotation.
    source_surface: [f32; 4],
    /// `[ambient_scale, 0, 0, black_background]` for the opt-in parity light path.
    lighting_controls: [f32; 4],
    /// `[s8_enabled, s8_gain, 0, 0]` for the S8 micro-normal variance path.
    micro_normal_controls: [f32; 4],
    /// `[has_authored_metallic, has_authored_fuzz, has_authored_mfp, 0]`.
    /// Zero keeps the legacy preview shading unchanged.
    authored_skin: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<PersonaMeshFrameUniforms>().is_multiple_of(16));

/// Vertex, fragment, shadow, eye, and final ACES/sRGB composite shaders for real 3D human head meshes.
///
/// Consumes [`SkinWgslUniforms`] and 2-byte/vertex [`SkinOpticsVertex`] payloads unpacked
/// from `u32` words for:
/// - Pass 0: `2048×2048` `Depth32Float` key-light shadow map (`vs_persona_mesh_shadow_opaque`,
///   `vs_persona_mesh_shadow` + `fs_persona_mesh_shadow_cutout`),
/// - screen-space cotangent-frame TBN normal mapping from `t_normal` + subtle procedural pores,
/// - `t_srmf` linear RGBA surface optics (`R`=specular, `G`=roughness, `B`=cavity/AO, `A`=flush),
/// - `t_albedo` modulated by `SkinComplexionParams` (`melanin`, `hemoglobin_flush`, `oil_sheen`),
/// - 3-point studio lighting (warm PCF-shadowed key, cool rim/back kicker, soft fill) with wrap SSS
///   and dual-lobe GGX specular into linear HDR `Rgba16Float`,
/// - followed by 2-pass `fs_persona_sss_separable`, Pass 2c unblurred `fs_persona_mesh_eye` /
///   `fs_persona_mesh_hair`, and `fs_persona_mesh_tonemap` (ACES filmic tone mapping + sRGB encoding).
pub const PERSONA_MESH_SSS_WGSL: &str = r#"
struct PersonaMeshFrameUniforms {
    view_proj: mat4x4<f32>,
    model: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    camera_pos_time: vec4<f32>,
    key_dir_intensity: vec4<f32>,
    key_color_sss_scale: vec4<f32>,
    fill_dir_intensity: vec4<f32>,
    fill_color_exposure: vec4<f32>,
    rim_dir_intensity: vec4<f32>,
    rim_color_pad: vec4<f32>,
    base_color_tint: vec4<f32>,
    submesh_params: vec4<f32>,
    shadow_params: vec4<f32>,
    optics_meta: vec4<u32>,
    source_surface: vec4<f32>,
    lighting_controls: vec4<f32>,
    micro_normal_controls: vec4<f32>,
    authored_skin: vec4<f32>,
};

struct SkinWgslUniforms {
    pigment_scatter: vec4<f32>,
    surface_optics: vec4<f32>,
    separable_sss_weights: array<vec4<f32>, 6>,
};

@group(0) @binding(0) var<uniform> u_frame: PersonaMeshFrameUniforms;
@group(0) @binding(1) var<uniform> u_skin: SkinWgslUniforms;
@group(0) @binding(2) var<storage, read> b_skin_optics: array<u32>;
@group(0) @binding(3) var t_albedo: texture_2d<f32>;
@group(0) @binding(4) var t_normal: texture_2d<f32>;
@group(0) @binding(5) var s_mesh_linear: sampler;
@group(0) @binding(6) var t_srmf: texture_2d<f32>;
@group(0) @binding(7) var t_anisotropy: texture_2d<f32>;
@group(0) @binding(8) var t_authored_metallic: texture_2d<f32>;
@group(0) @binding(9) var t_authored_fuzz: texture_2d<f32>;
@group(0) @binding(10) var t_authored_mfp: texture_2d<f32>;

@group(1) @binding(0) var t_shadow_map: texture_depth_2d;
@group(1) @binding(1) var s_shadow_cmp: sampler_comparison;

@group(2) @binding(0) var t_hdr_input: texture_2d<f32>;
@group(2) @binding(1) var s_hdr_linear: sampler;

struct MeshVertexIn {
    @builtin(vertex_index) vid: u32,
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) tangent: vec4<f32>,
};

struct MeshVertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) scatter_thickness: vec2<f32>,
    @location(4) color: vec4<f32>,
    @location(5) tangent: vec4<f32>,
};

struct ShadowMeshVertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) alpha: f32,
};

struct FullscreenOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

fn unpack_skin_optics_word(packed_word: u32, vertex_idx: u32) -> vec2<f32> {
    let half_shift: u32 = (vertex_idx & 1u) * 16u;
    let half_u16: u32 = (packed_word >> half_shift) & 0xFFFFu;
    let scatter_u8: u32 = half_u16 & 0xFFu;
    let thickness_u8: u32 = (half_u16 >> 8u) & 0xFFu;
    return vec2<f32>(f32(scatter_u8) / 255.0, f32(thickness_u8) / 255.0);
}

fn hash21_mesh(p: vec2<f32>) -> f32 {
    let h = dot(p, vec2<f32>(127.1, 311.7));
    let s = sin(h) * 43758.547;
    return s - floor(s);
}

fn value_noise_2d_mesh(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21_mesh(i);
    let b = hash21_mesh(i + vec2<f32>(1.0, 0.0));
    let c = hash21_mesh(i + vec2<f32>(0.0, 1.0));
    let d = hash21_mesh(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn eval_pore_relief_mesh(uv: vec2<f32>, pore_scale: f32) -> vec3<f32> {
    let freq = max(pore_scale, 0.05) * 210.0;
    let q = uv * freq;
    let eps = 0.25;
    let h0 = value_noise_2d_mesh(q) * 0.65
        + value_noise_2d_mesh(q * 2.4 + vec2<f32>(7.1, 3.7)) * 0.35;
    let hx = value_noise_2d_mesh(q + vec2<f32>(eps, 0.0)) * 0.65
        + value_noise_2d_mesh((q + vec2<f32>(eps, 0.0)) * 2.4 + vec2<f32>(7.1, 3.7)) * 0.35;
    let hy = value_noise_2d_mesh(q + vec2<f32>(0.0, eps)) * 0.65
        + value_noise_2d_mesh((q + vec2<f32>(0.0, eps)) * 2.4 + vec2<f32>(7.1, 3.7)) * 0.35;
    let dx = (hx - h0) / eps;
    let dy = (hy - h0) / eps;
    return vec3<f32>(dx * 0.045, dy * 0.045, h0);
}

fn eval_cotangent_basis(
    n_geom: vec3<f32>,
    world_pos: vec3<f32>,
    uv: vec2<f32>,
) -> mat3x3<f32> {
    let dp1 = dpdx(world_pos);
    let dp2 = dpdy(world_pos);
    let duv1 = dpdx(uv);
    let duv2 = dpdy(uv);
    let det = duv1.x * duv2.y - duv2.x * duv1.y;
    if (abs(det) < 1e-10) {
        let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n_geom.y) > 0.9);
        let t = normalize(cross(up, n_geom));
        let b = cross(n_geom, t);
        return mat3x3<f32>(t, b, n_geom);
    }
    let inv_det = 1.0 / det;
    let t_raw = (dp1 * duv2.y - dp2 * duv1.y) * inv_det;
    let b_raw = (dp2 * duv1.x - dp1 * duv2.x) * inv_det;
    let t_proj = t_raw - n_geom * dot(n_geom, t_raw);
    let b_proj = b_raw - n_geom * dot(n_geom, b_raw);
    let t_len = length(t_proj);
    let b_len = length(b_proj);
    if (t_len < 1e-6 || b_len < 1e-6) {
        let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n_geom.y) > 0.9);
        let t = normalize(cross(up, n_geom));
        let b = cross(n_geom, t);
        return mat3x3<f32>(t, b, n_geom);
    }
    return mat3x3<f32>(t_proj / t_len, b_proj / b_len, n_geom);
}

fn perturb_normal_cotangent(
    n_geom: vec3<f32>,
    world_pos: vec3<f32>,
    uv: vec2<f32>,
    map_n: vec3<f32>,
) -> vec3<f32> {
    let tbn = eval_cotangent_basis(n_geom, world_pos, uv);
    return normalize(tbn[0] * map_n.x + tbn[1] * map_n.y + tbn[2] * map_n.z);
}

fn eval_kajiya_kay_mesh_light(
    albedo: vec3<f32>,
    tangent: vec3<f32>,
    n: vec3<f32>,
    view_dir: vec3<f32>,
    light_dir: vec3<f32>,
    radiance: vec3<f32>,
    shift: f32,
    r_long: f32,
) -> vec3<f32> {
    let t = normalize(tangent);
    let t_dot_l = clamp(dot(t, light_dir), -1.0, 1.0);
    let t_dot_v = clamp(dot(t, view_dir), -1.0, 1.0);
    let sin_tl = sqrt(max(1.0 - t_dot_l * t_dot_l, 0.0));
    let n_wrap = clamp((dot(n, light_dir) + 0.45) / 1.45, 0.0, 1.0);

    let h_raw = light_dir + view_dir;
    let h_len = length(h_raw);
    let h = select(view_dir, h_raw / max(h_len, 1e-6), h_len > 1e-6);
    let t_dot_h = clamp(dot(t, h), -0.99999, 0.99999);
    let theta_h = asin(t_dot_h);

    let diff_p = theta_h - shift;
    let diff_s = theta_h + 1.5 * shift;
    let lobe_p = exp(-(diff_p * diff_p) / (2.0 * r_long * r_long));
    let lobe_s = exp(-(diff_s * diff_s) / (8.0 * r_long * r_long));

    let l_perp = light_dir - t * t_dot_l;
    let v_perp = view_dir - t * t_dot_v;
    let lp_len = length(l_perp);
    let vp_len = length(v_perp);
    let cos_phi = select(
        0.5,
        clamp(dot(l_perp / max(lp_len, 1e-6), v_perp / max(vp_len, 1e-6)), -1.0, 1.0),
        lp_len > 1e-5 && vp_len > 1e-5,
    );
    let azim = pow(max(0.5 + 0.5 * cos_phi, 1e-5), 4.0);

    let inv_pi = 0.31830989;
    let diffuse = albedo * inv_pi * mix(sin_tl, n_wrap, 0.55);
    let primary_spec = vec3<f32>(0.98, 0.90, 0.82) * (lobe_p * 0.024 * n_wrap);
    let secondary_spec = (albedo * 1.45) * (lobe_s * azim * 0.14 * n_wrap);
    return (diffuse + primary_spec + secondary_spec) * radiance;
}

fn fresnel_schlick_mesh(cos_theta: f32, f0: f32) -> f32 {
    let om = 1.0 - clamp(cos_theta, 0.0, 1.0);
    let om2 = om * om;
    return f0 + (1.0 - f0) * (om2 * om2 * om);
}

fn ggx_ndf_mesh(n_dot_h: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(3.14159265 * denom * denom, 1e-5);
}

// S8: GGX uses alpha = roughness^2. Spreading the NDF by normal variance v
// gives alpha_eff = sqrt(alpha^2 + v), i.e. roughness_eff = (roughness^4 + v)^(1/4).
fn roughness_with_normal_variance(roughness: f32, variance: f32) -> f32 {
    let alpha = roughness * roughness;
    return sqrt(sqrt(alpha * alpha + max(variance, 0.0)));
}

fn smith_g1_mesh(n_dot_x: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) * 0.125;
    return n_dot_x / max(n_dot_x * (1.0 - k) + k, 1e-4);
}

fn sample_persona_key_shadow_pcf(
    world_pos: vec3<f32>,
    n_geom: vec3<f32>,
    key_dir: vec3<f32>,
) -> f32 {
    let n_dot_l = clamp(dot(n_geom, key_dir), 0.0, 1.0);
    let slope = 1.0 - n_dot_l;
    let normal_offset = u_frame.shadow_params.z * (0.65 + 1.35 * slope);
    let biased_pos = world_pos + n_geom * normal_offset;
    let light_clip = u_frame.light_view_proj * vec4<f32>(biased_pos, 1.0);
    if (abs(light_clip.w) < 1e-6) {
        return 1.0;
    }
    let ndc = light_clip.xyz / light_clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let depth = ndc.z - u_frame.shadow_params.w * (0.45 + 1.25 * slope);
    if (uv.x <= 0.001 || uv.x >= 0.999 || uv.y <= 0.001 || uv.y >= 0.999 || depth <= 0.0 || depth >= 1.0) {
        return 1.0;
    }

    let inv_res = u_frame.shadow_params.x;
    let poisson = array<vec2<f32>, 16>(
        vec2<f32>(-0.94201624, -0.39906216),
        vec2<f32>( 0.94558609, -0.76890725),
        vec2<f32>(-0.09418410, -0.92938870),
        vec2<f32>( 0.34495938,  0.29387760),
        vec2<f32>(-0.91588581,  0.45771432),
        vec2<f32>(-0.81544232, -0.87912464),
        vec2<f32>(-0.38277543,  0.27676845),
        vec2<f32>( 0.97484398,  0.75648379),
        vec2<f32>( 0.44323325, -0.97511554),
        vec2<f32>( 0.53742981, -0.47373420),
        vec2<f32>(-0.26496911, -0.41893023),
        vec2<f32>( 0.79197514,  0.19090188),
        vec2<f32>(-0.24188840,  0.99706507),
        vec2<f32>(-0.81409955,  0.91437590),
        vec2<f32>( 0.19984126,  0.78641367),
        vec2<f32>( 0.14383161, -0.14100790),
    );
    let noise = hash21_mesh(world_pos.xz * 73.1 + world_pos.yy * 31.7 + uv * 19.3);
    let angle = noise * 6.2831853;
    let s = sin(angle);
    let c = cos(angle);
    let filter_radius = inv_res * 2.25;

    var vis = 0.0;
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let p = poisson[i];
        let rot = vec2<f32>(p.x * c - p.y * s, p.x * s + p.y * c);
        let sample_uv = clamp(uv + rot * filter_radius, vec2<f32>(0.0), vec2<f32>(1.0));
        vis = vis + textureSampleCompareLevel(t_shadow_map, s_shadow_cmp, sample_uv, depth);
    }
    return vis * (1.0 / 16.0);
}

struct StudioLightSplit {
    diffuse: vec3<f32>,
    spec: vec3<f32>,
};

struct MeshMrtOut {
    @location(0) diffuse_hdr: vec4<f32>,
    @location(1) spec_hdr: vec4<f32>,
    @location(2) depth_optics: vec4<f32>,
};

fn eval_studio_light_split(
    albedo: vec3<f32>,
    n: vec3<f32>,
    n_geom: vec3<f32>,
    view_dir: vec3<f32>,
    light_dir: vec3<f32>,
    radiance: vec3<f32>,
    local_scatter: f32,
    thinness: f32,
    hemoglobin_flush: f32,
    scatter_radius_mm: f32,
    oil_sheen: f32,
    sweat_amount: f32,
    rough_base_in: f32,
    rough_oil_in: f32,
    spec_gain: f32,
    diffuse_ao: f32,
    cavity_ao: f32,
    f0: f32,
    is_rim: bool,
    fuzz_amount: f32,
) -> StudioLightSplit {
    let n_dot_l = dot(n, light_dir);
    let n_dot_l_sat = clamp(n_dot_l, 0.0, 1.0);
    let burley_mfp = vec3<f32>(
        max(u_skin.separable_sss_weights[0].w, 0.0),
        max(u_skin.separable_sss_weights[1].w, 0.0),
        max(u_skin.separable_sss_weights[2].w, 0.0),
    );
    let has_burley = burley_mfp.x > 0.0;
    let eff_scatter_mm = select(scatter_radius_mm, burley_mfp.x, has_burley);
    let sss_norm = clamp(eff_scatter_mm / 3.0, 0.15, 1.6) * local_scatter;
    let spectral_wrap_rgb = select(
        vec3<f32>(1.0),
        clamp(burley_mfp / max(burley_mfp.x, 1e-4), vec3<f32>(0.20), vec3<f32>(1.0)),
        has_burley,
    );

    // Wrap subsurface scattering tinted warm red along the shadow terminator.
    let wrap_amt = 0.28 + 0.25 * local_scatter;
    let wrap = clamp((n_dot_l + wrap_amt) / (1.0 + wrap_amt), 0.0, 1.0);
    let band = clamp((wrap - n_dot_l_sat) * 2.2, 0.0, 1.0);
    let sss_tint = mix(vec3<f32>(1.0), vec3<f32>(1.0, 0.42, 0.28), (0.35 + 0.50 * hemoglobin_flush) * band);

    var sss_irradiance = vec3<f32>(0.0);
    for (var k: u32 = 0u; k < 6u; k = k + 1u) {
        let tap_w = u_skin.separable_sss_weights[k].rgb;
        let step_rgb = vec3<f32>(0.075 * f32(k + 1u) * sss_norm) * spectral_wrap_rgb;
        let tap_wrap = clamp((vec3<f32>(n_dot_l) + step_rgb) / (vec3<f32>(1.0) + step_rgb), vec3<f32>(0.0), vec3<f32>(1.0));
        sss_irradiance = sss_irradiance + tap_w * mix(vec3<f32>(n_dot_l_sat), tap_wrap, 0.65);
    }

    // Back-scattering dermal translucency through thin regions (ears, nostrils, outer cheeks).
    let back_dot = clamp(dot(view_dir, -light_dir + n_geom * 0.40), 0.0, 1.0);
    let back_gain = select(0.28, 0.72, is_rim);
    let back_sss = pow(max(back_dot, 1e-5), 2.4) * thinness * (0.25 + 0.75 * hemoglobin_flush) * back_gain;
    let inv_pi = 0.31830989;
    let diffuse = albedo * inv_pi * (sss_irradiance * sss_tint + vec3<f32>(0.92, 0.25, 0.14) * back_sss) * diffuse_ao;

    // Energy-conserving dual-lobe GGX specular (epidermis + sebum/oil sheen) driven by SRMF.
    let h_vec = normalize(light_dir + view_dir);
    let n_dot_h = clamp(dot(n, h_vec), 0.0, 1.0);
    let n_dot_v = clamp(dot(n, view_dir), 1e-4, 1.0);
    let h_dot_v = clamp(dot(h_vec, view_dir), 0.0, 1.0);
    let fresnel = fresnel_schlick_mesh(h_dot_v, f0);

    let rough_base = rough_base_in;
    let rough_oil = rough_oil_in;
    let g_base = smith_g1_mesh(n_dot_v, rough_base) * smith_g1_mesh(max(n_dot_l, 1e-4), rough_base);
    let g_oil = smith_g1_mesh(n_dot_v, rough_oil) * smith_g1_mesh(max(n_dot_l, 1e-4), rough_oil);
    let spec_denom = max(4.0 * n_dot_v * max(n_dot_l, 1e-4), 0.05);
    let spec_ao = clamp(
        pow(max(n_dot_v + cavity_ao, 0.0), exp2(-16.0 * rough_base - 1.0)) - 1.0 + cavity_ao,
        0.10,
        1.0,
    );
    let spec_base = ggx_ndf_mesh(n_dot_h, rough_base) * g_base * fresnel * 0.38 / spec_denom;
    let spec_oil = ggx_ndf_mesh(n_dot_h, rough_oil) * g_oil * fresnel * (oil_sheen * 0.16 + sweat_amount * 0.35) / spec_denom;
    let spec = vec3<f32>(spec_base + spec_oil) * n_dot_l_sat * spec_gain * spec_ao;

    // Authored fuzz: a grazing-angle sheen (not an albedo term). fuzz_amount is
    // exactly 0 when no authored fuzz plane is bound, so the legacy path is unchanged.
    let fuzz_sheen = fuzz_amount
        * pow(1.0 - n_dot_v, 2.5)
        * (0.20 * n_dot_l_sat + 0.04)
        * mix(albedo, vec3<f32>(1.0), 0.35);

    // Subtle cool Fresnel rim grazing lift for studio separation.
    let rim_grazing = select(0.0, pow(1.0 - n_dot_v, 3.2) * (0.12 + 0.55 * clamp(dot(n_geom, light_dir) * 0.5 + 0.5, 0.0, 1.0)) * cavity_ao, is_rim);

    var out: StudioLightSplit;
    out.diffuse = diffuse * radiance;
    out.spec = (spec + fuzz_sheen + vec3<f32>(rim_grazing * 0.05)) * radiance;
    return out;
}

fn eval_studio_light(
    albedo: vec3<f32>,
    n: vec3<f32>,
    n_geom: vec3<f32>,
    view_dir: vec3<f32>,
    light_dir: vec3<f32>,
    radiance: vec3<f32>,
    local_scatter: f32,
    thinness: f32,
    hemoglobin_flush: f32,
    scatter_radius_mm: f32,
    oil_sheen: f32,
    sweat_amount: f32,
    rough_base_in: f32,
    rough_oil_in: f32,
    spec_gain: f32,
    diffuse_ao: f32,
    cavity_ao: f32,
    f0: f32,
    is_rim: bool,
    fuzz_amount: f32,
) -> vec3<f32> {
    let split = eval_studio_light_split(
        albedo, n, n_geom, view_dir, light_dir, radiance,
        local_scatter, thinness, hemoglobin_flush, scatter_radius_mm,
        oil_sheen, sweat_amount, rough_base_in, rough_oil_in, spec_gain,
        diffuse_ao, cavity_ao, f0, is_rim, fuzz_amount,
    );
    return split.diffuse + split.spec;
}

fn aces_filmic(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

@vertex
fn vs_persona_mesh_shadow_opaque(in: MeshVertexIn) -> @builtin(position) vec4<f32> {
    let world_pos4 = u_frame.model * vec4<f32>(in.position, 1.0);
    return u_frame.light_view_proj * world_pos4;
}

@vertex
fn vs_persona_mesh_shadow(in: MeshVertexIn) -> ShadowMeshVertexOut {
    let world_pos4 = u_frame.model * vec4<f32>(in.position, 1.0);
    var out: ShadowMeshVertexOut;
    out.clip_pos = u_frame.light_view_proj * world_pos4;
    out.uv = in.uv;
    out.alpha = in.color.a;
    return out;
}

@fragment
fn fs_persona_mesh_shadow_cutout(in: ShadowMeshVertexOut) {
    let tex_sample = textureSample(t_albedo, s_mesh_linear, in.uv);
    let threshold = fract(52.9829189 * fract(dot(floor(in.clip_pos.xy), vec2<f32>(0.06711056, 0.00583715))
        + in.clip_pos.z * 0.61803399));
    let cutoff = select(max(u_frame.submesh_params.x, 0.001), max(0.008, threshold), u_frame.source_surface.x > 0.5);
    if (tex_sample.a * u_frame.base_color_tint.a * in.alpha < cutoff) {
        discard;
    }
}

@vertex
fn vs_persona_mesh(in: MeshVertexIn) -> MeshVertexOut {
    let world_pos4 = u_frame.model * vec4<f32>(in.position, 1.0);
    let model_mat3 = mat3x3<f32>(
        u_frame.model[0].xyz,
        u_frame.model[1].xyz,
        u_frame.model[2].xyz,
    );
    let n_len = length(model_mat3 * in.normal);
    let world_n = select(vec3<f32>(0.0, 0.0, 1.0), (model_mat3 * in.normal) / max(n_len, 1e-6), n_len > 1e-6);

    let optics_count = arrayLength(&b_skin_optics);
    var optics = vec2<f32>(0.55, 0.55);
    let global_vid = in.vid + u_frame.optics_meta.x;
    let word_idx = global_vid >> 1u;
    if (word_idx < optics_count) {
        optics = unpack_skin_optics_word(b_skin_optics[word_idx], global_vid);
    }

    var out: MeshVertexOut;
    out.clip_pos = u_frame.view_proj * world_pos4;
    out.world_pos = world_pos4.xyz;
    out.world_normal = world_n;
    out.uv = in.uv;
    out.scatter_thickness = optics;
    out.color = in.color;
    out.tangent = vec4<f32>(model_mat3 * in.tangent.xyz, in.tangent.w);
    return out;
}

fn pack_oct_normal(n: vec3<f32>) -> vec2<f32> {
    let denom = max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    var p = n.xy / denom;
    if (n.z < 0.0) {
        p = (vec2<f32>(1.0) - abs(p.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), p >= vec2<f32>(0.0));
    }
    return p;
}

fn shade_persona_mesh(in: MeshVertexOut, front_facing: bool) -> MeshMrtOut {
    let melanin = clamp(u_skin.pigment_scatter.x, 0.0, 1.0);
    let hemoglobin_flush = clamp(u_skin.pigment_scatter.y, 0.0, 1.0);
    let scatter_radius_mm = max(u_skin.pigment_scatter.z, 0.05);
    let pore_scale = max(u_skin.pigment_scatter.w, 0.05);

    let oil_sheen = clamp(u_skin.surface_optics.x, 0.0, 1.0);
    let sweat_amount = clamp(u_skin.surface_optics.y, 0.0, 1.0);
    let freckle_density = clamp(u_skin.surface_optics.z, 0.0, 1.0);
    let ior = max(u_skin.surface_optics.w, 1.01);

    let local_scatter = clamp(in.scatter_thickness.x, 0.0, 1.0);
    let local_thickness = clamp(in.scatter_thickness.y, 0.0, 1.0);
    let thinness = 1.0 - local_thickness;

    let n_raw = normalize(in.world_normal);
    let n_geom = select(-n_raw, n_raw, front_facing);
    let map_raw = textureSample(t_normal, s_mesh_linear, in.uv).rgb * 2.0 - vec3<f32>(1.0);
    let pore = eval_pore_relief_mesh(in.uv, pore_scale);
    // OpenGL tangent-space normal maps (+Y up) sampled with top-left UV origin (+V down) negate Y.
    // Keep synthetic pore relief subtle so it complements rather than fights the 4K scanned normal map.
    let map_n = normalize(vec3<f32>(map_raw.x + 0.15 * pore.x, -map_raw.y + 0.15 * pore.y, max(map_raw.z, 0.08)));
    // S8: the sampled normal map is a box-filtered, unnormalised normal. Its
    // squared length is |E[n]|^2; 1 - |E[n]|^2 is the normal variance that the
    // mip filter averaged away (P2 measured ~9.5% at mip 7-8). The toggle
    // (micro_normal_controls.x) keeps legacy/look tiles byte-identical.
    let sampled_normal_variance = clamp(1.0 - dot(map_raw, map_raw), 0.0, 0.25);
    let detail_normal_variance = clamp(
        u_frame.micro_normal_controls.x
            * u_frame.micro_normal_controls.y
            * sampled_normal_variance,
        0.0,
        0.25,
    );
    let n = perturb_normal_cotangent(n_geom, in.world_pos, in.uv, map_n);

    let tex_sample = textureSample(t_albedo, s_mesh_linear, in.uv);
    let cutoff = u_frame.submesh_params.x;
    if (cutoff > 0.0 && tex_sample.a * u_frame.base_color_tint.a * in.color.a < cutoff) {
        discard;
    }
    // Linear SRMF map: R=Specular, G=Roughness, B=Micro-Cavity/AO, A=Vascular Flush mask.
    // Neutral fallback [128, 150, 255, 128] reproduces baseline skin response exactly.
    let srmf = textureSample(t_srmf, s_mesh_linear, in.uv);
    let srmf_spec = clamp(srmf.r, 0.0, 1.0);
    let srmf_rough = clamp(srmf.g, 0.0, 1.0);
    let srmf_cavity = clamp(srmf.b, 0.0, 1.0);
    let srmf_flush_mask = clamp(srmf.a * 2.0, 0.0, 2.0);
    // Authored mhpkg channel planes (optional; flags keep the legacy preview unchanged).
    // The textures are linear data: no sRGB decode. Defaults are metallic 0, fuzz 0
    // and MFP scale 1.0, which reproduce the legacy skin shading exactly.
    let authored_metallic = select(
        0.0,
        clamp(textureSample(t_authored_metallic, s_mesh_linear, in.uv).r, 0.0, 1.0),
        u_frame.authored_skin.x > 0.5,
    );
    let authored_fuzz = select(
        0.0,
        clamp(textureSample(t_authored_fuzz, s_mesh_linear, in.uv).r, 0.0, 1.0),
        u_frame.authored_skin.y > 0.5,
    );
    let authored_mfp_scale = select(
        1.0,
        clamp(
            dot(textureSample(t_authored_mfp, s_mesh_linear, in.uv).rgb, vec3<f32>(0.2126, 0.7152, 0.0722)),
            0.0,
            1.0,
        ),
        u_frame.authored_skin.z > 0.5,
    );
    let authored_local_scatter = clamp(local_scatter * authored_mfp_scale, 0.0, 1.0);

    let tex_albedo = tex_sample.rgb * u_frame.base_color_tint.rgb;
    let freckle_noise = value_noise_2d_mesh(in.uv * 48.0);
    let freckle_mask = smoothstep(1.0 - freckle_density * 0.45, 1.0, freckle_noise);
    let effective_melanin = clamp(melanin + freckle_mask * 0.22 * freckle_density, 0.0, 1.0);

    // Modulate albedo around fair photographic baseline when a texture is supplied,
    // or apply dermal base when falling back to the 1x1 white texture.
    let has_albedo_tex = u_frame.rim_color_pad.w > 0.5;
    let melanin_delta = select(effective_melanin, clamp(effective_melanin - 0.24, -0.24, 0.76), has_albedo_tex);
    let melanin_gain = exp(-melanin_delta * vec3<f32>(0.85, 1.45, 2.25));
    let base_surface = select(vec3<f32>(0.76, 0.56, 0.48) * u_frame.base_color_tint.rgb, tex_albedo, has_albedo_tex) * melanin_gain * in.color.rgb;
    let vascular_tint = base_surface * vec3<f32>(1.28, 0.42, 0.36);
    let flush_strength = select(
        clamp(hemoglobin_flush * (0.20 + 0.45 * thinness) * srmf_flush_mask, 0.0, 0.72),
        clamp(((hemoglobin_flush - 0.25) * 0.15 + max(srmf_flush_mask - 1.0, 0.0) * 0.14) * srmf_flush_mask, 0.0, 0.28),
        has_albedo_tex,
    );
    var albedo = mix(base_surface, vascular_tint, flush_strength);
    let mesh_burley_x = max(u_skin.separable_sss_weights[0].w, 0.0);
    let mesh_cyanosis = clamp(u_skin.separable_sss_weights[3].w, 0.0, 1.0);
    let mesh_erythema = clamp(u_skin.separable_sss_weights[4].w, 0.0, 1.0);
    let mesh_spec_rough = clamp(u_skin.separable_sss_weights[5].w, 0.0, 1.0);
    if ((mesh_burley_x > 0.0) || (mesh_spec_rough > 0.0)) {
        albedo = mix(albedo, vascular_tint, mesh_erythema * (0.14 + 0.24 * thinness));
        albedo = mix(albedo, base_surface * vec3<f32>(0.62, 0.56, 1.18), mesh_cyanosis * (0.24 + 0.36 * thinness));
    }
    let local_flush = clamp(hemoglobin_flush * clamp(srmf_flush_mask, 0.0, 1.5), 0.0, 1.0);

    let view_dir = normalize(u_frame.camera_pos_time.xyz - in.world_pos);
    let f0_base = pow((1.0 - ior) / (1.0 + ior), 2.0);
    let dielectric_f0 = clamp(f0_base * mix(0.25, 1.75, srmf_spec), 0.004, 0.16);
    let metallic_f0 = clamp(dot(albedo, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.004, 0.16);
    let f0 = mix(dielectric_f0, metallic_f0, authored_metallic);
    let spec_gain = mix(mix(0.30, 1.70, srmf_spec), 1.0, authored_metallic);
    // Metals have no diffuse lobe; authored metallic 0 (T_Body_SRMF.B) leaves this equal to albedo.
    let diffuse_albedo = albedo * (1.0 - authored_metallic);
    let rough_base_legacy = clamp(srmf_rough - 0.16 * sweat_amount + 0.06 * (pore.z - 0.5), 0.08, 0.96);
    let rough_oil_legacy = clamp(srmf_rough * 0.51 - 0.10 * sweat_amount, 0.04, 0.62);
    let rough_base0 = select(
        rough_base_legacy,
        clamp(mix(rough_base_legacy, mesh_spec_rough + 0.06 * (pore.z - 0.5), 0.65), 0.08, 0.96),
        mesh_spec_rough > 0.0,
    );
    let rough_oil0 = select(
        rough_oil_legacy,
        clamp(mix(rough_oil_legacy, mesh_spec_rough * 0.42, 0.55), 0.04, 0.62),
        mesh_spec_rough > 0.0,
    );
    // S8: spread both GGX lobes by the detail-normal variance
    // (alpha_eff = sqrt(alpha^2 + variance)); it is 0 when disabled.
    let rough_base = roughness_with_normal_variance(rough_base0, detail_normal_variance);
    let rough_oil = roughness_with_normal_variance(rough_oil0, detail_normal_variance);
    let diffuse_ao = mix(0.35, 1.0, srmf_cavity);
    let ambient_ao = mix(0.12, 1.0, srmf_cavity);

    let key_dir = normalize(u_frame.key_dir_intensity.xyz);
    let key_rad = u_frame.key_color_sss_scale.xyz * u_frame.key_dir_intensity.w;
    let fill_dir = normalize(u_frame.fill_dir_intensity.xyz);
    let fill_rad = u_frame.fill_color_exposure.xyz * u_frame.fill_dir_intensity.w;
    let rim_dir = normalize(u_frame.rim_dir_intensity.xyz);
    let rim_rad = u_frame.rim_color_pad.xyz * u_frame.rim_dir_intensity.w;

    let key_shadow = sample_persona_key_shadow_pcf(in.world_pos, n_geom, key_dir);
    let lit_key = eval_studio_light_split(
        diffuse_albedo, n, n_geom, view_dir, key_dir, key_rad,
        authored_local_scatter, thinness, local_flush, scatter_radius_mm,
        oil_sheen, sweat_amount, rough_base, rough_oil, spec_gain,
        diffuse_ao, srmf_cavity, f0, false, authored_fuzz,
    );
    let lit_fill = eval_studio_light_split(
        diffuse_albedo, n, n_geom, view_dir, fill_dir, fill_rad,
        authored_local_scatter, thinness, local_flush, scatter_radius_mm,
        oil_sheen, sweat_amount, rough_base, rough_oil, spec_gain,
        diffuse_ao, srmf_cavity, f0, false, authored_fuzz,
    );
    let lit_rim = eval_studio_light_split(
        diffuse_albedo, n, n_geom, view_dir, rim_dir, rim_rad,
        authored_local_scatter, thinness, local_flush, scatter_radius_mm,
        oil_sheen, sweat_amount, rough_base, rough_oil, spec_gain,
        diffuse_ao, srmf_cavity, f0, true, authored_fuzz,
    );

    // Subtle studio hemisphere bounce keeps shadowed folds sculpted.
    let hemi = n.y * 0.5 + 0.5;
    let ambient = diffuse_albedo * mix(vec3<f32>(0.028, 0.024, 0.026), vec3<f32>(0.055, 0.068, 0.095), hemi) * ambient_ao * u_frame.lighting_controls.x;
    let diffuse_hdr = max(ambient + lit_key.diffuse * key_shadow + lit_fill.diffuse + lit_rim.diffuse, vec3<f32>(0.0));
    let spec_hdr = max(lit_key.spec * key_shadow + lit_fill.spec + lit_rim.spec, vec3<f32>(0.0));
    let alpha = select(1.0, tex_sample.a * u_frame.base_color_tint.a * in.color.a, u_frame.source_surface.x > 0.5);
    let linear_view_dist_m = clamp(length(u_frame.camera_pos_time.xyz - in.world_pos), 1e-4, 60000.0);
    let is_eye = u_frame.optics_meta.y != 0u;
    let local_scatter_mask = select(authored_local_scatter * (1.0 - authored_metallic), 0.0, is_eye);

    var out: MeshMrtOut;
    out.diffuse_hdr = vec4<f32>(diffuse_hdr, alpha);
    out.spec_hdr = vec4<f32>(spec_hdr, alpha);
    let oct_n = pack_oct_normal(n_geom);
    out.depth_optics = vec4<f32>(linear_view_dist_m, local_scatter_mask, oct_n.x, oct_n.y);
    return out;
}

@fragment
fn fs_persona_mesh(in: MeshVertexOut, @builtin(front_facing) front_facing: bool) -> MeshMrtOut {
    return shade_persona_mesh(in, front_facing);
}

@fragment
fn fs_persona_mesh_alpha_blend(in: MeshVertexOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    let out = shade_persona_mesh(in, front_facing);
    return vec4<f32>(out.diffuse_hdr.rgb + out.spec_hdr.rgb, out.diffuse_hdr.a);
}

@fragment
fn fs_persona_mesh_eye(in: MeshVertexOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    let n_raw = normalize(in.world_normal);
    let n_geom = select(-n_raw, n_raw, front_facing);
    let map_raw = textureSample(t_normal, s_mesh_linear, in.uv).rgb * 2.0 - vec3<f32>(1.0);
    let map_n = normalize(vec3<f32>(map_raw.x, -map_raw.y, max(map_raw.z, 0.25)));
    let n_cornea = perturb_normal_cotangent(n_geom, in.world_pos, in.uv, map_n);

    let tex_sample = textureSample(t_albedo, s_mesh_linear, in.uv);
    let cutoff = u_frame.submesh_params.x;
    if (cutoff > 0.0 && tex_sample.a * u_frame.base_color_tint.a * in.color.a < cutoff) {
        discard;
    }
    let srmf = textureSample(t_srmf, s_mesh_linear, in.uv);
    let cavity_ao = clamp(srmf.b, 0.0, 1.0);
    let has_albedo_tex = u_frame.rim_color_pad.w > 0.5;
    let albedo = select(
        vec3<f32>(0.88, 0.86, 0.84) * u_frame.base_color_tint.rgb,
        tex_sample.rgb * u_frame.base_color_tint.rgb,
        has_albedo_tex,
    );

    let view_dir = normalize(u_frame.camera_pos_time.xyz - in.world_pos);
    let key_dir = normalize(u_frame.key_dir_intensity.xyz);
    let key_rad = u_frame.key_color_sss_scale.xyz * u_frame.key_dir_intensity.w;
    let fill_dir = normalize(u_frame.fill_dir_intensity.xyz);
    let fill_rad = u_frame.fill_color_exposure.xyz * u_frame.fill_dir_intensity.w;
    let rim_dir = normalize(u_frame.rim_dir_intensity.xyz);
    let rim_rad = u_frame.rim_color_pad.xyz * u_frame.rim_dir_intensity.w;

    let key_shadow = sample_persona_key_shadow_pcf(in.world_pos, n_geom, key_dir);
    let inv_pi = 0.31830989;
    let f0_cornea = 0.025;
    let eye_rough = clamp(mix(0.028, 0.095, srmf.g * 0.4), 0.024, 0.12);
    let n_dot_v = clamp(dot(n_cornea, view_dir), 1e-4, 1.0);
    let diff_ao = mix(0.45, 1.0, cavity_ao);

    let kd_key = clamp(dot(n_geom, key_dir), 0.0, 1.0);
    let kd_fill = clamp(dot(n_geom, fill_dir), 0.0, 1.0);
    let kd_rim = clamp(dot(n_geom, rim_dir), 0.0, 1.0);

    let hk = normalize(key_dir + view_dir);
    let hf = normalize(fill_dir + view_dir);
    let hr = normalize(rim_dir + view_dir);
    let g_k = smith_g1_mesh(n_dot_v, eye_rough) * smith_g1_mesh(max(kd_key, 1e-4), eye_rough);
    let g_f = smith_g1_mesh(n_dot_v, eye_rough) * smith_g1_mesh(max(kd_fill, 1e-4), eye_rough);
    let g_r = smith_g1_mesh(n_dot_v, eye_rough) * smith_g1_mesh(max(kd_rim, 1e-4), eye_rough);
    let sk = ggx_ndf_mesh(clamp(dot(n_cornea, hk), 0.0, 1.0), eye_rough) * g_k
        * fresnel_schlick_mesh(clamp(dot(hk, view_dir), 0.0, 1.0), f0_cornea) * kd_key
        / max(4.0 * n_dot_v * max(kd_key, 1e-4), 0.04);
    let sf = ggx_ndf_mesh(clamp(dot(n_cornea, hf), 0.0, 1.0), eye_rough) * g_f
        * fresnel_schlick_mesh(clamp(dot(hf, view_dir), 0.0, 1.0), f0_cornea) * kd_fill
        / max(4.0 * n_dot_v * max(kd_fill, 1e-4), 0.04);
    let sr = ggx_ndf_mesh(clamp(dot(n_cornea, hr), 0.0, 1.0), eye_rough) * g_r
        * fresnel_schlick_mesh(clamp(dot(hr, view_dir), 0.0, 1.0), f0_cornea) * kd_rim
        / max(4.0 * n_dot_v * max(kd_rim, 1e-4), 0.04);

    let eye_key_shadow = mix(0.32, 1.0, key_shadow);
    let lit_key = (albedo * inv_pi * kd_key * diff_ao + vec3<f32>(min(sk, 8.0))) * key_rad * eye_key_shadow;
    let lit_fill = (albedo * inv_pi * kd_fill * diff_ao + vec3<f32>(min(sf, 4.0))) * fill_rad;
    let lit_rim = (albedo * inv_pi * kd_rim * diff_ao + vec3<f32>(min(sr, 4.0))) * rim_rad;
    let hemi = n_geom.y * 0.5 + 0.5;
    let ambient = albedo * mix(vec3<f32>(0.032, 0.030, 0.036), vec3<f32>(0.068, 0.080, 0.105), hemi) * mix(0.25, 1.0, cavity_ao) * u_frame.lighting_controls.x;
    return vec4<f32>(max(ambient + lit_key + lit_fill + lit_rim, vec3<f32>(0.0)), 1.0);
}

// Anisotropic GGX for authored card direction, using the glTF linear map.
fn imported_fiber_light(
    albedo: vec3<f32>, n: vec3<f32>, t: vec3<f32>, view: vec3<f32>,
    light: vec3<f32>, radiance: vec3<f32>, roughness: f32, strength: f32,
) -> vec3<f32> {
    let half_vector = normalize(light + view);
    let nl = max(dot(n, light), 0.0);
    let nv = max(dot(n, view), 0.02);
    let nh = max(dot(n, half_vector), 0.0);
    let th = dot(t, half_vector);
    let bh = dot(cross(n, t), half_vector);
    let alpha = clamp(roughness * roughness, 0.025, 1.0);
    let at = mix(alpha, 1.0, strength * strength);
    let dist = th*th/(at*at) + bh*bh/(alpha*alpha) + nh*nh;
    let d = 1.0 / max(3.14159265 * at * alpha * dist * dist, 0.001);
    let g = smith_g1_mesh(nv, roughness) * smith_g1_mesh(nl, roughness);
    let f = fresnel_schlick_mesh(max(dot(half_vector, view), 0.0), 0.04);
    let diffuse = albedo * (0.18 + 0.24 * abs(dot(n, light)));
    return radiance * (diffuse + vec3<f32>(min(d * g * f * nl / max(4.0 * nv * nl, 0.04), 0.42)));
}

@fragment
fn fs_persona_mesh_hair(in: MeshVertexOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    let n_raw = normalize(in.world_normal);
    let n_geom = select(-n_raw, n_raw, front_facing);
    var tbn = eval_cotangent_basis(n_geom, in.world_pos, in.uv);
    let tangent = in.tangent.xyz - n_geom * dot(n_geom, in.tangent.xyz);
    if (dot(tangent, tangent) > 1e-8 && abs(in.tangent.w) > 0.5) {
        let t = normalize(tangent);
        // Keep the source UV frame on both sides and reverse the material normal.
        let bitangent = cross(n_raw, t) * sign(in.tangent.w);
        tbn = mat3x3<f32>(t, bitangent, n_geom);
    }
    let map_raw = textureSample(t_normal, s_mesh_linear, in.uv).rgb * 2.0 - vec3<f32>(1.0);
    let map_n = normalize(vec3<f32>(map_raw.x, -map_raw.y, max(map_raw.z, 0.15)));
    let n = normalize(tbn[0] * map_n.x + tbn[1] * map_n.y + tbn[2] * map_n.z);

    let tex_sample = textureSample(t_albedo, s_mesh_linear, in.uv);
    let imported = u_frame.source_surface.y >= 0.0;
    let blend = u_frame.source_surface.x > 0.5;
    let alpha = tex_sample.a * u_frame.base_color_tint.a * in.color.a;
    let cutoff = select(max(u_frame.submesh_params.x, 0.001), 0.0001, blend);
    if ((!imported || blend || u_frame.optics_meta.z != 0u) && alpha < cutoff) {
        discard;
    }
    let srmf = textureSample(t_srmf, s_mesh_linear, in.uv);
    let hair_ao = mix(0.42, 1.0, clamp(srmf.b, 0.0, 1.0));
    let source_roughness = select(srmf.g, u_frame.source_surface.y, imported && u_frame.submesh_params.w < 0.5);
    let hair_r_long = clamp(mix(0.08, 0.28, source_roughness), 0.08, 0.28);

    let has_albedo_tex = u_frame.rim_color_pad.w > 0.5;
    let base_tex = select(vec3<f32>(1.0), tex_sample.rgb, has_albedo_tex);
    let albedo = base_tex * u_frame.base_color_tint.rgb * hair_ao * in.color.rgb;

    let anisotropy = textureSample(t_anisotropy, s_mesh_linear, in.uv).rgb;
    let map_dir = anisotropy.rg * 2.0 - vec2<f32>(1.0);
    let map_length = length(map_dir);
    let direction = select(vec2<f32>(1.0, 0.0), map_dir / max(map_length, 1e-5), map_length > 0.005);
    let angle = u_frame.source_surface.w;
    let rotated = vec2<f32>(cos(angle)*direction.x - sin(angle)*direction.y,
        sin(angle)*direction.x + cos(angle)*direction.y);
    let authored_axis = normalize(tbn[0] * rotated.x + tbn[1] * rotated.y);
    let hair_tangent = normalize(tbn[1]);
    let view_dir = normalize(u_frame.camera_pos_time.xyz - in.world_pos);
    let key_dir = normalize(u_frame.key_dir_intensity.xyz);
    let key_rad = u_frame.key_color_sss_scale.xyz * u_frame.key_dir_intensity.w;
    let fill_dir = normalize(u_frame.fill_dir_intensity.xyz);
    let fill_rad = u_frame.fill_color_exposure.xyz * u_frame.fill_dir_intensity.w;
    let rim_dir = normalize(u_frame.rim_dir_intensity.xyz);
    let rim_rad = u_frame.rim_color_pad.xyz * u_frame.rim_dir_intensity.w;

    let key_shadow = mix(0.32, 1.0, sample_persona_key_shadow_pcf(in.world_pos, n_geom, key_dir));
    let lit_key = eval_kajiya_kay_mesh_light(albedo, hair_tangent, n, view_dir, key_dir, key_rad, 0.10, hair_r_long) * key_shadow;
    let lit_fill = eval_kajiya_kay_mesh_light(albedo, hair_tangent, n, view_dir, fill_dir, fill_rad, 0.10, clamp(hair_r_long + 0.05, 0.10, 0.34));
    let lit_rim = eval_kajiya_kay_mesh_light(albedo, hair_tangent, n, view_dir, rim_dir, rim_rad, -0.06, clamp(hair_r_long - 0.01, 0.07, 0.27));

    let hemi = n.y * 0.5 + 0.5;
    let ambient = albedo * mix(vec3<f32>(0.035, 0.030, 0.032), vec3<f32>(0.075, 0.088, 0.115), hemi) * u_frame.lighting_controls.x;
    var hdr = max(ambient + lit_key + lit_fill + lit_rim, vec3<f32>(0.0));
    if (imported && u_frame.source_surface.z > 0.0) {
        let strength = clamp(u_frame.source_surface.z * anisotropy.b, 0.0, 1.0);
        let roughness = clamp(select(u_frame.source_surface.y, srmf.g, u_frame.submesh_params.w > 0.5), 0.06, 1.0);
        let axis = authored_axis - n * dot(authored_axis, n);
        let fiber = select(hair_tangent, normalize(axis), dot(axis, axis) > 1e-7);
        hdr = ambient
            + imported_fiber_light(albedo, n, fiber, view_dir, key_dir, key_rad, roughness, strength) * key_shadow
            + imported_fiber_light(albedo, n, fiber, view_dir, fill_dir, fill_rad, roughness, strength)
            + imported_fiber_light(albedo, n, fiber, view_dir, rim_dir, rim_rad, roughness, strength);
    }
    return vec4<f32>(hdr, select(1.0, alpha, blend));
}

@vertex
fn vs_persona_mesh_quad(@builtin(vertex_index) vid: u32) -> FullscreenOut {
    var out: FullscreenOut;
    let x = f32((vid << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(vid & 2u) * 2.0 - 1.0;
    out.clip_pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 1.0 - (y * 0.5 + 0.5));
    return out;
}

@fragment
fn fs_persona_mesh_tonemap(in: FullscreenOut) -> @location(0) vec4<f32> {
    let hdr = textureSampleLevel(t_hdr_input, s_hdr_linear, in.uv, 0.0);
    let mask = clamp(hdr.a, 0.0, 1.0);
    let hdr_unpremult = select(hdr.rgb, hdr.rgb / max(mask, 1e-4), mask > 1e-4 && mask < 0.999);
    let exposure = max(u_frame.fill_color_exposure.w, 0.01);
    let mapped = aces_filmic(max(hdr_unpremult, vec3<f32>(0.0)) * exposure);
    let skin_srgb = linear_to_srgb(mapped);

    // Studio Obsidian radial backdrop gradient behind the portrait silhouette.
    let centered = (in.uv - vec2<f32>(0.5, 0.44)) * vec2<f32>(1.35, 1.15);
    let radial = clamp(1.0 - dot(centered, centered), 0.0, 1.0);
    let bg_linear = mix(vec3<f32>(0.005, 0.007, 0.012), vec3<f32>(0.022, 0.028, 0.044), radial * radial);
    let bg_srgb = linear_to_srgb(bg_linear);
    let bg_srgb_override = select(bg_srgb, vec3<f32>(0.0), u_frame.lighting_controls.w > 0.5);

    return vec4<f32>(mix(bg_srgb_override, skin_srgb, mask), 1.0);
}
"#;

/// CPU-to-GPU frame staging packet for a single Foreplay Persona render pass.
#[derive(Clone, Debug, PartialEq)]
pub struct PersonaGpuFrameDispatch {
    /// 16-byte aligned WGSL uniform block for Separable SSS and skin pigment/pore optics.
    pub uniforms: SkinWgslUniforms,
    /// Active LOD budget derived from [`PersonaLodTier`].
    pub lod_budget: PersonaLodBudget,
    /// Packed 2-byte/vertex [`SkinOpticsVertex`] pairs in `u32` words for WGSL storage upload.
    pub packed_skin_optics: Vec<u32>,
    /// Number of skin vertices represented by `packed_skin_optics`.
    pub vertex_count: u32,
    /// Number of active [`HairCardQuad`] records dispatched in the hair pass.
    pub hair_card_count: u32,
    /// Optional GPU-packed [`HairCardQuad`] geometry used when rendering custom head meshes.
    pub hair_cards: Vec<PersonaHairCardQuadGpu>,
    /// Atlas `[cols, rows]` used to normalize per-cell UV coordinates for procedural hair fibers.
    pub hair_atlas_dims: [u32; 2],
    /// Optional baked RGBA8 [`foreplay_persona::HairCardTextureAtlas`] payload
    /// `(rgba_bytes, width, height)` (`R = coverage`, `G = strand_id`, `B = root_to_tip_u`,
    /// `A = tangent_x_encoded`) uploaded as `t_hair_atlas`.
    pub hair_texture_atlas: Option<(Vec<u8>, u32, u32)>,
    /// Optional `HeroLod0` 3D hair strands rendered via [`PersonaHeroStrandPass`] in Pass 2c.
    pub hero_strands: Vec<HairStrand>,
    /// Optional per-point linear RGB tints aligned with `hero_strands` (root first,
    /// then `control_points` in the same order). When present, the hero strand pass
    /// interpolates a root-to-tip tint from source point colour instead of the
    /// single per-strand `tint`.
    pub hero_strand_vertex_tints: Option<Vec<Vec<bevy_math::Vec3>>>,
    /// Posed guide rows and seeded followers for GPU expansion.
    pub hero_groom: Option<PersonaGroomGpu>,
    /// Optional [`HairVolumeVoxelGrid`] density/self-shadow grid paired with `hero_strands`.
    pub hero_hair_voxel_grid: Option<HairVolumeVoxelGrid>,
    /// Lower and upper physical strand radius bounds, in meters.
    pub hero_strand_radii_m: [f32; 2],
    /// Use preintegrated volume shadows and preserve overlapping fiber coverage.
    pub hero_strand_dense_groom: bool,
    /// Per-character hair linear RGB base color, melanin density, and specular lobe parameters.
    pub hair_sheen: HairOpticsSheen,
    /// Pheomelanin redness factor in `[0.0, 1.0]` controlling warm copper/auburn transmission.
    pub hair_redness: f32,
    /// Multiplier on the hero-strand dual-scatter (multiple-bounce) weight.
    /// `1.0` keeps the historical 0.55 weight (Round 15 H05 probe).
    pub hair_dual_scatter_scale: f32,
    /// Round 24 coarse LOD tier: Catmull-Rom sub-segments per authored edge
    /// (2 = Studio default, 1 = compact tier — same curves/roots, half segments).
    pub hero_strand_subdivisions: u32,
    /// Round-17 H06 compensation: transmittance strength (1.0 = full shadow,
    /// 0.0 = no shadow).
    pub hero_shadow_strength: f32,
    /// Round-17 H06 compensation: energy-conserving diffuse fill weight
    /// (blocked direct light re-emitted as multiple scattering; 0 = old H06).
    pub hero_shadow_fill: f32,
    /// Round-19: chroma retention of the H06 fill albedo (1 = base_albedo,
    /// 0 = achromatic luminance of base_albedo).
    pub hero_shadow_fill_chroma: f32,
    /// Optional character-specific iris tint for the corneal eye pass.
    pub eye_iris_rgb: Option<[f32; 3]>,
    /// Optional authored eye-look overrides for the corneal eye pass. `None`
    /// preserves the legacy diagnostic defaults for `eye_iris_rgb`.
    pub eye_look: Option<PersonaEyeLookOverride>,
    /// S8: convert the sampled detail normal's screen-space variance into a
    /// GGX roughness increase (`micro_normal_controls.x`). Default `false`
    /// keeps every existing dispatch byte-identical.
    pub micro_normal_variance: bool,
    /// Zero-VRAM procedural fabric material uniforms aligned with `garment_stencil_layers`.
    pub fabric_layers: Vec<FabricMaterialUniforms>,
    /// Deterministic garment layer stencil specs ordered outermost-first for render submission.
    pub garment_stencil_layers: Vec<GarmentStencilLayerSpec>,
}

fn default_character_hair_sheen() -> HairOpticsSheen {
    HairOpticsSheen {
        base_color: bevy_math::Vec3::new(0.38, 0.25, 0.18),
        melanin: 0.83,
        roughness_longitudinal: 0.22,
        roughness_azimuthal: 0.34,
        shift_angle_rad: 0.058,
        dual_lobe_gain: 1.15,
    }
}

const DEFAULT_CHARACTER_HAIR_REDNESS: f32 = 0.24;

impl Default for PersonaGpuFrameDispatch {
    fn default() -> Self {
        Self::new(&SkinComplexionParams::default(), PersonaLodTier::HeroLod0)
    }
}

impl PersonaGpuFrameDispatch {
    /// Creates a new dispatch packet for `complexion` and `tier`.
    #[must_use]
    pub fn new(complexion: &SkinComplexionParams, tier: PersonaLodTier) -> Self {
        Self {
            uniforms: complexion.pack_wgsl_uniforms(),
            lod_budget: Self::build_lod_budget(tier),
            packed_skin_optics: Vec::new(),
            vertex_count: 0,
            hair_card_count: 0,
            hair_cards: Vec::new(),
            hair_atlas_dims: [1, 1],
            hair_texture_atlas: None,
            hero_strands: Vec::new(),
            hero_strand_vertex_tints: None,
            hero_groom: None,
            hero_hair_voxel_grid: None,
            hero_strand_radii_m: [
                HeroStrandUniformsGpu::DEFAULT_MIN_RADIUS_M,
                HeroStrandUniformsGpu::DEFAULT_MAX_RADIUS_M,
            ],
            hero_strand_dense_groom: false,
            hair_sheen: default_character_hair_sheen(),
            hair_redness: DEFAULT_CHARACTER_HAIR_REDNESS,
            hair_dual_scatter_scale: 1.0,
            hero_strand_subdivisions: 2,
            hero_shadow_strength: 1.0,
            hero_shadow_fill: 0.0,
            hero_shadow_fill_chroma: 1.0,
            eye_iris_rgb: None,
            eye_look: None,
            micro_normal_variance: false,
            fabric_layers: Vec::new(),
            garment_stencil_layers: Vec::new(),
        }
    }

    /// Creates a complete frame dispatch packing `skin_verts` and tracking `hair_quads`.
    #[must_use]
    pub fn from_persona(
        complexion: &SkinComplexionParams,
        tier: PersonaLodTier,
        skin_verts: &[SkinOpticsVertex],
        hair_quads: &[HairCardQuad],
    ) -> Self {
        Self {
            uniforms: complexion.pack_wgsl_uniforms(),
            lod_budget: Self::build_lod_budget(tier),
            packed_skin_optics: Self::pack_skin_optics_u32(skin_verts),
            vertex_count: skin_verts.len() as u32,
            hair_card_count: hair_quads.len() as u32,
            hair_cards: Self::pack_hair_card_quads(hair_quads),
            hair_atlas_dims: [1, 1],
            hair_texture_atlas: None,
            hero_strands: Vec::new(),
            hero_strand_vertex_tints: None,
            hero_groom: None,
            hero_hair_voxel_grid: None,
            hero_strand_radii_m: [
                HeroStrandUniformsGpu::DEFAULT_MIN_RADIUS_M,
                HeroStrandUniformsGpu::DEFAULT_MAX_RADIUS_M,
            ],
            hero_strand_dense_groom: false,
            hair_sheen: default_character_hair_sheen(),
            hair_redness: DEFAULT_CHARACTER_HAIR_REDNESS,
            hair_dual_scatter_scale: 1.0,
            hero_strand_subdivisions: 2,
            hero_shadow_strength: 1.0,
            hero_shadow_fill: 0.0,
            hero_shadow_fill_chroma: 1.0,
            eye_iris_rgb: None,
            eye_look: None,
            micro_normal_variance: false,
            fabric_layers: Vec::new(),
            garment_stencil_layers: Vec::new(),
        }
    }

    /// Packs a live 8-band [`foreplay_persona::SpectralSkinEvaluation`] into the 6 `.w`
    /// lanes of `self.uniforms.separable_sss_weights` without changing the 128-byte ABI.
    #[must_use]
    pub fn with_spectral_evaluation(
        mut self,
        spectral: &foreplay_persona::SpectralSkinEvaluation,
    ) -> Self {
        self.uniforms.pack_spectral_evaluation(spectral);
        self
    }

    /// Evaluates and packs live 8-band spectral skin optics from `phys` at arterial
    /// `oxygen_saturation` (`0..=1`, e.g. `0.98` normoxic or `0.80` hypoxic).
    #[must_use]
    pub fn with_physiological_spectral(
        mut self,
        phys: &foreplay_persona::PhysiologicalSkinState,
        oxygen_saturation: f32,
    ) -> Self {
        let spectral = phys.evaluate_spectral(self.uniforms.pigment_scatter[0], oxygen_saturation);
        self.uniforms.pack_spectral_evaluation(&spectral);
        self
    }

    /// Attaches `HeroLod0` 3D [`HairStrand`] curves and an optional [`HairVolumeVoxelGrid`]
    /// self-shadow volume rendered via [`PersonaHeroStrandPass`] in Pass 2c before tone mapping.
    #[must_use]
    pub fn with_hero_strands(
        mut self,
        strands: Vec<HairStrand>,
        grid: Option<HairVolumeVoxelGrid>,
    ) -> Self {
        self.hero_strands = strands;
        self.hero_hair_voxel_grid = grid;
        self
    }

    /// Records the baked `HairCardAtlas` grid `[cols, rows]` so procedural fiber masking
    /// and root-to-tip taper normalize cleanly inside each atlas cell.
    #[must_use]
    pub fn with_hair_atlas_grid(mut self, cols: u32, rows: u32) -> Self {
        self.hair_atlas_dims = [cols.max(1), rows.max(1)];
        self
    }

    /// Attaches a baked RGBA8 strand texture atlas (`R = strand_coverage_alpha`,
    /// `G = strand_id_variation`, `B = root_to_tip_u`, `A = local_tangent_x_encoded`)
    /// uploaded as `t_hair_atlas` in `PERSONA_HAIR_CARD_WGSL`.
    #[must_use]
    pub fn with_hair_texture_atlas(mut self, rgba: Vec<u8>, width: u32, height: u32) -> Self {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(4));
        if width > 0 && height > 0 && expected.is_some_and(|len| rgba.len() >= len) {
            self.hair_texture_atlas = Some((rgba, width, height));
        } else {
            self.hair_texture_atlas = None;
        }
        self
    }

    /// Sets per-character linear RGB hair base color, melanin density `[0, 1]`, and
    /// pheomelanin redness `[0, 1]` used by Marschner absorption and dual-scattering.
    #[must_use]
    pub fn with_hair_appearance(
        mut self,
        base_color: [f32; 3],
        melanin: f32,
        redness: f32,
    ) -> Self {
        let cur = self.hair_sheen.base_color;
        self.hair_sheen.base_color = bevy_math::Vec3::new(
            if base_color[0].is_finite() {
                base_color[0].clamp(0.0, 1.0)
            } else {
                cur.x
            },
            if base_color[1].is_finite() {
                base_color[1].clamp(0.0, 1.0)
            } else {
                cur.y
            },
            if base_color[2].is_finite() {
                base_color[2].clamp(0.0, 1.0)
            } else {
                cur.z
            },
        );
        if melanin.is_finite() {
            self.hair_sheen.melanin = melanin.clamp(0.0, 1.0);
        }
        if redness.is_finite() {
            self.hair_redness = redness.clamp(0.0, 1.0);
        }
        self
    }

    /// Stages layered garment stencil specs and procedural fabric uniforms in render order
    /// (outermost garment first) from an innermost-to-outermost `(label, preset)` slice.
    #[must_use]
    pub fn with_garment_layers(
        mut self,
        layers: &[(&str, FabricWeavePreset)],
        depth_stencil_format: wgpu::TextureFormat,
        base_draw_order: u32,
    ) -> Self {
        let names: Vec<&str> = layers.iter().map(|&(name, _)| name).collect();
        let mut stencil_layers =
            GarmentStencilLayerSpec::build_stack(&names, depth_stencil_format, base_draw_order);
        GarmentStencilLayerSpec::sort_for_render(&mut stencil_layers);
        self.fabric_layers = stencil_layers
            .iter()
            .map(|spec| FabricMaterialUniforms::from_preset(layers[spec.layer_index as usize].1))
            .collect();
        self.garment_stencil_layers = stencil_layers;
        self
    }

    /// Updates `wetness` (clamped to `[0.0, 1.0]`) on every staged entry in `fabric_layers`.
    pub fn sync_fabric_wetness(&mut self, wetness: f32) {
        let clamped = wetness.clamp(0.0, 1.0);
        for layer in &mut self.fabric_layers {
            *layer = layer.with_wetness(clamped);
        }
    }

    /// Packs 2-byte [`SkinOpticsVertex`] elements into `u32` GPU words (2 vertices per `u32`):
    /// - bits `0..8`: vertex `2k` `scatter_radius_u8`
    /// - bits `8..16`: vertex `2k` `thickness_u8`
    /// - bits `16..24`: vertex `2k + 1` `scatter_radius_u8` (`0` if odd tail)
    /// - bits `24..32`: vertex `2k + 1` `thickness_u8` (`0` if odd tail)
    #[must_use]
    pub fn pack_skin_optics_u32(verts: &[SkinOpticsVertex]) -> Vec<u32> {
        let mut words = Vec::with_capacity(verts.len().div_ceil(2));
        for pair in verts.chunks(2) {
            let v0 = pair[0];
            let lo = u32::from(v0.scatter_radius_u8) | (u32::from(v0.thickness_u8) << 8);
            let hi = pair.get(1).map_or(0_u32, |v1| {
                u32::from(v1.scatter_radius_u8) | (u32::from(v1.thickness_u8) << 8)
            });
            words.push(lo | (hi << 16));
        }
        words
    }

    /// Unpacks `vertex_count` [`SkinOpticsVertex`] values from `packed` `u32` words.
    #[must_use]
    pub fn unpack_skin_optics_u32(packed: &[u32], vertex_count: usize) -> Vec<SkinOpticsVertex> {
        let max_capacity = packed.len().saturating_mul(2);
        let count = vertex_count.min(max_capacity);
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let word = packed[i >> 1];
            let shift = (i & 1) * 16;
            let half = (word >> shift) & 0xFFFF;
            out.push(SkinOpticsVertex {
                scatter_radius_u8: (half & 0xFF) as u8,
                thickness_u8: ((half >> 8) & 0xFF) as u8,
            });
        }
        out
    }

    /// Maps a [`PersonaLodTier`] to its [`PersonaLodBudget`].
    #[must_use]
    pub const fn build_lod_budget(tier: PersonaLodTier) -> PersonaLodBudget {
        PersonaLodBudget::from_tier(tier)
    }

    /// Returns all 3 Phase-2 Persona WGSL shader sources:
    /// `[PERSONA_DEFORM_COMPUTE_WGSL, PERSONA_SKIN_SSS_WGSL, PERSONA_HAIR_CARD_WGSL]`.
    #[must_use]
    pub const fn wgsl_sources() -> [&'static str; 3] {
        [
            PERSONA_DEFORM_COMPUTE_WGSL,
            PERSONA_SKIN_SSS_WGSL,
            PERSONA_HAIR_CARD_WGSL,
        ]
    }

    /// Packs CPU [`HairCardQuad`] records into GPU-aligned [`PersonaHairCardQuadGpu`] structs.
    #[must_use]
    pub fn pack_hair_card_quads(quads: &[HairCardQuad]) -> Vec<PersonaHairCardQuadGpu> {
        quads.iter().map(PersonaHairCardQuadGpu::from).collect()
    }

    /// Returns the `@workgroup_size(64)` dispatch count required for `vertex_count` vertices.
    #[must_use]
    pub const fn deform_workgroups(vertex_count: u32) -> u32 {
        vertex_count.div_ceil(64)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct PersonaMeshVertexGpu {
    position: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
}

fn compute_submeshes_bounds(
    submeshes: &[PersonaCharacterSubmesh<'_>],
) -> (bevy_math::Vec3, bevy_math::Vec3) {
    let mut bmin = bevy_math::Vec3::splat(f32::INFINITY);
    let mut bmax = bevy_math::Vec3::splat(f32::NEG_INFINITY);
    for sub in submeshes {
        for &p in sub.mesh.positions {
            bmin = bmin.min(p);
            bmax = bmax.max(p);
        }
    }
    (bmin, bmax)
}

fn compute_scene_bounds(entries: &[PersonaLineupEntry<'_>]) -> (bevy_math::Vec3, bevy_math::Vec3) {
    let mut bmin = bevy_math::Vec3::splat(f32::INFINITY);
    let mut bmax = bevy_math::Vec3::splat(f32::NEG_INFINITY);
    for entry in entries {
        let (emin, emax) = compute_submeshes_bounds(entry.submeshes);
        bmin = bmin.min(emin);
        bmax = bmax.max(emax);
    }
    (bmin, bmax)
}

fn compute_scene_shadow_bounds(
    entries: &[PersonaLineupEntry<'_>],
) -> (bevy_math::Vec3, bevy_math::Vec3) {
    let (mut bmin, mut bmax) = compute_scene_bounds(entries);
    for entry in entries {
        if entry.dispatch.lod_budget.max_hair_strands == 0 {
            continue;
        }
        let max_cards = entry
            .dispatch
            .hair_cards
            .len()
            .min(entry.dispatch.lod_budget.max_hair_strands as usize);
        for card in &entry.dispatch.hair_cards[..max_cards] {
            for p in [card.p0, card.p1, card.p2, card.p3] {
                let v = bevy_math::Vec3::new(p[0], p[1], p[2]);
                bmin = bmin.min(v);
                bmax = bmax.max(v);
            }
        }
    }
    (bmin, bmax)
}

fn look_at_rh_mat4(
    eye: bevy_math::Vec3,
    target: bevy_math::Vec3,
    up: bevy_math::Vec3,
) -> bevy_math::Mat4 {
    let f = (target - eye).normalize_or(bevy_math::Vec3::NEG_Z);
    let s = f.cross(up).normalize_or(bevy_math::Vec3::X);
    let u = s.cross(f);
    bevy_math::Mat4::from_cols_array_2d(&[
        [s.x, u.x, -f.x, 0.0],
        [s.y, u.y, -f.y, 0.0],
        [s.z, u.z, -f.z, 0.0],
        [-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0],
    ])
}

fn orthographic_rh_01_mat4(
    left: f32,
    right: f32,
    bottom: f32,
    top: f32,
    near: f32,
    far: f32,
) -> bevy_math::Mat4 {
    let r_l = 1.0 / (right - left);
    let t_b = 1.0 / (top - bottom);
    let f_n = 1.0 / (far - near);
    bevy_math::Mat4::from_cols_array_2d(&[
        [2.0 * r_l, 0.0, 0.0, 0.0],
        [0.0, 2.0 * t_b, 0.0, 0.0],
        [0.0, 0.0, -f_n, 0.0],
        [
            -(right + left) * r_l,
            -(top + bottom) * t_b,
            -near * f_n,
            1.0,
        ],
    ])
}

/// Computes a square orthographic light-space view-projection tightly fitted around the
/// scene (character submeshes + active hair cards) along `key_dir` (`[0, 1]` WebGPU depth).
/// Returns `(light_view_proj, shadow_params)`.
fn compute_key_light_shadow_ortho(
    entries: &[PersonaLineupEntry<'_>],
    key_dir: bevy_math::Vec3,
    shadow_map_size: u32,
) -> (bevy_math::Mat4, [f32; 4]) {
    let (bmin, bmax) = compute_scene_shadow_bounds(entries);
    let center = (bmin + bmax) * 0.5;
    let extents = (bmax - bmin).max(bevy_math::Vec3::splat(1e-4));
    let diag = extents.length();
    let dir = key_dir.normalize_or(bevy_math::Vec3::new(0.4, 0.7, 0.5).normalize());
    let up_ref = if dir.y.abs() > 0.92 {
        bevy_math::Vec3::Z
    } else {
        bevy_math::Vec3::Y
    };
    let eye = center + dir * (diag * 1.5 + 0.1);
    let light_view = look_at_rh_mat4(eye, center, up_ref);

    let mut ls_min = bevy_math::Vec3::splat(f32::INFINITY);
    let mut ls_max = bevy_math::Vec3::splat(f32::NEG_INFINITY);
    for ix in 0..2 {
        let x = if ix == 0 { bmin.x } else { bmax.x };
        for iy in 0..2 {
            let y = if iy == 0 { bmin.y } else { bmax.y };
            for iz in 0..2 {
                let z = if iz == 0 { bmin.z } else { bmax.z };
                let lp = light_view.transform_point3(bevy_math::Vec3::new(x, y, z));
                ls_min = ls_min.min(lp);
                ls_max = ls_max.max(lp);
            }
        }
    }

    let span_x = (ls_max.x - ls_min.x).max(1e-3);
    let span_y = (ls_max.y - ls_min.y).max(1e-3);
    let span = span_x.max(span_y) * 1.12;
    let half = span * 0.5;
    let mid_x = (ls_min.x + ls_max.x) * 0.5;
    let mid_y = (ls_min.y + ls_max.y) * 0.5;
    let z_pad = (ls_max.z - ls_min.z) * 0.25 + diag * 0.15;
    let near = (-ls_max.z - z_pad).max(0.01);
    let far = (-ls_min.z + z_pad).max(near + 0.1);

    let light_proj = orthographic_rh_01_mat4(
        mid_x - half,
        mid_x + half,
        mid_y - half,
        mid_y + half,
        near,
        far,
    );
    let inv_res = 1.0 / shadow_map_size.max(1) as f32;
    let world_texel = span * inv_res;
    let normal_offset = world_texel * 1.65;
    let depth_bias = 0.00045;
    (
        light_proj * light_view,
        [inv_res, world_texel, normal_offset, depth_bias],
    )
}

#[cfg(test)]
fn persona_character_portrait_camera(
    entries: &[PersonaLineupEntry<'_>],
    aspect_ratio: f32,
    yaw_deg: f32,
    pitch_deg: f32,
    fit_pad_y: f32,
    fit_pad_x: f32,
    target_y_bias: f32,
) -> (
    crate::PerspectiveCamera3D,
    bevy_math::Vec3,
    bevy_math::Vec3,
    bevy_math::Vec3,
) {
    let (bmin, bmax) = compute_scene_bounds(entries);
    persona_camera_for_bounds(
        (bmin, bmax),
        aspect_ratio,
        yaw_deg,
        pitch_deg,
        fit_pad_y,
        fit_pad_x,
        target_y_bias,
        35.0,
        1.0,
    )
}

pub(crate) fn persona_camera_for_bounds(
    (bmin, bmax): (bevy_math::Vec3, bevy_math::Vec3),
    aspect_ratio: f32,
    yaw_deg: f32,
    pitch_deg: f32,
    fit_pad_y: f32,
    fit_pad_x: f32,
    target_y_bias: f32,
    fov_y_deg: f32,
    zoom: f32,
) -> (
    crate::PerspectiveCamera3D,
    bevy_math::Vec3,
    bevy_math::Vec3,
    bevy_math::Vec3,
) {
    let center = (bmin + bmax) * 0.5;
    let extents = (bmax - bmin).max(bevy_math::Vec3::splat(1e-4));
    let safe_bias = if target_y_bias.is_finite() {
        target_y_bias
    } else {
        0.0
    };
    let target = bevy_math::Vec3::new(center.x, center.y + extents.y * safe_bias, center.z);

    // Front-3/4 studio portrait angle (default 35 deg vertical FOV, subtle yaw & elevation).
    let fov_y_deg = if fov_y_deg.is_finite() {
        fov_y_deg.clamp(10.0, 90.0)
    } else {
        35.0
    };
    let zoom = if zoom.is_finite() {
        zoom.clamp(0.25, 4.0)
    } else {
        1.0
    };
    let yaw = (if yaw_deg.is_finite() { yaw_deg } else { 0.0 }).to_radians();
    let pitch = (if pitch_deg.is_finite() {
        pitch_deg.clamp(-89.0, 89.0)
    } else {
        0.0
    })
    .to_radians();
    let cam_dir = bevy_math::Vec3::new(
        yaw.sin() * pitch.cos(),
        pitch.sin(),
        yaw.cos() * pitch.cos(),
    )
    .normalize();

    let tan_half_y = (fov_y_deg.to_radians() * 0.5).tan();
    let tan_half_x = tan_half_y * aspect_ratio.max(0.1);
    let fit_half_y = extents.y * 0.5 * fit_pad_y;
    let fit_half_x =
        (extents.x * 0.5 * yaw.cos().abs() + extents.z * 0.5 * yaw.sin().abs()) * fit_pad_x;
    let dist = ((fit_half_y / tan_half_y).max(fit_half_x / tan_half_x) + extents.z * 0.5 * 0.32)
        / zoom;

    let mut cam = crate::PerspectiveCamera3D::new(target + cam_dir * dist, fov_y_deg, aspect_ratio);
    cam.near = (dist * 0.05).max(0.01);
    cam.far = dist * 4.0 + extents.length();
    cam.look_at(target, bevy_math::Vec3::Y);

    let view_fwd = (target - cam.position).normalize_or(bevy_math::Vec3::NEG_Z);
    let view_right = view_fwd
        .cross(bevy_math::Vec3::Y)
        .normalize_or(bevy_math::Vec3::X);
    let view_up = view_right.cross(view_fwd).normalize_or(bevy_math::Vec3::Y);

    // Studio 3-point rig anchored to the camera framing (Rembrandt key, soft cool fill, rim kicker).
    let key_dir = (-view_fwd * 0.48 + view_right * 0.76 + view_up * 0.44).normalize();
    let fill_dir = (-view_fwd * 0.56 - view_right * 0.80 + view_up * 0.16).normalize();
    let rim_dir = (view_fwd * 0.62 - view_right * 0.60 + view_up * 0.50).normalize();
    (cam, key_dir, fill_dir, rim_dir)
}

fn upload_rgba8_texture_or_fallback(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    input: Option<(&[u8], u32, u32)>,
    fallback_pixel: [u8; 4],
    format: wgpu::TextureFormat,
    mipmapped: bool,
) -> Result<(wgpu::Texture, wgpu::TextureView), String> {
    let owned_fallback;
    let (bytes, tex_w, tex_h) = if let Some((data, w, h)) = input {
        if w == 0 || h == 0 {
            return Err(format!("invalid {label} texture dimensions: {w}x{h}"));
        }
        let expected = (w as usize)
            .checked_mul(h as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| format!("{label} texture size overflow for {w}x{h}"))?;
        if data.len() < expected {
            return Err(format!(
                "{label} texture buffer too short: expected {expected} bytes, got {}",
                data.len()
            ));
        }
        (&data[..expected], w, h)
    } else {
        owned_fallback = fallback_pixel;
        (&owned_fallback[..], 1, 1)
    };

    let size = wgpu::Extent3d {
        width: tex_w,
        height: tex_h,
        depth_or_array_layers: 1,
    };
    let mip_level_count = if mipmapped {
        size.max_mips(wgpu::TextureDimension::D2)
    } else {
        1
    };
    let mut usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
    if mip_level_count > 1 {
        usage |= wgpu::TextureUsages::RENDER_ATTACHMENT;
    }
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size,
        mip_level_count,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    queue.write_texture(
        tex.as_image_copy(),
        bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(tex_w * 4),
            rows_per_image: Some(tex_h),
        },
        size,
    );
    Ok((tex, view))
}

fn validate_persona_mesh_input(mesh: &PersonaMeshInput<'_>) -> Result<(), String> {
    if mesh.positions.is_empty() {
        return Err("persona mesh has zero vertices".to_string());
    }
    if mesh.normals.len() != mesh.positions.len() {
        return Err(format!(
            "persona mesh normal count {} does not match position count {}",
            mesh.normals.len(),
            mesh.positions.len()
        ));
    }
    if mesh.uvs.len() != mesh.positions.len() {
        return Err(format!(
            "persona mesh uv count {} does not match position count {}",
            mesh.uvs.len(),
            mesh.positions.len()
        ));
    }
    if mesh.indices.len() < 3 || !mesh.indices.len().is_multiple_of(3) {
        return Err(format!(
            "persona mesh index count {} must be >= 3 and a multiple of 3",
            mesh.indices.len()
        ));
    }
    let vert_count = mesh.positions.len() as u32;
    if let Some(&bad_idx) = mesh.indices.iter().find(|&&i| i >= vert_count) {
        return Err(format!(
            "persona mesh index {bad_idx} out of bounds for {vert_count} vertices"
        ));
    }
    Ok(())
}

fn aces_filmic_cpu(v: bevy_math::Vec3) -> bevy_math::Vec3 {
    let a = v * (v * 2.51 + bevy_math::Vec3::splat(0.03));
    let b = v * (v * 2.43 + bevy_math::Vec3::splat(0.59)) + bevy_math::Vec3::splat(0.14);
    (a / b).clamp(bevy_math::Vec3::ZERO, bevy_math::Vec3::ONE)
}

fn linear_to_srgb_channel(c: f32) -> f32 {
    let x = c.clamp(0.0, 1.0);
    if x <= 0.003_130_8 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

#[derive(Clone, Copy, Debug)]
struct ResolvedPersonaLighting {
    key_dir: bevy_math::Vec3,
    fill_dir: bevy_math::Vec3,
    rim_dir: bevy_math::Vec3,
    key_intensity: f32,
    key_color: [f32; 3],
    fill_intensity: f32,
    fill_color: [f32; 3],
    rim_intensity: f32,
    rim_color: [f32; 3],
    exposure: f32,
    ambient_scale: f32,
    black_background: bool,
}

fn resolve_persona_studio_lighting(
    has_bounds: bool,
    mut key_dir: bevy_math::Vec3,
    mut fill_dir: bevy_math::Vec3,
    mut rim_dir: bevy_math::Vec3,
    lighting_override: Option<&PersonaStudioLightingOverride>,
) -> Result<ResolvedPersonaLighting, String> {
    let mut key_intensity = if has_bounds { 2.75 } else { 3.85 };
    let mut key_color = if has_bounds {
        [1.0, 0.977, 0.953]
    } else {
        [1.0, 0.94, 0.87]
    };
    let mut fill_intensity = if has_bounds { 1.08 } else { 0.62 };
    let mut fill_color = if has_bounds {
        [0.87, 0.93, 1.0]
    } else {
        [0.68, 0.82, 1.0]
    };
    let mut rim_intensity = if has_bounds { 1.85 } else { 2.55 };
    let mut rim_color = [0.66, 0.84, 1.0];
    let mut exposure = if has_bounds { 1.10 } else { 1.15 };
    let mut ambient_scale = 1.0_f32;
    let mut black_background = false;
    if let Some(lighting) = lighting_override {
        let to_light = |label: &str, direction: [f32; 3]| -> Result<bevy_math::Vec3, String> {
            if direction.iter().any(|value| !value.is_finite()) {
                return Err(format!(
                    "persona lighting override {label} direction is not finite"
                ));
            }
            let vector = bevy_math::Vec3::from_array(direction);
            if vector.length_squared() <= 1.0e-12 {
                return Err(format!(
                    "persona lighting override {label} direction is zero"
                ));
            }
            Ok(vector.normalize_or(bevy_math::Vec3::Y))
        };
        key_dir = to_light("key", lighting.key_direction)?;
        fill_dir = to_light("fill", lighting.fill_direction)?;
        rim_dir = to_light("rim", lighting.rim_direction)?;
        let scalar_values = [
            lighting.key_intensity,
            lighting.fill_intensity,
            lighting.rim_intensity,
            lighting.ambient_scale,
        ];
        if scalar_values
            .iter()
            .any(|value| !value.is_finite() || *value < 0.0)
        {
            return Err(
                "persona lighting override intensities/ambient must be finite and non-negative"
                    .into(),
            );
        }
        if !lighting.exposure.is_finite() || lighting.exposure <= 0.0 {
            return Err("persona lighting override exposure must be finite and positive".into());
        }
        for (label, color) in [
            ("key", lighting.key_color),
            ("fill", lighting.fill_color),
            ("rim", lighting.rim_color),
        ] {
            if color.iter().any(|value| !value.is_finite() || *value < 0.0) {
                return Err(format!(
                    "persona lighting override {label} color must be finite and non-negative"
                ));
            }
        }
        key_intensity = lighting.key_intensity;
        key_color = lighting.key_color;
        fill_intensity = lighting.fill_intensity;
        fill_color = lighting.fill_color;
        rim_intensity = lighting.rim_intensity;
        rim_color = lighting.rim_color;
        exposure = lighting.exposure;
        ambient_scale = lighting.ambient_scale;
        black_background = lighting.black_background;
    }
    Ok(ResolvedPersonaLighting {
        key_dir,
        fill_dir,
        rim_dir,
        key_intensity,
        key_color,
        fill_intensity,
        fill_color,
        rim_intensity,
        rim_color,
        exposure,
        ambient_scale,
        black_background,
    })
}

#[allow(clippy::too_many_arguments)]
fn render_persona_character_software_fallback(
    dispatch: &PersonaGpuFrameDispatch,
    submeshes: &[PersonaCharacterSubmesh<'_>],
    bounds: Option<(bevy_math::Vec3, bevy_math::Vec3)>,
    yaw_deg: f32,
    pitch_deg: f32,
    fit_pad_y: f32,
    fit_pad_x: f32,
    target_y_bias: f32,
    fov_y_deg: f32,
    zoom: f32,
    width: u32,
    height: u32,
    lighting_override: Option<&PersonaStudioLightingOverride>,
) -> Result<Vec<u8>, String> {
    let entry = PersonaLineupEntry {
        dispatch,
        submeshes,
    };
    let aspect = width as f32 / height as f32;
    let (cam, base_key, base_fill, base_rim) = persona_camera_for_bounds(
        bounds.unwrap_or_else(|| compute_scene_bounds(&[entry])),
        aspect,
        yaw_deg,
        pitch_deg,
        fit_pad_y,
        fit_pad_x,
        target_y_bias,
        fov_y_deg,
        zoom,
    );
    let light = resolve_persona_studio_lighting(
        bounds.is_some(),
        base_key,
        base_fill,
        base_rim,
        lighting_override,
    )?;

    let mut out = vec![0_u8; (width as usize) * (height as usize) * 4];
    let mut depth = vec![f32::INFINITY; (width as usize) * (height as usize)];

    // Studio Obsidian radial backdrop gradient matching fs_persona_mesh_tonemap.
    for py in 0..height {
        let v = (py as f32 + 0.5) / height as f32;
        for px in 0..width {
            let idx = ((py as usize) * (width as usize) + (px as usize)) * 4;
            if light.black_background {
                out[idx] = 0;
                out[idx + 1] = 0;
                out[idx + 2] = 0;
                out[idx + 3] = 255;
            } else {
                let u = (px as f32 + 0.5) / width as f32;
                let cx = (u - 0.5) * 1.35;
                let cy = (v - 0.44) * 1.15;
                let radial = (1.0 - (cx * cx + cy * cy)).clamp(0.0, 1.0);
                let bg = bevy_math::Vec3::new(0.005, 0.007, 0.012)
                    .lerp(bevy_math::Vec3::new(0.022, 0.028, 0.044), radial * radial);
                out[idx] = linear_to_rgba8_channel(linear_to_srgb_channel(bg.x));
                out[idx + 1] = linear_to_rgba8_channel(linear_to_srgb_channel(bg.y));
                out[idx + 2] = linear_to_rgba8_channel(linear_to_srgb_channel(bg.z));
                out[idx + 3] = 255;
            }
        }
    }

    let vp = cam.view_projection_matrix();
    let melanin = dispatch.uniforms.pigment_scatter[0].clamp(0.0, 1.0);
    let key_rgb = bevy_math::Vec3::from_array(light.key_color) * light.key_intensity;
    let fill_rgb = bevy_math::Vec3::from_array(light.fill_color) * light.fill_intensity;
    let rim_rgb = bevy_math::Vec3::from_array(light.rim_color) * light.rim_intensity;
    let ambient = bevy_math::Vec3::splat(0.04 * light.ambient_scale);

    for sub in submeshes {
        let mesh = &sub.mesh;
        let has_albedo = mesh.albedo_rgba.is_some();
        let tint = bevy_math::Vec3::new(
            sub.base_color_tint[0],
            sub.base_color_tint[1],
            sub.base_color_tint[2],
        );
        let base_albedo = if sub.is_hair_or_eyelash {
            tint
        } else {
            let melanin_delta = if has_albedo {
                (melanin - 0.22).clamp(-0.22, 0.78)
            } else {
                melanin
            };
            let melanin_gain = bevy_math::Vec3::new(
                (-melanin_delta * 0.85).exp(),
                (-melanin_delta * 1.45).exp(),
                (-melanin_delta * 2.25).exp(),
            );
            if let Some((data, w, h)) = mesh.albedo_rgba {
                let count = (w as usize * h as usize).max(1);
                let step = (count / 256).max(1);
                let mut sum = bevy_math::Vec3::ZERO;
                let mut n = 0.0_f32;
                for px in (0..count).step_by(step) {
                    let off = px * 4;
                    if off + 2 < data.len() {
                        sum.x += (data[off] as f32 / 255.0).powf(2.2);
                        sum.y += (data[off + 1] as f32 / 255.0).powf(2.2);
                        sum.z += (data[off + 2] as f32 / 255.0).powf(2.2);
                        n += 1.0;
                    }
                }
                (sum / n.max(1.0)) * tint * melanin_gain
            } else {
                bevy_math::Vec3::new(0.76, 0.56, 0.48) * tint * melanin_gain
            }
        };

        for tri in mesh.indices.chunks_exact(3) {
            let [i0, i1, i2] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
            let p0 = vp * mesh.positions[i0].extend(1.0);
            let p1 = vp * mesh.positions[i1].extend(1.0);
            let p2 = vp * mesh.positions[i2].extend(1.0);
            if p0.w <= 1e-4 || p1.w <= 1e-4 || p2.w <= 1e-4 {
                continue;
            }
            let s0 = bevy_math::Vec3::new(
                (p0.x / p0.w * 0.5 + 0.5) * width as f32,
                (0.5 - p0.y / p0.w * 0.5) * height as f32,
                p0.z / p0.w,
            );
            let s1 = bevy_math::Vec3::new(
                (p1.x / p1.w * 0.5 + 0.5) * width as f32,
                (0.5 - p1.y / p1.w * 0.5) * height as f32,
                p1.z / p1.w,
            );
            let s2 = bevy_math::Vec3::new(
                (p2.x / p2.w * 0.5 + 0.5) * width as f32,
                (0.5 - p2.y / p2.w * 0.5) * height as f32,
                p2.z / p2.w,
            );
            let area = (s1.x - s0.x) * (s2.y - s0.y) - (s2.x - s0.x) * (s1.y - s0.y);
            if area.abs() < 1e-5 {
                continue;
            }
            let min_x = s0.x.min(s1.x).min(s2.x).floor().max(0.0) as u32;
            let max_x = s0.x.max(s1.x).max(s2.x).ceil().min((width - 1) as f32) as u32;
            let min_y = s0.y.min(s1.y).min(s2.y).floor().max(0.0) as u32;
            let max_y = s0.y.max(s1.y).max(s2.y).ceil().min((height - 1) as f32) as u32;
            let n_tri = (mesh.normals[i0] + mesh.normals[i1] + mesh.normals[i2])
                .normalize_or(bevy_math::Vec3::Z);
            let wrap_k = ((n_tri.dot(light.key_dir) + 0.35) / 1.35).clamp(0.0, 1.0);
            let wrap_f = ((n_tri.dot(light.fill_dir) + 0.35) / 1.35).clamp(0.0, 1.0);
            let rim = ((n_tri.dot(light.rim_dir) + 0.25) / 1.25).clamp(0.0, 1.0);
            let hdr = base_albedo
                * (ambient
                    + (key_rgb * wrap_k + fill_rgb * wrap_f + rim_rgb * rim)
                        * std::f32::consts::FRAC_1_PI);
            let mapped = aces_filmic_cpu(hdr * light.exposure);
            let px_rgb = [
                linear_to_rgba8_channel(linear_to_srgb_channel(mapped.x)),
                linear_to_rgba8_channel(linear_to_srgb_channel(mapped.y)),
                linear_to_rgba8_channel(linear_to_srgb_channel(mapped.z)),
                255,
            ];
            for py in min_y..=max_y {
                let fy = py as f32 + 0.5;
                for px in min_x..=max_x {
                    let fx = px as f32 + 0.5;
                    let w0 = ((s1.x - fx) * (s2.y - fy) - (s2.x - fx) * (s1.y - fy)) / area;
                    let w1 = ((s2.x - fx) * (s0.y - fy) - (s0.x - fx) * (s2.y - fy)) / area;
                    let w2 = 1.0 - w0 - w1;
                    if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
                        let z = w0 * s0.z + w1 * s1.z + w2 * s2.z;
                        let idx = (py as usize) * (width as usize) + (px as usize);
                        if z >= 0.0 && z <= 1.0 && z < depth[idx] {
                            depth[idx] = z;
                            out[idx * 4..idx * 4 + 4].copy_from_slice(&px_rgb);
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
fn render_persona_mesh_software_fallback(
    dispatch: &PersonaGpuFrameDispatch,
    mesh: &PersonaMeshInput<'_>,
    width: u32,
    height: u32,
) -> Vec<u8> {
    let submesh = PersonaCharacterSubmesh {
        mesh: *mesh,
        base_color_tint: [1.0, 1.0, 1.0, 1.0],
        alpha_cutoff: 0.0,
        is_hair_or_eyelash: false,
        is_eye: false,
    };
    render_persona_character_software_fallback(
        dispatch,
        &[submesh],
        None,
        18.0,
        4.0,
        1.10,
        1.08,
        0.03,
        35.0,
        1.0,
        width,
        height,
        None,
    )
    .unwrap_or_default()
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct PersonaBoneTransformGpu {
    lbs_matrix: [[f32; 4]; 4],
    dq_real: [f32; 4],
    dq_dual: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct PersonaVertexInGpu {
    position: [f32; 4],
    normal: [f32; 4],
    tangent: [f32; 4],
    joints: [u32; 4],
    weights: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct PersonaMorphDeltaGpu {
    delta_pos: [f32; 4],
    delta_norm: [f32; 4],
}

struct PersonaProxyMesh {
    vertices: Vec<PersonaVertexInGpu>,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u32>,
    morph_deltas: Vec<PersonaMorphDeltaGpu>,
}

const PERSONA_HEAD_CENTER: [f32; 3] = [0.0, 1.55, 0.0];
const PERSONA_HEAD_RADII: [f32; 3] = [0.13, 0.17, 0.14];
const PERSONA_VERTEX_OUT_STRIDE: u64 = 48;

fn persona_camera(aspect_ratio: f32) -> crate::PerspectiveCamera3D {
    let mut cam = crate::PerspectiveCamera3D::new(
        bevy_math::Vec3::new(0.0, PERSONA_HEAD_CENTER[1], 0.65),
        45.0,
        aspect_ratio,
    );
    cam.near = 0.05;
    cam.far = 10.0;
    cam.look_at(
        bevy_math::Vec3::from_array(PERSONA_HEAD_CENTER),
        bevy_math::Vec3::Y,
    );
    cam
}

fn build_persona_proxy_mesh() -> PersonaProxyMesh {
    const STACKS: usize = 12;
    const SLICES: usize = 16;
    let [cx, cy, cz] = PERSONA_HEAD_CENTER;
    let [rx, ry, rz] = PERSONA_HEAD_RADII;
    let stride = SLICES + 1;
    let vert_count = (STACKS + 1) * stride;

    let mut vertices = Vec::with_capacity(vert_count);
    let mut uvs = Vec::with_capacity(vert_count);
    let mut morph_deltas = Vec::with_capacity(vert_count);

    for lat in 0..=STACKS {
        let v = lat as f32 / STACKS as f32;
        let theta = v * std::f32::consts::PI;
        let sin_t = theta.sin();
        let cos_t = theta.cos();

        for lon in 0..=SLICES {
            let u = lon as f32 / SLICES as f32;
            let phi = u * std::f32::consts::TAU;
            let sin_p = phi.sin();
            let cos_p = phi.cos();

            let lx = rx * sin_t * cos_p;
            let ly = ry * cos_t;
            let lz = rz * sin_t * sin_p;

            let normal = bevy_math::Vec3::new(sin_t * cos_p / rx, cos_t / ry, sin_t * sin_p / rz)
                .normalize_or(bevy_math::Vec3::Y);
            let tangent =
                bevy_math::Vec3::new(-rx * sin_p, 0.0, rz * cos_p).normalize_or(bevy_math::Vec3::X);

            vertices.push(PersonaVertexInGpu {
                position: [cx + lx, cy + ly, cz + lz, 1.0],
                normal: [normal.x, normal.y, normal.z, 0.0],
                tangent: [tangent.x, tangent.y, tangent.z, 1.0],
                joints: [0, 0, 0, 0],
                weights: [1.0, 0.0, 0.0, 0.0],
            });
            uvs.push([u, v]);

            let front_weight = (sin_t * sin_p).max(0.0);
            morph_deltas.push(PersonaMorphDeltaGpu {
                delta_pos: [0.0, 0.0, 0.015 * front_weight, 0.0],
                delta_norm: [0.0, 0.0, 0.0, 0.0],
            });
        }
    }

    let mut indices = Vec::with_capacity(STACKS * SLICES * 6);
    for lat in 0..STACKS {
        for lon in 0..SLICES {
            let i00 = (lat * stride + lon) as u32;
            let i01 = i00 + 1;
            let i10 = i00 + stride as u32;
            let i11 = i10 + 1;
            if lat > 0 {
                indices.extend_from_slice(&[i00, i01, i11]);
            }
            if lat + 1 < STACKS {
                indices.extend_from_slice(&[i00, i11, i10]);
            }
        }
    }

    PersonaProxyMesh {
        vertices,
        uvs,
        indices,
        morph_deltas,
    }
}

fn compute_hair_crown_sphere(cards: &[PersonaHairCardQuadGpu]) -> [f32; 4] {
    if cards.is_empty() {
        return [
            PERSONA_HEAD_CENTER[0],
            PERSONA_HEAD_CENTER[1],
            PERSONA_HEAD_CENTER[2],
            PERSONA_HEAD_RADII[0].max(PERSONA_HEAD_RADII[2]),
        ];
    }
    let mut bmin = bevy_math::Vec3::splat(f32::INFINITY);
    let mut bmax = bevy_math::Vec3::splat(f32::NEG_INFINITY);
    for card in cards {
        for p in [card.p0, card.p1, card.p2, card.p3] {
            let v = bevy_math::Vec3::new(p[0], p[1], p[2]);
            bmin = bmin.min(v);
            bmax = bmax.max(v);
        }
    }
    let ext = (bmax - bmin).max(bevy_math::Vec3::splat(0.05));
    let radius = (ext.x.max(ext.z) * 0.52).max(0.08);
    let center = bevy_math::Vec3::new(
        (bmin.x + bmax.x) * 0.5,
        bmax.y - radius * 0.90,
        (bmin.z + bmax.z) * 0.5,
    );
    [center.x, center.y, center.z, radius]
}

fn build_persona_hair_cards(
    dispatch: &PersonaGpuFrameDispatch,
) -> (Vec<PersonaHairCardQuadGpu>, u32) {
    if dispatch.lod_budget.max_hair_strands == 0 {
        let dummy = HairCardQuad {
            positions: [
                bevy_math::Vec3::new(-0.02, PERSONA_HEAD_CENTER[1] + 0.12, 0.12),
                bevy_math::Vec3::new(0.02, PERSONA_HEAD_CENTER[1] + 0.12, 0.12),
                bevy_math::Vec3::new(0.02, PERSONA_HEAD_CENTER[1] + 0.02, 0.12),
                bevy_math::Vec3::new(-0.02, PERSONA_HEAD_CENTER[1] + 0.02, 0.12),
            ],
            uvs: [
                bevy_math::Vec2::new(0.0, 0.0),
                bevy_math::Vec2::new(1.0, 0.0),
                bevy_math::Vec2::new(1.0, 1.0),
                bevy_math::Vec2::new(0.0, 1.0),
            ],
            tangent: bevy_math::Vec3::NEG_Y,
            lock_id: 0,
        };
        return (vec![PersonaHairCardQuadGpu::from(&dummy)], 0);
    }

    let requested = if dispatch.hair_card_count > 0 {
        dispatch.hair_card_count
    } else {
        4
    };
    let max_cards = dispatch.lod_budget.max_hair_strands.clamp(1, 64);
    let active_count = requested.clamp(1, max_cards);

    let [cx, cy, cz] = PERSONA_HEAD_CENTER;
    let [rx, ry, rz] = PERSONA_HEAD_RADII;
    let mut cards = Vec::with_capacity(active_count as usize);

    for i in 0..active_count {
        let t = if active_count == 1 {
            0.5
        } else {
            i as f32 / (active_count - 1) as f32
        };
        let angle = (t - 0.5) * 1.9;
        let x_center = cx + (rx * 1.05) * angle.sin();
        let z_base = cz + (rz * 1.06) * angle.cos();
        let y_top = cy + ry * 1.06 - 0.03 * angle.abs();
        let y_bot = y_top - 0.11;
        let half_w = 0.045;
        let side = bevy_math::Vec3::new(angle.cos(), 0.0, -angle.sin()) * half_w;
        let top = bevy_math::Vec3::new(x_center, y_top, z_base * 0.85);
        let bot = bevy_math::Vec3::new(x_center * 1.06, y_bot, z_base);
        let tangent = (bot - top).normalize_or(bevy_math::Vec3::NEG_Y);

        let quad = HairCardQuad {
            positions: [top - side, top + side, bot + side, bot - side],
            uvs: [
                bevy_math::Vec2::new(0.0, 0.0),
                bevy_math::Vec2::new(1.0, 0.0),
                bevy_math::Vec2::new(1.0, 1.0),
                bevy_math::Vec2::new(0.0, 1.0),
            ],
            tangent,
            lock_id: i + 1,
        };
        cards.push(PersonaHairCardQuadGpu::from(&quad));
    }

    (cards, active_count)
}

fn bgl_buffer_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    ty: wgpu::BufferBindingType,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn create_offscreen_tex(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn linear_to_rgba8_channel(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn render_persona_software_fallback(
    dispatch: &PersonaGpuFrameDispatch,
    width: u32,
    height: u32,
) -> Vec<u8> {
    let mut out = vec![0_u8; (width as usize) * (height as usize) * 4];
    let bg = [13_u8, 15, 23, 255];
    let aspect = width as f32 / height as f32;
    let cam = persona_camera(aspect);
    let tan_half_fov = (cam.fov_y_radians * 0.5).tan();
    let dist = cam.position.z - PERSONA_HEAD_CENTER[2];
    let ndc_rx = PERSONA_HEAD_RADII[0] / (dist * tan_half_fov * aspect);
    let ndc_ry = PERSONA_HEAD_RADII[1] / (dist * tan_half_fov);

    let melanin = dispatch.uniforms.pigment_scatter[0].clamp(0.0, 1.0);
    let flush = dispatch.uniforms.pigment_scatter[1].clamp(0.0, 1.0);
    let oil = dispatch.uniforms.surface_optics[0].clamp(0.0, 1.0);
    let light_dir = bevy_math::Vec3::new(0.4, 0.8, 0.45).normalize();
    let view_dir = bevy_math::Vec3::Z;
    let hair_sheen = HairOpticsSheen::default();
    let has_hair = dispatch.lod_budget.max_hair_strands > 0;
    let melanin_gain = bevy_math::Vec3::new(
        (-melanin * 0.95).exp(),
        (-melanin * 1.75).exp(),
        (-melanin * 2.85).exp(),
    );
    let dermal = bevy_math::Vec3::new(0.76, 0.56, 0.48) * melanin_gain;
    let vascular = bevy_math::Vec3::new(0.88, 0.19, 0.16) * melanin_gain;
    let base_albedo = dermal.lerp(vascular, flush * 0.45);

    for py in 0..height {
        for px in 0..width {
            let nx = ((px as f32 + 0.5) / width as f32) * 2.0 - 1.0;
            let ny = 1.0 - ((py as f32 + 0.5) / height as f32) * 2.0;
            let ex = nx / ndc_rx;
            let ey = ny / ndc_ry;
            let r2 = ex * ex + ey * ey;

            let mut pixel = bg;
            if r2 <= 1.0 {
                let ez = (1.0 - r2).sqrt();
                let n = bevy_math::Vec3::new(ex, ey, ez).normalize();
                let n_dot_l = n.dot(light_dir);
                let wrap = ((n_dot_l + 0.25) / 1.25).clamp(0.0, 1.0);
                let half_v = (light_dir + view_dir).normalize();
                let spec = n.dot(half_v).max(0.0).powf(24.0) * (0.15 + 0.4 * oil);
                let mut rgb =
                    (base_albedo * (0.12 + 1.15 * wrap) + bevy_math::Vec3::splat(spec)) * 1.25;

                if has_hair && ey > 0.25 {
                    let hair_t = bevy_math::Vec3::new(ex * 0.3, -1.0, 0.2).normalize();
                    let sheen = hair_sheen.evaluate_kajiya_kay_sheen(hair_t, view_dir, light_dir);
                    let hair_alpha = ((ey - 0.25) * 1.4).clamp(0.0, 0.9);
                    rgb = rgb.lerp(sheen * 1.35 + hair_sheen.base_color * 0.12, hair_alpha);
                }

                pixel = [
                    linear_to_rgba8_channel(rgb.x),
                    linear_to_rgba8_channel(rgb.y),
                    linear_to_rgba8_channel(rgb.z),
                    255,
                ];
            }

            let idx = ((py as usize) * (width as usize) + (px as usize)) * 4;
            out[idx..idx + 4].copy_from_slice(&pixel);
        }
    }
    out
}

impl crate::WgpuRenderDevice {
    /// Compiles and executes the Phase-2 Foreplay Persona pipeline on hardware `wgpu`:
    ///
    /// 1. `PERSONA_DEFORM_COMPUTE_WGSL` (`cs_persona_neural_morph` + `cs_persona_deform`)
    /// 2. `PERSONA_SKIN_SSS_WGSL` (`vs_persona_skin` / `fs_persona_skin` + 2-pass `fs_persona_sss_separable`)
    /// 3. `PERSONA_HAIR_CARD_WGSL` (`vs_persona_hair_card` / `fs_persona_hair_card`)
    ///
    /// Reads back `width * height * 4` tightly-packed RGBA8 bytes, falling back
    /// deterministically to software rasterization when `self.device()` is `None`.
    pub fn render_persona_offscreen_rgba(
        &self,
        dispatch: &PersonaGpuFrameDispatch,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, String> {
        if width == 0 || height == 0 {
            return Err(format!(
                "invalid persona offscreen dimensions: {width}x{height}"
            ));
        }
        let byte_len = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| format!("persona offscreen buffer overflow for {width}x{height}"))?;

        let (Some(device), Some(queue)) = (self.device(), self.queue()) else {
            let bytes = render_persona_software_fallback(dispatch, width, height);
            debug_assert_eq!(bytes.len(), byte_len);
            return Ok(bytes);
        };

        use wgpu::util::DeviceExt;

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);

        let deform_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("persona_deform_compute_shader"),
            source: wgpu::ShaderSource::Wgsl(PERSONA_DEFORM_COMPUTE_WGSL.into()),
        });
        let skin_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("persona_skin_sss_shader"),
            source: wgpu::ShaderSource::Wgsl(PERSONA_SKIN_SSS_WGSL.into()),
        });
        let hair_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("persona_hair_card_shader"),
            source: wgpu::ShaderSource::Wgsl(PERSONA_HAIR_CARD_WGSL.into()),
        });

        let deform_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("persona_deform_bgl"),
            entries: &[
                bgl_buffer_entry(
                    0,
                    wgpu::ShaderStages::COMPUTE,
                    wgpu::BufferBindingType::Uniform,
                ),
                bgl_buffer_entry(
                    1,
                    wgpu::ShaderStages::COMPUTE,
                    wgpu::BufferBindingType::Storage { read_only: true },
                ),
                bgl_buffer_entry(
                    2,
                    wgpu::ShaderStages::COMPUTE,
                    wgpu::BufferBindingType::Storage { read_only: true },
                ),
                bgl_buffer_entry(
                    3,
                    wgpu::ShaderStages::COMPUTE,
                    wgpu::BufferBindingType::Storage { read_only: true },
                ),
                bgl_buffer_entry(
                    4,
                    wgpu::ShaderStages::COMPUTE,
                    wgpu::BufferBindingType::Storage { read_only: true },
                ),
                bgl_buffer_entry(
                    5,
                    wgpu::ShaderStages::COMPUTE,
                    wgpu::BufferBindingType::Storage { read_only: false },
                ),
                bgl_buffer_entry(
                    6,
                    wgpu::ShaderStages::COMPUTE,
                    wgpu::BufferBindingType::Storage { read_only: true },
                ),
                bgl_buffer_entry(
                    7,
                    wgpu::ShaderStages::COMPUTE,
                    wgpu::BufferBindingType::Storage { read_only: false },
                ),
            ],
        });
        let deform_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("persona_deform_layout"),
            bind_group_layouts: &[Some(&deform_bgl)],
            immediate_size: 0,
        });
        let neural_morph_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("persona_neural_morph_pipeline"),
            layout: Some(&deform_layout),
            module: &deform_sm,
            entry_point: Some("cs_persona_neural_morph"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let deform_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("persona_deform_pipeline"),
            layout: Some(&deform_layout),
            module: &deform_sm,
            entry_point: Some("cs_persona_deform"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let skin_g0_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("persona_skin_g0_bgl"),
            entries: &[
                bgl_buffer_entry(
                    0,
                    wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    wgpu::BufferBindingType::Uniform,
                ),
                bgl_buffer_entry(
                    1,
                    wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    wgpu::BufferBindingType::Uniform,
                ),
                bgl_buffer_entry(
                    2,
                    wgpu::ShaderStages::VERTEX,
                    wgpu::BufferBindingType::Storage { read_only: true },
                ),
            ],
        });
        let skin_g1_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("persona_skin_g1_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let skin_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("persona_skin_layout"),
            bind_group_layouts: &[Some(&skin_g0_bgl)],
            immediate_size: 0,
        });
        let sss_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("persona_sss_layout"),
            bind_group_layouts: &[Some(&skin_g0_bgl), Some(&skin_g1_bgl)],
            immediate_size: 0,
        });

        let skin_deformed_attrs = [
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 0,
                shader_location: 0,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 16,
                shader_location: 1,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 32,
                shader_location: 3,
            },
        ];
        let skin_uv_attrs = [wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x2,
            offset: 0,
            shader_location: 2,
        }];
        let depth_write_state = wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        };
        let skin_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("persona_skin_pass_pipeline"),
            layout: Some(&skin_layout),
            vertex: wgpu::VertexState {
                module: &skin_sm,
                entry_point: Some("vs_persona_skin"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[
                    Some(wgpu::VertexBufferLayout {
                        array_stride: PERSONA_VERTEX_OUT_STRIDE,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &skin_deformed_attrs,
                    }),
                    Some(wgpu::VertexBufferLayout {
                        array_stride: 8,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &skin_uv_attrs,
                    }),
                ],
            },
            fragment: Some(wgpu::FragmentState {
                module: &skin_sm,
                entry_point: Some("fs_persona_skin"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(depth_write_state),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let make_sss_pipe =
            |label: &str, format: wgpu::TextureFormat, write_mask: wgpu::ColorWrites| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&sss_layout),
                    vertex: wgpu::VertexState {
                        module: &skin_sm,
                        entry_point: Some("vs_persona_sss_quad"),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        buffers: &[],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &skin_sm,
                        entry_point: Some("fs_persona_sss_separable"),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format,
                            blend: None,
                            write_mask,
                        })],
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        cull_mode: None,
                        ..Default::default()
                    },
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                })
            };
        let sss_horiz_pipe = make_sss_pipe(
            "persona_sss_horiz_pipeline",
            wgpu::TextureFormat::Rgba16Float,
            wgpu::ColorWrites::ALL,
        );
        let sss_vert_pipe = make_sss_pipe(
            "persona_sss_vert_pipeline",
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::ColorWrites::COLOR,
        );

        let hair_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("persona_hair_bgl"),
            entries: &[
                bgl_buffer_entry(
                    0,
                    wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    wgpu::BufferBindingType::Uniform,
                ),
                bgl_buffer_entry(
                    1,
                    wgpu::ShaderStages::VERTEX,
                    wgpu::BufferBindingType::Storage { read_only: true },
                ),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let hair_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("persona_hair_layout"),
            bind_group_layouts: &[Some(&hair_bgl)],
            immediate_size: 0,
        });
        let hair_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("persona_hair_pass_pipeline"),
            layout: Some(&hair_layout),
            vertex: wgpu::VertexState {
                module: &hair_sm,
                entry_point: Some("vs_persona_hair_card"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &hair_sm,
                entry_point: Some("fs_persona_hair_card"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // Stage compute & mesh buffers
        let mesh = build_persona_proxy_mesh();
        let mesh_vertex_count = mesh.vertices.len() as u32;
        let morph_enabled = dispatch.lod_budget.neural_morph_enabled;
        let deform_uniforms = PersonaDeformUniforms {
            vertex_count: mesh_vertex_count,
            bone_count: 1,
            morph_count: u32::from(morph_enabled),
            skinning_mode: PersonaSkinningMode::DualQuaternion as u32,
            neural_input_dim: u32::from(morph_enabled),
            neural_hidden_dim: u32::from(morph_enabled),
            neural_output_dim: u32::from(morph_enabled),
            neural_activation: 0,
        };
        let identity_bone = PersonaBoneTransformGpu {
            lbs_matrix: bevy_math::Mat4::IDENTITY.to_cols_array_2d(),
            dq_real: [0.0, 0.0, 0.0, 1.0],
            dq_dual: [0.0, 0.0, 0.0, 0.0],
        };
        // Layout: 4 header floats, 1 mean, 1 std, 1 W_h, 1 b_h, 1 W_o, 1 b_o.
        let neural_params: [f32; 10] = [1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.5, 0.1, 0.25, 0.05];
        let joint_angles: [f32; 1] = [0.4];
        let initial_morph_weights: [f32; 1] = [0.0];

        let deform_u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("persona_deform_uniforms_buf"),
            contents: bytemuck::bytes_of(&deform_uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let vertices_in_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("persona_vertices_in_buf"),
            contents: bytemuck::cast_slice(&mesh.vertices),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let bones_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("persona_bones_buf"),
            contents: bytemuck::bytes_of(&identity_bone),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let neural_params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("persona_neural_params_buf"),
            contents: bytemuck::cast_slice(&neural_params),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let joint_angles_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("persona_joint_angles_buf"),
            contents: bytemuck::cast_slice(&joint_angles),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let morph_weights_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("persona_morph_weights_buf"),
            contents: bytemuck::cast_slice(&initial_morph_weights),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let morph_deltas_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("persona_morph_deltas_buf"),
            contents: bytemuck::cast_slice(&mesh.morph_deltas),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let vertices_out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("persona_vertices_out_buf"),
            size: u64::from(mesh_vertex_count) * PERSONA_VERTEX_OUT_STRIDE,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::VERTEX,
            mapped_at_creation: false,
        });
        let uv_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("persona_uv_buf"),
            contents: bytemuck::cast_slice(&mesh.uvs),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("persona_index_buf"),
            contents: bytemuck::cast_slice(&mesh.indices),
            usage: wgpu::BufferUsages::INDEX,
        });

        let deform_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("persona_deform_bg"),
            layout: &deform_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: deform_u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: vertices_in_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: bones_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: neural_params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: joint_angles_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: morph_weights_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: morph_deltas_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: vertices_out_buf.as_entire_binding(),
                },
            ],
        });

        // Stage skin & SSS uniforms + render targets
        let cam = persona_camera(width as f32 / height as f32);
        let view_proj = cam.view_projection_matrix().to_cols_array_2d();
        let sss_strength = (dispatch.lod_budget.sss_taps as f32 / 6.0).clamp(0.0, 1.0);
        let frame_h_uniforms = PersonaSkinFrameUniforms {
            view_proj,
            model: bevy_math::Mat4::IDENTITY.to_cols_array_2d(),
            camera_pos_time: [cam.position.x, cam.position.y, cam.position.z, 0.0],
            light_dir_intensity: [0.4, 0.8, 0.45, 1.35],
            light_color_sss_scale: [1.0, 0.98, 0.95, sss_strength],
            inv_viewport_blur_dir: [1.0 / width as f32, 1.0 / height as f32, 1.0, 0.0],
        };
        let frame_v_uniforms = PersonaSkinFrameUniforms {
            inv_viewport_blur_dir: [1.0 / width as f32, 1.0 / height as f32, 0.0, 1.0],
            ..frame_h_uniforms
        };
        let frame_h_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("persona_skin_frame_h_buf"),
            contents: bytemuck::bytes_of(&frame_h_uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let frame_v_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("persona_skin_frame_v_buf"),
            contents: bytemuck::bytes_of(&frame_v_uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let skin_u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("persona_skin_wgsl_uniforms_buf"),
            contents: bytemuck::bytes_of(&dispatch.uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let default_optics = [0x8080_8080_u32];
        let skin_optics_slice = if dispatch.packed_skin_optics.is_empty() {
            &default_optics[..]
        } else {
            &dispatch.packed_skin_optics[..]
        };
        let skin_optics_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("persona_skin_optics_buf"),
            contents: bytemuck::cast_slice(skin_optics_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let (_skin_irradiance_tex, skin_irradiance_view) = create_offscreen_tex(
            device,
            "persona_skin_irradiance_tex",
            width,
            height,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let (_skin_specular_tex, skin_specular_view) = create_offscreen_tex(
            device,
            "persona_skin_specular_tex",
            width,
            height,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let (_skin_sss_horiz_tex, skin_sss_horiz_view) = create_offscreen_tex(
            device,
            "persona_skin_sss_horiz_tex",
            width,
            height,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let (_depth_optics_tex, depth_optics_view) = create_offscreen_tex(
            device,
            "persona_skin_depth_optics_tex",
            width,
            height,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let (_depth_tex, depth_view) = create_offscreen_tex(
            device,
            "persona_depth_tex",
            width,
            height,
            wgpu::TextureFormat::Depth32Float,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        );
        let (final_rgba8_tex, final_rgba8_view) = create_offscreen_tex(
            device,
            "persona_final_rgba8_tex",
            width,
            height,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        );

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("persona_sss_linear_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let make_skin_g0_bg = |label: &str, fbuf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &skin_g0_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: fbuf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: skin_u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: skin_optics_buf.as_entire_binding(),
                    },
                ],
            })
        };
        let skin_g0_h_bg = make_skin_g0_bg("persona_skin_g0_h_bg", &frame_h_buf);
        let skin_g0_v_bg = make_skin_g0_bg("persona_skin_g0_v_bg", &frame_v_buf);

        let make_sss_g1_bg = |label: &str, irr_view: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &skin_g1_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(irr_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&depth_optics_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&linear_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&skin_specular_view),
                    },
                ],
            })
        };
        let sss_g1_h_bg = make_sss_g1_bg("persona_sss_g1_h_bg", &skin_irradiance_view);
        let sss_g1_v_bg = make_sss_g1_bg("persona_sss_g1_v_bg", &skin_sss_horiz_view);

        // Stage hair card uniforms, storage buffer, and optional baked strand texture atlas.
        let (hair_cards_gpu, active_hair_cards) = build_persona_hair_cards(dispatch);
        let hair_atlas_input = dispatch
            .hair_texture_atlas
            .as_ref()
            .map(|(data, w, h)| (data.as_slice(), *w, *h));
        let (has_hair_atlas, hair_atlas_w, hair_atlas_h) = match hair_atlas_input {
            Some((_, w, h)) => (1.0_f32, w.max(1) as f32, h.max(1) as f32),
            None => (0.0_f32, 1.0_f32, 1.0_f32),
        };
        let (_hair_atlas_tex, hair_atlas_view) = upload_rgba8_texture_or_fallback(
            device,
            queue,
            "persona_hair_atlas_tex",
            hair_atlas_input,
            [255, 128, 128, 128],
            wgpu::TextureFormat::Rgba8Unorm,
            false,
        )?;
        let hair_uniforms = PersonaHairUniforms {
            view_proj,
            camera_pos_alpha_cutoff: [cam.position.x, cam.position.y, cam.position.z, 0.05],
            light_dir_intensity: [0.4, 0.8, 0.45, 1.35],
            atlas_flags: [has_hair_atlas, 1.0 / hair_atlas_w, 1.0 / hair_atlas_h, 0.0],
            head_sphere_ao: [
                PERSONA_HEAD_CENTER[0],
                PERSONA_HEAD_CENTER[1],
                PERSONA_HEAD_CENTER[2],
                PERSONA_HEAD_RADII[0].max(PERSONA_HEAD_RADII[2]),
            ],
            ..Default::default()
        };

        let hair_u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("persona_hair_uniforms_buf"),
            contents: bytemuck::bytes_of(&hair_uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let hair_quads_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("persona_hair_quads_buf"),
            contents: bytemuck::cast_slice(&hair_cards_gpu),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let hair_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("persona_hair_bg"),
            layout: &hair_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: hair_u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: hair_quads_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&hair_atlas_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&linear_sampler),
                },
            ],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("persona_offscreen_encoder"),
        });

        // Pass 1: Compute neural morph + mesh deformation
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("persona_deform_compute_pass"),
                timestamp_writes: None,
            });
            cpass.set_bind_group(0, &deform_bg, &[]);
            cpass.set_pipeline(&neural_morph_pipe);
            cpass.dispatch_workgroups(
                PersonaGpuFrameDispatch::deform_workgroups(
                    deform_uniforms.neural_output_dim.max(1),
                ),
                1,
                1,
            );
            cpass.set_pipeline(&deform_pipe);
            cpass.dispatch_workgroups(
                PersonaGpuFrameDispatch::deform_workgroups(mesh_vertex_count),
                1,
                1,
            );
        }

        let clear_bg = wgpu::Color {
            r: 0.05,
            g: 0.06,
            b: 0.09,
            a: 1.0,
        };

        let clear_zero = wgpu::Color {
            r: 0.0,
            g: 0.0,
            b: 0.0,
            a: 0.0,
        };

        // Pass 2a: Skin diffuse/specular/depth_optics MRT pass consuming deformed vertices + packed 2B/vertex optics
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("persona_skin_render_pass"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &skin_irradiance_view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(clear_bg),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &skin_specular_view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(clear_zero),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &depth_optics_view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(clear_zero),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&skin_pipe);
            rpass.set_bind_group(0, &skin_g0_h_bg, &[]);
            rpass.set_vertex_buffer(0, vertices_out_buf.slice(..));
            rpass.set_vertex_buffer(1, uv_buf.slice(..));
            rpass.set_index_buffer(index_buf.slice(..), wgpu::IndexFormat::Uint32);
            rpass.draw_indexed(0..mesh.indices.len() as u32, 0, 0..1);
        }

        // Pass 2b: Horizontal Separable SSS diffusion pass
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("persona_sss_horiz_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &skin_sss_horiz_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_bg),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&sss_horiz_pipe);
            rpass.set_bind_group(0, &skin_g0_h_bg, &[]);
            rpass.set_bind_group(1, &sss_g1_h_bg, &[]);
            rpass.draw(0..3, 0..1);
        }

        // Pass 2c: Vertical Separable SSS diffusion pass -> Rgba8Unorm target
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("persona_sss_vert_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &final_rgba8_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_bg),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&sss_vert_pipe);
            rpass.set_bind_group(0, &skin_g0_v_bg, &[]);
            rpass.set_bind_group(1, &sss_g1_v_bg, &[]);
            rpass.draw(0..3, 0..1);
        }

        // Pass 3: Hair cards Kajiya-Kay dual-lobe sheen pass
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("persona_hair_card_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &final_rgba8_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&hair_pipe);
            rpass.set_bind_group(0, &hair_bg, &[]);
            if active_hair_cards > 0 {
                rpass.draw(0..(active_hair_cards * 6), 0..1);
            }
        }

        // Copy offscreen Rgba8Unorm texture into 256-byte row-aligned staging buffer
        let unpadded_bytes_per_row = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = (unpadded_bytes_per_row + align - 1) & !(align - 1);
        let staging_size = u64::from(padded_bytes_per_row) * u64::from(height);
        let staging_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("persona_offscreen_staging_buffer"),
            size: staging_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &final_rgba8_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging_buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );

        queue.submit(Some(encoder.finish()));

        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(format!("persona wgpu validation error: {err}"));
        }

        let buffer_slice = staging_buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        buffer_slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });

        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .map_err(|e| format!("persona wgpu poll failed: {e}"))?;

        rx.recv()
            .map_err(|_| "persona readback channel closed".to_string())?
            .map_err(|e| format!("persona buffer map failed: {e}"))?;

        let mapped = buffer_slice
            .get_mapped_range()
            .map_err(|e| format!("persona mapped range failed: {e}"))?;
        let mut tightly_packed_rgba = Vec::with_capacity(byte_len);
        for row in 0..height {
            let start = (row * padded_bytes_per_row) as usize;
            let end = start + unpadded_bytes_per_row as usize;
            tightly_packed_rgba.extend_from_slice(&mapped[start..end]);
        }

        drop(mapped);
        staging_buffer.unmap();

        Ok(tightly_packed_rgba)
    }

    /// Renders a real 3D human head mesh offscreen with studio 3-point lighting,
    /// tangent-space normal mapping, albedo modulation, 2-pass Separable SSS,
    /// optional [`PERSONA_HAIR_CARD_WGSL`] quads (when `dispatch.hair_cards` is non-empty),
    /// and ACES filmic tone mapping with sRGB encoding.
    ///
    /// Delegates directly to [`Self::render_persona_character_offscreen_rgba`] with a single
    /// opaque submesh.
    pub fn render_persona_mesh_offscreen_rgba(
        &self,
        dispatch: &PersonaGpuFrameDispatch,
        mesh: &PersonaMeshInput<'_>,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, String> {
        self.render_persona_mesh_with_camera_and_lighting_rgba(
            dispatch, mesh, width, height, None, None,
        )
    }

    /// Renders a single opaque Persona mesh with optional camera framing and
    /// directional studio lighting overrides.
    pub fn render_persona_mesh_with_camera_and_lighting_rgba(
        &self,
        dispatch: &PersonaGpuFrameDispatch,
        mesh: &PersonaMeshInput<'_>,
        width: u32,
        height: u32,
        camera: Option<&PersonaCameraOverride>,
        lighting: Option<&PersonaStudioLightingOverride>,
    ) -> Result<Vec<u8>, String> {
        let submeshes = [PersonaCharacterSubmesh {
            mesh: *mesh,
            base_color_tint: [1.0, 1.0, 1.0, 1.0],
            alpha_cutoff: 0.0,
            is_hair_or_eyelash: false,
            is_eye: false,
        }];
        let entry = PersonaLineupEntry {
            dispatch,
            submeshes: &submeshes,
        };
        let (yaw_deg, pitch_deg, target_y_bias, fov_y_deg, zoom) = match camera {
            Some(cam) => (
                cam.yaw_deg,
                cam.pitch_deg,
                cam.target_y_bias,
                cam.fov_y_deg,
                cam.zoom,
            ),
            None => (18.0, 4.0, 0.03, 35.0, 1.0),
        };
        self.render_persona_scene_offscreen_rgba(
            &[entry],
            None,
            yaw_deg,
            pitch_deg,
            1.10,
            1.08,
            target_y_bias,
            fov_y_deg,
            zoom,
            width,
            height,
            &[],
            &[],
            false,
            lighting,
        )
    }

    /// Renders a multi-submesh full-body or portrait character offscreen:
    /// 1. Computes a unified bounding box across all `submeshes` + active hair cards, frames a
    ///    3/4 portrait camera (`fov = 35°`), and fits a square orthographic `light_view_proj`
    ///    along `key_dir`.
    /// 2. **Pass 0 (`2048×2048` `Depth32Float`):** renders opaque submeshes, alpha-cutout
    ///    brows/lashes/hair submeshes, and R2-dithered `dispatch.hair_cards` into `t_shadow_map`.
    /// 3. **Pass 1:** draws all non-hair submeshes (`!is_hair_or_eyelash`, including `is_eye` for
    ///    depth & SSS-edge priming) into `Rgba16Float` + `Depth32Float` using `PERSONA_MESH_SSS_WGSL`
    ///    with `t_srmf` (`SRMF`) modulation and 16-tap rotated Poisson PCF key-light shadows.
    /// 4. **Pass 2a/2b:** runs the 2-pass `fs_persona_sss_separable` diffusion blur (H → V).
    /// 5. **Pass 2c:** re-shades `is_eye` submeshes cleanly with the unblurred corneal-gloss eye
    ///    shader (`fs_persona_mesh_eye`), then composites alpha-tested Kajiya-Kay `is_hair_or_eyelash`
    ///    submeshes and linear-HDR Marschner `dispatch.hair_cards` against `Depth32Float`.
    /// 6. **Pass 3:** applies ACES filmic tone mapping + sRGB encoding into `Rgba8Unorm` bytes.
    pub fn render_persona_character_offscreen_rgba(
        &self,
        dispatch: &PersonaGpuFrameDispatch,
        submeshes: &[PersonaCharacterSubmesh<'_>],
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, String> {
        let entry = PersonaLineupEntry {
            dispatch,
            submeshes,
        };
        self.render_persona_scene_offscreen_rgba(
            &[entry],
            None,
            18.0,
            4.0,
            1.10,
            1.08,
            0.03,
            35.0,
            1.0,
            width,
            height,
            &[],
            &[],
            false,
            None,
        )
    }

    /// Renders an imported character from a chosen yaw and pitch in degrees.
    /// Eye surfaces keep their authored iris texture and UVs during gaze.
    /// Optional framing bounds zoom the camera without hiding geometry or shadows.
    /// Vertex colors are linear RGBA, indexed by submesh, with empty slices
    /// for submeshes that use only material and texture color.
    pub fn render_persona_character_view_rgba(
        &self,
        dispatch: &PersonaGpuFrameDispatch,
        submeshes: &[PersonaCharacterSubmesh<'_>],
        [width, height]: [u32; 2],
        [yaw, pitch]: [f32; 2],
        bounds: Option<(bevy_math::Vec3, bevy_math::Vec3)>,
        vertex_colors: &[&[[f32; 4]]],
    ) -> Result<Vec<u8>, String> {
        let entry = PersonaLineupEntry {
            dispatch,
            submeshes,
        };
        self.render_persona_scene_offscreen_rgba(
            &[entry],
            bounds,
            yaw,
            pitch,
            1.10,
            1.08,
            0.03,
            35.0,
            1.0,
            width,
            height,
            vertex_colors,
            &[],
            true,
            None,
        )
    }

    /// Render embedded source materials with per-vertex tangent frames and
    /// depth-tested, back-to-front alpha-over for imported card triangles.
    #[allow(clippy::too_many_arguments)]
    pub fn render_persona_imported_view_rgba(
        &self,
        dispatch: &PersonaGpuFrameDispatch,
        submeshes: &[PersonaCharacterSubmesh<'_>],
        [width, height]: [u32; 2],
        [yaw, pitch]: [f32; 2],
        bounds: Option<(bevy_math::Vec3, bevy_math::Vec3)>,
        vertex_colors: &[&[[f32; 4]]],
        surfaces: &[PersonaImportedSurface<'_>],
    ) -> Result<Vec<u8>, String> {
        if surfaces.len() != submeshes.len() {
            return Err("Persona source material and submesh counts differ".into());
        }
        let entry = PersonaLineupEntry {
            dispatch,
            submeshes,
        };
        self.render_persona_scene_offscreen_rgba(
            &[entry],
            bounds,
            yaw,
            pitch,
            1.10,
            1.08,
            0.03,
            35.0,
            1.0,
            width,
            height,
            vertex_colors,
            surfaces,
            true,
            None,
        )
    }

    /// Uses a fixed head-scale frame for comparing expressions and identities.
    /// Input positions use meters with the top of the head near Y=1.73.
    pub fn render_persona_comparison_rgba(
        &self,
        dispatch: &PersonaGpuFrameDispatch,
        submeshes: &[PersonaCharacterSubmesh<'_>],
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, String> {
        self.render_persona_comparison_with_camera_and_lighting_rgba(
            dispatch, submeshes, width, height, None, None,
        )
    }

    /// Additive diagnostic entry point: same fixed comparison camera/bounds as
    /// [`Self::render_persona_comparison_rgba`], but with an explicit directional
    /// key/fill/rim + ambient scale/exposure/background override. Normal render
    /// calls never pass an override and keep their camera-anchored studio rig.
    pub fn render_persona_comparison_with_lighting_rgba(
        &self,
        dispatch: &PersonaGpuFrameDispatch,
        submeshes: &[PersonaCharacterSubmesh<'_>],
        width: u32,
        height: u32,
        lighting_override: &PersonaStudioLightingOverride,
    ) -> Result<Vec<u8>, String> {
        self.render_persona_comparison_with_camera_and_lighting_rgba(
            dispatch,
            submeshes,
            width,
            height,
            None,
            Some(lighting_override),
        )
    }

    /// Renders the fixed head-scale comparison bounds with optional camera
    /// framing (focal length/FOV, orbit angles, zoom, target bias) and studio
    /// lighting overrides.
    pub fn render_persona_comparison_with_camera_and_lighting_rgba(
        &self,
        dispatch: &PersonaGpuFrameDispatch,
        submeshes: &[PersonaCharacterSubmesh<'_>],
        width: u32,
        height: u32,
        camera: Option<&PersonaCameraOverride>,
        lighting: Option<&PersonaStudioLightingOverride>,
    ) -> Result<Vec<u8>, String> {
        use bevy_math::Vec3;
        let bounds = (
            Vec3::new(-0.125, 1.431, -0.072),
            Vec3::new(0.125, 1.764, 0.153),
        );
        let entry = PersonaLineupEntry {
            dispatch,
            submeshes,
        };
        let (yaw_deg, pitch_deg, target_y_bias, fov_y_deg, zoom) = match camera {
            Some(cam) => (
                cam.yaw_deg,
                cam.pitch_deg,
                cam.target_y_bias,
                cam.fov_y_deg,
                cam.zoom,
            ),
            None => (2.0, 0.5, 0.0, 35.0, 1.0),
        };
        self.render_persona_scene_offscreen_rgba(
            &[entry],
            Some(bounds),
            yaw_deg,
            pitch_deg,
            1.02,
            1.00,
            target_y_bias,
            fov_y_deg,
            zoom,
            width,
            height,
            &[],
            &[],
            false,
            lighting,
        )
    }

    /// Renders multiple independent characters (and optional floor props) side-by-side in a
    /// shared perspective scene, preserving each entry's own skin melanin/SSS uniforms,
    /// packed skin-optics buffer, brows/lashes submeshes, and Marschner hair-card appearance
    /// against one shared `Depth32Float` buffer and ACES filmic tone map pass.
    pub fn render_persona_lineup_offscreen_rgba(
        &self,
        entries: &[PersonaLineupEntry<'_>],
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, String> {
        self.render_persona_scene_offscreen_rgba(
            entries,
            None,
            7.0,
            2.0,
            1.09,
            1.05,
            0.01,
            35.0,
            1.0,
            width,
            height,
            &[],
            &[],
            false,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn render_persona_scene_offscreen_rgba(
        &self,
        entries: &[PersonaLineupEntry<'_>],
        bounds: Option<(bevy_math::Vec3, bevy_math::Vec3)>,
        yaw_deg: f32,
        pitch_deg: f32,
        fit_pad_y: f32,
        fit_pad_x: f32,
        target_y_bias: f32,
        fov_y_deg: f32,
        zoom: f32,
        width: u32,
        height: u32,
        vertex_colors: &[&[[f32; 4]]],
        surfaces: &[PersonaImportedSurface<'_>],
        preserve_eye_uvs: bool,
        lighting_override: Option<&PersonaStudioLightingOverride>,
    ) -> Result<Vec<u8>, String> {
        if width == 0 || height == 0 {
            return Err(format!(
                "invalid persona mesh offscreen dimensions: {width}x{height}"
            ));
        }
        if entries.is_empty() {
            return Err("persona scene has zero entries".to_string());
        }
        for entry in entries {
            if entry.submeshes.is_empty() {
                return Err("persona character has zero submeshes".to_string());
            }
            for sub in entry.submeshes {
                validate_persona_mesh_input(&sub.mesh)?;
            }
        }
        if !vertex_colors.is_empty()
            && (entries.len() != 1
                || vertex_colors.len() != entries[0].submeshes.len()
                || vertex_colors
                    .iter()
                    .zip(entries[0].submeshes)
                    .any(|(colors, sub)| {
                        !colors.is_empty()
                            && (colors.len() != sub.mesh.positions.len()
                                || colors.iter().flatten().any(|value| !value.is_finite()))
                    }))
        {
            return Err("Invalid Persona vertex colors".into());
        }
        let byte_len = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| {
                format!("persona mesh offscreen buffer overflow for {width}x{height}")
            })?;

        let (Some(device), Some(queue)) = (self.device(), self.queue()) else {
            let bytes = render_persona_character_software_fallback(
                entries[0].dispatch,
                entries[0].submeshes,
                bounds,
                yaw_deg,
                pitch_deg,
                fit_pad_y,
                fit_pad_x,
                target_y_bias,
                fov_y_deg,
                zoom,
                width,
                height,
                lighting_override,
            )?;
            debug_assert_eq!(bytes.len(), byte_len);
            return Ok(bytes);
        };

        use std::collections::HashMap;
        use wgpu::util::DeviceExt;

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);

        let mesh_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("persona_mesh_sss_shader"),
            source: wgpu::ShaderSource::Wgsl(PERSONA_MESH_SSS_WGSL.into()),
        });
        let sss_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("persona_skin_sss_separable_shader"),
            source: wgpu::ShaderSource::Wgsl(PERSONA_SKIN_SSS_WGSL.into()),
        });

        let mesh_g0_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("persona_mesh_g0_bgl"),
            entries: &[
                bgl_buffer_entry(
                    0,
                    wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    wgpu::BufferBindingType::Uniform,
                ),
                bgl_buffer_entry(
                    1,
                    wgpu::ShaderStages::FRAGMENT,
                    wgpu::BufferBindingType::Uniform,
                ),
                bgl_buffer_entry(
                    2,
                    wgpu::ShaderStages::VERTEX,
                    wgpu::BufferBindingType::Storage { read_only: true },
                ),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 10,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let shadow_g1_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("persona_mesh_shadow_g1_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });
        let tonemap_g2_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("persona_mesh_tonemap_g2_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let shadow_pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("persona_mesh_shadow_pipe_layout"),
            bind_group_layouts: &[Some(&mesh_g0_bgl)],
            immediate_size: 0,
        });
        let mesh_pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("persona_mesh_pipe_layout"),
            bind_group_layouts: &[Some(&mesh_g0_bgl), Some(&shadow_g1_bgl)],
            immediate_size: 0,
        });
        let tonemap_pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("persona_mesh_tonemap_layout"),
            bind_group_layouts: &[Some(&mesh_g0_bgl), None, Some(&tonemap_g2_bgl)],
            immediate_size: 0,
        });

        let mesh_attrs = wgpu::vertex_attr_array![
            0 => Float32x3,
            1 => Float32x3,
            2 => Float32x2
        ];
        let color_attrs = wgpu::vertex_attr_array![3 => Float32x4];
        let tangent_attrs = wgpu::vertex_attr_array![4 => Float32x4];
        let mesh_layouts = [
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<PersonaMeshVertexGpu>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &mesh_attrs,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: 16,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &color_attrs,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: 16,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &tangent_attrs,
            }),
        ];
        let shadow_depth_bias = wgpu::DepthBiasState {
            constant: 2,
            slope_scale: 1.75,
            clamp: 0.0,
        };
        let shadow_opaque_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("persona_mesh_shadow_opaque_pipeline"),
            layout: Some(&shadow_pipe_layout),
            vertex: wgpu::VertexState {
                module: &mesh_sm,
                entry_point: Some("vs_persona_mesh_shadow_opaque"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &mesh_layouts,
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: shadow_depth_bias,
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let shadow_cutout_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("persona_mesh_shadow_cutout_pipeline"),
            layout: Some(&shadow_pipe_layout),
            vertex: wgpu::VertexState {
                module: &mesh_sm,
                entry_point: Some("vs_persona_mesh_shadow"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &mesh_layouts,
            },
            fragment: Some(wgpu::FragmentState {
                module: &mesh_sm,
                entry_point: Some("fs_persona_mesh_shadow_cutout"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: shadow_depth_bias,
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let make_submesh_pipe_targets = |label: &str, fs_entry: &str, blend: bool, mrt: bool| {
            let single_target = [Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba16Float,
                blend: blend.then_some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })];
            let mrt_targets = [
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
            ];
            let targets: &[Option<wgpu::ColorTargetState>] = if mrt {
                &mrt_targets
            } else {
                &single_target
            };
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&mesh_pipe_layout),
                vertex: wgpu::VertexState {
                    module: &mesh_sm,
                    entry_point: Some("vs_persona_mesh"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &mesh_layouts,
                },
                fragment: Some(wgpu::FragmentState {
                    module: &mesh_sm,
                    entry_point: Some(fs_entry),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets,
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(!blend),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let make_submesh_pipe = |label: &str, fs_entry: &str, blend: bool| {
            make_submesh_pipe_targets(label, fs_entry, blend, false)
        };
        let mesh_pipe =
            make_submesh_pipe_targets("persona_mesh_skin_pipeline", "fs_persona_mesh", false, true);
        let hair_submesh_pipe = make_submesh_pipe(
            "persona_mesh_hair_submesh_pipeline",
            "fs_persona_mesh_hair",
            false,
        );

        let blend_pipes = surfaces.iter().any(|surface| surface.alpha_blend).then(|| {
            (
                make_submesh_pipe("persona_import_alpha_over", "fs_persona_mesh_alpha_blend", true),
                make_submesh_pipe(
                    "persona_import_hair_alpha_over",
                    "fs_persona_mesh_hair",
                    true,
                ),
            )
        });

        // Existing 2-pass Separable SSS pipelines (operating in linear HDR Rgba16Float).
        let sss_g0_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("persona_mesh_sss_g0_bgl"),
            entries: &[
                bgl_buffer_entry(
                    0,
                    wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    wgpu::BufferBindingType::Uniform,
                ),
                bgl_buffer_entry(
                    1,
                    wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    wgpu::BufferBindingType::Uniform,
                ),
                bgl_buffer_entry(
                    2,
                    wgpu::ShaderStages::VERTEX,
                    wgpu::BufferBindingType::Storage { read_only: true },
                ),
            ],
        });
        let sss_g1_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("persona_mesh_sss_g1_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let sss_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("persona_mesh_sss_layout"),
            bind_group_layouts: &[Some(&sss_g0_bgl), Some(&sss_g1_bgl)],
            immediate_size: 0,
        });
        let sss_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("persona_mesh_sss_separable_pipeline"),
            layout: Some(&sss_layout),
            vertex: wgpu::VertexState {
                module: &sss_sm,
                entry_point: Some("vs_persona_sss_quad"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &sss_sm,
                entry_point: Some("fs_persona_sss_separable"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let tonemap_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("persona_mesh_tonemap_pipeline"),
            layout: Some(&tonemap_pipe_layout),
            vertex: wgpu::VertexState {
                module: &mesh_sm,
                entry_point: Some("vs_persona_mesh_quad"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &mesh_sm,
                entry_point: Some("fs_persona_mesh_tonemap"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let mesh_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("persona_mesh_repeat_sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let sss_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("persona_sss_clamp_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("persona_key_shadow_cmp_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        let (cam, base_key, base_fill, base_rim) = persona_camera_for_bounds(
            bounds.unwrap_or_else(|| compute_scene_bounds(entries)),
            width as f32 / height as f32,
            yaw_deg,
            pitch_deg,
            fit_pad_y,
            fit_pad_x,
            target_y_bias,
            fov_y_deg,
            zoom,
        );
        let resolved_light = resolve_persona_studio_lighting(
            bounds.is_some(),
            base_key,
            base_fill,
            base_rim,
            lighting_override,
        )?;
        let key_dir = resolved_light.key_dir;
        let fill_dir = resolved_light.fill_dir;
        let rim_dir = resolved_light.rim_dir;
        let mesh_key_intensity = resolved_light.key_intensity;
        let mesh_key_color = resolved_light.key_color;
        let mesh_fill_intensity = resolved_light.fill_intensity;
        let mesh_fill_color = resolved_light.fill_color;
        let mesh_rim_intensity = resolved_light.rim_intensity;
        let mesh_rim_color = resolved_light.rim_color;
        let mesh_exposure = resolved_light.exposure;
        let ambient_scale = resolved_light.ambient_scale;
        let black_background = resolved_light.black_background;
        let general_key_intensity = if lighting_override.is_some() {
            mesh_key_intensity
        } else {
            3.85
        };
        let general_key_color = if lighting_override.is_some() {
            mesh_key_color
        } else {
            [1.0, 0.94, 0.87]
        };
        let general_fill_intensity = if lighting_override.is_some() {
            mesh_fill_intensity
        } else {
            0.62
        };
        let general_fill_color = if lighting_override.is_some() {
            mesh_fill_color
        } else {
            [0.68, 0.82, 1.0]
        };
        let general_rim_intensity = if lighting_override.is_some() {
            mesh_rim_intensity
        } else {
            2.55
        };
        let general_rim_color = if lighting_override.is_some() {
            mesh_rim_color
        } else {
            [0.66, 0.84, 1.0]
        };
        let view_proj = cam.view_projection_matrix().to_cols_array_2d();
        let (light_view_proj_mat, shadow_params) =
            compute_key_light_shadow_ortho(entries, key_dir, PERSONA_SHADOW_MAP_SIZE);
        let light_view_proj = light_view_proj_mat.to_cols_array_2d();
        let (_shadow_tex, shadow_view) = create_offscreen_tex(
            device,
            "persona_mesh_key_shadow_map_tex",
            PERSONA_SHADOW_MAP_SIZE,
            PERSONA_SHADOW_MAP_SIZE,
            wgpu::TextureFormat::Depth32Float,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let sss_strength =
            (entries[0].dispatch.lod_budget.sss_taps as f32 / 6.0).clamp(0.0, 1.0) * 0.58;

        // Deduplicate uploaded textures across all entries & submeshes (e.g. shared 4K Eliza maps).
        type TexCacheKey = (Option<(usize, u32, u32)>, u8, bool);
        let mut tex_cache: HashMap<TexCacheKey, (wgpu::Texture, wgpu::TextureView)> =
            HashMap::new();

        struct PreparedSubmesh {
            vertex_buf: wgpu::Buffer,
            color_buf: wgpu::Buffer,
            tangent_buf: wgpu::Buffer,
            alpha_blend: bool,
            shadow_cutout: bool,
            sort_depth: f32,
            index_buf: wgpu::Buffer,
            index_count: u32,
            shadow_indices: Option<(wgpu::Buffer, u32)>,
            g0_bg: wgpu::BindGroup,
            eye_bg: Option<wgpu::BindGroup>,
            is_hair_or_eyelash: bool,
            is_eye: bool,
        }

        struct PreparedEntry {
            skin_u_buf: wgpu::Buffer,
            skin_optics_buf: wgpu::Buffer,
            submeshes: Vec<PreparedSubmesh>,
            active_hair_cards: u32,
            hair_shadow_bg: Option<wgpu::BindGroup>,
            hair_core_bg: Option<wgpu::BindGroup>,
            hair_fringe_bg: Option<wgpu::BindGroup>,
            hero_strand_pass: Option<PersonaHeroStrandPass>,
        }

        // Create corneal refraction eye pass once if any entry has non-hair eye submeshes.
        let any_eye_submeshes = entries.iter().any(|e| {
            e.submeshes
                .iter()
                .any(|s| s.is_eye && !s.is_hair_or_eyelash)
        });
        let eye_pass = if any_eye_submeshes && !preserve_eye_uvs {
            Some(PersonaEyeGpuPass::new(device, queue)?)
        } else {
            None
        };
        let imported_eye_pipe = (any_eye_submeshes && preserve_eye_uvs).then(|| {
            make_submesh_pipe(
                "persona_imported_eye_pipeline",
                "fs_persona_mesh_eye",
                false,
            )
        });

        // Create hair pipelines once if any entry has baked hair cards.
        let any_hair_cards = entries.iter().any(|e| {
            e.dispatch.lod_budget.max_hair_strands > 0 && !e.dispatch.hair_cards.is_empty()
        });
        let hair_pipelines = if any_hair_cards {
            let hair_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("persona_mesh_hair_card_shader"),
                source: wgpu::ShaderSource::Wgsl(PERSONA_HAIR_CARD_WGSL.into()),
            });
            let hair_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("persona_mesh_hair_bgl"),
                entries: &[
                    bgl_buffer_entry(
                        0,
                        wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                        wgpu::BufferBindingType::Uniform,
                    ),
                    bgl_buffer_entry(
                        1,
                        wgpu::ShaderStages::VERTEX,
                        wgpu::BufferBindingType::Storage { read_only: true },
                    ),
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });
            let hair_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("persona_mesh_hair_layout"),
                bind_group_layouts: &[Some(&hair_bgl)],
                immediate_size: 0,
            });
            let make_hair_pipe =
                |label: &str, blend: Option<wgpu::BlendState>, depth_write: bool| {
                    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                        label: Some(label),
                        layout: Some(&hair_layout),
                        vertex: wgpu::VertexState {
                            module: &hair_sm,
                            entry_point: Some("vs_persona_hair_card"),
                            compilation_options: wgpu::PipelineCompilationOptions::default(),
                            buffers: &[],
                        },
                        fragment: Some(wgpu::FragmentState {
                            module: &hair_sm,
                            entry_point: Some("fs_persona_hair_card"),
                            compilation_options: wgpu::PipelineCompilationOptions::default(),
                            targets: &[Some(wgpu::ColorTargetState {
                                format: wgpu::TextureFormat::Rgba16Float,
                                blend,
                                write_mask: wgpu::ColorWrites::ALL,
                            })],
                        }),
                        primitive: wgpu::PrimitiveState {
                            topology: wgpu::PrimitiveTopology::TriangleList,
                            cull_mode: None,
                            ..Default::default()
                        },
                        depth_stencil: Some(wgpu::DepthStencilState {
                            format: wgpu::TextureFormat::Depth32Float,
                            depth_write_enabled: Some(depth_write),
                            depth_compare: Some(wgpu::CompareFunction::LessEqual),
                            stencil: wgpu::StencilState::default(),
                            bias: wgpu::DepthBiasState::default(),
                        }),
                        multisample: wgpu::MultisampleState::default(),
                        multiview_mask: None,
                        cache: None,
                    })
                };
            let hair_shadow_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("persona_mesh_hair_shadow_pipeline"),
                layout: Some(&hair_layout),
                vertex: wgpu::VertexState {
                    module: &hair_sm,
                    entry_point: Some("vs_persona_hair_card_shadow"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &hair_sm,
                    entry_point: Some("fs_persona_hair_card_shadow"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: wgpu::StencilState::default(),
                    bias: shadow_depth_bias,
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            });
            let hair_core_pipe = make_hair_pipe("persona_mesh_hair_core_pipeline", None, true);
            let hair_fringe_pipe = make_hair_pipe(
                "persona_mesh_hair_fringe_pipeline",
                Some(wgpu::BlendState::ALPHA_BLENDING),
                false,
            );
            Some((hair_bgl, hair_shadow_pipe, hair_core_pipe, hair_fringe_pipe))
        } else {
            None
        };

        let default_optics = [0x8888_8888_u32];
        let mut prepared_entries = Vec::with_capacity(entries.len());
        for (entry_idx, entry) in entries.iter().enumerate() {
            let dispatch = entry.dispatch;
            let skin_u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("persona_entry_{entry_idx}_skin_uniforms_buf")),
                contents: bytemuck::bytes_of(&dispatch.uniforms),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let skin_optics_slice = if dispatch.packed_skin_optics.is_empty() {
                &default_optics[..]
            } else {
                &dispatch.packed_skin_optics[..]
            };
            let skin_optics_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("persona_entry_{entry_idx}_skin_optics_buf")),
                contents: bytemuck::cast_slice(skin_optics_slice),
                usage: wgpu::BufferUsages::STORAGE,
            });

            let mut prepared_submeshes = Vec::with_capacity(entry.submeshes.len());
            let mut vertex_offset = 0_u32;
            for (idx, sub) in entry.submeshes.iter().enumerate() {
                let mesh = &sub.mesh;
                let source = surfaces.get(idx);
                let alpha_blend = source.is_some_and(|material| material.alpha_blend);
                let use_eye_pass = eye_pass.is_some() && sub.is_eye && !sub.is_hair_or_eyelash;
                let (model_mat, eye_bounds) = if use_eye_pass {
                    let mut bb_min = bevy_math::Vec3::splat(f32::INFINITY);
                    let mut bb_max = bevy_math::Vec3::splat(f32::NEG_INFINITY);
                    for &p in mesh.positions {
                        bb_min = bb_min.min(p);
                        bb_max = bb_max.max(p);
                    }
                    let eye_center = 0.5 * (bb_min + bb_max);
                    let max_dist = mesh
                        .positions
                        .iter()
                        .map(|&p| (p - eye_center).length())
                        .fold(0.0_f32, f32::max);
                    let eye_radius = if max_dist.is_finite() && max_dist > 1e-6 {
                        max_dist
                    } else {
                        1.0
                    };
                    (
                        PersonaEyeUniforms::model_matrix(
                            eye_center,
                            eye_radius,
                            bevy_math::Quat::IDENTITY,
                        ),
                        Some((eye_center, eye_radius)),
                    )
                } else {
                    (bevy_math::Mat4::IDENTITY.to_cols_array_2d(), None)
                };
                // For `is_eye` submeshes, store normalized eye-local positions so Pass 0, Pass 1,
                // and Pass 2c (`PersonaEyeGpuPass::vs_persona_eye_mesh`) execute identical
                // `model * pos` clip transforms (bit-exact `LessEqual` depth) while mapping
                // character-world vertices cleanly onto unit `p_unit` in `fs_persona_eye`.
                let vertices: Vec<PersonaMeshVertexGpu> = mesh
                    .positions
                    .iter()
                    .zip(mesh.normals.iter())
                    .zip(mesh.uvs.iter())
                    .map(|((&p, &n), &uv)| {
                        let nn = n.normalize_or(bevy_math::Vec3::Z);
                        let local_p = match eye_bounds {
                            Some((center, radius)) => (p - center) / radius,
                            None => p,
                        };
                        PersonaMeshVertexGpu {
                            position: local_p.to_array(),
                            normal: nn.to_array(),
                            uv: uv.to_array(),
                        }
                    })
                    .collect();
                let vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(&format!("persona_e{entry_idx}_sub_{idx}_vertex_buf")),
                    contents: bytemuck::cast_slice(&vertices),
                    usage: wgpu::BufferUsages::VERTEX,
                });
                let mut white = Vec::new();
                let colors = vertex_colors.get(idx).copied().unwrap_or_default();
                let colors = if colors.is_empty() {
                    white.resize(vertices.len(), [1.0_f32; 4]);
                    &white
                } else {
                    colors
                };
                let color_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("persona_mesh_vertex_colors"),
                    contents: bytemuck::cast_slice(colors),
                    usage: wgpu::BufferUsages::VERTEX,
                });
                let fallback_tangents;
                let tangents = match source {
                    Some(material) if material.tangents.len() == vertices.len() => {
                        material.tangents
                    }
                    _ => {
                        fallback_tangents = vec![[0.0_f32; 4]; vertices.len()];
                        &fallback_tangents[..]
                    }
                };
                let tangent_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("Persona mesh source tangents"),
                    contents: bytemuck::cast_slice(tangents),
                    usage: wgpu::BufferUsages::VERTEX,
                });
                let mut sorted = Vec::new();
                let mut sort_depth = 0.0;
                if alpha_blend {
                    let view = cam.view_matrix();
                    let toward = -bevy_math::Vec3::new(view.x_axis.z, view.y_axis.z, view.z_axis.z);
                    let mut triangles = mesh
                        .indices
                        .chunks_exact(3)
                        .filter_map(|tri| {
                            let [a, b, c] = [tri[0], tri[1], tri[2]];
                            let [p, q, r] = [a, b, c].map(|i| mesh.positions[i as usize]);
                            let depth = (p + q + r).dot(toward) / 3.0;
                            if source.is_some_and(|material| !material.double_sided)
                                && (q - p).cross(r - p).dot(cam.position - p) <= 0.0
                            {
                                return None;
                            }
                            Some((depth, [a, b, c]))
                        })
                        .collect::<Vec<_>>();
                    if !triangles.is_empty() {
                        sort_depth = triangles.iter().map(|(depth, _)| depth).sum::<f32>()
                            / triangles.len() as f32;
                    }
                    triangles.sort_by(|a, b| b.0.total_cmp(&a.0));
                    sorted.extend(triangles.into_iter().flat_map(|(_, triangle)| triangle));
                }
                let indices = if alpha_blend {
                    &sorted[..]
                } else {
                    mesh.indices
                };
                let draw_indices = if indices.is_empty() {
                    &[0_u32, 0, 0][..]
                } else {
                    indices
                };
                let index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(&format!("persona_e{entry_idx}_sub_{idx}_index_buf")),
                    contents: bytemuck::cast_slice(draw_indices),
                    usage: wgpu::BufferUsages::INDEX,
                });

                let shadow_indices =
                    (alpha_blend && indices.len() != mesh.indices.len()).then(|| {
                        (
                            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                                label: Some("Persona source shadow indices"),
                                contents: bytemuck::cast_slice(mesh.indices),
                                usage: wgpu::BufferUsages::INDEX,
                            }),
                            mesh.indices.len() as u32,
                        )
                    });

                // Preserve the authored alpha coverage along fine hair and lash edges.
                let mipmapped = !alpha_blend && !sub.is_hair_or_eyelash && sub.alpha_cutoff <= 0.0;
                let albedo_key = (
                    mesh.albedo_rgba
                        .map(|(data, w, h)| (data.as_ptr() as usize, w, h)),
                    0_u8,
                    mipmapped,
                );
                if !tex_cache.contains_key(&albedo_key) {
                    let uploaded = upload_rgba8_texture_or_fallback(
                        device,
                        queue,
                        &format!("persona_e{entry_idx}_sub_{idx}_albedo_tex"),
                        mesh.albedo_rgba,
                        [255, 255, 255, 255],
                        wgpu::TextureFormat::Rgba8UnormSrgb,
                        mipmapped,
                    )?;
                    tex_cache.insert(albedo_key, uploaded);
                }
                let normal_key = (
                    mesh.normal_rgba
                        .map(|(data, w, h)| (data.as_ptr() as usize, w, h)),
                    1_u8,
                    mipmapped,
                );
                if !tex_cache.contains_key(&normal_key) {
                    let uploaded = upload_rgba8_texture_or_fallback(
                        device,
                        queue,
                        &format!("persona_e{entry_idx}_sub_{idx}_normal_tex"),
                        mesh.normal_rgba,
                        [128, 128, 255, 255],
                        wgpu::TextureFormat::Rgba8Unorm,
                        mipmapped,
                    )?;
                    tex_cache.insert(normal_key, uploaded);
                }
                let srmf_key = (
                    mesh.srmf_rgba
                        .map(|(data, w, h)| (data.as_ptr() as usize, w, h)),
                    3_u8,
                    mipmapped,
                );
                if !tex_cache.contains_key(&srmf_key) {
                    let uploaded = upload_rgba8_texture_or_fallback(
                        device,
                        queue,
                        &format!("persona_e{entry_idx}_sub_{idx}_srmf_tex"),
                        mesh.srmf_rgba,
                        DEFAULT_SRMF_PIXEL,
                        wgpu::TextureFormat::Rgba8Unorm,
                        mipmapped,
                    )?;
                    tex_cache.insert(srmf_key, uploaded);
                }
                let anisotropy = source.and_then(|m| m.anisotropy_rgba);
                let anisotropy_key = (
                    anisotropy.map(|(data, w, h)| (data.as_ptr() as usize, w, h)),
                    4_u8,
                    false,
                );
                if !tex_cache.contains_key(&anisotropy_key) {
                    let uploaded = upload_rgba8_texture_or_fallback(
                        device,
                        queue,
                        "Persona source anisotropy",
                        anisotropy,
                        [255, 128, 255, 255],
                        wgpu::TextureFormat::Rgba8Unorm,
                        false,
                    )?;
                    tex_cache.insert(anisotropy_key, uploaded);
                }
                let authored_skin = mesh.authored_skin;
                let authored_metallic_key = (
                    authored_skin
                        .and_then(|channels| channels.metallic_rgba)
                        .map(|(data, w, h)| (data.as_ptr() as usize, w, h)),
                    5_u8,
                    false,
                );
                if !tex_cache.contains_key(&authored_metallic_key) {
                    let uploaded = upload_rgba8_texture_or_fallback(
                        device,
                        queue,
                        &format!("persona_e{entry_idx}_sub_{idx}_authored_metallic_tex"),
                        authored_skin.and_then(|channels| channels.metallic_rgba),
                        [0, 0, 0, 0],
                        wgpu::TextureFormat::Rgba8Unorm,
                        false,
                    )?;
                    tex_cache.insert(authored_metallic_key, uploaded);
                }
                let authored_fuzz_key = (
                    authored_skin
                        .and_then(|channels| channels.fuzz_rgba)
                        .map(|(data, w, h)| (data.as_ptr() as usize, w, h)),
                    6_u8,
                    false,
                );
                if !tex_cache.contains_key(&authored_fuzz_key) {
                    let uploaded = upload_rgba8_texture_or_fallback(
                        device,
                        queue,
                        &format!("persona_e{entry_idx}_sub_{idx}_authored_fuzz_tex"),
                        authored_skin.and_then(|channels| channels.fuzz_rgba),
                        [0, 0, 0, 0],
                        wgpu::TextureFormat::Rgba8Unorm,
                        false,
                    )?;
                    tex_cache.insert(authored_fuzz_key, uploaded);
                }
                let authored_mfp_key = (
                    authored_skin
                        .and_then(|channels| channels.mean_free_path_rgba)
                        .map(|(data, w, h)| (data.as_ptr() as usize, w, h)),
                    7_u8,
                    false,
                );
                if !tex_cache.contains_key(&authored_mfp_key) {
                    let uploaded = upload_rgba8_texture_or_fallback(
                        device,
                        queue,
                        &format!("persona_e{entry_idx}_sub_{idx}_authored_mfp_tex"),
                        authored_skin.and_then(|channels| channels.mean_free_path_rgba),
                        [255, 255, 255, 255],
                        wgpu::TextureFormat::Rgba8Unorm,
                        false,
                    )?;
                    tex_cache.insert(authored_mfp_key, uploaded);
                }
                let anisotropy_view = &tex_cache[&anisotropy_key].1;
                let albedo_view = &tex_cache[&albedo_key].1;
                let normal_view = &tex_cache[&normal_key].1;
                let srmf_view = &tex_cache[&srmf_key].1;
                let authored_metallic_view = &tex_cache[&authored_metallic_key].1;
                let authored_fuzz_view = &tex_cache[&authored_fuzz_key].1;
                let authored_mfp_view = &tex_cache[&authored_mfp_key].1;

                let mesh_frame = PersonaMeshFrameUniforms {
                    view_proj,
                    model: model_mat,
                    light_view_proj,
                    camera_pos_time: [cam.position.x, cam.position.y, cam.position.z, 0.0],
                    key_dir_intensity: [key_dir.x, key_dir.y, key_dir.z, mesh_key_intensity],
                    key_color_sss_scale: [
                        mesh_key_color[0],
                        mesh_key_color[1],
                        mesh_key_color[2],
                        sss_strength,
                    ],
                    fill_dir_intensity: [fill_dir.x, fill_dir.y, fill_dir.z, mesh_fill_intensity],
                    fill_color_exposure: [
                        mesh_fill_color[0],
                        mesh_fill_color[1],
                        mesh_fill_color[2],
                        mesh_exposure,
                    ],
                    rim_dir_intensity: [rim_dir.x, rim_dir.y, rim_dir.z, mesh_rim_intensity],
                    rim_color_pad: [
                        mesh_rim_color[0],
                        mesh_rim_color[1],
                        mesh_rim_color[2],
                        if mesh.albedo_rgba.is_some() { 1.0 } else { 0.0 },
                    ],
                    base_color_tint: sub.base_color_tint,
                    submesh_params: [
                        sub.alpha_cutoff.max(0.0),
                        if sub.is_hair_or_eyelash { 1.0 } else { 0.0 },
                        1.0,
                        if mesh.srmf_rgba.is_some() { 1.0 } else { 0.0 },
                    ],
                    shadow_params,
                    optics_meta: [
                        vertex_offset,
                        u32::from(sub.is_eye),
                        u32::from(sub.alpha_cutoff > 0.0),
                        0,
                    ],
                    source_surface: source.map_or([0.0, -1.0, 0.0, 0.0], |m| {
                        [
                            f32::from(alpha_blend),
                            m.roughness,
                            m.anisotropy[0],
                            m.anisotropy[1],
                        ]
                    }),
                    lighting_controls: [
                        ambient_scale,
                        0.0,
                        0.0,
                        if black_background { 1.0 } else { 0.0 },
                    ],
                    micro_normal_controls: [
                        if dispatch.micro_normal_variance {
                            1.0
                        } else {
                            0.0
                        },
                        1.0,
                        0.0,
                        0.0,
                    ],
                    authored_skin: [
                        if authored_skin.is_some_and(|channels| channels.metallic_rgba.is_some()) {
                            1.0
                        } else {
                            0.0
                        },
                        if authored_skin.is_some_and(|channels| channels.fuzz_rgba.is_some()) {
                            1.0
                        } else {
                            0.0
                        },
                        if authored_skin
                            .is_some_and(|channels| channels.mean_free_path_rgba.is_some())
                        {
                            1.0
                        } else {
                            0.0
                        },
                        0.0,
                    ],
                };
                vertex_offset = vertex_offset.saturating_add(mesh.positions.len() as u32);

                let mesh_frame_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(&format!("persona_e{entry_idx}_sub_{idx}_frame_buf")),
                    contents: bytemuck::bytes_of(&mesh_frame),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let g0_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(&format!("persona_e{entry_idx}_sub_{idx}_g0_bg")),
                    layout: &mesh_g0_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: mesh_frame_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: skin_u_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: skin_optics_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(albedo_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::TextureView(normal_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: wgpu::BindingResource::Sampler(&mesh_sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: wgpu::BindingResource::TextureView(srmf_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: wgpu::BindingResource::TextureView(anisotropy_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 8,
                            resource: wgpu::BindingResource::TextureView(authored_metallic_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 9,
                            resource: wgpu::BindingResource::TextureView(authored_fuzz_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 10,
                            resource: wgpu::BindingResource::TextureView(authored_mfp_view),
                        },
                    ],
                });
                let eye_bg = if let (Some(ep), Some((_eye_center, _eye_radius))) =
                    (&eye_pass, eye_bounds)
                {
                    let mut eye_uniforms = PersonaEyeUniforms {
                        view_proj,
                        model: model_mat,
                        camera_pos_time: [cam.position.x, cam.position.y, cam.position.z, 0.0],
                        light_dir_intensity: [
                            key_dir.x,
                            key_dir.y,
                            key_dir.z,
                            general_key_intensity,
                        ],
                        light_color_ambient: [
                            general_key_color[0],
                            general_key_color[1],
                            general_key_color[2],
                            0.14 * ambient_scale,
                        ],
                        shadow_view_proj: light_view_proj,
                        shadow_params,
                        ..PersonaEyeUniforms::default()
                    };
                    if let Some(iris) = dispatch.eye_iris_rgb {
                        eye_uniforms.iris_color_rgb = iris;
                        eye_uniforms.pupil_dilation = 0.22;
                        eye_uniforms.light_dir_intensity[3] = 1.45;
                        eye_uniforms.light_color_ambient = [1.0, 0.97, 0.94, 0.32];
                        eye_uniforms.limbus_darkening = 0.28;
                        eye_uniforms.sclera_tint_rgb = [0.71, 0.68, 0.63];
                        eye_uniforms.iris_fiber_contrast = 0.35;
                    }
                    if lighting_override.is_some() {
                        eye_uniforms.light_dir_intensity =
                            [key_dir.x, key_dir.y, key_dir.z, general_key_intensity];
                        eye_uniforms.light_color_ambient = [
                            general_key_color[0],
                            general_key_color[1],
                            general_key_color[2],
                            0.14 * ambient_scale,
                        ];
                    }
                    if let Some(look) = dispatch.eye_look {
                        eye_uniforms.pupil_dilation = look.pupil_dilation.clamp(0.0, 1.0);
                        eye_uniforms.limbus_darkening = look.limbus_darkening.clamp(0.0, 1.0);
                        eye_uniforms.sclera_tint_rgb = [
                            look.sclera_tint_rgb[0].clamp(0.0, 1.0),
                            look.sclera_tint_rgb[1].clamp(0.0, 1.0),
                            look.sclera_tint_rgb[2].clamp(0.0, 1.0),
                        ];
                        eye_uniforms.iris_fiber_contrast = look.iris_fiber_contrast.clamp(0.0, 1.0);
                        eye_uniforms.eyelid_shape = [
                            look.eyelid_aperture[0].max(0.02),
                            look.eyelid_aperture[1].min(-0.02),
                            look.eyelid_aperture[2].max(0.0),
                            look.eyelid_aperture[3].clamp(0.0, 1.0),
                        ];
                        eye_uniforms.iris_shape = [
                            look.iris_rim_darkening.clamp(0.0, 1.0),
                            look.iris_collarette.clamp(0.0, 2.0),
                            look.cornea_specular_gain.clamp(0.0, 4.0),
                            look.socket_ao.clamp(0.0, 1.0),
                        ];
                        eye_uniforms.shadow_strength =
                            [look.shadow_occlusion.clamp(0.0, 1.0), 0.0, 0.0, 0.0];
                        eye_uniforms.iris_detail_controls = [
                            look.iris_detail.clamp(0.0, 1.0),
                            0.0,
                            0.0,
                            look.eye_normal_strength.clamp(0.0, 1.0),
                        ];
                        if let Some(iris) = look.iris_authored {
                            eye_uniforms.iris_authored_primary = [
                                iris.primary_color_uv[0],
                                iris.primary_color_uv[1],
                                iris.secondary_color_uv[0],
                                iris.secondary_color_uv[1],
                            ];
                            eye_uniforms.iris_authored_blend = [
                                iris.color_blend,
                                iris.color_blend_softness,
                                iris.rotation,
                                iris.shadow_details,
                            ];
                            eye_uniforms.iris_authored_shape = [
                                iris.limbal_ring_size,
                                iris.limbal_ring_softness,
                                iris.global_saturation,
                                if iris.radial_blend { 1.0 } else { 0.0 },
                            ];
                            eye_uniforms.iris_authored_ring_color = iris.limbal_ring_color;
                            eye_uniforms.iris_authored_global_tint = iris.global_tint;
                            eye_uniforms.iris_detail_controls[1] = 1.0;
                            eye_uniforms.iris_detail_controls[2] = iris.pattern_id as f32;
                        }
                    }
                    let eye_u_buf = ep.create_uniform_buffer(device, &eye_uniforms);
                    let eye_albedo_opt = if mesh.albedo_rgba.is_some() {
                        Some(albedo_view)
                    } else {
                        None
                    };
                    Some(ep.create_bind_group_with_shadow(
                        device,
                        &eye_u_buf,
                        eye_albedo_opt,
                        &shadow_view,
                        &shadow_sampler,
                        if mesh.normal_rgba.is_some() {
                            Some(normal_view)
                        } else {
                            None
                        },
                    ))
                } else {
                    None
                };
                prepared_submeshes.push(PreparedSubmesh {
                    vertex_buf,
                    color_buf,
                    tangent_buf,
                    alpha_blend,
                    shadow_cutout: alpha_blend
                        || sub.alpha_cutoff > 0.0
                        || (source.is_none() && sub.is_hair_or_eyelash),
                    sort_depth,
                    index_buf,
                    index_count: indices.len() as u32,
                    shadow_indices,
                    g0_bg,
                    eye_bg,
                    is_hair_or_eyelash: sub.is_hair_or_eyelash,
                    is_eye: sub.is_eye,
                });
            }

            let active_hair_cards = if dispatch.lod_budget.max_hair_strands > 0 {
                dispatch
                    .hair_cards
                    .len()
                    .min(dispatch.lod_budget.max_hair_strands as usize) as u32
            } else {
                0
            };
            let (hair_shadow_bg, hair_core_bg, hair_fringe_bg) =
                if let (true, Some((hair_bgl, _, _, _))) = (active_hair_cards > 0, &hair_pipelines)
                {
                    let atlas_cols = dispatch.hair_atlas_dims[0].max(1) as f32;
                    let atlas_rows = dispatch.hair_atlas_dims[1].max(1) as f32;
                    let hb = dispatch.hair_sheen.base_color;
                    let hm = if dispatch.hair_sheen.melanin.is_finite() {
                        dispatch.hair_sheen.melanin.clamp(0.0, 1.0)
                    } else {
                        0.83
                    };
                    let hr = if dispatch.hair_redness.is_finite() {
                        dispatch.hair_redness.clamp(0.0, 1.0)
                    } else {
                        DEFAULT_CHARACTER_HAIR_REDNESS
                    };
                    let hair_atlas_key = (
                        dispatch
                            .hair_texture_atlas
                            .as_ref()
                            .map(|(data, w, h)| (data.as_ptr() as usize, *w, *h)),
                        2_u8,
                        false,
                    );
                    if let std::collections::hash_map::Entry::Vacant(slot) =
                        tex_cache.entry(hair_atlas_key)
                    {
                        let atlas_input = dispatch
                            .hair_texture_atlas
                            .as_ref()
                            .map(|(data, w, h)| (data.as_slice(), *w, *h));
                        let uploaded = upload_rgba8_texture_or_fallback(
                            device,
                            queue,
                            &format!("persona_e{entry_idx}_hair_atlas_tex"),
                            atlas_input,
                            [255, 128, 128, 128],
                            wgpu::TextureFormat::Rgba8Unorm,
                            false,
                        )?;
                        slot.insert(uploaded);
                    }
                    let hair_atlas_view = &tex_cache[&hair_atlas_key].1;
                    let (has_hair_atlas, hair_tex_w, hair_tex_h) =
                        match &dispatch.hair_texture_atlas {
                            Some((_, w, h)) => (1.0_f32, (*w).max(1) as f32, (*h).max(1) as f32),
                            None => (0.0_f32, 1.0_f32, 1.0_f32),
                        };
                    let head_sphere_ao = compute_hair_crown_sphere(
                        &dispatch.hair_cards[..active_hair_cards as usize],
                    );

                    let hair_core_uniforms = PersonaHairUniforms {
                        view_proj,
                        model: bevy_math::Mat4::IDENTITY.to_cols_array_2d(),
                        camera_pos_alpha_cutoff: [
                            cam.position.x,
                            cam.position.y,
                            cam.position.z,
                            0.48,
                        ],
                        light_dir_intensity: [
                            key_dir.x,
                            key_dir.y,
                            key_dir.z,
                            general_key_intensity,
                        ],
                        light_color_pad: [
                            general_key_color[0],
                            general_key_color[1],
                            general_key_color[2],
                            0.16,
                        ],
                        base_color_melanin: [
                            hb.x.clamp(0.0, 1.0),
                            hb.y.clamp(0.0, 1.0),
                            hb.z.clamp(0.0, 1.0),
                            hm,
                        ],
                        optics_params: [
                            dispatch.hair_sheen.roughness_longitudinal,
                            dispatch.hair_sheen.roughness_azimuthal,
                            dispatch.hair_sheen.shift_angle_rad,
                            dispatch.hair_sheen.dual_lobe_gain,
                        ],
                        fill_dir_intensity: [
                            fill_dir.x,
                            fill_dir.y,
                            fill_dir.z,
                            general_fill_intensity,
                        ],
                        fill_color_redness: [
                            general_fill_color[0],
                            general_fill_color[1],
                            general_fill_color[2],
                            hr,
                        ],
                        rim_dir_intensity: [rim_dir.x, rim_dir.y, rim_dir.z, general_rim_intensity],
                        rim_color_backlit: [
                            general_rim_color[0],
                            general_rim_color[1],
                            general_rim_color[2],
                            1.05,
                        ],
                        atlas_dims: [atlas_cols, atlas_rows, 1.0, 0.72],
                        atlas_flags: [has_hair_atlas, 1.0 / hair_tex_w, 1.0 / hair_tex_h, 1.0],
                        head_sphere_ao,
                    };
                    let hair_shadow_uniforms = PersonaHairUniforms {
                        view_proj: light_view_proj,
                        camera_pos_alpha_cutoff: [
                            cam.position.x,
                            cam.position.y,
                            cam.position.z,
                            0.34,
                        ],
                        atlas_dims: [atlas_cols, atlas_rows, 1.0, 0.72],
                        atlas_flags: [has_hair_atlas, 1.0 / hair_tex_w, 1.0 / hair_tex_h, 1.0],
                        ..hair_core_uniforms
                    };
                    let hair_fringe_uniforms = PersonaHairUniforms {
                        camera_pos_alpha_cutoff: [
                            cam.position.x,
                            cam.position.y,
                            cam.position.z,
                            0.04,
                        ],
                        atlas_dims: [atlas_cols, atlas_rows, 0.0, 0.75],
                        atlas_flags: [has_hair_atlas, 1.0 / hair_tex_w, 1.0 / hair_tex_h, 0.0],
                        ..hair_core_uniforms
                    };
                    let hair_quads_buf =
                        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some(&format!("persona_e{entry_idx}_hair_quads_buf")),
                            contents: bytemuck::cast_slice(
                                &dispatch.hair_cards[..active_hair_cards as usize],
                            ),
                            usage: wgpu::BufferUsages::STORAGE,
                        });
                    let make_hair_bg = |label: &str, uniforms: &PersonaHairUniforms| {
                        let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some(label),
                            contents: bytemuck::bytes_of(uniforms),
                            usage: wgpu::BufferUsages::UNIFORM,
                        });
                        device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some(label),
                            layout: hair_bgl,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: u_buf.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: hair_quads_buf.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 2,
                                    resource: wgpu::BindingResource::TextureView(hair_atlas_view),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 3,
                                    resource: wgpu::BindingResource::Sampler(&sss_sampler),
                                },
                            ],
                        })
                    };
                    (
                        Some(make_hair_bg(
                            &format!("persona_e{entry_idx}_hair_shadow_bg"),
                            &hair_shadow_uniforms,
                        )),
                        Some(make_hair_bg(
                            &format!("persona_e{entry_idx}_hair_core_bg"),
                            &hair_core_uniforms,
                        )),
                        Some(make_hair_bg(
                            &format!("persona_e{entry_idx}_hair_fringe_bg"),
                            &hair_fringe_uniforms,
                        )),
                    )
                } else {
                    (None, None, None)
                };

            let hero_strand_pass = if !dispatch.hero_strands.is_empty()
                || dispatch.hero_groom.is_some()
            {
                let mut hp = PersonaHeroStrandPass::new(
                    device,
                    wgpu::TextureFormat::Rgba16Float,
                    wgpu::TextureFormat::Depth32Float,
                )?;
                let hb = dispatch.hair_sheen.base_color;
                let base_tint = bevy_math::Vec3::new(
                    if hb.x.is_finite() {
                        hb.x.clamp(0.02, 1.0)
                    } else {
                        0.38
                    },
                    if hb.y.is_finite() {
                        hb.y.clamp(0.02, 1.0)
                    } else {
                        0.25
                    },
                    if hb.z.is_finite() {
                        hb.z.clamp(0.02, 1.0)
                    } else {
                        0.18
                    },
                );
                // `HeroStrandUniformsGpu` has no dedicated base_color field (it carries melanin,
                // redness, and roughness/tilt), so apply `hair_sheen.base_color` to default-white
                // strands while preserving explicit per-strand tints.
                let strands_to_upload: Vec<HairStrand> = dispatch
                    .hero_strands
                    .iter()
                    .map(|s| {
                        if (s.tint - bevy_math::Vec3::ONE).length_squared() < 1e-6 {
                            let mut tinted = s.clone();
                            tinted.tint = base_tint;
                            tinted
                        } else {
                            s.clone()
                        }
                    })
                    .collect();
                let [strand_radius_min, strand_radius_max] = dispatch.hero_strand_radii_m;
                let strand_radius_min = strand_radius_min.max(1e-5);
                let strand_radius_max = strand_radius_max.max(strand_radius_min);
                if let Some(groom) = &dispatch.hero_groom {
                    hp.stage_groom(device, queue, groom)?;
                } else {
                    hp.upload_strands_with_radii_and_tints(
                        device,
                        queue,
                        &strands_to_upload,
                        dispatch.hero_strand_vertex_tints.as_deref(),
                        dispatch.hero_strand_subdivisions.clamp(1, 4) as usize,
                        strand_radius_min,
                        strand_radius_max,
                    );
                }

                let hm = if dispatch.hair_sheen.melanin.is_finite() {
                    dispatch.hair_sheen.melanin.clamp(0.0, 1.0)
                } else {
                    0.83
                };
                let hr = if dispatch.hair_redness.is_finite() {
                    dispatch.hair_redness.clamp(0.0, 1.0)
                } else {
                    DEFAULT_CHARACTER_HAIR_REDNESS
                };
                let marschner = MarschnerHairParams {
                    melanin: hm,
                    pheomelanin_redness: hr,
                    longitudinal_roughness: dispatch
                        .hair_sheen
                        .roughness_longitudinal
                        .clamp(0.03, 1.0),
                    azimuthal_roughness: dispatch.hair_sheen.roughness_azimuthal.clamp(0.03, 1.0),
                    cuticle_tilt_rad: dispatch.hair_sheen.shift_angle_rad.clamp(-0.35, 0.35),
                    ior: 1.55,
                    backlit: 1.05,
                    specular_scale: dispatch.hair_sheen.dual_lobe_gain.max(0.0),
                };
                let default_grid;
                let voxel_grid = match &dispatch.hero_hair_voxel_grid {
                    Some(grid) => {
                        hp.upload_voxel_grid(device, queue, grid, key_dir);
                        grid
                    }
                    None => {
                        let mut gmin = bevy_math::Vec3::splat(f32::INFINITY);
                        let mut gmax = bevy_math::Vec3::splat(f32::NEG_INFINITY);
                        for s in &dispatch.hero_strands {
                            gmin = gmin.min(s.root_pos);
                            gmax = gmax.max(s.root_pos);
                            for &cp in &s.control_points {
                                gmin = gmin.min(cp);
                                gmax = gmax.max(cp);
                            }
                        }
                        if !gmin.is_finite() || !gmax.is_finite() {
                            gmin = bevy_math::Vec3::splat(-0.3);
                            gmax = bevy_math::Vec3::splat(0.3);
                        }
                        default_grid = HairVolumeVoxelGrid::new(
                            gmin - bevy_math::Vec3::splat(0.02),
                            gmax + bevy_math::Vec3::splat(0.02),
                            [4, 4, 4],
                            0.25,
                            8.0,
                        );
                        &default_grid
                    }
                };
                let mut hero_uniforms = HeroStrandUniformsGpu::from_params(
                    &marschner,
                    cam.view_projection_matrix(),
                    cam.position,
                    key_dir,
                    voxel_grid,
                    width,
                    height,
                );
                hero_uniforms.light_dir_intensity[3] = general_key_intensity;
                hero_uniforms.light_color_dual_scatter = [
                    general_key_color[0],
                    general_key_color[1],
                    general_key_color[2],
                    foreplay_persona::authored_groom::AUTHORED_GROOM_DUAL_SCATTER_WEIGHT
                        * dispatch.hair_dual_scatter_scale.max(0.0),
                ];
                if ambient_scale != 1.0 {
                    for channel in &mut hero_uniforms.ambient_color_root_ao[..3] {
                        *channel *= ambient_scale;
                    }
                }
                hero_uniforms.strand_radius_and_flags[0] = strand_radius_min;
                hero_uniforms.strand_radius_and_flags[1] = strand_radius_max;
                hero_uniforms.shadow_energy[0] = dispatch.hero_shadow_strength.clamp(0.0, 1.0);
                hero_uniforms.shadow_energy[1] = dispatch.hero_shadow_fill.max(0.0);
                hero_uniforms.shadow_energy[2] = dispatch.hero_shadow_fill_chroma.clamp(0.0, 1.0);
                if dispatch.hero_strand_dense_groom {
                    hero_uniforms.light_color_dual_scatter = [1.0, 0.99, 0.98, 0.61];
                    hero_uniforms.camera_pos_shadow_sigma[3] = 27.0;
                    hero_uniforms.strand_radius_and_flags[2] = 0.84;
                    hero_uniforms.strand_radius_and_flags[3] = 1.0;
                }
                hp.set_uniforms(queue, &hero_uniforms);
                Some(hp)
            } else {
                None
            };

            prepared_entries.push(PreparedEntry {
                skin_u_buf,
                skin_optics_buf,
                submeshes: prepared_submeshes,
                active_hair_cards,
                hair_shadow_bg,
                hair_core_bg,
                hair_fringe_bg,
                hero_strand_pass,
            });
        }

        let sss_frame_h = PersonaSkinFrameUniforms {
            view_proj,
            model: bevy_math::Mat4::IDENTITY.to_cols_array_2d(),
            camera_pos_time: [cam.position.x, cam.position.y, cam.position.z, 0.0],
            light_dir_intensity: [key_dir.x, key_dir.y, key_dir.z, 2.55],
            light_color_sss_scale: [
                general_key_color[0],
                general_key_color[1],
                general_key_color[2],
                sss_strength,
            ],
            inv_viewport_blur_dir: [1.0 / width as f32, 1.0 / height as f32, 1.0, 0.0],
        };
        let sss_frame_v = PersonaSkinFrameUniforms {
            inv_viewport_blur_dir: [1.0 / width as f32, 1.0 / height as f32, 0.0, 1.0],
            ..sss_frame_h
        };
        let sss_frame_h_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("persona_mesh_sss_h_buf"),
            contents: bytemuck::bytes_of(&sss_frame_h),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let sss_frame_v_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("persona_mesh_sss_v_buf"),
            contents: bytemuck::bytes_of(&sss_frame_v),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let (_hdr_skin_tex, hdr_skin_view) = create_offscreen_tex(
            device,
            "persona_mesh_hdr_skin_tex",
            width,
            height,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let (_hdr_spec_tex, hdr_spec_view) = create_offscreen_tex(
            device,
            "persona_mesh_hdr_spec_tex",
            width,
            height,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let (_hdr_sss_h_tex, hdr_sss_h_view) = create_offscreen_tex(
            device,
            "persona_mesh_hdr_sss_h_tex",
            width,
            height,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let (_hdr_sss_v_tex, hdr_sss_v_view) = create_offscreen_tex(
            device,
            "persona_mesh_hdr_sss_v_tex",
            width,
            height,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let (_depth_optics_tex, depth_optics_view) = create_offscreen_tex(
            device,
            "persona_mesh_depth_optics_tex",
            width,
            height,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let (_depth_tex, depth_view) = create_offscreen_tex(
            device,
            "persona_mesh_depth_tex",
            width,
            height,
            wgpu::TextureFormat::Depth32Float,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        );
        let (final_rgba8_tex, final_rgba8_view) = create_offscreen_tex(
            device,
            "persona_mesh_final_rgba8_tex",
            width,
            height,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        );
        let shadow_g1_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("persona_mesh_shadow_g1_bg"),
            layout: &shadow_g1_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&shadow_sampler),
                },
            ],
        });

        let make_sss_g0 = |label: &str, fbuf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &sss_g0_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: fbuf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: prepared_entries[0].skin_u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: prepared_entries[0].skin_optics_buf.as_entire_binding(),
                    },
                ],
            })
        };
        let sss_g0_h_bg = make_sss_g0("persona_mesh_sss_g0_h_bg", &sss_frame_h_buf);
        let sss_g0_v_bg = make_sss_g0("persona_mesh_sss_g0_v_bg", &sss_frame_v_buf);

        let make_sss_g1 = |label: &str, irr_view: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &sss_g1_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(irr_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&depth_optics_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&sss_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&hdr_spec_view),
                    },
                ],
            })
        };
        let sss_g1_h_bg = make_sss_g1("persona_mesh_sss_g1_h_bg", &hdr_skin_view);
        let sss_g1_v_bg = make_sss_g1("persona_mesh_sss_g1_v_bg", &hdr_sss_h_view);

        let tonemap_g2_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("persona_mesh_tonemap_g2_bg"),
            layout: &tonemap_g2_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&hdr_sss_v_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sss_sampler),
                },
            ],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("persona_mesh_offscreen_encoder"),
        });
        material_mips::encode(
            device,
            &mut encoder,
            tex_cache.values().map(|(texture, _)| texture),
        );

        let clear_hdr = wgpu::Color {
            r: 0.0,
            g: 0.0,
            b: 0.0,
            a: 0.0,
        };

        // Pass 0: 2048x2048 Depth32Float key-light shadow map (opaque + alpha-cutout + hair cards).
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("persona_mesh_key_shadow_pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &shadow_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&shadow_opaque_pipe);
            for entry in &prepared_entries {
                for sub in entry.submeshes.iter().filter(|s| !s.shadow_cutout) {
                    rpass.set_bind_group(0, &sub.g0_bg, &[]);
                    rpass.set_vertex_buffer(0, sub.vertex_buf.slice(..));
                    rpass.set_vertex_buffer(1, sub.color_buf.slice(..));
                    rpass.set_vertex_buffer(2, sub.tangent_buf.slice(..));
                    rpass.set_index_buffer(sub.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                    rpass.draw_indexed(0..sub.index_count, 0, 0..1);
                }
            }
            rpass.set_pipeline(&shadow_cutout_pipe);
            for entry in &prepared_entries {
                for sub in entry.submeshes.iter().filter(|s| s.shadow_cutout) {
                    rpass.set_bind_group(0, &sub.g0_bg, &[]);
                    rpass.set_vertex_buffer(0, sub.vertex_buf.slice(..));
                    rpass.set_vertex_buffer(1, sub.color_buf.slice(..));
                    rpass.set_vertex_buffer(2, sub.tangent_buf.slice(..));
                    let (indices, count) = sub
                        .shadow_indices
                        .as_ref()
                        .map_or((&sub.index_buf, sub.index_count), |(buffer, count)| {
                            (buffer, *count)
                        });
                    rpass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);
                    rpass.draw_indexed(0..count, 0, 0..1);
                }
            }
            if let Some((_, hair_shadow_pipe, _, _)) = &hair_pipelines {
                rpass.set_pipeline(hair_shadow_pipe);
                for entry in &prepared_entries {
                    if let Some(shadow_bg) = &entry.hair_shadow_bg {
                        rpass.set_bind_group(0, shadow_bg, &[]);
                        rpass.draw(0..(entry.active_hair_cards * 6), 0..1);
                    }
                }
            }
        }

        // Pass 1: Opaque/cutout skin, body, eyes (depth/edge prime), and floor diffuse/spec/depth_optics MRT shading.
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("persona_mesh_skin_pass"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &hdr_skin_view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(clear_hdr),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &hdr_spec_view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(clear_hdr),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &depth_optics_view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(clear_hdr),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&mesh_pipe);
            rpass.set_bind_group(1, &shadow_g1_bg, &[]);
            for entry in &prepared_entries {
                for sub in entry
                    .submeshes
                    .iter()
                    .filter(|s| !s.is_hair_or_eyelash && !s.alpha_blend)
                {
                    rpass.set_bind_group(0, &sub.g0_bg, &[]);
                    rpass.set_vertex_buffer(0, sub.vertex_buf.slice(..));
                    rpass.set_vertex_buffer(1, sub.color_buf.slice(..));
                    rpass.set_vertex_buffer(2, sub.tangent_buf.slice(..));
                    rpass.set_index_buffer(sub.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                    rpass.draw_indexed(0..sub.index_count, 0, 0..1);
                }
            }
        }

        // Pass 2a: Horizontal Separable SSS diffusion in linear HDR.
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("persona_mesh_sss_horiz_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &hdr_sss_h_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_hdr),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&sss_pipe);
            rpass.set_bind_group(0, &sss_g0_h_bg, &[]);
            rpass.set_bind_group(1, &sss_g1_h_bg, &[]);
            rpass.draw(0..3, 0..1);
        }

        // Pass 2b: Vertical Separable SSS diffusion in linear HDR.
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("persona_mesh_sss_vert_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &hdr_sss_v_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_hdr),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&sss_pipe);
            rpass.set_bind_group(0, &sss_g0_v_bg, &[]);
            rpass.set_bind_group(1, &sss_g1_v_bg, &[]);
            rpass.draw(0..3, 0..1);
        }

        // Pass 2c: Re-shade `is_eye` submeshes cleanly with `PersonaEyeGpuPass` (ray-sphere
        // corneal refraction, iris parallax, catchlight, tear meniscus), composite alpha-tested
        // hair/brows/lashes submeshes, linear-HDR Marschner `dispatch.hair_cards`, and optional
        // `HeroLod0` 3D strands (`PersonaHeroStrandPass`) over `Depth32Float` before Pass 3 ACES.
        let has_eye_submeshes = eye_pass.is_some() || imported_eye_pipe.is_some();
        let has_hair_submeshes = prepared_entries
            .iter()
            .any(|e| e.submeshes.iter().any(|s| s.is_hair_or_eyelash));
        let has_hero_strands = prepared_entries
            .iter()
            .any(|e| e.hero_strand_pass.is_some());
        if has_eye_submeshes
            || has_hair_submeshes
            || blend_pipes.is_some()
            || hair_pipelines.is_some()
            || has_hero_strands
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("persona_mesh_eye_hair_hdr_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &hdr_sss_v_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if let Some(ep) = &eye_pass {
                for entry in &prepared_entries {
                    for sub in entry
                        .submeshes
                        .iter()
                        .filter(|s| s.is_eye && !s.is_hair_or_eyelash)
                    {
                        if let Some(eye_bg) = &sub.eye_bg {
                            ep.encode_eye_draw(
                                &mut rpass,
                                PersonaEyeVertexLayout::Mesh32,
                                eye_bg,
                                &sub.vertex_buf,
                                &sub.index_buf,
                                sub.index_count,
                                1,
                            );
                        }
                    }
                }
            }
            if let Some(pipe) = &imported_eye_pipe {
                rpass.set_pipeline(pipe);
                rpass.set_bind_group(1, &shadow_g1_bg, &[]);
                for entry in &prepared_entries {
                    for sub in entry
                        .submeshes
                        .iter()
                        .filter(|s| s.is_eye && !s.is_hair_or_eyelash)
                    {
                        rpass.set_bind_group(0, &sub.g0_bg, &[]);
                        rpass.set_vertex_buffer(0, sub.vertex_buf.slice(..));
                        rpass.set_vertex_buffer(1, sub.color_buf.slice(..));
                        rpass.set_vertex_buffer(2, sub.tangent_buf.slice(..));
                        rpass.set_index_buffer(sub.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                        rpass.draw_indexed(0..sub.index_count, 0, 0..1);
                    }
                }
            }
            if has_hair_submeshes {
                rpass.set_pipeline(&hair_submesh_pipe);
                rpass.set_bind_group(1, &shadow_g1_bg, &[]);
                for entry in &prepared_entries {
                    for sub in entry
                        .submeshes
                        .iter()
                        .filter(|s| s.is_hair_or_eyelash && !s.alpha_blend)
                    {
                        rpass.set_bind_group(0, &sub.g0_bg, &[]);
                        rpass.set_vertex_buffer(0, sub.vertex_buf.slice(..));
                        rpass.set_vertex_buffer(1, sub.color_buf.slice(..));
                        rpass.set_vertex_buffer(2, sub.tangent_buf.slice(..));
                        rpass.set_index_buffer(sub.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                        rpass.draw_indexed(0..sub.index_count, 0, 0..1);
                    }
                }
            }
            if let Some((mesh_blend, hair_blend)) = &blend_pipes {
                let mut drawn: Vec<_> = prepared_entries
                    .iter()
                    .flat_map(|entry| entry.submeshes.iter())
                    .filter(|sub| sub.alpha_blend)
                    .collect();
                drawn.sort_by(|a, b| b.sort_depth.total_cmp(&a.sort_depth));
                for sub in drawn {
                    rpass.set_pipeline(if sub.is_hair_or_eyelash {
                        hair_blend
                    } else {
                        mesh_blend
                    });
                    rpass.set_bind_group(1, &shadow_g1_bg, &[]);
                    rpass.set_bind_group(0, &sub.g0_bg, &[]);
                    rpass.set_vertex_buffer(0, sub.vertex_buf.slice(..));
                    rpass.set_vertex_buffer(1, sub.color_buf.slice(..));
                    rpass.set_vertex_buffer(2, sub.tangent_buf.slice(..));
                    rpass.set_index_buffer(sub.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                    rpass.draw_indexed(0..sub.index_count, 0, 0..1);
                }
            }
            if let Some((_, _, hair_core_pipe, hair_fringe_pipe)) = &hair_pipelines {
                for entry in &prepared_entries {
                    if let (Some(core_bg), Some(fringe_bg)) =
                        (&entry.hair_core_bg, &entry.hair_fringe_bg)
                    {
                        rpass.set_pipeline(hair_core_pipe);
                        rpass.set_bind_group(0, core_bg, &[]);
                        rpass.draw(0..(entry.active_hair_cards * 6), 0..1);

                        rpass.set_pipeline(hair_fringe_pipe);
                        rpass.set_bind_group(0, fringe_bg, &[]);
                        rpass.draw(0..(entry.active_hair_cards * 6), 0..1);
                    }
                }
            }
            for entry in &prepared_entries {
                if let Some(hp) = &entry.hero_strand_pass {
                    hp.draw_into_pass(&mut rpass);
                }
            }
        }

        // Pass 3: ACES filmic tone map + sRGB encoding + Studio Obsidian backdrop -> Rgba8Unorm.
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("persona_mesh_tonemap_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &final_rgba8_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&tonemap_pipe);
            rpass.set_bind_group(0, &prepared_entries[0].submeshes[0].g0_bg, &[]);
            rpass.set_bind_group(2, &tonemap_g2_bg, &[]);
            rpass.draw(0..3, 0..1);
        }

        let unpadded_bytes_per_row = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = (unpadded_bytes_per_row + align - 1) & !(align - 1);
        let staging_size = u64::from(padded_bytes_per_row) * u64::from(height);
        let staging_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("persona_mesh_staging_buffer"),
            size: staging_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &final_rgba8_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging_buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );

        queue.submit(Some(encoder.finish()));

        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(format!("persona mesh wgpu validation error: {err}"));
        }

        let buffer_slice = staging_buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        buffer_slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });

        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .map_err(|e| format!("persona mesh wgpu poll failed: {e}"))?;

        rx.recv()
            .map_err(|_| "persona mesh readback channel closed".to_string())?
            .map_err(|e| format!("persona mesh buffer map failed: {e}"))?;

        let mapped = buffer_slice
            .get_mapped_range()
            .map_err(|e| format!("persona mesh mapped range failed: {e}"))?;
        let mut tightly_packed_rgba = Vec::with_capacity(byte_len);
        for row in 0..height {
            let start = (row * padded_bytes_per_row) as usize;
            let end = start + unpadded_bytes_per_row as usize;
            tightly_packed_rgba.extend_from_slice(&mapped[start..end]);
        }

        drop(mapped);
        staging_buffer.unmap();

        Ok(tightly_packed_rgba)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::{Vec2, Vec3};
    use foreplay_persona::pack_skin_optics_vertices;

    #[test]
    fn imported_hair_preserves_fractional_coverage_on_overlapping_cards() {
        let gpu = crate::WgpuRenderDevice::new_or_fallback();
        if gpu.device().is_none() && !cfg!(target_os = "macos") {
            return;
        }
        let positions = [
            Vec3::new(-0.08, 1.52, 0.0),
            Vec3::new(0.08, 1.52, 0.0),
            Vec3::new(0.0, 1.72, 0.0),
        ];
        let normals = [Vec3::Z; 3];
        let uvs = [Vec2::ZERO, Vec2::X, Vec2::Y];
        let dispatch = PersonaGpuFrameDispatch::default();
        let surface = PersonaImportedSurface {
            alpha_blend: true,
            double_sided: true,
            roughness: 0.45,
            tangents: &[[1.0, 0.0, 0.0, 1.0]; 3],
            anisotropy: [0.0; 2],
            anisotropy_rgba: None,
        };
        let pixel = |indices: &[u32], alpha| -> [u8; 3] {
            let submesh = PersonaCharacterSubmesh {
                mesh: PersonaMeshInput {
                    positions: &positions,
                    normals: &normals,
                    uvs: &uvs,
                    indices,
                    albedo_rgba: None,
                    normal_rgba: None,
                    srmf_rgba: None,
                    authored_skin: None,
                },
                base_color_tint: [0.8, 0.5, 0.16, alpha],
                alpha_cutoff: 0.0,
                is_hair_or_eyelash: true,
                is_eye: false,
            };
            let image = gpu
                .render_persona_imported_view_rgba(
                    &dispatch,
                    &[submesh],
                    [48, 48],
                    [0.0, 0.0],
                    None,
                    &[],
                    &[surface],
                )
                .unwrap();
            let center = (24 * 48 + 24) * 4;
            image[center..center + 3].try_into().unwrap()
        };
        let single = [0, 1, 2];
        let stacked = pixel(&[0, 1, 2, 0, 1, 2], 0.25);
        let expected = pixel(&single, 1.0 - 0.75_f32.powi(2));
        assert_ne!(stacked, pixel(&single, 0.25));
        assert_ne!(stacked, pixel(&single, 0.0));
        assert!(
            stacked
                .into_iter()
                .zip(expected)
                .all(|(a, b)| a.abs_diff(b) <= 3),
            "stacked coverage {stacked:?} does not match source-over {expected:?}"
        );
    }

    #[test]
    fn wgsl_entrypoints_and_wgpu_naga_validation() {
        let sources = PersonaGpuFrameDispatch::wgsl_sources();
        assert_eq!(sources.len(), 3);
        assert_eq!(sources[0], PERSONA_DEFORM_COMPUTE_WGSL);
        assert_eq!(sources[1], PERSONA_SKIN_SSS_WGSL);
        assert_eq!(sources[2], PERSONA_HAIR_CARD_WGSL);

        assert!(PERSONA_DEFORM_COMPUTE_WGSL.contains("@compute @workgroup_size(64)"));
        assert!(PERSONA_DEFORM_COMPUTE_WGSL.contains("fn cs_persona_neural_morph"));
        assert!(PERSONA_DEFORM_COMPUTE_WGSL.contains("fn cs_persona_deform"));

        assert!(PERSONA_SKIN_SSS_WGSL.contains("struct SkinWgslUniforms"));
        assert!(PERSONA_SKIN_SSS_WGSL.contains("fn unpack_skin_optics_word"));
        assert!(PERSONA_SKIN_SSS_WGSL.contains("fn vs_persona_skin"));
        assert!(PERSONA_SKIN_SSS_WGSL.contains("fn fs_persona_skin"));
        assert!(PERSONA_SKIN_SSS_WGSL.contains("fn vs_persona_sss_quad"));
        assert!(PERSONA_SKIN_SSS_WGSL.contains("fn fs_persona_sss_separable"));

        assert!(PERSONA_HAIR_CARD_WGSL.contains("struct HairCardQuadGpu"));
        assert!(PERSONA_HAIR_CARD_WGSL.contains("fn eval_kajiya_kay_sheen"));
        assert!(PERSONA_HAIR_CARD_WGSL.contains("fn vs_persona_hair_card"));
        assert!(PERSONA_HAIR_CARD_WGSL.contains("fn fs_persona_hair_card"));

        let render_device = crate::WgpuRenderDevice::new_or_fallback();
        if cfg!(target_os = "macos") {
            assert!(
                render_device.device().is_some(),
                "macOS Metal hardware device must be available for WGSL validation"
            );
        }
        if let Some(device) = render_device.device() {
            for (idx, (label, wgsl)) in [
                ("persona_deform_compute_wgsl", PERSONA_DEFORM_COMPUTE_WGSL),
                ("persona_skin_sss_wgsl", PERSONA_SKIN_SSS_WGSL),
                ("persona_hair_card_wgsl", PERSONA_HAIR_CARD_WGSL),
            ]
            .into_iter()
            .enumerate()
            {
                let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
                let _module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(label),
                    source: wgpu::ShaderSource::Wgsl(wgsl.into()),
                });
                let err = pollster::block_on(scope.pop());
                assert!(
                    err.is_none(),
                    "shader[{idx}] ({label}) failed wgpu/naga validation: {err:?}"
                );
            }

            let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let deform_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("persona_deform_module"),
                source: wgpu::ShaderSource::Wgsl(PERSONA_DEFORM_COMPUTE_WGSL.into()),
            });
            let _neural_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("persona_neural_morph_pipeline"),
                layout: None,
                module: &deform_sm,
                entry_point: Some("cs_persona_neural_morph"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
            let _deform_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("persona_deform_pipeline"),
                layout: None,
                module: &deform_sm,
                entry_point: Some("cs_persona_deform"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });

            let skin_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("persona_skin_module"),
                source: wgpu::ShaderSource::Wgsl(PERSONA_SKIN_SSS_WGSL.into()),
            });
            let skin_vertex_attrs = wgpu::vertex_attr_array![
                0 => Float32x3,
                1 => Float32x3,
                2 => Float32x2,
                3 => Float32x4
            ];
            let _skin_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("persona_skin_pipeline"),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &skin_sm,
                    entry_point: Some("vs_persona_skin"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: 48,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &skin_vertex_attrs,
                    })],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &skin_sm,
                    entry_point: Some("fs_persona_skin"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[
                        Some(wgpu::TextureFormat::Rgba16Float.into()),
                        Some(wgpu::TextureFormat::Rgba16Float.into()),
                        Some(wgpu::TextureFormat::Rgba16Float.into()),
                    ],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            });
            let _sss_blur_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("persona_sss_blur_pipeline"),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &skin_sm,
                    entry_point: Some("vs_persona_sss_quad"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &skin_sm,
                    entry_point: Some("fs_persona_sss_separable"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::TextureFormat::Rgba16Float.into())],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            });

            let hair_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("persona_hair_module"),
                source: wgpu::ShaderSource::Wgsl(PERSONA_HAIR_CARD_WGSL.into()),
            });
            let _hair_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("persona_hair_card_pipeline"),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &hair_sm,
                    entry_point: Some("vs_persona_hair_card"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &hair_sm,
                    entry_point: Some("fs_persona_hair_card"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::TextureFormat::Rgba16Float.into())],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            });

            let pipeline_err = pollster::block_on(scope.pop());
            assert!(
                pipeline_err.is_none(),
                "persona_gpu wgpu pipeline creation failed: {pipeline_err:?}"
            );
        }
    }

    #[test]
    fn persona_spectral_skin_wgsl_lanes_validate_and_modulate_offscreen_render() {
        assert!(PERSONA_SKIN_SSS_WGSL.contains("u_skin.separable_sss_weights[0].w"));
        assert!(PERSONA_SKIN_SSS_WGSL.contains("u_skin.separable_sss_weights[3].w"));
        assert!(PERSONA_SKIN_SSS_WGSL.contains("u_skin.separable_sss_weights[4].w"));
        assert!(PERSONA_SKIN_SSS_WGSL.contains("u_skin.separable_sss_weights[5].w"));
        assert!(PERSONA_MESH_SSS_WGSL.contains("u_skin.separable_sss_weights[0].w"));
        assert!(PERSONA_MESH_SSS_WGSL.contains("u_skin.separable_sss_weights[3].w"));
        assert!(PERSONA_MESH_SSS_WGSL.contains("u_skin.separable_sss_weights[4].w"));
        assert!(PERSONA_MESH_SSS_WGSL.contains("u_skin.separable_sss_weights[5].w"));

        let render_device = crate::WgpuRenderDevice::new_or_fallback();
        if let Some(device) = render_device.device() {
            for (label, wgsl) in [
                ("persona_skin_sss_spectral", PERSONA_SKIN_SSS_WGSL),
                ("persona_mesh_sss_spectral", PERSONA_MESH_SSS_WGSL),
            ] {
                let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
                let _sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(label),
                    source: wgpu::ShaderSource::Wgsl(wgsl.into()),
                });
                let err = pollster::block_on(scope.pop());
                assert!(err.is_none(), "{label} failed wgpu/naga validation: {err:?}");
            }
        }

        // Verify live spectral packing shifts offscreen skin render pixels under hypoxia.
        let complexion = SkinComplexionParams {
            melanin: 0.22,
            hemoglobin_flush: 0.30,
            ..Default::default()
        };
        let phys = foreplay_persona::PhysiologicalSkinState {
            heart_rate_bpm: 135.0,
            blush_intensity: 0.35,
            exertion_sweat: 0.20,
            ..Default::default()
        };
        let normoxic_dispatch = PersonaGpuFrameDispatch::new(&complexion, PersonaLodTier::HeroLod0)
            .with_physiological_spectral(&phys, 0.98);
        let hypoxic_dispatch = PersonaGpuFrameDispatch::new(&complexion, PersonaLodTier::HeroLod0)
            .with_physiological_spectral(&phys, 0.78);
        assert!(normoxic_dispatch.uniforms.has_spectral_optics());
        assert!(
            hypoxic_dispatch.uniforms.spectral_cyanosis()
                > normoxic_dispatch.uniforms.spectral_cyanosis() + 0.25
        );

        let rgba_norm = render_device
            .render_persona_offscreen_rgba(&normoxic_dispatch, 48, 48)
            .expect("normoxic spectral offscreen render must succeed");
        let rgba_hypox = render_device
            .render_persona_offscreen_rgba(&hypoxic_dispatch, 48, 48)
            .expect("hypoxic spectral offscreen render must succeed");
        assert_eq!(rgba_norm.len(), 48 * 48 * 4);
        assert_eq!(rgba_hypox.len(), 48 * 48 * 4);
        if render_device.device().is_some() {
            assert_ne!(
                rgba_norm, rgba_hypox,
                "hypoxic spectral cyanosis lane must visibly shift rendered skin pixels"
            );
        }
    }

    #[test]
    fn pack_skin_optics_u32_roundtrip_and_bitmasks() {
        let even_verts = vec![
            SkinOpticsVertex {
                scatter_radius_u8: 0x12,
                thickness_u8: 0x34,
            },
            SkinOpticsVertex {
                scatter_radius_u8: 0xAB,
                thickness_u8: 0xCD,
            },
            SkinOpticsVertex {
                scatter_radius_u8: 0x00,
                thickness_u8: 0xFF,
            },
            SkinOpticsVertex {
                scatter_radius_u8: 0xFF,
                thickness_u8: 0x00,
            },
        ];

        let packed_even = PersonaGpuFrameDispatch::pack_skin_optics_u32(&even_verts);
        assert_eq!(packed_even.len(), 2);
        assert_eq!(packed_even[0], 0xCDAB_3412);
        assert_eq!(packed_even[1], 0x00FF_FF00);

        let unpacked_even =
            PersonaGpuFrameDispatch::unpack_skin_optics_u32(&packed_even, even_verts.len());
        assert_eq!(unpacked_even, even_verts);

        // Odd vertex count must pad high 16 bits to zero and still round-trip cleanly.
        let mut odd_verts =
            pack_skin_optics_vertices(&[0.0, 0.25, 0.5, 0.75, 1.0], &[1.0, 0.8, 0.6, 0.4, 0.2]);
        assert_eq!(odd_verts.len(), 5);
        let packed_odd = PersonaGpuFrameDispatch::pack_skin_optics_u32(&odd_verts);
        assert_eq!(packed_odd.len(), 3);
        assert_eq!(packed_odd[2] >> 16, 0);

        let unpacked_odd =
            PersonaGpuFrameDispatch::unpack_skin_optics_u32(&packed_odd, odd_verts.len());
        assert_eq!(unpacked_odd, odd_verts);

        // Empty input produces empty output.
        odd_verts.clear();
        assert!(PersonaGpuFrameDispatch::pack_skin_optics_u32(&odd_verts).is_empty());
        assert!(PersonaGpuFrameDispatch::unpack_skin_optics_u32(&[], 0).is_empty());
    }

    #[test]
    fn lod_budget_monotonicity() {
        let hero = PersonaGpuFrameDispatch::build_lod_budget(PersonaLodTier::HeroLod0);
        let near = PersonaGpuFrameDispatch::build_lod_budget(PersonaLodTier::NearLod1);
        let crowd = PersonaGpuFrameDispatch::build_lod_budget(PersonaLodTier::CrowdLod2);
        let impostor = PersonaGpuFrameDispatch::build_lod_budget(PersonaLodTier::ImpostorLod3);

        assert!(hero.max_triangles > near.max_triangles);
        assert!(near.max_triangles > crowd.max_triangles);
        assert!(crowd.max_triangles > impostor.max_triangles);

        assert!(hero.max_hair_strands > near.max_hair_strands);
        assert!(near.max_hair_strands > crowd.max_hair_strands);
        assert!(crowd.max_hair_strands > impostor.max_hair_strands);

        assert!(hero.sss_taps > near.sss_taps);
        assert!(near.sss_taps > crowd.sss_taps);
        assert!(crowd.sss_taps > impostor.sss_taps);

        assert!(hero.max_bones > near.max_bones);
        assert!(near.max_bones > crowd.max_bones);
        assert!(crowd.max_bones > impostor.max_bones);

        assert!(hero.max_morph_channels > near.max_morph_channels);
        assert!(near.max_morph_channels > crowd.max_morph_channels);
        assert!(crowd.max_morph_channels > impostor.max_morph_channels);

        assert!(!hero.use_hair_cards);
        assert!(near.use_hair_cards);
        assert!(crowd.use_hair_cards);
        assert!(!impostor.use_hair_cards);
    }

    #[test]
    fn frame_dispatch_uniforms_and_gpu_struct_alignments() {
        assert_eq!(std::mem::size_of::<PersonaDeformUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<PersonaSkinFrameUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<SkinWgslUniforms>(), 128);
        assert_eq!(std::mem::size_of::<PersonaHairUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<PersonaHairCardQuadGpu>() % 16, 0);

        let complexion = SkinComplexionParams {
            melanin: 0.42,
            hemoglobin_flush: 0.61,
            scatter_radius_mm: 2.2,
            pore_scale: 1.35,
            oil_sheen: 0.3,
            sweat_amount: 0.15,
            freckle_density: 0.2,
            ior: 1.42,
            ..Default::default()
        };
        let verts = pack_skin_optics_vertices(&[0.2, 0.7, 0.9], &[0.8, 0.5, 0.3]);
        let quad = HairCardQuad {
            positions: [
                Vec3::new(-0.01, 1.6, 0.0),
                Vec3::new(0.01, 1.6, 0.0),
                Vec3::new(0.01, 1.4, 0.02),
                Vec3::new(-0.01, 1.4, 0.02),
            ],
            uvs: [
                Vec2::new(0.0, 0.0),
                Vec2::new(1.0, 0.0),
                Vec2::new(1.0, 1.0),
                Vec2::new(0.0, 1.0),
            ],
            tangent: Vec3::new(0.0, -1.0, 0.1).normalize(),
            lock_id: 42,
        };
        let dispatch = PersonaGpuFrameDispatch::from_persona(
            &complexion,
            PersonaLodTier::NearLod1,
            &verts,
            &[quad],
        );

        assert!((dispatch.uniforms.pigment_scatter[0] - 0.42).abs() < 1e-6);
        assert!((dispatch.uniforms.pigment_scatter[1] - 0.61).abs() < 1e-6);
        assert_eq!(dispatch.lod_budget.tier, PersonaLodTier::NearLod1);
        assert_eq!(dispatch.vertex_count, 3);
        assert_eq!(dispatch.hair_card_count, 1);
        assert_eq!(dispatch.packed_skin_optics.len(), 2);
        assert_eq!(PersonaGpuFrameDispatch::deform_workgroups(65), 2);

        let gpu_quads = PersonaGpuFrameDispatch::pack_hair_card_quads(&[quad]);
        assert_eq!(gpu_quads.len(), 1);
        assert_eq!(gpu_quads[0].lock_id, 42);
    }

    #[test]
    fn wgpu_device_renders_persona_offscreen_rgba() {
        let render_device = crate::WgpuRenderDevice::new_or_fallback();
        let complexion = SkinComplexionParams {
            melanin: 0.30,
            hemoglobin_flush: 0.45,
            scatter_radius_mm: 2.0,
            pore_scale: 1.1,
            oil_sheen: 0.35,
            sweat_amount: 0.1,
            freckle_density: 0.15,
            ior: 1.4,
            ..Default::default()
        };
        let verts = pack_skin_optics_vertices(&[0.3, 0.7, 0.9, 0.5], &[0.8, 0.5, 0.3, 0.6]);
        let quad = HairCardQuad {
            positions: [
                Vec3::new(-0.04, 1.72, 0.12),
                Vec3::new(0.04, 1.72, 0.12),
                Vec3::new(0.04, 1.60, 0.14),
                Vec3::new(-0.04, 1.60, 0.14),
            ],
            uvs: [
                Vec2::new(0.0, 0.0),
                Vec2::new(1.0, 0.0),
                Vec2::new(1.0, 1.0),
                Vec2::new(0.0, 1.0),
            ],
            tangent: Vec3::new(0.0, -1.0, 0.1).normalize(),
            lock_id: 7,
        };
        let dispatch = PersonaGpuFrameDispatch::from_persona(
            &complexion,
            PersonaLodTier::NearLod1,
            &verts,
            &[quad],
        );

        let bytes = render_device
            .render_persona_offscreen_rgba(&dispatch, 64, 64)
            .expect("persona offscreen RGBA render must succeed");
        assert_eq!(bytes.len(), 64 * 64 * 4);
        assert!(
            bytes.iter().any(|&b| b != 0),
            "persona offscreen RGBA output must contain non-zero pixel data"
        );
        // Verify rendered skin/hair differs from uniform background clear pixels.
        let first_px = &bytes[0..4];
        let has_variation = bytes.chunks_exact(4).any(|px| px != first_px);
        assert!(
            has_variation,
            "persona offscreen RGBA output must contain shaded persona geometry pixels"
        );

        // Also validate odd/unaligned width readback + software fallback determinism.
        let odd_bytes = render_device
            .render_persona_offscreen_rgba(&PersonaGpuFrameDispatch::default(), 63, 47)
            .expect("unaligned 63x47 persona render must succeed");
        assert_eq!(odd_bytes.len(), 63 * 47 * 4);
        assert!(odd_bytes.iter().any(|&b| b != 0));

        let sw_bytes = render_persona_software_fallback(&dispatch, 64, 64);
        assert_eq!(sw_bytes.len(), 64 * 64 * 4);
        assert!(sw_bytes.iter().any(|&b| b != 0));
    }

    #[test]
    fn wgpu_device_renders_custom_persona_mesh_offscreen_rgba() {
        let render_device = crate::WgpuRenderDevice::new_or_fallback();

        // Build an outward-wound octahedron-like multi-triangle bust mesh with UVs.
        let positions = [
            Vec3::new(0.0, 1.3, 0.0),   // 0: crown
            Vec3::new(0.0, -1.2, 0.0),  // 1: chin/neck base
            Vec3::new(0.0, 0.05, 1.15), // 2: nose tip (+Z)
            Vec3::new(1.0, 0.0, 0.0),   // 3: left cheek (+X)
            Vec3::new(0.0, 0.0, -1.0),  // 4: occiput (-Z)
            Vec3::new(-1.0, 0.0, 0.0),  // 5: right cheek (-X)
        ];
        let normals: Vec<Vec3> = positions.iter().map(|p| p.normalize()).collect();
        let uvs = [
            Vec2::new(0.5, 0.05),
            Vec2::new(0.5, 0.95),
            Vec2::new(0.5, 0.50),
            Vec2::new(0.75, 0.50),
            Vec2::new(0.0, 0.50),
            Vec2::new(0.25, 0.50),
        ];
        let indices: [u32; 24] = [
            0, 5, 2, 0, 2, 3, 0, 3, 4, 0, 4, 5, // upper hemisphere (CCW)
            1, 2, 5, 1, 3, 2, 1, 4, 3, 1, 5, 4, // lower hemisphere (CCW)
        ];

        let skin_verts = pack_skin_optics_vertices(
            &[0.5, 0.4, 0.85, 0.7, 0.45, 0.7],
            &[0.8, 0.75, 0.35, 0.45, 0.7, 0.45],
        );
        let complexion = SkinComplexionParams {
            melanin: 0.28,
            hemoglobin_flush: 0.35,
            scatter_radius_mm: 2.0,
            oil_sheen: 0.26,
            ..Default::default()
        };
        let dispatch = PersonaGpuFrameDispatch::from_persona(
            &complexion,
            PersonaLodTier::HeroLod0,
            &skin_verts,
            &[],
        );

        let albedo_px = [
            214_u8, 170, 146, 255, 206, 160, 138, 255, 198, 152, 130, 255, 218, 176, 152, 255,
        ];
        let normal_px = [
            128_u8, 128, 255, 255, 140, 122, 250, 255, 118, 132, 250, 255, 128, 128, 255, 255,
        ];
        let mesh = PersonaMeshInput {
            positions: &positions,
            normals: &normals,
            uvs: &uvs,
            indices: &indices,
            albedo_rgba: Some((&albedo_px, 2, 2)),
            normal_rgba: Some((&normal_px, 2, 2)),
            srmf_rgba: None,
            authored_skin: None,
        };

        let bytes = render_device
            .render_persona_mesh_offscreen_rgba(&dispatch, &mesh, 96, 96)
            .expect("custom persona mesh offscreen RGBA render must succeed");
        assert_eq!(bytes.len(), 96 * 96 * 4);
        assert!(bytes.iter().any(|&b| b != 0));
        let corner = &bytes[0..4];
        assert!(
            bytes.chunks_exact(4).any(|px| px != corner),
            "custom persona mesh render must shade geometry distinctly from backdrop"
        );

        // Validate 1x1 texture fallbacks + optional hair cards on an odd width.
        let untextured = PersonaMeshInput {
            albedo_rgba: None,
            normal_rgba: None,
            ..mesh
        };
        let quad = HairCardQuad {
            positions: [
                Vec3::new(-0.35, 1.35, 0.25),
                Vec3::new(0.35, 1.35, 0.25),
                Vec3::new(0.35, 0.65, 0.55),
                Vec3::new(-0.35, 0.65, 0.55),
            ],
            uvs: [
                Vec2::new(0.0, 0.0),
                Vec2::new(1.0, 0.0),
                Vec2::new(1.0, 1.0),
                Vec2::new(0.0, 1.0),
            ],
            tangent: Vec3::new(0.0, -1.0, 0.2).normalize(),
            lock_id: 3,
        };
        let hair_dispatch = PersonaGpuFrameDispatch::from_persona(
            &complexion,
            PersonaLodTier::NearLod1,
            &skin_verts,
            &[quad],
        );
        let fallback_bytes = render_device
            .render_persona_mesh_offscreen_rgba(&hair_dispatch, &untextured, 63, 49)
            .expect("untextured persona mesh render with hair cards must succeed");
        assert_eq!(fallback_bytes.len(), 63 * 49 * 4);
        assert!(fallback_bytes.iter().any(|&b| b != 0));

        let sw_bytes = render_persona_mesh_software_fallback(&dispatch, &mesh, 64, 64);
        assert_eq!(sw_bytes.len(), 64 * 64 * 4);
        assert!(sw_bytes.iter().any(|&b| b != 0));
    }

    #[test]
    fn comparison_lighting_override_changes_light_and_can_black_the_background() {
        let gpu = crate::WgpuRenderDevice::new_or_fallback();
        if gpu.device().is_none() {
            return; // software fallback intentionally does not implement the GPU light override
        }
        let positions = [
            Vec3::new(-0.05, 1.45, -0.01),
            Vec3::new(0.05, 1.45, -0.01),
            Vec3::new(0.0, 1.65, -0.01),
        ];
        let normals = [Vec3::Z; 3];
        let uvs = [
            Vec2::new(0.0, 1.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(0.5, 0.0),
        ];
        let indices = [0_u32, 1, 2];
        let skin = pack_skin_optics_vertices(&[0.5; 3], &[0.75; 3]);
        let dispatch = PersonaGpuFrameDispatch::from_persona(
            &SkinComplexionParams::default(),
            PersonaLodTier::HeroLod0,
            &skin,
            &[],
        );
        let submesh = PersonaCharacterSubmesh {
            mesh: PersonaMeshInput {
                positions: &positions,
                normals: &normals,
                uvs: &uvs,
                indices: &indices,
                albedo_rgba: None,
                normal_rgba: None,
                srmf_rgba: None,
                authored_skin: None,
            },
            base_color_tint: [1.0; 4],
            alpha_cutoff: 0.0,
            is_hair_or_eyelash: false,
            is_eye: false,
        };
        let submeshes = [submesh];
        let baseline = gpu
            .render_persona_comparison_rgba(&dispatch, &submeshes, 64, 64)
            .expect("baseline comparison render must succeed");
        let lighting = PersonaStudioLightingOverride {
            key_direction: [0.0, 0.0, 1.0],
            key_intensity: 4.0,
            key_color: [1.0, 0.0, 0.0],
            fill_direction: [0.0, 1.0, 0.0],
            fill_intensity: 0.3,
            fill_color: [0.0, 1.0, 0.0],
            rim_direction: [-1.0, 0.0, 0.0],
            rim_intensity: 0.2,
            rim_color: [0.0, 0.0, 1.0],
            ambient_scale: 0.0,
            exposure: 1.1,
            black_background: true,
        };
        let modified = gpu
            .render_persona_comparison_with_lighting_rgba(&dispatch, &submeshes, 64, 64, &lighting)
            .expect("comparison lighting override render must succeed");
        assert_eq!(modified.len(), 64 * 64 * 4);
        assert_ne!(
            baseline, modified,
            "lighting override must alter the comparison render"
        );
        assert_eq!(
            &modified[0..3],
            &[0, 0, 0],
            "black_background must clear the corner"
        );
        assert_ne!(
            &baseline[0..3],
            &[0, 0, 0],
            "default Studio Obsidian backdrop is not pure black"
        );

        let mut invalid = lighting;
        invalid.key_direction = [0.0; 3];
        assert!(
            gpu.render_persona_comparison_with_lighting_rgba(
                &dispatch, &submeshes, 64, 64, &invalid
            )
            .is_err(),
            "a zero key direction must fail validation"
        );
    }

    #[test]
    fn wgpu_device_renders_multi_submesh_full_body_character() {
        let render_device = crate::WgpuRenderDevice::new_or_fallback();

        // Submesh 0: opaque body slab (y in [0.0, 1.4]).
        let body_positions = [
            Vec3::new(-0.22, 0.0, 0.08),
            Vec3::new(0.22, 0.0, 0.08),
            Vec3::new(0.22, 1.4, 0.08),
            Vec3::new(-0.22, 1.4, 0.08),
        ];
        let body_normals = [Vec3::Z; 4];
        let body_uvs = [
            Vec2::new(0.0, 1.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(0.0, 0.0),
        ];
        let body_indices = [0_u32, 1, 2, 0, 2, 3];
        let body_albedo = [212_u8, 166, 148, 255];

        // Submesh 1: opaque head quad (y in [1.4, 1.72]).
        let head_positions = [
            Vec3::new(-0.12, 1.4, 0.09),
            Vec3::new(0.12, 1.4, 0.09),
            Vec3::new(0.12, 1.72, 0.09),
            Vec3::new(-0.12, 1.72, 0.09),
        ];
        let head_normals = [Vec3::Z; 4];
        let head_uvs = body_uvs;
        let head_indices = [0_u32, 1, 2, 0, 2, 3];

        // Submesh 2: alpha-masked hair card overlapping upper head (2x2 RGBA: top opaque, bottom transparent).
        let hair_positions = [
            Vec3::new(-0.14, 1.54, 0.11),
            Vec3::new(0.14, 1.54, 0.11),
            Vec3::new(0.14, 1.78, 0.11),
            Vec3::new(-0.14, 1.78, 0.11),
        ];
        let hair_normals = [Vec3::Z; 4];
        let hair_uvs = body_uvs;
        let hair_indices = [0_u32, 1, 2, 0, 2, 3];
        let hair_albedo = [
            220_u8, 220, 220, 255, 220, 220, 220, 255, // top row opaque strand
            220, 220, 220, 0, 220, 220, 220, 0, // bottom row discarded by alpha_cutoff
        ];

        let skin_verts = pack_skin_optics_vertices(&[0.45; 12], &[0.75; 12]);
        let dispatch = PersonaGpuFrameDispatch::from_persona(
            &SkinComplexionParams::default(),
            PersonaLodTier::HeroLod0,
            &skin_verts,
            &[],
        );

        let submeshes = [
            PersonaCharacterSubmesh {
                mesh: PersonaMeshInput {
                    positions: &body_positions,
                    normals: &body_normals,
                    uvs: &body_uvs,
                    indices: &body_indices,
                    albedo_rgba: Some((&body_albedo, 1, 1)),
                    normal_rgba: None,
                    srmf_rgba: None,
                    authored_skin: None,
                },
                base_color_tint: [1.0, 1.0, 1.0, 1.0],
                alpha_cutoff: 0.0,
                is_hair_or_eyelash: false,
                is_eye: false,
            },
            PersonaCharacterSubmesh {
                mesh: PersonaMeshInput {
                    positions: &head_positions,
                    normals: &head_normals,
                    uvs: &head_uvs,
                    indices: &head_indices,
                    albedo_rgba: Some((&body_albedo, 1, 1)),
                    normal_rgba: None,
                    srmf_rgba: None,
                    authored_skin: None,
                },
                base_color_tint: [1.0, 0.98, 0.96, 1.0],
                alpha_cutoff: 0.0,
                is_hair_or_eyelash: false,
                is_eye: false,
            },
            PersonaCharacterSubmesh {
                mesh: PersonaMeshInput {
                    positions: &hair_positions,
                    normals: &hair_normals,
                    uvs: &hair_uvs,
                    indices: &hair_indices,
                    albedo_rgba: Some((&hair_albedo, 2, 2)),
                    normal_rgba: None,
                    srmf_rgba: None,
                    authored_skin: None,
                },
                base_color_tint: [0.08, 0.05, 0.04, 1.0],
                alpha_cutoff: 0.35,
                is_hair_or_eyelash: true,
                is_eye: false,
            },
        ];

        let (w, h) = (96_u32, 128_u32);
        let bytes = render_device
            .render_persona_character_offscreen_rgba(&dispatch, &submeshes, w, h)
            .expect("multi-submesh full-body character render must succeed");
        assert_eq!(bytes.len(), (w * h * 4) as usize);

        // Verify upper (hair/head), middle (body), and corner (backdrop) regions are all present
        // and distinct (alpha-masked hair didn't wipe out the head, full-body bounds are framed).
        let corner = &bytes[0..4];
        let body_px = |y: u32| -> &[u8] {
            let off = ((y * w + w / 2) * 4) as usize;
            &bytes[off..off + 4]
        };
        let has_lit_pixels = bytes.chunks_exact(4).any(|px| px != corner);
        assert!(
            has_lit_pixels,
            "multi-submesh render must contain shaded geometry"
        );
        let mid_body_differs = (35..95).any(|y| body_px(y) != corner);
        assert!(
            mid_body_differs,
            "body region must be framed inside 96x128 portrait"
        );
        let head_or_hair_differs = (8..40).any(|y| body_px(y) != corner);
        assert!(
            head_or_hair_differs,
            "head/hair region must be framed inside 96x128 portrait"
        );
        // Verify skin pixel is brighter than dark-tinted hair pixel.
        let max_mid_luma = (45..95)
            .map(|y| {
                let p = body_px(y);
                u32::from(p[0]) + u32::from(p[1]) + u32::from(p[2])
            })
            .max()
            .unwrap_or(0);
        let min_top_luma = (10..32)
            .filter(|&y| body_px(y) != corner)
            .map(|y| {
                let p = body_px(y);
                u32::from(p[0]) + u32::from(p[1]) + u32::from(p[2])
            })
            .min()
            .unwrap_or(u32::MAX);
        assert!(
            max_mid_luma > min_top_luma,
            "skin ({max_mid_luma}) should be brighter than dark-tinted hair ({min_top_luma})"
        );
    }

    #[test]
    fn with_garment_layers_orders_outermost_first_and_syncs_wetness() {
        let base = PersonaGpuFrameDispatch::default();
        assert!(base.fabric_layers.is_empty());
        assert!(base.garment_stencil_layers.is_empty());

        let mut dispatch = base.with_garment_layers(
            &[
                ("undershirt", FabricWeavePreset::LinenCrossHatch),
                ("shirt", FabricWeavePreset::DenimTwill),
                ("coat", FabricWeavePreset::WoolFelt),
            ],
            wgpu::TextureFormat::Depth24PlusStencil8,
            10,
        );

        assert_eq!(dispatch.garment_stencil_layers.len(), 3);
        assert_eq!(dispatch.fabric_layers.len(), 3);

        assert_eq!(dispatch.garment_stencil_layers[0].label, "coat");
        assert_eq!(dispatch.garment_stencil_layers[0].stencil_reference, 3);
        assert_eq!(dispatch.garment_stencil_layers[0].draw_order, 10);
        assert_eq!(
            dispatch.fabric_layers[0],
            FabricMaterialUniforms::from_preset(FabricWeavePreset::WoolFelt)
        );

        assert_eq!(dispatch.garment_stencil_layers[1].label, "shirt");
        assert_eq!(dispatch.garment_stencil_layers[1].stencil_reference, 2);
        assert_eq!(dispatch.garment_stencil_layers[1].draw_order, 11);
        assert_eq!(
            dispatch.fabric_layers[1],
            FabricMaterialUniforms::from_preset(FabricWeavePreset::DenimTwill)
        );

        assert_eq!(dispatch.garment_stencil_layers[2].label, "undershirt");
        assert_eq!(dispatch.garment_stencil_layers[2].stencil_reference, 1);
        assert_eq!(dispatch.garment_stencil_layers[2].draw_order, 12);
        assert_eq!(
            dispatch.fabric_layers[2],
            FabricMaterialUniforms::from_preset(FabricWeavePreset::LinenCrossHatch)
        );

        dispatch.sync_fabric_wetness(0.65);
        for layer in &dispatch.fabric_layers {
            assert!((layer.wet_seam_wrinkle_preset[0] - 0.65).abs() < 1e-6);
        }

        dispatch.sync_fabric_wetness(1.75);
        for layer in &dispatch.fabric_layers {
            assert!((layer.wet_seam_wrinkle_preset[0] - 1.0).abs() < 1e-6);
        }

        dispatch.sync_fabric_wetness(-0.25);
        for layer in &dispatch.fabric_layers {
            assert!((layer.wet_seam_wrinkle_preset[0] - 0.0).abs() < 1e-6);
        }
    }

    #[test]
    fn with_hair_appearance_preserves_defaults_and_clamps_inputs() {
        let base = PersonaGpuFrameDispatch::default();
        assert_eq!(
            base.hair_sheen.base_color,
            bevy_math::Vec3::new(0.38, 0.25, 0.18)
        );
        assert!((base.hair_sheen.melanin - 0.83).abs() < 1e-6);
        assert!((base.hair_redness - 0.24).abs() < 1e-6);

        let auburn = PersonaGpuFrameDispatch::from_persona(
            &SkinComplexionParams::default(),
            PersonaLodTier::HeroLod0,
            &[],
            &[],
        )
        .with_hair_appearance([0.58, 0.24, 0.12], 0.35, 0.90);
        assert_eq!(
            auburn.hair_sheen.base_color,
            bevy_math::Vec3::new(0.58, 0.24, 0.12)
        );
        assert!((auburn.hair_sheen.melanin - 0.35).abs() < 1e-6);
        assert!((auburn.hair_redness - 0.90).abs() < 1e-6);

        let clamped = auburn.with_hair_appearance([-0.2, 1.5, f32::NAN], 2.0, f32::INFINITY);
        assert_eq!(
            clamped.hair_sheen.base_color,
            bevy_math::Vec3::new(0.0, 1.0, 0.12)
        );
        assert!((clamped.hair_sheen.melanin - 1.0).abs() < 1e-6);
        assert!((clamped.hair_redness - 0.90).abs() < 1e-6);
    }

    #[test]
    fn character_offscreen_hair_appearance_produces_distinct_tints() {
        let device = crate::WgpuRenderDevice::new_or_fallback();
        let positions = vec![
            bevy_math::Vec3::new(-0.08, 1.52, 0.0),
            bevy_math::Vec3::new(0.08, 1.52, 0.0),
            bevy_math::Vec3::new(0.0, 1.72, 0.0),
        ];
        let normals = vec![bevy_math::Vec3::Z; 3];
        let uvs = vec![
            bevy_math::Vec2::new(0.0, 1.0),
            bevy_math::Vec2::new(1.0, 1.0),
            bevy_math::Vec2::new(0.5, 0.0),
        ];
        let indices = vec![0, 1, 2];
        let submesh = PersonaCharacterSubmesh {
            mesh: PersonaMeshInput {
                positions: &positions,
                normals: &normals,
                uvs: &uvs,
                indices: &indices,
                albedo_rgba: None,
                normal_rgba: None,
                srmf_rgba: None,
                authored_skin: None,
            },
            base_color_tint: [0.8, 0.7, 0.65, 1.0],
            alpha_cutoff: 0.0,
            is_hair_or_eyelash: false,
            is_eye: false,
        };
        let quad = HairCardQuad {
            positions: [
                bevy_math::Vec3::new(-0.06, 1.74, 0.04),
                bevy_math::Vec3::new(0.06, 1.74, 0.04),
                bevy_math::Vec3::new(0.06, 1.54, 0.04),
                bevy_math::Vec3::new(-0.06, 1.54, 0.04),
            ],
            uvs: [
                bevy_math::Vec2::new(0.0, 0.0),
                bevy_math::Vec2::new(1.0, 0.0),
                bevy_math::Vec2::new(1.0, 1.0),
                bevy_math::Vec2::new(0.0, 1.0),
            ],
            tangent: bevy_math::Vec3::NEG_Y,
            lock_id: 7,
        };
        let skin = SkinComplexionParams::default();
        let optics = vec![
            SkinOpticsVertex {
                scatter_radius_u8: 128,
                thickness_u8: 128,
            };
            positions.len()
        ];

        let auburn_dispatch = PersonaGpuFrameDispatch::from_persona(
            &skin,
            PersonaLodTier::HeroLod0,
            &optics,
            &[quad],
        )
        .with_hair_appearance([0.58, 0.24, 0.12], 0.35, 0.90);
        let black_dispatch = PersonaGpuFrameDispatch::from_persona(
            &skin,
            PersonaLodTier::HeroLod0,
            &optics,
            &[quad],
        )
        .with_hair_appearance([0.06, 0.05, 0.05], 0.95, 0.05);
        let silver_dispatch = PersonaGpuFrameDispatch::from_persona(
            &skin,
            PersonaLodTier::HeroLod0,
            &optics,
            &[quad],
        )
        .with_hair_appearance([0.72, 0.72, 0.74], 0.18, 0.05);

        let submeshes = [submesh];
        let auburn_px = device
            .render_persona_character_offscreen_rgba(&auburn_dispatch, &submeshes, 64, 64)
            .expect("auburn render succeeds");
        let black_px = device
            .render_persona_character_offscreen_rgba(&black_dispatch, &submeshes, 64, 64)
            .expect("black render succeeds");
        let silver_px = device
            .render_persona_character_offscreen_rgba(&silver_dispatch, &submeshes, 64, 64)
            .expect("silver render succeeds");

        assert_eq!(auburn_px.len(), 64 * 64 * 4);
        if device.device().is_some() {
            assert_ne!(
                auburn_px, black_px,
                "auburn and jet-black hair renders must differ"
            );
            assert_ne!(
                auburn_px, silver_px,
                "auburn and silver hair renders must differ"
            );
            assert_ne!(
                black_px, silver_px,
                "jet-black and silver hair renders must differ"
            );
            let avg_rgb = |rgba: &[u8]| -> (f32, f32, f32) {
                let mut r = 0.0_f64;
                let mut g = 0.0_f64;
                let mut b = 0.0_f64;
                let n = (rgba.len() / 4) as f64;
                for px in rgba.chunks_exact(4) {
                    r += f64::from(px[0]);
                    g += f64::from(px[1]);
                    b += f64::from(px[2]);
                }
                ((r / n) as f32, (g / n) as f32, (b / n) as f32)
            };
            let (ar, _ag, ab) = avg_rgb(&auburn_px);
            let (kr, kg, kb) = avg_rgb(&black_px);
            let (sr, sg, sb) = avg_rgb(&silver_px);
            assert!(
                ar - ab > sr - sb,
                "auburn ({ar:.2}, {ab:.2}) should be warmer than silver ({sr:.2}, {sb:.2})"
            );
            assert!(
                sr + sg + sb > kr + kg + kb,
                "silver ({sr:.2},{sg:.2},{sb:.2}) should be brighter than jet-black ({kr:.2},{kg:.2},{kb:.2})"
            );
        }
    }

    #[test]
    fn with_hair_texture_atlas_validates_and_renders_with_r2_and_sphere_ao() {
        assert!(PERSONA_HAIR_CARD_WGSL.contains("var t_hair_atlas: texture_2d<f32>"));
        assert!(PERSONA_HAIR_CARD_WGSL.contains("fn r2_dither_threshold"));
        assert!(PERSONA_HAIR_CARD_WGSL.contains("head_sphere_ao"));

        let atlas =
            foreplay_persona::HairCardTextureAtlas::bake_procedural_strand_atlas(128, 128, 2, 2);
        let skin = SkinComplexionParams::default();
        let bad = PersonaGpuFrameDispatch::new(&skin, PersonaLodTier::HeroLod0)
            .with_hair_texture_atlas(vec![0_u8; 8], 128, 128);
        assert!(bad.hair_texture_atlas.is_none());

        let quad = HairCardQuad {
            positions: [
                bevy_math::Vec3::new(-0.06, 1.74, 0.04),
                bevy_math::Vec3::new(0.06, 1.74, 0.04),
                bevy_math::Vec3::new(0.06, 1.54, 0.04),
                bevy_math::Vec3::new(-0.06, 1.54, 0.04),
            ],
            uvs: [
                bevy_math::Vec2::new(0.0, 0.0),
                bevy_math::Vec2::new(0.5, 0.0),
                bevy_math::Vec2::new(0.5, 0.5),
                bevy_math::Vec2::new(0.0, 0.5),
            ],
            tangent: bevy_math::Vec3::NEG_Y,
            lock_id: 3,
        };
        let positions = vec![
            bevy_math::Vec3::new(-0.08, 1.52, 0.0),
            bevy_math::Vec3::new(0.08, 1.52, 0.0),
            bevy_math::Vec3::new(0.0, 1.72, 0.0),
        ];
        let normals = vec![bevy_math::Vec3::Z; 3];
        let uvs = vec![
            bevy_math::Vec2::new(0.0, 1.0),
            bevy_math::Vec2::new(1.0, 1.0),
            bevy_math::Vec2::new(0.5, 0.0),
        ];
        let indices = vec![0, 1, 2];
        let submesh = PersonaCharacterSubmesh {
            mesh: PersonaMeshInput {
                positions: &positions,
                normals: &normals,
                uvs: &uvs,
                indices: &indices,
                albedo_rgba: None,
                normal_rgba: None,
                srmf_rgba: None,
                authored_skin: None,
            },
            base_color_tint: [0.8, 0.7, 0.65, 1.0],
            alpha_cutoff: 0.0,
            is_hair_or_eyelash: false,
            is_eye: false,
        };
        let optics = vec![
            SkinOpticsVertex {
                scatter_radius_u8: 128,
                thickness_u8: 128,
            };
            positions.len()
        ];

        let with_atlas = PersonaGpuFrameDispatch::from_persona(
            &skin,
            PersonaLodTier::HeroLod0,
            &optics,
            &[quad],
        )
        .with_hair_atlas_grid(2, 2)
        .with_hair_texture_atlas(atlas.rgba_data, atlas.width, atlas.height);
        assert!(with_atlas.hair_texture_atlas.is_some());

        let fallback = PersonaGpuFrameDispatch::from_persona(
            &skin,
            PersonaLodTier::HeroLod0,
            &optics,
            &[quad],
        )
        .with_hair_atlas_grid(2, 2);
        let device = crate::WgpuRenderDevice::new_or_fallback();
        let atlas_px = device
            .render_persona_character_offscreen_rgba(&with_atlas, &[submesh], 64, 64)
            .expect("atlas hair render succeeds");
        let fallback_px = device
            .render_persona_character_offscreen_rgba(
                &fallback,
                &[PersonaCharacterSubmesh {
                    mesh: PersonaMeshInput {
                        positions: &positions,
                        normals: &normals,
                        uvs: &uvs,
                        indices: &indices,
                        albedo_rgba: None,
                        normal_rgba: None,
                        srmf_rgba: None,
                        authored_skin: None,
                    },
                    base_color_tint: [0.8, 0.7, 0.65, 1.0],
                    alpha_cutoff: 0.0,
                    is_hair_or_eyelash: false,
                    is_eye: false,
                }],
                64,
                64,
            )
            .expect("fallback hair render succeeds");
        assert_eq!(atlas_px.len(), 64 * 64 * 4);
        if device.device().is_some() {
            assert_ne!(
                atlas_px, fallback_px,
                "baked t_hair_atlas render must differ from procedural fallback"
            );
        }
    }

    #[test]
    fn key_light_pcf_shadow_map_darkens_occluded_receiver_and_hair_casts_shadow() {
        assert_eq!(PERSONA_SHADOW_MAP_SIZE, 2048);
        assert!(PERSONA_MESH_SSS_WGSL.contains("var t_shadow_map: texture_depth_2d"));
        assert!(PERSONA_MESH_SSS_WGSL.contains("fn sample_persona_key_shadow_pcf"));
        assert!(PERSONA_HAIR_CARD_WGSL.contains("fn vs_persona_hair_card_shadow"));
        assert!(PERSONA_HAIR_CARD_WGSL.contains("fn fs_persona_hair_card_shadow"));

        let device = crate::WgpuRenderDevice::new_or_fallback();
        let (w, h) = (96_u32, 96_u32);

        // Large front-facing receiver wall centered at (0, 0.5, 0).
        let center = Vec3::new(0.0, 0.5, 0.0);
        let recv_positions = [
            Vec3::new(-0.55, 0.0, 0.0),
            Vec3::new(0.55, 0.0, 0.0),
            Vec3::new(0.55, 1.0, 0.0),
            Vec3::new(-0.55, 1.0, 0.0),
        ];
        let recv_normals = [Vec3::Z; 4];
        let recv_uvs = [
            Vec2::new(0.0, 1.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(0.0, 0.0),
        ];
        let quad_indices = [0_u32, 1, 2, 0, 2, 3];
        let skin_albedo = [218_u8, 178, 154, 255];

        // Compute the exact portrait key_dir by querying the same camera rig helper
        // using a symmetric dummy bound so both occluded & control runs share identical
        // bounding box, camera view_proj, and light_view_proj.
        let recv_only_sub = [PersonaCharacterSubmesh {
            mesh: PersonaMeshInput {
                positions: &recv_positions,
                normals: &recv_normals,
                uvs: &recv_uvs,
                indices: &quad_indices,
                albedo_rgba: Some((&skin_albedo, 1, 1)),
                normal_rgba: None,
                srmf_rgba: None,
                authored_skin: None,
            },
            base_color_tint: [1.0, 1.0, 1.0, 1.0],
            alpha_cutoff: 0.0,
            is_hair_or_eyelash: false,
            is_eye: false,
        }];
        let optics = pack_skin_optics_vertices(&[0.5; 12], &[0.75; 12]);
        let dispatch = PersonaGpuFrameDispatch::from_persona(
            &SkinComplexionParams::default(),
            PersonaLodTier::HeroLod0,
            &optics,
            &[],
        );
        let entry = PersonaLineupEntry {
            dispatch: &dispatch,
            submeshes: &recv_only_sub,
        };
        let (_, key_dir, _, _) = persona_character_portrait_camera(
            &[entry],
            w as f32 / h as f32,
            18.0,
            4.0,
            1.10,
            1.08,
            0.03,
        );
        let (lvp, shadow_params) =
            compute_key_light_shadow_ortho(&[entry], key_dir, PERSONA_SHADOW_MAP_SIZE);
        let c_clip = lvp * center.extend(1.0);
        assert!(
            c_clip.z >= 0.0 && c_clip.z <= 1.0 && shadow_params[0] == 1.0 / 2048.0,
            "ortho light_view_proj must map character center into [0, 1] depth, got z={}",
            c_clip.z
        );

        let build_occ_quad = |offset: Vec3, half: f32| -> [Vec3; 4] {
            let right = key_dir.cross(Vec3::Y).normalize_or(Vec3::X) * half;
            let up = right.cross(key_dir).normalize_or(Vec3::Y) * half;
            let c = center + offset;
            [
                c - right - up,
                c + right - up,
                c + right + up,
                c - right + up,
            ]
        };
        let occ_front = build_occ_quad(key_dir * 0.34, 0.14);
        let occ_behind = build_occ_quad(-key_dir * 0.34, 0.14);
        let occ_normals = [key_dir; 4];

        // Keep identical scene AABB across occluded & unoccluded runs via a tiny invisible
        // back-corner anchor matching the opposing quad's extents behind the receiver.
        let make_anchor = |pts: &[Vec3; 4]| -> Vec<Vec3> {
            let mut bmin = Vec3::splat(f32::INFINITY);
            let mut bmax = Vec3::splat(f32::NEG_INFINITY);
            for &p in pts {
                bmin = bmin.min(p);
                bmax = bmax.max(p);
            }
            vec![bmin, Vec3::new(bmin.x + 1e-4, bmin.y, bmin.z), bmax]
        };
        let anchor_front = make_anchor(&occ_front);
        let anchor_behind = make_anchor(&occ_behind);
        let anchor_normals = [Vec3::NEG_Z; 3];
        let anchor_uvs = [Vec2::ZERO; 3];
        let anchor_idx = [0_u32, 1, 2];

        let make_scene = |occ_pos: &[Vec3; 4], anchor_pos: &[Vec3]| -> Vec<u8> {
            let scene = [
                PersonaCharacterSubmesh {
                    mesh: PersonaMeshInput {
                        positions: &recv_positions,
                        normals: &recv_normals,
                        uvs: &recv_uvs,
                        indices: &quad_indices,
                        albedo_rgba: Some((&skin_albedo, 1, 1)),
                        normal_rgba: None,
                        srmf_rgba: None,
                        authored_skin: None,
                    },
                    base_color_tint: [1.0, 1.0, 1.0, 1.0],
                    alpha_cutoff: 0.0,
                    is_hair_or_eyelash: false,
                    is_eye: false,
                },
                PersonaCharacterSubmesh {
                    mesh: PersonaMeshInput {
                        positions: occ_pos,
                        normals: &occ_normals,
                        uvs: &recv_uvs,
                        indices: &quad_indices,
                        albedo_rgba: Some((&skin_albedo, 1, 1)),
                        normal_rgba: None,
                        srmf_rgba: None,
                        authored_skin: None,
                    },
                    base_color_tint: [1.0, 1.0, 1.0, 1.0],
                    alpha_cutoff: 0.0,
                    is_hair_or_eyelash: false,
                    is_eye: false,
                },
                PersonaCharacterSubmesh {
                    mesh: PersonaMeshInput {
                        positions: anchor_pos,
                        normals: &anchor_normals,
                        uvs: &anchor_uvs,
                        indices: &anchor_idx,
                        albedo_rgba: None,
                        normal_rgba: None,
                        srmf_rgba: None,
                        authored_skin: None,
                    },
                    base_color_tint: [1.0, 1.0, 1.0, 1.0],
                    alpha_cutoff: 0.0,
                    is_hair_or_eyelash: false,
                    is_eye: false,
                },
            ];
            device
                .render_persona_character_offscreen_rgba(&dispatch, &scene, w, h)
                .expect("shadow test render succeeds")
        };

        let unoccluded_px = make_scene(&occ_behind, &anchor_front);
        let occluded_px = make_scene(&occ_front, &anchor_behind);

        if device.device().is_some() {
            let center_patch_luma = |rgba: &[u8]| -> f64 {
                let mut sum = 0.0_f64;
                let mut count = 0_u64;
                for y in 42..54 {
                    for x in 42..54 {
                        let off = ((y * w + x) * 4) as usize;
                        sum += 0.2126 * f64::from(rgba[off])
                            + 0.7152 * f64::from(rgba[off + 1])
                            + 0.0722 * f64::from(rgba[off + 2]);
                        count += 1;
                    }
                }
                sum / count as f64
            };
            let lit_luma = center_patch_luma(&unoccluded_px);
            let shad_luma = center_patch_luma(&occluded_px);
            assert!(
                shad_luma < lit_luma * 0.72,
                "key-light occluder must measurably darken receiver center (unoccluded={lit_luma:.2}, occluded={shad_luma:.2})"
            );

            // Also verify active hair cards cast strand shadows onto the receiver in Pass 0.
            let hair_right = key_dir.cross(Vec3::Y).normalize_or(Vec3::X) * 0.14;
            let hair_up = hair_right.cross(key_dir).normalize_or(Vec3::Y) * 0.14;
            let hc = center + key_dir * 0.34;
            let hair_quad = HairCardQuad {
                positions: [
                    hc - hair_right + hair_up,
                    hc + hair_right + hair_up,
                    hc + hair_right - hair_up,
                    hc - hair_right - hair_up,
                ],
                uvs: [
                    Vec2::new(0.0, 0.0),
                    Vec2::new(1.0, 0.0),
                    Vec2::new(1.0, 1.0),
                    Vec2::new(0.0, 1.0),
                ],
                tangent: (-hair_up).normalize(),
                lock_id: 5,
            };
            let opaque_atlas = vec![255_u8; 4 * 4 * 4];
            let hair_dispatch = PersonaGpuFrameDispatch::from_persona(
                &SkinComplexionParams::default(),
                PersonaLodTier::HeroLod0,
                &optics,
                &[hair_quad],
            )
            .with_hair_texture_atlas(opaque_atlas, 4, 4);
            let hair_unoccluded_scene = [
                PersonaCharacterSubmesh {
                    mesh: PersonaMeshInput {
                        positions: &recv_positions,
                        normals: &recv_normals,
                        uvs: &recv_uvs,
                        indices: &quad_indices,
                        albedo_rgba: Some((&skin_albedo, 1, 1)),
                        normal_rgba: None,
                        srmf_rgba: None,
                        authored_skin: None,
                    },
                    base_color_tint: [1.0, 1.0, 1.0, 1.0],
                    alpha_cutoff: 0.0,
                    is_hair_or_eyelash: false,
                    is_eye: false,
                },
                PersonaCharacterSubmesh {
                    mesh: PersonaMeshInput {
                        positions: &occ_behind,
                        normals: &occ_normals,
                        uvs: &recv_uvs,
                        indices: &quad_indices,
                        albedo_rgba: Some((&skin_albedo, 1, 1)),
                        normal_rgba: None,
                        srmf_rgba: None,
                        authored_skin: None,
                    },
                    base_color_tint: [1.0, 1.0, 1.0, 1.0],
                    alpha_cutoff: 0.0,
                    is_hair_or_eyelash: false,
                    is_eye: false,
                },
                PersonaCharacterSubmesh {
                    mesh: PersonaMeshInput {
                        positions: &anchor_front,
                        normals: &anchor_normals,
                        uvs: &anchor_uvs,
                        indices: &anchor_idx,
                        albedo_rgba: None,
                        normal_rgba: None,
                        srmf_rgba: None,
                        authored_skin: None,
                    },
                    base_color_tint: [1.0, 1.0, 1.0, 1.0],
                    alpha_cutoff: 0.0,
                    is_hair_or_eyelash: false,
                    is_eye: false,
                },
            ];
            let hair_occluded_px = device
                .render_persona_character_offscreen_rgba(
                    &hair_dispatch,
                    &hair_unoccluded_scene,
                    w,
                    h,
                )
                .expect("hair shadow test render succeeds");
            let hair_shad_luma = center_patch_luma(&hair_occluded_px);
            assert!(
                hair_shad_luma < lit_luma * 0.75,
                "hair card in Pass 0 must cast shadow onto receiver center (unoccluded={lit_luma:.2}, hair_shadow={hair_shad_luma:.2})"
            );
        }
    }

    #[test]
    fn srmf_texture_modulates_roughness_cavity_and_flush_and_eye_routes_pass2c() {
        assert!(PERSONA_MESH_SSS_WGSL.contains("var t_srmf: texture_2d<f32>"));
        assert!(PERSONA_MESH_SSS_WGSL.contains("fn fs_persona_mesh_eye"));

        let device = crate::WgpuRenderDevice::new_or_fallback();
        let (w, h) = (96_u32, 96_u32);

        // Build a curved UV sphere patch so GGX specular peak + grazing Fresnel both appear.
        let stacks = 12_usize;
        let slices = 16_usize;
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut uvs = Vec::new();
        let mut indices = Vec::new();
        for lat in 0..=stacks {
            let v = lat as f32 / stacks as f32;
            let theta = v * std::f32::consts::PI;
            for lon in 0..=slices {
                let u = lon as f32 / slices as f32;
                let phi = u * std::f32::consts::TAU;
                let n = Vec3::new(
                    theta.sin() * phi.cos(),
                    theta.cos(),
                    theta.sin() * phi.sin(),
                )
                .normalize();
                positions.push(n * 0.25);
                normals.push(n);
                uvs.push(Vec2::new(u, v));
            }
        }
        let stride = slices + 1;
        for lat in 0..stacks {
            for lon in 0..slices {
                let i00 = (lat * stride + lon) as u32;
                let i01 = i00 + 1;
                let i10 = i00 + stride as u32;
                let i11 = i10 + 1;
                indices.extend_from_slice(&[i00, i01, i11, i00, i11, i10]);
            }
        }
        let optics =
            pack_skin_optics_vertices(&vec![0.55; positions.len()], &vec![0.65; positions.len()]);
        let complexion = SkinComplexionParams {
            melanin: 0.25,
            hemoglobin_flush: 0.65,
            oil_sheen: 0.70,
            sweat_amount: 0.0,
            ..Default::default()
        };
        let dispatch = PersonaGpuFrameDispatch::from_persona(
            &complexion,
            PersonaLodTier::HeroLod0,
            &optics,
            &[],
        );
        let albedo = [212_u8, 174, 152, 255];

        let render_srmf = |srmf: [u8; 4], is_eye: bool| -> Vec<u8> {
            let sub = PersonaCharacterSubmesh {
                mesh: PersonaMeshInput {
                    positions: &positions,
                    normals: &normals,
                    uvs: &uvs,
                    indices: &indices,
                    albedo_rgba: Some((&albedo, 1, 1)),
                    normal_rgba: None,
                    srmf_rgba: Some((&srmf, 1, 1)),
                    authored_skin: None,
                },
                base_color_tint: [1.0, 1.0, 1.0, 1.0],
                alpha_cutoff: 0.0,
                is_hair_or_eyelash: false,
                is_eye,
            };
            device
                .render_persona_character_offscreen_rgba(&dispatch, &[sub], w, h)
                .expect("SRMF sphere render succeeds")
        };

        let glossy = render_srmf([245, 28, 255, 128], false);
        let matte = render_srmf([40, 235, 255, 128], false);
        let open_cavity = render_srmf([128, 150, 255, 128], false);
        let deep_cavity = render_srmf([128, 150, 24, 128], false);
        let no_flush = render_srmf([128, 150, 255, 0], false);
        let full_flush = render_srmf([128, 150, 255, 255], false);
        let eye_render = render_srmf([128, 150, 255, 128], true);

        if device.device().is_some() {
            let max_luma = |rgba: &[u8]| -> u32 {
                rgba.chunks_exact(4)
                    .map(|px| u32::from(px[0]) + u32::from(px[1]) + u32::from(px[2]))
                    .max()
                    .unwrap_or(0)
            };
            let avg_rgb = |rgba: &[u8]| -> (f64, f64, f64) {
                let n = (rgba.len() / 4) as f64;
                let (mut r, mut g, mut b) = (0.0, 0.0, 0.0);
                for px in rgba.chunks_exact(4) {
                    r += f64::from(px[0]);
                    g += f64::from(px[1]);
                    b += f64::from(px[2]);
                }
                (r / n, g / n, b / n)
            };

            assert_ne!(glossy, matte, "SRMF spec/roughness must alter shading");
            assert!(
                max_luma(&glossy) > max_luma(&matte) + 25,
                "glossy SRMF ([245,28,255,128]) peak ({}) must exceed matte SRMF ([40,235,255,128]) peak ({})",
                max_luma(&glossy),
                max_luma(&matte)
            );

            let (or, og, ob) = avg_rgb(&open_cavity);
            let (dr, dg, db) = avg_rgb(&deep_cavity);
            assert!(
                dr + dg + db < (or + og + ob) * 0.85,
                "deep cavity SRMF AO must measurably darken render (open={:.2}, deep={:.2})",
                or + og + ob,
                dr + dg + db
            );

            let (nr, ng, nb) = avg_rgb(&no_flush);
            let (fr, fg, fb) = avg_rgb(&full_flush);
            assert!(
                (fr - fg) > (nr - ng) + 0.5 && (fr - fb) > (nr - nb) + 0.5,
                "high SRMF flush mask must increase redness vs zero flush (no=({nr:.2},{ng:.2},{nb:.2}), full=({fr:.2},{fg:.2},{fb:.2}))"
            );

            assert_ne!(
                eye_render, open_cavity,
                "is_eye=true must route through dedicated unblurred corneal eye shader in Pass 2c"
            );
        }
    }

    #[test]
    fn authored_metallic_fuzz_and_mfp_channels_are_consumed_by_the_skin_shader() {
        assert!(PERSONA_MESH_SSS_WGSL.contains("var t_authored_metallic: texture_2d<f32>"));
        assert!(PERSONA_MESH_SSS_WGSL.contains("var t_authored_fuzz: texture_2d<f32>"));
        assert!(PERSONA_MESH_SSS_WGSL.contains("var t_authored_mfp: texture_2d<f32>"));

        let device = crate::WgpuRenderDevice::new_or_fallback();
        let (w, h) = (96_u32, 96_u32);

        // Curved sphere patch: both near-facing and grazing pixels exist.
        let stacks = 12_usize;
        let slices = 16_usize;
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut uvs = Vec::new();
        let mut indices = Vec::new();
        for lat in 0..=stacks {
            let v = lat as f32 / stacks as f32;
            let theta = v * std::f32::consts::PI;
            for lon in 0..=slices {
                let u = lon as f32 / slices as f32;
                let phi = u * std::f32::consts::TAU;
                let n = Vec3::new(
                    theta.sin() * phi.cos(),
                    theta.cos(),
                    theta.sin() * phi.sin(),
                )
                .normalize();
                positions.push(n * 0.25);
                normals.push(n);
                uvs.push(Vec2::new(u, v));
            }
        }
        let stride = slices + 1;
        for lat in 0..stacks {
            for lon in 0..slices {
                let i00 = (lat * stride + lon) as u32;
                let i01 = i00 + 1;
                let i10 = i00 + stride as u32;
                let i11 = i10 + 1;
                indices.extend_from_slice(&[i00, i01, i11, i00, i11, i10]);
            }
        }
        let optics =
            pack_skin_optics_vertices(&vec![0.55; positions.len()], &vec![0.65; positions.len()]);
        let complexion = SkinComplexionParams {
            melanin: 0.25,
            hemoglobin_flush: 0.65,
            oil_sheen: 0.70,
            sweat_amount: 0.0,
            ..Default::default()
        };
        let dispatch = PersonaGpuFrameDispatch::from_persona(
            &complexion,
            PersonaLodTier::HeroLod0,
            &optics,
            &[],
        );
        let albedo = [212_u8, 174, 152, 255];
        let srmf = [128_u8, 168, 255, 128];
        let channel_zero = [0_u8; 4];
        let channel_one = [255_u8; 4];

        let render = |authored: Option<PersonaAuthoredSkinChannels<'_>>| -> Vec<u8> {
            let sub = PersonaCharacterSubmesh {
                mesh: PersonaMeshInput {
                    positions: &positions,
                    normals: &normals,
                    uvs: &uvs,
                    indices: &indices,
                    albedo_rgba: Some((&albedo, 1, 1)),
                    normal_rgba: None,
                    srmf_rgba: Some((&srmf, 1, 1)),
                    authored_skin: authored,
                },
                base_color_tint: [1.0, 1.0, 1.0, 1.0],
                alpha_cutoff: 0.0,
                is_hair_or_eyelash: false,
                is_eye: false,
            };
            device
                .render_persona_character_offscreen_rgba(&dispatch, &[sub], w, h)
                .expect("authored channel sphere render succeeds")
        };

        let base = render(None);
        let base_again = render(None);
        assert_eq!(base, base_again, "legacy path must be deterministic");

        // No authored data -> exact legacy output. An authored texture whose values are
        // the dielectric default (metallic 0, fuzz 0) also leaves the legacy output equal:
        // the 0 is a consumed authored value, not an absent channel.
        let no_channels = render(Some(PersonaAuthoredSkinChannels::default()));
        assert_eq!(
            base, no_channels,
            "authored_skin with all None must equal legacy"
        );
        let metallic_zero = render(Some(PersonaAuthoredSkinChannels {
            metallic_rgba: Some((&channel_zero, 1, 1)),
            ..Default::default()
        }));
        assert_eq!(
            base, metallic_zero,
            "authored metallic=0 (T_Body_SRMF.B) must take the dielectric path unchanged"
        );
        let fuzz_zero = render(Some(PersonaAuthoredSkinChannels {
            fuzz_rgba: Some((&channel_zero, 1, 1)),
            ..Default::default()
        }));
        assert_eq!(base, fuzz_zero, "authored fuzz=0 must equal legacy");
        let mfp_white = render(Some(PersonaAuthoredSkinChannels {
            mean_free_path_rgba: Some((&channel_one, 1, 1)),
            ..Default::default()
        }));
        assert_eq!(base, mfp_white, "authored MFP scale=1.0 must equal legacy");

        let mean_luma = |rgba: &[u8]| -> f64 {
            rgba.chunks_exact(4)
                .map(|px| {
                    0.2126 * f64::from(px[0])
                        + 0.7152 * f64::from(px[1])
                        + 0.0722 * f64::from(px[2])
                })
                .sum::<f64>()
                / (rgba.len() / 4) as f64
        };
        let changed_pixels = |a: &[u8], b: &[u8]| -> usize {
            a.chunks_exact(4)
                .zip(b.chunks_exact(4))
                .filter(|(p, q)| p[..3] != q[..3])
                .count()
        };

        if device.device().is_some() {
            let metallic_one = render(Some(PersonaAuthoredSkinChannels {
                metallic_rgba: Some((&channel_one, 1, 1)),
                ..Default::default()
            }));
            let metal_changed = changed_pixels(&base, &metallic_one);
            assert!(
                metal_changed > 500,
                "authored metallic=1 must change the skin shading (changed {metal_changed} px)"
            );
            assert!(
                mean_luma(&metallic_one) < mean_luma(&base) - 1.0,
                "metallic=1 removes the diffuse albedo lobe (base {:.2}, metallic {:.2})",
                mean_luma(&base),
                mean_luma(&metallic_one)
            );

            let fuzz_one = render(Some(PersonaAuthoredSkinChannels {
                fuzz_rgba: Some((&channel_one, 1, 1)),
                ..Default::default()
            }));
            let fuzz_changed = changed_pixels(&base, &fuzz_one);
            assert!(
                fuzz_changed > 200,
                "authored fuzz=1 must add a visible grazing sheen (changed {fuzz_changed} px)"
            );
            assert!(
                mean_luma(&fuzz_one) > mean_luma(&base) + 0.05,
                "fuzz=1 must raise luminance (base {:.2}, fuzz {:.2})",
                mean_luma(&base),
                mean_luma(&fuzz_one)
            );

            let mfp_zero = render(Some(PersonaAuthoredSkinChannels {
                mean_free_path_rgba: Some((&channel_zero, 1, 1)),
                ..Default::default()
            }));
            let mfp_changed = changed_pixels(&base, &mfp_zero);
            assert!(
                mfp_changed > 100,
                "authored MFP=0 must change the scatter weight (changed {mfp_changed} px)"
            );

            println!(
                "authored skin channels: metallic changed {metal_changed} px (mean luma {:.2} -> {:.2}); fuzz changed {fuzz_changed} px (mean luma {:.2} -> {:.2}); mfp=0 changed {mfp_changed} px",
                mean_luma(&base),
                mean_luma(&metallic_one),
                mean_luma(&base),
                mean_luma(&fuzz_one),
            );

            let combined = render(Some(PersonaAuthoredSkinChannels {
                metallic_rgba: Some((&channel_one, 1, 1)),
                fuzz_rgba: Some((&channel_one, 1, 1)),
                mean_free_path_rgba: Some((&channel_zero, 1, 1)),
            }));
            assert_ne!(combined, base);
            assert_ne!(combined, metallic_one);
            assert_ne!(combined, fuzz_one);
            assert_ne!(combined, mfp_zero);
        }
    }

    #[test]
    fn hero_strands_and_eye_pass_render_in_pass2c_without_validation_errors() {
        let base_default = PersonaGpuFrameDispatch::default();
        assert!(base_default.hero_strands.is_empty());
        assert!(base_default.hero_hair_voxel_grid.is_none());

        let base_new = PersonaGpuFrameDispatch::new(
            &SkinComplexionParams::default(),
            PersonaLodTier::HeroLod0,
        );
        assert!(base_new.hero_strands.is_empty());
        assert!(base_new.hero_hair_voxel_grid.is_none());

        let strands: Vec<HairStrand> = (0..12)
            .map(|i| {
                let x = (i as f32 - 5.5) * 0.018;
                HairStrand {
                    root_pos: Vec3::new(x, 0.22, 0.06),
                    root_normal: Vec3::new(0.0, 0.8, 0.6).normalize(),
                    control_points: vec![
                        Vec3::new(x * 1.05, 0.14, 0.18),
                        Vec3::new(x * 1.1, 0.02, 0.24),
                        Vec3::new(x * 1.08, -0.10, 0.26),
                    ],
                    widths: vec![0.0004, 0.00035, 0.0003, 0.0002],
                    tint: Vec3::ONE,
                }
            })
            .collect();
        let grid = HairVolumeVoxelGrid::new(
            Vec3::new(-0.25, -0.25, -0.25),
            Vec3::new(0.25, 0.30, 0.35),
            [4, 4, 4],
            0.25,
            8.0,
        );

        let without_strands = PersonaGpuFrameDispatch::from_persona(
            &SkinComplexionParams::default(),
            PersonaLodTier::HeroLod0,
            &[],
            &[],
        );
        assert!(without_strands.hero_strands.is_empty());
        assert!(without_strands.hero_hair_voxel_grid.is_none());

        let with_strands = without_strands
            .clone()
            .with_hair_appearance([0.85, 0.62, 0.28], 0.25, 0.35)
            .with_hero_strands(strands.clone(), Some(grid.clone()));
        assert_eq!(with_strands.hero_strands.len(), strands.len());
        assert!(with_strands.hero_hair_voxel_grid.is_some());

        // Off-center eyeball sphere verifies character-world -> eye-local mapping.
        let eye_center = Vec3::new(0.08, 0.04, 0.02);
        let eye_r = 0.12;
        let stacks = 8_usize;
        let slices = 12_usize;
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut uvs = Vec::new();
        let mut indices = Vec::new();
        for lat in 0..=stacks {
            let v = lat as f32 / stacks as f32;
            let theta = v * std::f32::consts::PI;
            for lon in 0..=slices {
                let u = lon as f32 / slices as f32;
                let phi = u * std::f32::consts::TAU;
                let n = Vec3::new(
                    theta.sin() * phi.cos(),
                    theta.cos(),
                    theta.sin() * phi.sin(),
                )
                .normalize();
                positions.push(eye_center + n * eye_r);
                normals.push(n);
                uvs.push(Vec2::new(u, v));
            }
        }
        let stride = slices + 1;
        for lat in 0..stacks {
            for lon in 0..slices {
                let i00 = (lat * stride + lon) as u32;
                let i01 = i00 + 1;
                let i10 = i00 + stride as u32;
                let i11 = i10 + 1;
                indices.extend_from_slice(&[i00, i01, i11, i00, i11, i10]);
            }
        }

        let sub = PersonaCharacterSubmesh {
            mesh: PersonaMeshInput {
                positions: &positions,
                normals: &normals,
                uvs: &uvs,
                indices: &indices,
                albedo_rgba: None,
                normal_rgba: None,
                srmf_rgba: None,
                authored_skin: None,
            },
            base_color_tint: [1.0, 1.0, 1.0, 1.0],
            alpha_cutoff: 0.0,
            is_hair_or_eyelash: false,
            is_eye: true,
        };

        let subs = [sub];
        let device = crate::WgpuRenderDevice::new_or_fallback();
        let img_no_strands = device
            .render_persona_character_offscreen_rgba(&without_strands, &subs, 96, 96)
            .expect("PersonaEyeGpuPass offscreen render succeeds without hero strands");
        let img_with_strands = device
            .render_persona_character_offscreen_rgba(&with_strands, &subs, 96, 96)
            .expect("PersonaEyeGpuPass + PersonaHeroStrandPass offscreen render succeeds");
        if device.device().is_some() {
            assert_ne!(
                img_with_strands, img_no_strands,
                "PersonaHeroStrandPass must composite hero strands before Pass 3 ACES tone mapping"
            );
            let mut fine_strands = with_strands;
            fine_strands.hero_strand_radii_m = [0.00001, 0.00007];
            let img_fine_strands = device
                .render_persona_character_offscreen_rgba(&fine_strands, &subs, 96, 96)
                .expect("custom fine-fiber radii render");
            assert_ne!(
                img_fine_strands, img_with_strands,
                "the draw must honor strand radius bounds"
            );
        }
    }

    #[test]
    fn eye_look_override_changes_eye_pass_and_default_keeps_legacy_values() {
        let mut dispatch = PersonaGpuFrameDispatch::from_persona(
            &SkinComplexionParams::default(),
            PersonaLodTier::HeroLod0,
            &[],
            &[],
        );
        assert!(
            dispatch.eye_look.is_none(),
            "default dispatch keeps legacy eye values"
        );
        dispatch.eye_iris_rgb = Some([0.193, 0.0646, 0.0059]);

        let eye_center = Vec3::new(0.08, 0.04, 0.02);
        let eye_r = 0.12;
        let (stacks, slices) = (6_usize, 8_usize);
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut uvs = Vec::new();
        let mut indices = Vec::new();
        for lat in 0..=stacks {
            let v = lat as f32 / stacks as f32;
            let theta = v * std::f32::consts::PI;
            for lon in 0..=slices {
                let u = lon as f32 / slices as f32;
                let phi = u * std::f32::consts::TAU;
                let n = Vec3::new(
                    theta.sin() * phi.cos(),
                    theta.cos(),
                    theta.sin() * phi.sin(),
                )
                .normalize();
                positions.push(eye_center + n * eye_r);
                normals.push(n);
                uvs.push(Vec2::new(u, v));
            }
        }
        let stride = slices + 1;
        for lat in 0..stacks {
            for lon in 0..slices {
                let i00 = (lat * stride + lon) as u32;
                let i01 = i00 + 1;
                let i10 = i00 + stride as u32;
                let i11 = i10 + 1;
                indices.extend_from_slice(&[i00, i01, i11, i00, i11, i10]);
            }
        }
        let sub = || PersonaCharacterSubmesh {
            mesh: PersonaMeshInput {
                positions: &positions,
                normals: &normals,
                uvs: &uvs,
                indices: &indices,
                albedo_rgba: None,
                normal_rgba: None,
                srmf_rgba: None,
                authored_skin: None,
            },
            base_color_tint: [1.0, 1.0, 1.0, 1.0],
            alpha_cutoff: 0.0,
            is_hair_or_eyelash: false,
            is_eye: true,
        };
        let device = crate::WgpuRenderDevice::new_or_fallback();
        let legacy = device
            .render_persona_character_offscreen_rgba(&dispatch, &[sub()], 96, 96)
            .expect("legacy eye pass renders");
        let mut looked = dispatch.clone();
        looked.eye_look = Some(PersonaEyeLookOverride {
            pupil_dilation: 0.955,
            limbus_darkening: 0.775,
            sclera_tint_rgb: [0.878, 0.837, 0.817],
            iris_fiber_contrast: 0.9998,
            eyelid_aperture: [0.62, -0.54, 0.24, 0.65],
            iris_rim_darkening: 0.0,
            iris_collarette: 0.44,
            cornea_specular_gain: 1.0,
            socket_ao: 0.0,
            shadow_occlusion: 0.0,
            iris_detail: 0.0,
            iris_authored: None,
            eye_normal_strength: 0.0,
        });
        let overridden = device
            .render_persona_character_offscreen_rgba(&looked, &[sub()], 96, 96)
            .expect("eye-look override renders");
        if device.device().is_some() {
            assert_ne!(
                legacy, overridden,
                "authored eye-look override must reach the Pass 2c eye uniforms"
            );
            // None must reproduce the legacy result byte for byte.
            let mut explicit_none = dispatch.clone();
            explicit_none.eye_look = None;
            let same = device
                .render_persona_character_offscreen_rgba(&explicit_none, &[sub()], 96, 96)
                .expect("explicit None eye pass renders");
            assert_eq!(legacy, same);
        }
    }
    #[test]
    fn eye_refined_shading_override_changes_procedural_eye_pass() {
        let mut dispatch = PersonaGpuFrameDispatch::from_persona(
            &SkinComplexionParams::default(),
            PersonaLodTier::HeroLod0,
            &[],
            &[],
        );
        dispatch.eye_iris_rgb = Some([0.193, 0.0646, 0.0059]);

        let eye_center = Vec3::new(0.08, 0.04, 0.02);
        let eye_r = 0.12;
        let (stacks, slices) = (6_usize, 8_usize);
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut uvs = Vec::new();
        let mut indices = Vec::new();
        for lat in 0..=stacks {
            let v = lat as f32 / stacks as f32;
            let theta = v * std::f32::consts::PI;
            for lon in 0..=slices {
                let u = lon as f32 / slices as f32;
                let phi = u * std::f32::consts::TAU;
                let n = Vec3::new(
                    theta.sin() * phi.cos(),
                    theta.cos(),
                    theta.sin() * phi.sin(),
                )
                .normalize();
                positions.push(eye_center + n * eye_r);
                normals.push(n);
                uvs.push(Vec2::new(u, v));
            }
        }
        let stride = slices + 1;
        for lat in 0..stacks {
            for lon in 0..slices {
                let i00 = (lat * stride + lon) as u32;
                let i01 = i00 + 1;
                let i10 = i00 + stride as u32;
                let i11 = i10 + 1;
                indices.extend_from_slice(&[i00, i01, i11, i00, i11, i10]);
            }
        }
        let sub = || PersonaCharacterSubmesh {
            mesh: PersonaMeshInput {
                positions: &positions,
                normals: &normals,
                uvs: &uvs,
                indices: &indices,
                albedo_rgba: None,
                normal_rgba: None,
                srmf_rgba: None,
                authored_skin: None,
            },
            base_color_tint: [1.0, 1.0, 1.0, 1.0],
            alpha_cutoff: 0.0,
            is_hair_or_eyelash: false,
            is_eye: true,
        };
        let device = crate::WgpuRenderDevice::new_or_fallback();
        let legacy = device
            .render_persona_character_offscreen_rgba(&dispatch, &[sub()], 96, 96)
            .expect("legacy procedural eye pass renders");
        let mut refined = dispatch.clone();
        refined.eye_look = Some(PersonaEyeLookOverride {
            pupil_dilation: 0.22,
            limbus_darkening: 0.775,
            sclera_tint_rgb: [0.55, 0.47, 0.42],
            iris_fiber_contrast: 0.9998,
            eyelid_aperture: [0.302, -0.470, 0.387, 0.42],
            iris_rim_darkening: 0.5,
            iris_collarette: 0.15,
            cornea_specular_gain: 0.45,
            socket_ao: 0.0,
            shadow_occlusion: 0.0,
            iris_detail: 0.0,
            iris_authored: None,
            eye_normal_strength: 0.0,
        });
        let refined_img = device
            .render_persona_character_offscreen_rgba(&refined, &[sub()], 96, 96)
            .expect("refined eye shading renders");
        if device.device().is_some() {
            assert_ne!(
                legacy, refined_img,
                "eyelid aperture, iris rim darkening/collarette and specular gain must reach the eye shader"
            );
            // The eyelid aperture alone must also change shading (it moves the
            // upper-lid cast-shadow arc onto the visible eyeball).
            let mut aperture_only = dispatch.clone();
            aperture_only.eye_look = Some(PersonaEyeLookOverride {
                pupil_dilation: 0.22,
                limbus_darkening: 0.28,
                sclera_tint_rgb: [0.71, 0.68, 0.63],
                iris_fiber_contrast: 0.35,
                eyelid_aperture: [0.302, -0.470, 0.387, 0.42],
                iris_rim_darkening: 0.0,
                iris_collarette: 0.44,
                cornea_specular_gain: 1.0,
                socket_ao: 0.0,
                shadow_occlusion: 0.0,
                iris_detail: 0.0,
                iris_authored: None,
                eye_normal_strength: 0.0,
            });
            let aperture_img = device
                .render_persona_character_offscreen_rgba(&aperture_only, &[sub()], 96, 96)
                .expect("eyelid aperture calibration renders");
            assert_ne!(legacy, aperture_img);

            // Round 14: turning on the eye shadow-map occlusion changes the
            // procedural eye pass; with no occluders in this tiny scene it is
            // the self-shadow/bias path being exercised (default stays off).
            let mut shadowed = refined.clone();
            shadowed.eye_look.as_mut().unwrap().shadow_occlusion = 1.0;
            let shadow_img = device
                .render_persona_character_offscreen_rgba(&shadowed, &[sub()], 96, 96)
                .expect("shadow-occluded eye pass renders");
            assert_ne!(
                refined_img, shadow_img,
                "shadow_occlusion must reach the eye key-shadow PCF"
            );
            let mut default_off = refined.clone();
            default_off.eye_look.as_mut().unwrap().shadow_occlusion = 0.0;
            let off_img = device
                .render_persona_character_offscreen_rgba(&default_off, &[sub()], 96, 96)
                .expect("shadow-off eye pass renders");
            assert_eq!(refined_img, off_img);

            // Round 18: owned procedural iris detail is opt-in; 0 must equal
            // the previously verified refined eye, 1 must reach the shader.
            let mut iris_detail = refined.clone();
            iris_detail.eye_look.as_mut().unwrap().iris_detail = 1.0;
            let iris_img = device
                .render_persona_character_offscreen_rgba(&iris_detail, &[sub()], 96, 96)
                .expect("iris-detail eye pass renders");
            assert_ne!(
                refined_img, iris_img,
                "iris_detail must reach the enhanced fibre pattern"
            );
            let mut iris_off = refined.clone();
            iris_off.eye_look.as_mut().unwrap().iris_detail = 0.0;
            let iris_off_img = device
                .render_persona_character_offscreen_rgba(&iris_off, &[sub()], 96, 96)
                .expect("iris-detail-off eye pass renders");
            assert_eq!(refined_img, iris_off_img);
        }
    }

    #[test]
    fn micro_normal_variance_toggle_changes_roughness_response_and_defaults_off() {
        let device = crate::WgpuRenderDevice::new_or_fallback();
        let positions = [
            Vec3::new(-0.5, 1.0, 0.0),
            Vec3::new(0.5, 1.0, 0.0),
            Vec3::new(0.5, 1.5, 0.0),
            Vec3::new(-0.5, 1.5, 0.0),
        ];
        let normals = [Vec3::Z; 4];
        let uvs = [
            Vec2::new(0.0, 1.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(0.0, 0.0),
        ];
        let indices = [0_u32, 1, 2, 0, 2, 3];
        // A high-frequency unit normal map whose hardware-box mips shorten the
        // average normal (the same mechanism the authored T_SkinMicro3_N uses).
        let (nw, nh) = (256_u32, 256_u32);
        let mut normal_px = Vec::with_capacity((nw * nh * 4) as usize);
        for y in 0..nh {
            for x in 0..nw {
                let nx = (x as f32 * 0.61 + y as f32 * 0.19).sin() * 0.8;
                let ny = (y as f32 * 0.53 - x as f32 * 0.23).cos() * 0.8;
                let nz = 1.0_f32;
                let inv = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt();
                normal_px.push(((nx * inv * 0.5 + 0.5) * 255.0).round() as u8);
                normal_px.push(((ny * inv * 0.5 + 0.5) * 255.0).round() as u8);
                normal_px.push(((nz * inv * 0.5 + 0.5) * 255.0).round() as u8);
                normal_px.push(255);
            }
        }
        let albedo_px = [214_u8, 170, 146, 255];
        let srmf_px = [128_u8, 168, 255, 128];
        let dispatch = PersonaGpuFrameDispatch::from_persona(
            &SkinComplexionParams {
                scatter_radius_mm: 2.0,
                oil_sheen: 0.22,
                ..Default::default()
            },
            PersonaLodTier::HeroLod0,
            &[],
            &[],
        );
        assert!(
            !dispatch.micro_normal_variance,
            "S8 must default off so all existing dispatches keep their bytes"
        );
        let subs = [PersonaCharacterSubmesh {
            mesh: PersonaMeshInput {
                positions: &positions,
                normals: &normals,
                uvs: &uvs,
                indices: &indices,
                albedo_rgba: Some((&albedo_px, 1, 1)),
                normal_rgba: Some((&normal_px, nw, nh)),
                srmf_rgba: Some((&srmf_px, 1, 1)),
                authored_skin: None,
            },
            base_color_tint: [1.0; 4],
            alpha_cutoff: 0.0,
            is_hair_or_eyelash: false,
            is_eye: false,
        }];
        let without = device
            .render_persona_character_offscreen_rgba(&dispatch, &subs, 128, 128)
            .expect("S8-off render");
        let mut with_variance = dispatch.clone();
        with_variance.micro_normal_variance = true;
        let with = device
            .render_persona_character_offscreen_rgba(&with_variance, &subs, 128, 128)
            .expect("S8-on render");
        assert_ne!(
            without, with,
            "toggling S8 micro-normal variance must reach the roughness path"
        );
    }

    #[test]
    fn sss_bilateral_blocks_depth_edge_bleed() {
        let device = crate::WgpuRenderDevice::new_or_fallback();
        if device.device().is_none() {
            return;
        }
        let (w, h) = (128_u32, 128_u32);
        let quad = |x0: f32, x1: f32, z: f32| -> (Vec<Vec3>, Vec<Vec3>, Vec<Vec2>, Vec<u32>) {
            let y0 = -0.14_f32;
            let y1 = 0.14_f32;
            (
                vec![
                    Vec3::new(x0, y0, z),
                    Vec3::new(x1, y0, z),
                    Vec3::new(x1, y1, z),
                    Vec3::new(x0, y1, z),
                ],
                vec![Vec3::Z; 4],
                vec![
                    Vec2::new(0.0, 1.0),
                    Vec2::new(1.0, 1.0),
                    Vec2::new(1.0, 0.0),
                    Vec2::new(0.0, 0.0),
                ],
                vec![0, 1, 2, 0, 2, 3],
            )
        };
        let bright_albedo = [245_u8, 224, 212, 255];
        let dark_albedo = [38_u8, 26, 22, 255];
        let matte_srmf = [0_u8, 250, 255, 128];
        let complexion = SkinComplexionParams {
            scatter_radius_mm: 3.5,
            oil_sheen: 0.0,
            sweat_amount: 0.0,
            ..Default::default()
        };
        let make_dispatch = |tier: PersonaLodTier| {
            let optics = pack_skin_optics_vertices(&[1.0; 8], &[0.5; 8]);
            PersonaGpuFrameDispatch::from_persona(&complexion, tier, &optics, &[])
        };
        let render_pair = |z_front: f32, sss_on: bool| -> Vec<u8> {
            let (fp, fn_, fu, fi) = quad(-0.14, 0.0, z_front);
            let (bp, bn, bu, bi) = quad(0.0, 0.14, 0.0);
            let mut dispatch = make_dispatch(PersonaLodTier::HeroLod0);
            if !sss_on {
                dispatch.lod_budget.sss_taps = 0;
            }
            let subs = [
                PersonaCharacterSubmesh {
                    mesh: PersonaMeshInput {
                        positions: &fp,
                        normals: &fn_,
                        uvs: &fu,
                        indices: &fi,
                        albedo_rgba: Some((&bright_albedo, 1, 1)),
                        normal_rgba: None,
                        srmf_rgba: Some((&matte_srmf, 1, 1)),
                        authored_skin: None,
                    },
                    base_color_tint: [1.0; 4],
                    alpha_cutoff: 0.0,
                    is_hair_or_eyelash: false,
                    is_eye: false,
                },
                PersonaCharacterSubmesh {
                    mesh: PersonaMeshInput {
                        positions: &bp,
                        normals: &bn,
                        uvs: &bu,
                        indices: &bi,
                        albedo_rgba: Some((&dark_albedo, 1, 1)),
                        normal_rgba: None,
                        srmf_rgba: Some((&matte_srmf, 1, 1)),
                        authored_skin: None,
                    },
                    base_color_tint: [1.0; 4],
                    alpha_cutoff: 0.0,
                    is_hair_or_eyelash: false,
                    is_eye: false,
                },
            ];
            device
                .render_persona_character_view_rgba(
                    &dispatch,
                    &subs,
                    [w, h],
                    [0.0, 0.0],
                    None,
                    &[],
                )
                .expect("bilateral SSS depth-edge render succeeds")
        };

        let luma = |rgba: &[u8], x: usize, y: usize| -> f64 {
            let i = (y * w as usize + x) * 4;
            0.2126 * f64::from(rgba[i])
                + 0.7152 * f64::from(rgba[i + 1])
                + 0.0722 * f64::from(rgba[i + 2])
        };

        let row = (h / 2) as usize;
        let coplanar_no_sss = render_pair(0.0, false);
        let coplanar_sss = render_pair(0.0, true);
        let step_no_sss = render_pair(0.05, false);
        let step_sss = render_pair(0.05, true);

        // Locate the bright->dark transition column from the unblurred renders.
        let find_edge = |img: &[u8]| -> usize {
            let mut best_x = w as usize / 2;
            let mut best_drop = -1.0_f64;
            for x in 16..(w as usize - 16) {
                let drop = luma(img, x, row) - luma(img, x + 1, row);
                if drop > best_drop {
                    best_drop = drop;
                    best_x = x;
                }
            }
            best_x
        };
        let coplanar_edge = find_edge(&coplanar_no_sss);
        let step_edge = find_edge(&step_no_sss);

        let coplanar_bleed =
            (luma(&coplanar_sss, coplanar_edge + 1, row) - luma(&coplanar_no_sss, coplanar_edge + 1, row)).abs()
                + (luma(&coplanar_sss, coplanar_edge + 2, row) - luma(&coplanar_no_sss, coplanar_edge + 2, row)).abs();
        let step_bleed =
            (luma(&step_sss, step_edge + 1, row) - luma(&step_no_sss, step_edge + 1, row)).abs()
                + (luma(&step_sss, step_edge + 2, row) - luma(&step_no_sss, step_edge + 2, row)).abs();

        // Check silhouette edge against Studio Obsidian background (no halo on background,
        // no black bleed into bright front skin quad).
        let bg_diff = (0..w as usize)
            .filter(|&x| luma(&step_no_sss, x, 2) < 60.0)
            .map(|x| (luma(&step_sss, x, 2) - luma(&step_no_sss, x, 2)).abs())
            .fold(0.0_f64, f64::max);
        let mut sil_left = 1_usize;
        while sil_left < w as usize - 1 && luma(&step_no_sss, sil_left, row) < 110.0 {
            sil_left += 1;
        }
        assert!(
            sil_left > 1 && sil_left < w as usize / 2,
            "failed to locate bright front quad left silhouette (sil_left={sil_left})"
        );
        let sil_bg_halo = (luma(&step_sss, sil_left - 1, row) - luma(&step_no_sss, sil_left - 1, row)).abs();
        let sil_skin_drop = (luma(&step_sss, sil_left, row) - luma(&step_no_sss, sil_left, row)).abs();

        println!(
            "bilateral SSS edge test: coplanar_bleed={coplanar_bleed:.2}, step_5cm_bleed={step_bleed:.2}, sil_bg_halo={sil_bg_halo:.2}, sil_skin_drop={sil_skin_drop:.2}, bg_diff={bg_diff:.2}"
        );
        assert!(
            coplanar_bleed > 8.0,
            "SSS must actively blur across continuous same-depth skin (coplanar_bleed={coplanar_bleed:.2})"
        );
        assert!(
            step_bleed <= 2.0,
            "bilateral depth rejection must block cross-edge bleed across 5 cm step (step_bleed={step_bleed:.2}, coplanar_bleed={coplanar_bleed:.2})"
        );
        assert!(
            step_bleed < coplanar_bleed * 0.15,
            "5 cm depth step bleed ({step_bleed:.2}) must be < 15% of coplanar bleed ({coplanar_bleed:.2})"
        );
        assert!(
            sil_bg_halo <= 0.5 && sil_skin_drop <= 2.0 && bg_diff <= 0.5,
            "silhouette must have zero haloing and zero background bleed (sil_bg_halo={sil_bg_halo:.2}, sil_skin_drop={sil_skin_drop:.2}, bg_diff={bg_diff:.2})"
        );
    }

    #[test]
    fn sss_preserves_crisp_specular_lobe() {
        let device = crate::WgpuRenderDevice::new_or_fallback();
        if device.device().is_none() {
            return;
        }
        let (w, h) = (128_u32, 128_u32);
        let stacks = 20_usize;
        let slices = 24_usize;
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut uvs = Vec::new();
        let mut indices = Vec::new();
        for lat in 0..=stacks {
            let v = lat as f32 / stacks as f32;
            let theta = v * std::f32::consts::PI;
            for lon in 0..=slices {
                let u = lon as f32 / slices as f32;
                let phi = u * std::f32::consts::TAU;
                let n = Vec3::new(
                    theta.sin() * phi.cos(),
                    theta.cos(),
                    theta.sin() * phi.sin(),
                )
                .normalize();
                positions.push(n * 0.25);
                normals.push(n);
                uvs.push(Vec2::new(u, v));
            }
        }
        let stride = slices + 1;
        for lat in 0..stacks {
            for lon in 0..slices {
                let i00 = (lat * stride + lon) as u32;
                let i01 = i00 + 1;
                let i10 = i00 + stride as u32;
                let i11 = i10 + 1;
                indices.extend_from_slice(&[i00, i01, i11, i00, i11, i10]);
            }
        }
        let optics =
            pack_skin_optics_vertices(&vec![1.0; positions.len()], &vec![0.5; positions.len()]);
        let albedo = [96_u8, 66, 56, 255];
        let glossy_srmf = [255_u8, 28, 255, 128];
        let matte_srmf = [0_u8, 250, 255, 128];

        let render = |oil: f32, sweat: f32, srmf: &[u8; 4], sss_on: bool| -> Vec<u8> {
            let complexion = SkinComplexionParams {
                scatter_radius_mm: 5.0,
                oil_sheen: oil,
                sweat_amount: sweat,
                ..Default::default()
            };
            let mut dispatch = PersonaGpuFrameDispatch::from_persona(
                &complexion,
                PersonaLodTier::HeroLod0,
                &optics,
                &[],
            );
            if !sss_on {
                dispatch.lod_budget.sss_taps = 0;
            }
            let sub = PersonaCharacterSubmesh {
                mesh: PersonaMeshInput {
                    positions: &positions,
                    normals: &normals,
                    uvs: &uvs,
                    indices: &indices,
                    albedo_rgba: Some((&albedo, 1, 1)),
                    normal_rgba: None,
                    srmf_rgba: Some((srmf, 1, 1)),
                    authored_skin: None,
                },
                base_color_tint: [1.0; 4],
                alpha_cutoff: 0.0,
                is_hair_or_eyelash: false,
                is_eye: false,
            };
            device
                .render_persona_character_offscreen_rgba(&dispatch, &[sub], w, h)
                .expect("specular lobe preservation render succeeds")
        };

        let stats = |img: &[u8]| -> (f64, f64, usize) {
            let mut max_luma = 0.0_f64;
            let mut sum = 0.0_f64;
            let mut count = 0_usize;
            for px in img.chunks_exact(4) {
                let l = 0.2126 * f64::from(px[0])
                    + 0.7152 * f64::from(px[1])
                    + 0.0722 * f64::from(px[2]);
                if l > 20.0 {
                    sum += l;
                    count += 1;
                }
                if l > max_luma {
                    max_luma = l;
                }
            }
            (max_luma, sum / count.max(1) as f64, count)
        };

        let glossy_sss_on = render(1.0, 0.7, &glossy_srmf, true);
        let glossy_sss_off = render(1.0, 0.7, &glossy_srmf, false);
        let diffuse_only = render(0.0, 0.0, &matte_srmf, true);

        let (peak_on, mean_on, _) = stats(&glossy_sss_on);
        let (peak_off, mean_off, _) = stats(&glossy_sss_off);
        let (peak_diff, mean_diff, _) = stats(&diffuse_only);

        let peak_drop = (peak_off - peak_on).abs();
        let sharpness_on = peak_on - mean_on;
        let sharpness_diff = peak_diff - mean_diff;
        println!(
            "SSS specular split: peak_on={peak_on:.2} (mean={mean_on:.2}), peak_off={peak_off:.2} (mean={mean_off:.2}), diffuse_only_peak={peak_diff:.2} (mean={mean_diff:.2}), peak_drop={peak_drop:.2}"
        );
        assert!(
            peak_on > peak_diff + 40.0,
            "glossy specular highlight must clearly rise above diffuse-only (peak_on={peak_on:.2}, diffuse_only={peak_diff:.2})"
        );
        assert!(
            peak_drop <= 3.0,
            "specular lobe must bypass SSS blur with negligible peak loss (peak_on={peak_on:.2}, peak_off={peak_off:.2}, drop={peak_drop:.2})"
        );
        assert!(
            sharpness_on > sharpness_diff + 35.0,
            "crisp specular peak-to-mean contrast must be preserved (on={sharpness_on:.2}, diffuse={sharpness_diff:.2})"
        );
    }

    #[test]
    fn sss_bilateral_blocks_opposite_z_normal_bleed() {
        let device = crate::WgpuRenderDevice::new_or_fallback();
        if device.device().is_none() {
            return;
        }
        let (w, h) = (128_u32, 128_u32);
        // Coplanar y-z quads at x = 0.0 viewed from +X (yaw = 90 deg, pitch = 0 deg).
        // Winding faces +X so front_facing is true and n_geom keeps exact world-space z sign.
        let quad_yz = |z0: f32, z1: f32, n: Vec3| -> (Vec<Vec3>, Vec<Vec3>, Vec<Vec2>, Vec<u32>) {
            let y0 = -0.14_f32;
            let y1 = 0.14_f32;
            let nn = n.normalize();
            (
                vec![
                    Vec3::new(0.0, y0, z0),
                    Vec3::new(0.0, y0, z1),
                    Vec3::new(0.0, y1, z1),
                    Vec3::new(0.0, y1, z0),
                ],
                vec![nn; 4],
                vec![
                    Vec2::new(0.0, 1.0),
                    Vec2::new(1.0, 1.0),
                    Vec2::new(1.0, 0.0),
                    Vec2::new(0.0, 0.0),
                ],
                vec![0, 1, 2, 0, 2, 3],
            )
        };
        let bright_albedo = [245_u8, 224, 212, 255];
        let dark_albedo = [38_u8, 26, 22, 255];
        let matte_srmf = [0_u8, 250, 255, 128];
        let complexion = SkinComplexionParams {
            scatter_radius_mm: 3.5,
            oil_sheen: 0.0,
            sweat_amount: 0.0,
            ..Default::default()
        };
        let optics = pack_skin_optics_vertices(&[1.0; 8], &[0.5; 8]);
        let n_pos_z = Vec3::new(0.3, 0.0, 0.954).normalize();
        let n_neg_z = Vec3::new(0.3, 0.0, -0.954).normalize();

        let render = |right_n: Vec3, sss_on: bool| -> Vec<u8> {
            let (lp, ln, lu, li) = quad_yz(0.14, 0.0, n_pos_z);
            let (rp, rn, ru, ri) = quad_yz(0.0, -0.14, right_n);
            let mut dispatch = PersonaGpuFrameDispatch::from_persona(
                &complexion,
                PersonaLodTier::HeroLod0,
                &optics,
                &[],
            );
            if !sss_on {
                dispatch.lod_budget.sss_taps = 0;
            }
            let subs = [
                PersonaCharacterSubmesh {
                    mesh: PersonaMeshInput {
                        positions: &lp,
                        normals: &ln,
                        uvs: &lu,
                        indices: &li,
                        albedo_rgba: Some((&bright_albedo, 1, 1)),
                        normal_rgba: None,
                        srmf_rgba: Some((&matte_srmf, 1, 1)),
                        authored_skin: None,
                    },
                    base_color_tint: [1.0; 4],
                    alpha_cutoff: 0.0,
                    is_hair_or_eyelash: false,
                    is_eye: false,
                },
                PersonaCharacterSubmesh {
                    mesh: PersonaMeshInput {
                        positions: &rp,
                        normals: &rn,
                        uvs: &ru,
                        indices: &ri,
                        albedo_rgba: Some((&dark_albedo, 1, 1)),
                        normal_rgba: None,
                        srmf_rgba: Some((&matte_srmf, 1, 1)),
                        authored_skin: None,
                    },
                    base_color_tint: [1.0; 4],
                    alpha_cutoff: 0.0,
                    is_hair_or_eyelash: false,
                    is_eye: false,
                },
            ];
            device
                .render_persona_character_view_rgba(
                    &dispatch,
                    &subs,
                    [w, h],
                    [90.0, 0.0],
                    None,
                    &[],
                )
                .expect("opposite-z normal rejection render succeeds")
        };

        let luma = |rgba: &[u8], x: usize, y: usize| -> f64 {
            let i = (y * w as usize + x) * 4;
            0.2126 * f64::from(rgba[i])
                + 0.7152 * f64::from(rgba[i + 1])
                + 0.0722 * f64::from(rgba[i + 2])
        };
        let row = (h / 2) as usize;
        let find_edge = |img: &[u8]| -> usize {
            let mut best_x = w as usize / 2;
            let mut best_drop = -1.0_f64;
            for x in 16..(w as usize - 16) {
                let drop = luma(img, x, row) - luma(img, x + 1, row);
                if drop > best_drop {
                    best_drop = drop;
                    best_x = x;
                }
            }
            best_x
        };

        let opp_no_sss = render(n_neg_z, false);
        let opp_sss = render(n_neg_z, true);
        let same_no_sss = render(n_pos_z, false);
        let same_sss = render(n_pos_z, true);

        let opp_edge = find_edge(&opp_no_sss);
        let same_edge = find_edge(&same_no_sss);
        let opp_bleed =
            (luma(&opp_sss, opp_edge + 1, row) - luma(&opp_no_sss, opp_edge + 1, row)).abs()
                + (luma(&opp_sss, opp_edge + 2, row) - luma(&opp_no_sss, opp_edge + 2, row)).abs();
        let same_bleed =
            (luma(&same_sss, same_edge + 1, row) - luma(&same_no_sss, same_edge + 1, row)).abs()
                + (luma(&same_sss, same_edge + 2, row) - luma(&same_no_sss, same_edge + 2, row))
                    .abs();

        println!(
            "bilateral SSS opposite-z test: matching_z_bleed={same_bleed:.2}, opposite_z_bleed={opp_bleed:.2}, opp_edge={opp_edge}, same_edge={same_edge}"
        );
        assert!(
            same_bleed > 8.0,
            "coplanar matching-z normals must actively blur (same_bleed={same_bleed:.2})"
        );
        assert!(
            opp_bleed <= 2.0,
            "octahedral normal decode must preserve n.z sign and block opposite-z bleed (opp_bleed={opp_bleed:.2}, same_bleed={same_bleed:.2})"
        );
        assert!(
            opp_bleed < same_bleed * 0.15,
            "opposite-z bleed ({opp_bleed:.2}) must be < 15% of matching-z bleed ({same_bleed:.2})"
        );
    }

    #[test]
    fn skin_offscreen_path_preserves_specular_with_octahedral_mrt() {
        let device = crate::WgpuRenderDevice::new_or_fallback();
        if device.device().is_none() {
            return;
        }
        let render = |oil: f32, sweat: f32, sss_on: bool| -> Vec<u8> {
            let complexion = SkinComplexionParams {
                melanin: 0.65,
                hemoglobin_flush: 0.25,
                scatter_radius_mm: 4.0,
                oil_sheen: oil,
                sweat_amount: sweat,
                ..Default::default()
            };
            let mut dispatch = PersonaGpuFrameDispatch::new(&complexion, PersonaLodTier::HeroLod0);
            if !sss_on {
                dispatch.lod_budget.sss_taps = 0;
            }
            device
                .render_persona_offscreen_rgba(&dispatch, 96, 96)
                .expect("render_persona_offscreen_rgba with octahedral MRT succeeds")
        };
        let stats = |img: &[u8]| -> (f64, f64) {
            let mut max_luma = 0.0_f64;
            let mut sum = 0.0_f64;
            let mut count = 0_usize;
            for px in img.chunks_exact(4) {
                let l = 0.2126 * f64::from(px[0])
                    + 0.7152 * f64::from(px[1])
                    + 0.0722 * f64::from(px[2]);
                if l > 20.0 {
                    sum += l;
                    count += 1;
                }
                if l > max_luma {
                    max_luma = l;
                }
            }
            (max_luma, sum / count.max(1) as f64)
        };

        let glossy_on = render(1.0, 0.0, true);
        let glossy_off = render(1.0, 0.0, false);
        let diffuse_on = render(0.0, 0.0, true);
        let diffuse_off = render(0.0, 0.0, false);
        let isolated_spec_peak = |with_spec: &[u8], diff_only: &[u8]| -> f64 {
            with_spec
                .chunks_exact(4)
                .zip(diff_only.chunks_exact(4))
                .map(|(a, b)| {
                    let la = 0.2126 * f64::from(a[0])
                        + 0.7152 * f64::from(a[1])
                        + 0.0722 * f64::from(a[2]);
                    let lb = 0.2126 * f64::from(b[0])
                        + 0.7152 * f64::from(b[1])
                        + 0.0722 * f64::from(b[2]);
                    la - lb
                })
                .fold(0.0_f64, f64::max)
        };
        let (peak_on, mean_on) = stats(&glossy_on);
        let (peak_off, mean_off) = stats(&glossy_off);
        let (peak_diff, mean_diff) = stats(&diffuse_on);
        let spec_peak_on = isolated_spec_peak(&glossy_on, &diffuse_on);
        let spec_peak_off = isolated_spec_peak(&glossy_off, &diffuse_off);
        let spec_drop = (spec_peak_off - spec_peak_on).abs();
        println!(
            "skin offscreen MRT specular: peak_on={peak_on:.2} (mean={mean_on:.2}), peak_off={peak_off:.2} (mean={mean_off:.2}), diffuse_only_peak={peak_diff:.2} (mean={mean_diff:.2}), spec_peak_on={spec_peak_on:.2}, spec_peak_off={spec_peak_off:.2}, spec_drop={spec_drop:.2}"
        );
        assert!(
            spec_peak_on > 40.0,
            "skin offscreen glossy isolated specular peak ({spec_peak_on:.2}) must clearly rise above diffuse-only"
        );
        assert!(
            spec_drop <= 2.0,
            "isolated specular peak must bypass SSS blur identically (spec_peak_on={spec_peak_on:.2}, spec_peak_off={spec_peak_off:.2}, spec_drop={spec_drop:.2})"
        );
    }

    #[test]
    fn software_fallback_honors_camera_and_lighting_overrides() {
        let positions = vec![
            bevy_math::Vec3::new(-0.20, 0.0, 0.0),
            bevy_math::Vec3::new(0.20, 0.0, 0.0),
            bevy_math::Vec3::new(0.20, 0.55, 0.0),
            bevy_math::Vec3::new(-0.20, 0.55, 0.0),
            bevy_math::Vec3::new(0.0, 0.28, 0.16),
        ];
        let normals = vec![
            bevy_math::Vec3::new(-0.4, 0.0, 0.916).normalize(),
            bevy_math::Vec3::new(0.4, 0.0, 0.916).normalize(),
            bevy_math::Vec3::new(0.4, 0.3, 0.866).normalize(),
            bevy_math::Vec3::new(-0.4, 0.3, 0.866).normalize(),
            bevy_math::Vec3::Z,
        ];
        let uvs = vec![bevy_math::Vec2::ZERO; positions.len()];
        let indices = vec![0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4];
        let submesh = [PersonaCharacterSubmesh {
            mesh: PersonaMeshInput {
                positions: &positions,
                normals: &normals,
                uvs: &uvs,
                indices: &indices,
                albedo_rgba: None,
                normal_rgba: None,
                srmf_rgba: None,
                authored_skin: None,
            },
            base_color_tint: [1.0; 4],
            alpha_cutoff: 0.0,
            is_hair_or_eyelash: false,
            is_eye: false,
        }];
        let dispatch = PersonaGpuFrameDispatch::from_persona(
            &SkinComplexionParams::default(),
            PersonaLodTier::HeroLod0,
            &[],
            &[],
        );
        let render = |yaw: f32,
                      pitch: f32,
                      bias: f32,
                      fov: f32,
                      zoom: f32,
                      light: Option<&PersonaStudioLightingOverride>| {
            render_persona_character_software_fallback(
                &dispatch, &submesh, None, yaw, pitch, 1.10, 1.08, bias, fov, zoom, 64, 64, light,
            )
        };
        let mad = |a: &[u8], b: &[u8]| -> f64 {
            a.chunks_exact(4)
                .zip(b.chunks_exact(4))
                .map(|(x, y)| {
                    f64::from(x[0].abs_diff(y[0]))
                        + f64::from(x[1].abs_diff(y[1]))
                        + f64::from(x[2].abs_diff(y[2]))
                })
                .sum::<f64>()
                / ((a.len() / 4) * 3) as f64
        };

        let base = render(0.0, 0.0, 0.0, 35.0, 1.0, None).expect("base fallback");
        let base_rep = render(0.0, 0.0, 0.0, 35.0, 1.0, None).expect("repeat fallback");
        assert_eq!(base, base_rep, "software fallback must be deterministic");

        let yawed = render(32.0, 0.0, 0.0, 35.0, 1.0, None).expect("yaw fallback");
        let pitched = render(0.0, 22.0, 0.0, 35.0, 1.0, None).expect("pitch fallback");
        let biased = render(0.0, 0.0, 0.25, 35.0, 1.0, None).expect("bias fallback");
        let wide = render(0.0, 0.0, 0.0, 62.0, 1.0, None).expect("fov fallback");
        let zoomed = render(0.0, 0.0, 0.0, 35.0, 1.75, None).expect("zoom fallback");
        let custom_light = PersonaStudioLightingOverride {
            key_direction: [-0.8, 0.2, 0.5],
            key_intensity: 5.5,
            key_color: [1.0, 0.2, 0.1],
            fill_direction: [0.8, 0.0, 0.5],
            fill_intensity: 0.15,
            fill_color: [0.1, 0.2, 1.0],
            rim_direction: [0.0, 0.6, -0.8],
            rim_intensity: 0.8,
            rim_color: [0.2, 1.0, 0.3],
            ambient_scale: 0.2,
            exposure: 1.6,
            black_background: true,
        };
        let lit = render(0.0, 0.0, 0.0, 35.0, 1.0, Some(&custom_light)).expect("light fallback");
        assert!(mad(&base, &yawed) > 0.5, "yaw_deg must alter fallback pixels");
        assert!(mad(&base, &pitched) > 0.5, "pitch_deg must alter fallback pixels");
        assert!(mad(&base, &biased) > 0.5, "target_y_bias must alter fallback pixels");
        assert!(mad(&base, &wide) > 0.5, "fov_y_deg must alter fallback pixels");
        assert!(mad(&base, &zoomed) > 0.5, "zoom must alter fallback pixels");
        assert!(mad(&base, &lit) > 5.0, "lighting_override must alter fallback pixels");
        assert_eq!(&lit[0..4], &[0, 0, 0, 255], "black_background must clear corner to black");

        let mut bad_light = custom_light;
        bad_light.key_direction = [0.0, 0.0, 0.0];
        assert!(render(0.0, 0.0, 0.0, 35.0, 1.0, Some(&bad_light)).is_err());
        bad_light.key_direction = [f32::NAN, 1.0, 0.0];
        assert!(render(0.0, 0.0, 0.0, 35.0, 1.0, Some(&bad_light)).is_err());
    }
}
