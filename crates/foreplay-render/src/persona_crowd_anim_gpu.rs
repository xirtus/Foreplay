// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! 10,000-NPC GPU [`PgaMotor3D`] Compute Inertializer + [`FourierHermiteGait448`]
//! (`foreplay-render::persona_crowd_anim_gpu`, `MPL-2.0`).
//!
//! Evaluates 4-harmonic [`FourierHermiteGait448`] crowd locomotion directly on the GPU
//! via `@compute @workgroup_size(64)` WGSL shaders, blends rigid screw motors
//! (`q_r + eps * q_d`) with antipodal sign alignment and Study-manifold projection,
//! and applies exponential inertialization decay (`exp(-decay * dt)`) across
//! 10,000+ NPCs with zero CPU per-bone loops.

#![forbid(unsafe_code)]

use std::sync::Mutex;

use bytemuck::{Pod, Zeroable};
use foreplay_core::persona_anim_rig::{FOURIER_TOTAL_FLOATS, FourierHermiteGait448, PgaMotor3D};

use crate::gpu_scratch::{
    ComputeBinding, GpuAllocMetrics, GpuBufferPool, create_compute_bgl, encode_compute_pass,
    read_mapped_pod,
};

/// Workgroup size for [`PERSONA_CROWD_PGA_COMPUTE_WGSL`] (`cs_crowd_pga_eval_and_inertialize`).
pub const CROWD_PGA_WORKGROUP_SIZE: u32 = 64;

/// Initial persistent NPC capacity pre-allocated for the zero-readback GPU-resident path.
pub const DEFAULT_CROWD_GPU_NPC_CAPACITY: usize = 10_000;

/// 16-byte aligned uniform block (`16` bytes) for [`PERSONA_CROWD_PGA_COMPUTE_WGSL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct CrowdAnimDispatchUniforms {
    /// Number of crowd NPCs to evaluate in this dispatch.
    pub npc_count: u32,
    /// Number of output [`PgaMotor3D`] joints emitted per NPC (`>= 1`).
    pub joints_per_npc: u32,
    /// Simulation time step in seconds (`>= 0.0`).
    pub dt: f32,
    /// Accumulated locomotion clock in seconds.
    pub time_s: f32,
}

/// Alias for [`CrowdAnimDispatchUniforms`] used by the zero-readback GPU-resident path
/// ([`PersonaCrowdAnimGpuPipeline::upload_crowd_inputs`]).
pub type CrowdAnimParamsGpu = CrowdAnimDispatchUniforms;

const _: () = assert!(std::mem::size_of::<CrowdAnimDispatchUniforms>() == 16);
const _: () = assert!(std::mem::size_of::<CrowdAnimDispatchUniforms>().is_multiple_of(16));

impl Default for CrowdAnimDispatchUniforms {
    fn default() -> Self {
        Self {
            npc_count: 0,
            joints_per_npc: 1,
            dt: 1.0 / 60.0,
            time_s: 0.0,
        }
    }
}

/// Per-NPC GPU input state (`48` bytes, 16-byte aligned) consumed by [`PERSONA_CROWD_PGA_COMPUTE_WGSL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct CrowdNpcStateGpu {
    /// Current gait cycle phase in radians.
    pub phase: f32,
    /// Normalized locomotion speed (`0.0` = idle, `1.0` = full sprint at `5.5 m/s`).
    pub speed_norm: f32,
    /// Inertialization blend weight in `[0.0, 1.0]`.
    pub blend_alpha: f32,
    /// Animation LOD tier (`0 = HeroLod0`, `1 = NearLod1`, `2 = CrowdLod2`, `3 = ImpostorLod3`).
    pub lod_tier: u32,
    /// Character root rigid screw motor (`32` bytes).
    pub root_motor: PgaMotor3D,
}

const _: () = assert!(std::mem::size_of::<CrowdNpcStateGpu>() == 48);
const _: () = assert!(std::mem::size_of::<CrowdNpcStateGpu>().is_multiple_of(16));
const _: () = assert!(std::mem::size_of::<PgaMotor3D>() == 32);
const _: () = assert!(std::mem::size_of::<FourierHermiteGait448>() == 448);

impl Default for CrowdNpcStateGpu {
    fn default() -> Self {
        Self {
            phase: 0.0,
            speed_norm: 0.0,
            blend_alpha: 1.0,
            lod_tier: 2,
            root_motor: PgaMotor3D::IDENTITY,
        }
    }
}

/// `@compute @workgroup_size(64)` WGSL compute shader evaluating `FourierHermiteGait448`,
/// antipodal-aligned `PgaMotor3D` (`q_r + eps * q_d`) blending, Study-manifold normalization,
/// and exponential inertialization decay (`exp(-decay * dt)`).
pub const PERSONA_CROWD_PGA_COMPUTE_WGSL: &str = r#"
struct CrowdAnimDispatchUniforms {
    npc_count: u32,
    joints_per_npc: u32,
    dt: f32,
    time_s: f32,
};

struct PgaMotor3D {
    real: vec4<f32>,
    dual: vec4<f32>,
};

struct CrowdNpcStateGpu {
    phase: f32,
    speed_norm: f32,
    blend_alpha: f32,
    lod_tier: u32,
    root_motor: PgaMotor3D,
};

@group(0) @binding(0) var<uniform> u_dispatch: CrowdAnimDispatchUniforms;
@group(0) @binding(1) var<storage, read> b_gait_coeffs: array<f32>;
@group(0) @binding(2) var<storage, read> b_npcs: array<CrowdNpcStateGpu>;
@group(0) @binding(3) var<storage, read_write> b_prev_joints: array<PgaMotor3D>;
@group(0) @binding(4) var<storage, read_write> b_out_joints: array<PgaMotor3D>;

fn pga_identity() -> PgaMotor3D {
    return PgaMotor3D(
        vec4<f32>(1.0, 0.0, 0.0, 0.0),
        vec4<f32>(0.0, 0.0, 0.0, 0.0)
    );
}

fn pga_normalize(m: PgaMotor3D) -> PgaMotor3D {
    let real_ok = all(abs(m.real) < vec4<f32>(1e15));
    let dual_ok = all(abs(m.dual) < vec4<f32>(1e15));
    if !(real_ok && dual_ok) {
        return pga_identity();
    }
    let norm2 = dot(m.real, m.real);
    if !(norm2 > 1e-24) {
        return pga_identity();
    }
    let inv_n = inverseSqrt(norm2);
    let r = m.real * inv_n;
    let u = m.dual * inv_n;
    // Project out Study manifold residual d = s*e0123 - e23*e01 - e31*e02 - e12*e03.
    let d = r.x * u.w - r.y * u.x - r.z * u.y - r.w * u.z;
    let dual_proj = vec4<f32>(
        u.x + d * r.y,
        u.y + d * r.z,
        u.z + d * r.w,
        u.w - d * r.x
    );
    return PgaMotor3D(r, dual_proj);
}

fn pga_from_translation(pos: vec3<f32>) -> PgaMotor3D {
    return PgaMotor3D(
        vec4<f32>(1.0, 0.0, 0.0, 0.0),
        vec4<f32>(-0.5 * pos.x, -0.5 * pos.y, -0.5 * pos.z, 0.0)
    );
}

fn pga_from_axis_angle(axis: vec3<f32>, angle_rad: f32) -> PgaMotor3D {
    let len2 = dot(axis, axis);
    if !(len2 > 1e-12) {
        return pga_identity();
    }
    let n = axis * inverseSqrt(len2);
    let half_a = 0.5 * angle_rad;
    let s = sin(half_a);
    let c = cos(half_a);
    return PgaMotor3D(
        vec4<f32>(c, -s * n.x, -s * n.y, -s * n.z),
        vec4<f32>(0.0, 0.0, 0.0, 0.0)
    );
}

fn pga_compose(a: PgaMotor3D, b: PgaMotor3D) -> PgaMotor3D {
    let as_ = a.real.x;
    let ae23 = a.real.y;
    let ae31 = a.real.z;
    let ae12 = a.real.w;
    let ae01 = a.dual.x;
    let ae02 = a.dual.y;
    let ae03 = a.dual.z;
    let ae0123 = a.dual.w;

    let bs = b.real.x;
    let be23 = b.real.y;
    let be31 = b.real.z;
    let be12 = b.real.w;
    let be01 = b.dual.x;
    let be02 = b.dual.y;
    let be03 = b.dual.z;
    let be0123 = b.dual.w;

    return PgaMotor3D(
        vec4<f32>(
            as_ * bs - ae23 * be23 - ae31 * be31 - ae12 * be12,
            as_ * be23 + ae23 * bs - ae31 * be12 + ae12 * be31,
            as_ * be31 + ae23 * be12 + ae31 * bs - ae12 * be23,
            as_ * be12 - ae23 * be31 + ae31 * be23 + ae12 * bs
        ),
        vec4<f32>(
            as_ * be01 - ae23 * be0123 - ae31 * be03 + ae12 * be02
                + ae01 * bs - ae02 * be12 + ae03 * be31 - ae0123 * be23,
            as_ * be02 + ae23 * be03 - ae31 * be0123 - ae12 * be01
                + ae01 * be12 + ae02 * bs - ae03 * be23 - ae0123 * be31,
            as_ * be03 - ae23 * be02 + ae31 * be01 - ae12 * be0123
                - ae01 * be31 + ae02 * be23 + ae03 * bs - ae0123 * be12,
            as_ * be0123 + ae23 * be01 + ae31 * be02 + ae12 * be03
                + ae01 * be23 + ae02 * be31 + ae03 * be12 + ae0123 * bs
        )
    );
}

// Dual-quaternion / PGA motor linear blend (q_r + eps * q_d) with antipodal sign alignment
// and Study-manifold projection.
fn pga_blend_normalized(a_in: PgaMotor3D, b_in: PgaMotor3D, alpha: f32) -> PgaMotor3D {
    let a = pga_normalize(a_in);
    let b = pga_normalize(b_in);
    let t = clamp(alpha, 0.0, 1.0);
    let sign_align = select(1.0, -1.0, dot(a.real, b.real) < 0.0);
    let b_real = b.real * sign_align;
    let b_dual = b.dual * sign_align;
    let blended = PgaMotor3D(
        a.real + (b_real - a.real) * t,
        a.dual + (b_dual - a.dual) * t
    );
    return pga_normalize(blended);
}

fn eval_fourier_hermite_limb(limb_idx: u32, phase_rad: f32, speed_mps: f32) -> f32 {
    if limb_idx >= 7u || ((limb_idx + 1u) * 16u) > arrayLength(&b_gait_coeffs) {
        return 0.0;
    }
    let base = limb_idx * 16u;

    let u_idle = clamp(speed_mps / 0.9, 0.0, 1.0);
    let idle_env = u_idle * u_idle * (3.0 - 2.0 * u_idle);

    let u_sprint = clamp((speed_mps - 1.4) / 4.1, 0.0, 1.0);
    let h_sprint = u_sprint * u_sprint * (3.0 - 2.0 * u_sprint);

    let dc_walk = b_gait_coeffs[base + 0u];
    let dc_sprint = b_gait_coeffs[base + 1u];
    let dc = idle_env * (dc_walk + (dc_sprint - dc_walk) * h_sprint);
    if idle_env <= 1e-6 {
        return dc;
    }

    let theta = phase_rad + b_gait_coeffs[base + 15u];
    let s1 = sin(theta);
    let c1 = cos(theta);

    // Single sin/cos + Chebyshev angle-addition recurrence for harmonics k = 1..=4.
    let c2 = 2.0 * c1 * c1 - 1.0;
    let s2 = 2.0 * s1 * c1;
    let c3 = 2.0 * c1 * c2 - c1;
    let s3 = 2.0 * c1 * s2 - s1;
    let c4 = 2.0 * c1 * c3 - c2;
    let s4 = 2.0 * c1 * s3 - s2;

    let cos_m = vec4<f32>(c1, c2, c3, c4);
    let sin_m = vec4<f32>(s1, s2, s3, s4);

    let a_walk = vec4<f32>(
        b_gait_coeffs[base + 2u],
        b_gait_coeffs[base + 3u],
        b_gait_coeffs[base + 4u],
        b_gait_coeffs[base + 5u]
    );
    let b_walk = vec4<f32>(
        b_gait_coeffs[base + 6u],
        b_gait_coeffs[base + 7u],
        b_gait_coeffs[base + 8u],
        b_gait_coeffs[base + 9u]
    );
    let a_sprint = vec4<f32>(
        b_gait_coeffs[base + 10u],
        b_gait_coeffs[base + 11u],
        b_gait_coeffs[base + 12u],
        b_gait_coeffs[base + 13u]
    );
    let sprint_sin_gain = b_gait_coeffs[base + 14u];
    let sin_gain = 1.0 + (sprint_sin_gain - 1.0) * h_sprint;

    let a_m = a_walk + (a_sprint - a_walk) * h_sprint;
    let b_m = b_walk * sin_gain;
    let harmonic_sum = dot(a_m, cos_m) + dot(b_m, sin_m);
    return dc + idle_env * harmonic_sum;
}

fn synthesize_joint_motor(
    joint_idx: u32,
    joints_per_npc: u32,
    angles: array<f32, 7>,
    speed_norm: f32
) -> PgaMotor3D {
    let leg_swing_avg = 0.5 * (angles[5] - angles[6]);
    let s_norm = clamp(speed_norm, 0.0, 1.0);

    if joints_per_npc <= 7u {
        let slot = joint_idx % 7u;
        if slot == 0u {
            let m_bob = pga_from_translation(vec3<f32>(0.0, angles[0], 0.0));
            let m_yaw = pga_from_axis_angle(vec3<f32>(0.0, 1.0, 0.0), 0.12 * leg_swing_avg);
            return pga_compose(m_bob, m_yaw);
        }
        if slot == 1u {
            let m_pitch = pga_from_axis_angle(vec3<f32>(1.0, 0.0, 0.0), angles[1]);
            let m_twist = pga_from_axis_angle(vec3<f32>(0.0, 1.0, 0.0), -0.10 * leg_swing_avg);
            return pga_compose(m_pitch, m_twist);
        }
        return pga_from_axis_angle(vec3<f32>(1.0, 0.0, 0.0), angles[slot]);
    }

    let bone = joint_idx % 16u;
    let pelvis_yaw = 0.10 * (angles[5] - angles[6]);
    let l_knee = clamp(0.65 * max(angles[5], 0.0) + 0.18 * s_norm, 0.0, 1.65);
    let r_knee = clamp(0.65 * max(angles[6], 0.0) + 0.18 * s_norm, 0.0, 1.65);
    let l_elbow = -clamp(0.22 + 0.65 * s_norm + 0.25 * max(angles[3], 0.0), 0.0, 1.55);
    let r_elbow = -clamp(0.22 + 0.65 * s_norm + 0.25 * max(angles[4], 0.0), 0.0, 1.55);

    switch bone {
        case 0u: {
            let m_bob = pga_from_translation(vec3<f32>(0.0, angles[0], 0.0));
            let m_yaw = pga_from_axis_angle(vec3<f32>(0.0, 1.0, 0.0), pelvis_yaw);
            return pga_compose(m_bob, m_yaw);
        }
        case 1u: {
            return pga_from_axis_angle(vec3<f32>(1.0, 0.0, 0.0), 0.5 * angles[1]);
        }
        case 2u: {
            let m_pitch = pga_from_axis_angle(vec3<f32>(1.0, 0.0, 0.0), 0.5 * angles[1]);
            let m_yaw = pga_from_axis_angle(vec3<f32>(0.0, 1.0, 0.0), -pelvis_yaw);
            return pga_compose(m_pitch, m_yaw);
        }
        case 3u: { return pga_from_axis_angle(vec3<f32>(1.0, 0.0, 0.0), angles[2]); }
        case 4u: { return pga_from_axis_angle(vec3<f32>(1.0, 0.0, 0.0), angles[3]); }
        case 5u: { return pga_from_axis_angle(vec3<f32>(1.0, 0.0, 0.0), l_elbow); }
        case 6u: { return pga_identity(); }
        case 7u: { return pga_from_axis_angle(vec3<f32>(1.0, 0.0, 0.0), angles[4]); }
        case 8u: { return pga_from_axis_angle(vec3<f32>(1.0, 0.0, 0.0), r_elbow); }
        case 9u: { return pga_identity(); }
        case 10u: { return pga_from_axis_angle(vec3<f32>(1.0, 0.0, 0.0), angles[5]); }
        case 11u: { return pga_from_axis_angle(vec3<f32>(1.0, 0.0, 0.0), l_knee); }
        case 12u: { return pga_from_axis_angle(vec3<f32>(1.0, 0.0, 0.0), -0.25 * l_knee); }
        case 13u: { return pga_from_axis_angle(vec3<f32>(1.0, 0.0, 0.0), angles[6]); }
        case 14u: { return pga_from_axis_angle(vec3<f32>(1.0, 0.0, 0.0), r_knee); }
        default: { return pga_from_axis_angle(vec3<f32>(1.0, 0.0, 0.0), -0.25 * r_knee); }
    }
}

@compute @workgroup_size(64)
fn cs_crowd_pga_eval_and_inertialize(@builtin(global_invocation_id) gid: vec3<u32>) {
    let npc_idx = gid.x;
    if npc_idx >= u_dispatch.npc_count || npc_idx >= arrayLength(&b_npcs) {
        return;
    }

    let joints_per_npc = max(u_dispatch.joints_per_npc, 1u);
    let npc = b_npcs[npc_idx];
    let root_norm = pga_normalize(npc.root_motor);

    let speed_norm = select(0.0, clamp(npc.speed_norm, 0.0, 2.0), abs(npc.speed_norm) < 1e15);
    let speed_mps = speed_norm * 5.5;
    let stride_omega = select(0.0, min(2.2 + 1.55 * speed_mps, 18.0), speed_mps > 0.02);
    let base_phase = select(0.0, npc.phase, abs(npc.phase) < 1e15);
    let safe_time = select(0.0, u_dispatch.time_s, abs(u_dispatch.time_s) < 1e15);
    let eval_phase = base_phase + safe_time * stride_omega;

    var angles: array<f32, 7>;
    for (var l: u32 = 0u; l < 7u; l = l + 1u) {
        angles[l] = eval_fourier_hermite_limb(l, eval_phase, speed_mps);
    }

    let safe_dt = select(0.0, max(u_dispatch.dt, 0.0), abs(u_dispatch.dt) < 1e15);
    let blend_alpha = select(0.0, clamp(npc.blend_alpha, 0.0, 1.0), abs(npc.blend_alpha) < 1e15);
    let lod_rate_scale = select(1.0, 1.25, npc.lod_tier >= 2u);
    let decay_rate = (12.0 + 12.0 * blend_alpha) * lod_rate_scale;
    let inertial_decay = exp(-decay_rate * safe_dt);
    let blend_step = blend_alpha * (1.0 - inertial_decay);

    let leg_swing_avg = 0.5 * (angles[5] - angles[6]);
    let pelvis_yaw = 0.12 * leg_swing_avg;
    let base_out = npc_idx * joints_per_npc;
    let out_cap = min(arrayLength(&b_out_joints), arrayLength(&b_prev_joints));

    for (var j: u32 = 0u; j < joints_per_npc; j = j + 1u) {
        let out_idx = base_out + j;
        if out_idx >= out_cap {
            break;
        }

        var target_motor: PgaMotor3D;
        if joints_per_npc == 1u {
            let m_bob = pga_from_translation(vec3<f32>(0.0, angles[0], 0.0));
            let m_yaw = pga_from_axis_angle(vec3<f32>(0.0, 1.0, 0.0), pelvis_yaw);
            let m_pitch = pga_from_axis_angle(vec3<f32>(1.0, 0.0, 0.0), 0.35 * angles[1]);
            let gait_local = pga_compose(m_bob, pga_compose(m_yaw, m_pitch));
            target_motor = pga_normalize(pga_compose(root_norm, gait_local));
        } else {
            let local_motor = synthesize_joint_motor(j, joints_per_npc, angles, speed_norm);
            if j == 0u {
                target_motor = pga_normalize(pga_compose(root_norm, local_motor));
            } else {
                target_motor = pga_normalize(local_motor);
            }
        }

        let prev_raw = b_prev_joints[out_idx];
        let prev_norm2 = dot(prev_raw.real, prev_raw.real);
        var prev_motor = root_norm;
        if j > 0u && joints_per_npc > 1u {
            prev_motor = pga_identity();
        }
        if prev_norm2 > 1e-12 && all(abs(prev_raw.real) < vec4<f32>(1e15)) {
            prev_motor = pga_normalize(prev_raw);
        }

        let inertialized = pga_blend_normalized(prev_motor, target_motor, blend_step);
        b_prev_joints[out_idx] = inertialized;
        b_out_joints[out_idx] = inertialized;
    }
}
"#;

const BINDINGS_LAYOUT: [ComputeBinding; 5] = [
    ComputeBinding::Uniform,
    ComputeBinding::StorageRo,
    ComputeBinding::StorageRo,
    ComputeBinding::StorageRw,
    ComputeBinding::StorageRw,
];

const KEY_UNIFORMS: &str = "crowd_pga_uniforms";
const KEY_GAIT: &str = "crowd_pga_gait_coeffs";
const KEY_NPCS: &str = "crowd_pga_npcs";
const KEY_PREV_JOINTS: &str = "crowd_pga_prev_joints";
const KEY_OUT_JOINTS: &str = "crowd_pga_out_joints";
const KEY_READBACK: &str = "crowd_pga_readback";
const KEY_BIND_GROUP: &str = "crowd_pga_bg";

/// Compiles [`PERSONA_CROWD_PGA_COMPUTE_WGSL`] and validates its compute pipeline on `device`.
pub fn validate_wgsl_on_device(device: &wgpu::Device) -> Result<(), String> {
    PersonaCrowdAnimGpuPipeline::validate_wgsl_on_device(device)
}

/// Step parameters for multi-joint or persistent crowd GPU dispatches.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrowdAnimStepDesc {
    /// Number of output [`PgaMotor3D`] joints emitted per NPC (`>= 1`).
    pub joints_per_npc: u32,
    /// Simulation time step in seconds (`>= 0.0`).
    pub dt: f32,
    /// Accumulated locomotion clock in seconds.
    pub time_s: f32,
}

impl Default for CrowdAnimStepDesc {
    fn default() -> Self {
        Self {
            joints_per_npc: 1,
            dt: 1.0 / 60.0,
            time_s: 0.0,
        }
    }
}

/// Hardware `wgpu` 30 compute pipeline for 10,000-NPC GPU `PgaMotor3D` inertialization
/// and `FourierHermiteGait448` harmonic synthesis.
#[derive(Debug)]
pub struct PersonaCrowdAnimGpuPipeline {
    pub module: wgpu::ShaderModule,
    pub bind_group_layout: wgpu::BindGroupLayout,
    pub pipeline: wgpu::ComputePipeline,
    device: wgpu::Device,
    // Persistent GPU-resident buffers for zero-readback single-encoder crowd dispatches.
    resident_uniforms_buf: wgpu::Buffer,
    resident_gait_buf: wgpu::Buffer,
    resident_npcs_buf: wgpu::Buffer,
    resident_prev_joints_buf: wgpu::Buffer,
    resident_out_joints_buf: wgpu::Buffer,
    resident_bind_group: wgpu::BindGroup,
    resident_npc_capacity: usize,
    resident_joint_capacity: usize,
    resident_realloc_count: u64,
    // Pooled scratch buffers for synchronous readback helpers (`dispatch_10k_npcs`, etc.).
    buffer_pool: Mutex<GpuBufferPool>,
}

impl PersonaCrowdAnimGpuPipeline {
    /// Compiles [`PERSONA_CROWD_PGA_COMPUTE_WGSL`], validates the compute pipeline on
    /// `device`, and warms up both the pooled readback buffers and the persistent
    /// 10,000-NPC GPU-resident buffers via `queue`.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Result<Self, String> {
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let (module, bind_group_layout, pipeline) = compile_pipeline_objects(device);

        let mut buffer_pool = GpuBufferPool::new();
        let default_uniforms = CrowdAnimDispatchUniforms::default();
        let default_gait = FourierHermiteGait448::default_humanoid();
        buffer_pool.write_pod(
            device,
            queue,
            KEY_UNIFORMS,
            &default_uniforms,
            wgpu::BufferUsages::UNIFORM,
        );
        buffer_pool.write_slice(
            device,
            queue,
            KEY_GAIT,
            &default_gait.coeffs,
            wgpu::BufferUsages::STORAGE,
        );

        let resident_npc_capacity = DEFAULT_CROWD_GPU_NPC_CAPACITY;
        let resident_joint_capacity = DEFAULT_CROWD_GPU_NPC_CAPACITY;
        let (
            resident_uniforms_buf,
            resident_gait_buf,
            resident_npcs_buf,
            resident_prev_joints_buf,
            resident_out_joints_buf,
            resident_bind_group,
        ) = create_resident_resources(
            device,
            queue,
            &bind_group_layout,
            &default_uniforms,
            &default_gait,
            resident_npc_capacity,
            resident_joint_capacity,
        );

        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(format!("persona_crowd_anim_gpu validation error: {err}"));
        }

        Ok(Self {
            module,
            bind_group_layout,
            pipeline,
            device: device.clone(),
            resident_uniforms_buf,
            resident_gait_buf,
            resident_npcs_buf,
            resident_prev_joints_buf,
            resident_out_joints_buf,
            resident_bind_group,
            resident_npc_capacity,
            resident_joint_capacity,
            resident_realloc_count: 0,
            buffer_pool: Mutex::new(buffer_pool),
        })
    }

    /// Uploads crowd NPC states and dispatch parameters into the persistent GPU-resident
    /// buffers with **zero per-frame buffer re-allocation** once capacity is sufficient.
    ///
    /// Grows persistent GPU buffers geometrically only if `npcs.len() > capacity` or
    /// `npcs.len() * params.joints_per_npc.max(1) > joint_capacity`.
    pub fn upload_crowd_inputs(
        &mut self,
        queue: &wgpu::Queue,
        npcs: &[CrowdNpcStateGpu],
        params: &CrowdAnimParamsGpu,
    ) {
        let joints_per_npc = params.joints_per_npc.max(1);
        let needed_npcs = npcs.len();
        let needed_joints = needed_npcs.saturating_mul(joints_per_npc as usize);

        if needed_npcs > self.resident_npc_capacity || needed_joints > self.resident_joint_capacity
        {
            let next_npc_cap = if needed_npcs > self.resident_npc_capacity {
                needed_npcs.max(self.resident_npc_capacity.saturating_mul(2))
            } else {
                self.resident_npc_capacity
            };
            let next_joint_cap = if needed_joints > self.resident_joint_capacity {
                needed_joints.max(self.resident_joint_capacity.saturating_mul(2))
            } else {
                self.resident_joint_capacity
            };

            if next_npc_cap != self.resident_npc_capacity {
                self.resident_npcs_buf = create_resident_npcs_buffer(&self.device, next_npc_cap);
                self.resident_npc_capacity = next_npc_cap;
            }
            if next_joint_cap != self.resident_joint_capacity {
                let (prev_buf, out_buf) =
                    create_resident_joint_buffers(&self.device, next_joint_cap);
                self.resident_prev_joints_buf = prev_buf;
                self.resident_out_joints_buf = out_buf;
                self.resident_joint_capacity = next_joint_cap;
            }
            self.resident_bind_group = build_resident_bind_group(
                &self.device,
                &self.bind_group_layout,
                &self.resident_uniforms_buf,
                &self.resident_gait_buf,
                &self.resident_npcs_buf,
                &self.resident_prev_joints_buf,
                &self.resident_out_joints_buf,
            );
            self.resident_realloc_count += 1;
        }

        let effective_npc_count = if params.npc_count == 0 {
            u32::try_from(needed_npcs).unwrap_or(u32::MAX)
        } else {
            params
                .npc_count
                .min(u32::try_from(needed_npcs).unwrap_or(u32::MAX))
        };
        let uniforms = CrowdAnimParamsGpu {
            npc_count: effective_npc_count,
            joints_per_npc,
            dt: params.dt,
            time_s: params.time_s,
        };
        queue.write_buffer(&self.resident_uniforms_buf, 0, bytemuck::bytes_of(&uniforms));
        if !npcs.is_empty() {
            queue.write_buffer(&self.resident_npcs_buf, 0, bytemuck::cast_slice(npcs));
        }
    }

    /// Updates the persistent 448-byte [`FourierHermiteGait448`] harmonic coefficient buffer
    /// used by [`Self::encode_crowd_pga_pass`] with zero buffer reallocation.
    pub fn upload_crowd_gait(&self, queue: &wgpu::Queue, gait: &FourierHermiteGait448) {
        const _: () = assert!(FOURIER_TOTAL_FLOATS == 112);
        queue.write_buffer(
            &self.resident_gait_buf,
            0,
            bytemuck::cast_slice(&gait.coeffs),
        );
    }

    /// Clears the persistent GPU-resident inertialization history buffer (`b_prev_joints`)
    /// directly inside `encoder` with zero CPU stall.
    pub fn clear_resident_inertial_history(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.resident_prev_joints_buf, 0, None);
    }

    /// Encodes `cs_crowd_pga_eval_and_inertialize` into `encoder`, writing Study-normalized
    /// [`PgaMotor3D`] outputs straight into [`Self::output_buffer`] with **zero**
    /// `copy_buffer_to_buffer` readback and **zero** CPU stall.
    pub fn encode_crowd_pga_pass(&self, encoder: &mut wgpu::CommandEncoder, npc_count: u32) {
        let cap = u32::try_from(self.resident_npc_capacity).unwrap_or(u32::MAX);
        let dispatch_count = npc_count.min(cap);
        if dispatch_count == 0 {
            return;
        }
        let workgroups = dispatch_count.div_ceil(CROWD_PGA_WORKGROUP_SIZE);
        encode_compute_pass(
            encoder,
            "cs_crowd_pga_eval_and_inertialize_resident",
            &self.pipeline,
            &[&self.resident_bind_group],
            [workgroups, 1, 1],
        );
    }

    /// Exposes the persistent GPU-resident `STORAGE` buffer of computed [`PgaMotor3D`] joint
    /// outputs so downstream indirect crowd renderers can bind it directly in the same
    /// [`wgpu::CommandEncoder`].
    #[inline]
    #[must_use]
    pub fn output_buffer(&self) -> &wgpu::Buffer {
        &self.resident_out_joints_buf
    }

    /// Current persistent NPC capacity of the zero-readback GPU-resident buffers.
    #[inline]
    #[must_use]
    pub const fn resident_npc_capacity(&self) -> usize {
        self.resident_npc_capacity
    }

    /// Current persistent [`PgaMotor3D`] output joint capacity of [`Self::output_buffer`].
    #[inline]
    #[must_use]
    pub const fn resident_joint_capacity(&self) -> usize {
        self.resident_joint_capacity
    }

    /// Number of times the GPU-resident buffers grew after pipeline construction.
    #[inline]
    #[must_use]
    pub const fn resident_realloc_count(&self) -> u64 {
        self.resident_realloc_count
    }

    /// Validates [`PERSONA_CROWD_PGA_COMPUTE_WGSL`] and its compute pipeline layout on `device`.
    pub fn validate_wgsl_on_device(device: &wgpu::Device) -> Result<(), String> {
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let (_module, _bgl, _pipeline) = compile_pipeline_objects(device);
        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(format!(
                "persona_crowd_anim_gpu WGSL validation failed: {err}"
            ));
        }
        Ok(())
    }

    /// Evaluates and inertializes `npcs` (e.g. `10_000` crowd NPCs) directly on the GPU,
    /// emitting one Study-normalized [`PgaMotor3D`] per NPC with zero CPU per-bone loops.
    pub fn dispatch_10k_npcs(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        npcs: &[CrowdNpcStateGpu],
        gait: &FourierHermiteGait448,
        dt: f32,
        time_s: f32,
    ) -> Result<Vec<PgaMotor3D>, String> {
        self.dispatch_crowd_joints(
            device,
            queue,
            npcs,
            gait,
            CrowdAnimStepDesc {
                joints_per_npc: 1,
                dt,
                time_s,
            },
        )
    }

    /// Evaluates `step.joints_per_npc` GPU [`PgaMotor3D`] joints for every NPC in `npcs`
    /// from fresh per-NPC `root_motor` priors (stateless across calls).
    pub fn dispatch_crowd_joints(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        npcs: &[CrowdNpcStateGpu],
        gait: &FourierHermiteGait448,
        step: CrowdAnimStepDesc,
    ) -> Result<Vec<PgaMotor3D>, String> {
        self.dispatch_inner(device, queue, npcs, gait, step, true)
    }

    /// Advances persistent GPU inertialization state across consecutive frames (`b_prev_joints`
    /// is retained on GPU between calls), converging exponentially at rate `exp(-decay * dt)`.
    pub fn step_crowd_inertialized(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        npcs: &[CrowdNpcStateGpu],
        gait: &FourierHermiteGait448,
        step: CrowdAnimStepDesc,
    ) -> Result<Vec<PgaMotor3D>, String> {
        self.dispatch_inner(device, queue, npcs, gait, step, false)
    }

    /// Clears persistent GPU inertialization history (`b_prev_joints`) on the GPU queue.
    pub fn reset_inertial_history(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<(), String> {
        let mut pool = self
            .buffer_pool
            .lock()
            .map_err(|_| "persona_crowd_anim_gpu buffer pool lock poisoned".to_string())?;
        let prev_buf =
            pool.ensure_storage(device, KEY_PREV_JOINTS, 32, wgpu::BufferUsages::COPY_DST);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("persona_crowd_pga_reset_encoder"),
        });
        encoder.clear_buffer(prev_buf, 0, None);
        queue.submit(Some(encoder.finish()));
        Ok(())
    }

    /// Returns cumulative GPU buffer/bind-group allocation and reuse counters.
    pub fn buffer_pool_metrics(&self) -> Result<GpuAllocMetrics, String> {
        let pool = self
            .buffer_pool
            .lock()
            .map_err(|_| "persona_crowd_anim_gpu buffer pool lock poisoned".to_string())?;
        Ok(pool.metrics())
    }

    fn dispatch_inner(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        npcs: &[CrowdNpcStateGpu],
        gait: &FourierHermiteGait448,
        step: CrowdAnimStepDesc,
        clear_prev_joints: bool,
    ) -> Result<Vec<PgaMotor3D>, String> {
        if npcs.is_empty() || step.joints_per_npc == 0 {
            return Ok(Vec::new());
        }
        let npc_count =
            u32::try_from(npcs.len()).map_err(|_| "npc_count exceeds u32 capacity".to_string())?;
        let total_joints = npcs
            .len()
            .checked_mul(step.joints_per_npc as usize)
            .ok_or_else(|| "total joint count overflow".to_string())?;
        let out_byte_len = u64::try_from(
            total_joints
                .checked_mul(std::mem::size_of::<PgaMotor3D>())
                .ok_or_else(|| "output byte length overflow".to_string())?,
        )
        .map_err(|_| "output byte length exceeds u64".to_string())?;

        let uniforms = CrowdAnimDispatchUniforms {
            npc_count,
            joints_per_npc: step.joints_per_npc,
            dt: step.dt,
            time_s: step.time_s,
        };

        let mut pool = self
            .buffer_pool
            .lock()
            .map_err(|_| "persona_crowd_anim_gpu buffer pool lock poisoned".to_string())?;

        pool.write_pod(
            device,
            queue,
            KEY_UNIFORMS,
            &uniforms,
            wgpu::BufferUsages::UNIFORM,
        );
        const _: () = assert!(FOURIER_TOTAL_FLOATS == 112);
        pool.write_slice(
            device,
            queue,
            KEY_GAIT,
            &gait.coeffs,
            wgpu::BufferUsages::STORAGE,
        );
        pool.write_slice(device, queue, KEY_NPCS, npcs, wgpu::BufferUsages::STORAGE);
        pool.ensure_storage(
            device,
            KEY_PREV_JOINTS,
            out_byte_len,
            wgpu::BufferUsages::COPY_DST,
        );
        pool.ensure_storage(
            device,
            KEY_OUT_JOINTS,
            out_byte_len,
            wgpu::BufferUsages::COPY_SRC,
        );
        pool.ensure_readback(device, KEY_READBACK, out_byte_len);

        let bg_keys = [
            KEY_UNIFORMS,
            KEY_GAIT,
            KEY_NPCS,
            KEY_PREV_JOINTS,
            KEY_OUT_JOINTS,
        ];
        let _ = pool.ensure_buffer_bind_group(
            device,
            KEY_BIND_GROUP,
            &self.bind_group_layout,
            &bg_keys,
        );

        let prev_buf = pool.buffer(KEY_PREV_JOINTS);
        let out_buf = pool.buffer(KEY_OUT_JOINTS);
        let readback_buf = pool.buffer(KEY_READBACK);
        let bg = pool.bind_group(KEY_BIND_GROUP);

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("persona_crowd_pga_encoder"),
        });
        if clear_prev_joints {
            encoder.clear_buffer(prev_buf, 0, Some(out_byte_len));
        }
        let workgroups = npc_count.div_ceil(CROWD_PGA_WORKGROUP_SIZE);
        encode_compute_pass(
            &mut encoder,
            "cs_crowd_pga_eval_and_inertialize",
            &self.pipeline,
            &[bg],
            [workgroups, 1, 1],
        );
        encoder.copy_buffer_to_buffer(out_buf, 0, readback_buf, 0, out_byte_len);
        queue.submit(Some(encoder.finish()));

        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(format!(
                "persona_crowd_anim_gpu dispatch validation error: {err}"
            ));
        }

        read_mapped_pod::<PgaMotor3D>(device, readback_buf, total_joints)
            .map_err(|e| format!("persona_crowd_anim_gpu readback failed: {e}"))
    }
}

fn compile_pipeline_objects(
    device: &wgpu::Device,
) -> (
    wgpu::ShaderModule,
    wgpu::BindGroupLayout,
    wgpu::ComputePipeline,
) {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("persona_crowd_pga_compute_wgsl"),
        source: wgpu::ShaderSource::Wgsl(PERSONA_CROWD_PGA_COMPUTE_WGSL.into()),
    });
    let bind_group_layout = create_compute_bgl(device, "persona_crowd_pga_bgl", &BINDINGS_LAYOUT);
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("persona_crowd_pga_layout"),
        bind_group_layouts: &[Some(&bind_group_layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("cs_crowd_pga_eval_and_inertialize_pipeline"),
        layout: Some(&pipeline_layout),
        module: &module,
        entry_point: Some("cs_crowd_pga_eval_and_inertialize"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    (module, bind_group_layout, pipeline)
}

fn create_resident_npcs_buffer(device: &wgpu::Device, npc_capacity: usize) -> wgpu::Buffer {
    let bytes = (npc_capacity.max(1) * std::mem::size_of::<CrowdNpcStateGpu>()) as u64;
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("persona_crowd_pga_resident_npcs"),
        size: bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn create_resident_joint_buffers(
    device: &wgpu::Device,
    joint_capacity: usize,
) -> (wgpu::Buffer, wgpu::Buffer) {
    let bytes = (joint_capacity.max(1) * std::mem::size_of::<PgaMotor3D>()) as u64;
    let prev_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("persona_crowd_pga_resident_prev_joints"),
        size: bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("persona_crowd_pga_resident_out_joints"),
        size: bytes,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    (prev_buf, out_buf)
}

fn build_resident_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniforms_buf: &wgpu::Buffer,
    gait_buf: &wgpu::Buffer,
    npcs_buf: &wgpu::Buffer,
    prev_joints_buf: &wgpu::Buffer,
    out_joints_buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("persona_crowd_pga_resident_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniforms_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: gait_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: npcs_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: prev_joints_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: out_joints_buf.as_entire_binding(),
            },
        ],
    })
}

fn create_resident_resources(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    layout: &wgpu::BindGroupLayout,
    default_uniforms: &CrowdAnimDispatchUniforms,
    default_gait: &FourierHermiteGait448,
    npc_capacity: usize,
    joint_capacity: usize,
) -> (
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::BindGroup,
) {
    let uniforms_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("persona_crowd_pga_resident_uniforms"),
        size: std::mem::size_of::<CrowdAnimDispatchUniforms>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let gait_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("persona_crowd_pga_resident_gait"),
        size: std::mem::size_of::<FourierHermiteGait448>() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&uniforms_buf, 0, bytemuck::bytes_of(default_uniforms));
    queue.write_buffer(&gait_buf, 0, bytemuck::cast_slice(&default_gait.coeffs));

    let npcs_buf = create_resident_npcs_buffer(device, npc_capacity);
    let (prev_buf, out_buf) = create_resident_joint_buffers(device, joint_capacity);
    let bind_group = build_resident_bind_group(
        device,
        layout,
        &uniforms_buf,
        &gait_buf,
        &npcs_buf,
        &prev_buf,
        &out_buf,
    );
    (uniforms_buf, gait_buf, npcs_buf, prev_buf, out_buf, bind_group)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::{Quat, Vec3};
    use foreplay_core::persona_anim_rig::HUMANOID_RIG_BONE_COUNT;

    fn make_test_npcs(count: usize) -> Vec<CrowdNpcStateGpu> {
        let mut npcs = Vec::with_capacity(count);
        for i in 0..count {
            let f = i as f32;
            let pos = Vec3::new(
                (i % 100) as f32 * 1.5 - 75.0,
                0.0,
                (i / 100) as f32 * 1.5 - 75.0,
            );
            let yaw = (f * 0.137).sin() * std::f32::consts::PI;
            let raw_motor = PgaMotor3D::from_pos_quat(pos, Quat::from_rotation_y(yaw));
            // Flip sign on odd NPCs to exercise antipodal Spin(3) hemisphere alignment on GPU.
            let root_motor = if i % 2 == 1 {
                raw_motor.negated()
            } else {
                raw_motor
            };
            npcs.push(CrowdNpcStateGpu {
                phase: (f * 0.31) % std::f32::consts::TAU,
                speed_norm: 0.15 + 0.85 * ((i % 20) as f32 / 19.0),
                blend_alpha: 0.65 + 0.35 * ((i % 5) as f32 / 4.0),
                lod_tier: (i % 4) as u32,
                root_motor,
            });
        }
        npcs
    }

    fn assert_unit_motor(m: &PgaMotor3D, idx: usize) {
        assert!(
            m.real.iter().chain(m.dual.iter()).all(|v| v.is_finite()),
            "output motor[{idx}] contains non-finite component: {m:?}"
        );
        let norm = (m.real[0] * m.real[0]
            + m.real[1] * m.real[1]
            + m.real[2] * m.real[2]
            + m.real[3] * m.real[3])
            .sqrt();
        assert!(
            (norm - 1.0).abs() < 1e-4,
            "output motor[{idx}] real norm {norm} != 1.0"
        );
        let residual = m.study_residual().abs();
        assert!(
            residual < 1e-4,
            "output motor[{idx}] Study residual {residual} >= 1e-4"
        );
    }

    #[test]
    fn crowd_uniforms_and_state_layout_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<CrowdAnimDispatchUniforms>(), 16);
        assert_eq!(std::mem::size_of::<CrowdAnimDispatchUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<CrowdNpcStateGpu>(), 48);
        assert_eq!(std::mem::size_of::<CrowdNpcStateGpu>() % 16, 0);
        assert_eq!(std::mem::size_of::<PgaMotor3D>(), 32);
        assert_eq!(std::mem::size_of::<FourierHermiteGait448>(), 448);

        let u = CrowdAnimDispatchUniforms::default();
        assert_eq!(bytemuck::bytes_of(&u).len(), 16);
    }

    #[test]
    fn wgsl_naga_metal_compiles_and_dispatches_10k_npcs_on_gpu() {
        assert!(PERSONA_CROWD_PGA_COMPUTE_WGSL.contains("@compute @workgroup_size(64)"));
        assert!(PERSONA_CROWD_PGA_COMPUTE_WGSL.contains("fn cs_crowd_pga_eval_and_inertialize"));
        assert!(PERSONA_CROWD_PGA_COMPUTE_WGSL.contains("exp(-decay_rate * safe_dt)"));

        let render_device = crate::WgpuRenderDevice::new_or_fallback();
        if cfg!(target_os = "macos") {
            assert!(
                render_device.device().is_some(),
                "macOS Metal hardware device must be available for persona_crowd_anim_gpu validation"
            );
        }

        let (Some(device), Some(queue)) = (render_device.device(), render_device.queue()) else {
            return;
        };

        validate_wgsl_on_device(device)
            .expect("PERSONA_CROWD_PGA_COMPUTE_WGSL Naga/Metal validation must succeed");
        let pipeline = PersonaCrowdAnimGpuPipeline::new(device, queue)
            .expect("PersonaCrowdAnimGpuPipeline creation must succeed");

        let gait = FourierHermiteGait448::default_humanoid();
        let npcs = make_test_npcs(10_000);
        let outputs = pipeline
            .dispatch_10k_npcs(device, queue, &npcs, &gait, 1.0 / 60.0, 0.35)
            .expect("10,000-NPC GPU dispatch must succeed");

        assert_eq!(outputs.len(), 10_000);
        for (i, motor) in outputs.iter().enumerate() {
            assert_unit_motor(motor, i);
        }

        // Verify steady-state zero-reallocation reuse on a second 10,000-NPC dispatch.
        let metrics_before = pipeline.buffer_pool_metrics().expect("metrics");
        let outputs_repeat = pipeline
            .dispatch_10k_npcs(device, queue, &npcs, &gait, 1.0 / 60.0, 0.35)
            .expect("repeat 10,000-NPC GPU dispatch must succeed");
        assert_eq!(outputs, outputs_repeat);
        let metrics_after = pipeline.buffer_pool_metrics().expect("metrics");
        let delta = metrics_after.delta_since(metrics_before);
        assert_eq!(delta.buffers_created, 0);
        assert_eq!(delta.bind_groups_created, 0);

        // Verify antipodal sign invariance and non-trivial gait displacement.
        let base_npc = CrowdNpcStateGpu {
            phase: 0.9,
            speed_norm: 0.85,
            blend_alpha: 1.0,
            lod_tier: 2,
            root_motor: PgaMotor3D::from_pos_quat(
                Vec3::new(3.0, 0.0, -4.0),
                Quat::from_rotation_y(0.7),
            ),
        };
        let flipped_npc = CrowdNpcStateGpu {
            root_motor: base_npc.root_motor.negated(),
            ..base_npc
        };
        let pair = pipeline
            .dispatch_10k_npcs(
                device,
                queue,
                &[base_npc, flipped_npc],
                &gait,
                1.0 / 60.0,
                0.2,
            )
            .expect("antipodal pair dispatch");
        let (p0, q0) = pair[0].to_pos_quat();
        let (p1, q1) = pair[1].to_pos_quat();
        assert!(
            (p0 - p1).length() < 1e-4,
            "antipodal position mismatch: {p0:?} vs {p1:?}"
        );
        assert!(
            q0.dot(q1).abs() > 0.9999,
            "antipodal rotation mismatch: {q0:?} vs {q1:?}"
        );
        let (root_p, _) = base_npc.root_motor.to_pos_quat();
        assert!(
            (p0 - root_p).length() > 1e-4,
            "active gait must produce measurable root locomotion displacement"
        );
    }

    #[test]
    fn gpu_multijoint_and_exponential_inertializer_convergence() {
        let render_device = crate::WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (render_device.device(), render_device.queue()) else {
            return;
        };
        let pipeline = PersonaCrowdAnimGpuPipeline::new(device, queue)
            .expect("PersonaCrowdAnimGpuPipeline creation must succeed");
        let gait = FourierHermiteGait448::default_humanoid();
        let npcs = make_test_npcs(128);

        // 7-limb FourierHermiteGait448 GPU-vs-CPU exact parity check when inertializer settles.
        let parity_npc = [CrowdNpcStateGpu {
            phase: 1.23,
            speed_norm: 0.62,
            blend_alpha: 1.0,
            lod_tier: 2,
            root_motor: PgaMotor3D::IDENTITY,
        }];
        let gpu_7 = pipeline
            .dispatch_crowd_joints(
                device,
                queue,
                &parity_npc,
                &gait,
                CrowdAnimStepDesc {
                    joints_per_npc: 7,
                    dt: 10.0,
                    time_s: 0.0,
                },
            )
            .expect("7-limb parity dispatch must succeed");
        let cpu_7 = gait.synthesize_motors(1.23, 0.62 * 5.5, 0.0);
        assert_eq!(gpu_7.len(), 7);
        for (j, (gm, cm)) in gpu_7.iter().zip(cpu_7.iter()).enumerate() {
            assert_unit_motor(gm, j);
            let (gp, gq) = gm.to_pos_quat();
            let (cp, cq) = cm.to_pos_quat();
            assert!(
                (gp - cp).length() < 1e-5,
                "limb[{j}] pos mismatch: {gp:?} vs {cp:?}"
            );
            assert!(
                gq.dot(cq).abs() > 0.999_99,
                "limb[{j}] rot mismatch: {gq:?} vs {cq:?}"
            );
        }

        // 16-bone humanoid joint buffer dispatch entirely on GPU.
        let joints_16 = pipeline
            .dispatch_crowd_joints(
                device,
                queue,
                &npcs,
                &gait,
                CrowdAnimStepDesc {
                    joints_per_npc: HUMANOID_RIG_BONE_COUNT as u32,
                    dt: 1.0 / 60.0,
                    time_s: 0.5,
                },
            )
            .expect("16-bone crowd dispatch must succeed");
        assert_eq!(joints_16.len(), 128 * HUMANOID_RIG_BONE_COUNT);
        for (i, motor) in joints_16.iter().enumerate() {
            assert_unit_motor(motor, i);
        }

        // Persistent exponential inertializer converges toward steady gait target.
        pipeline
            .reset_inertial_history(device, queue)
            .expect("reset history");
        let static_npc = [CrowdNpcStateGpu {
            phase: 1.1,
            speed_norm: 0.7,
            blend_alpha: 1.0,
            lod_tier: 2,
            root_motor: PgaMotor3D::IDENTITY,
        }];
        let mut prev = PgaMotor3D::IDENTITY;
        let mut last_step_delta = f32::MAX;
        for step in 0..12 {
            let out = pipeline
                .step_crowd_inertialized(
                    device,
                    queue,
                    &static_npc,
                    &gait,
                    CrowdAnimStepDesc {
                        joints_per_npc: 1,
                        dt: 1.0 / 60.0,
                        time_s: 0.0,
                    },
                )
                .expect("inertialized step");
            assert_unit_motor(&out[0], step);
            let (p_curr, _) = out[0].to_pos_quat();
            let (p_prev, _) = prev.to_pos_quat();
            let step_delta = (p_curr - p_prev).length();
            if step >= 2 {
                assert!(
                    step_delta <= last_step_delta + 1e-6,
                    "exponential inertializer step delta must decay monotonically: step={step}, curr={step_delta}, prev={last_step_delta}"
                );
            }
            last_step_delta = step_delta;
            prev = out[0];
        }
        assert!(
            last_step_delta < 1e-3,
            "inertializer must settle near target: {last_step_delta}"
        );
    }

    #[test]
    fn gpu_resident_zero_readback_10k_pga_pass_reuses_buffers_and_matches_readback() {
        use std::time::Instant;

        let render_device = crate::WgpuRenderDevice::new_or_fallback();
        if cfg!(target_os = "macos") {
            assert!(
                render_device.device().is_some(),
                "macOS Metal hardware device must be available for zero-readback crowd PGA test"
            );
        }
        let (Some(device), Some(queue)) = (render_device.device(), render_device.queue()) else {
            return;
        };

        let mut pipeline = PersonaCrowdAnimGpuPipeline::new(device, queue)
            .expect("PersonaCrowdAnimGpuPipeline creation must succeed");
        let gait = FourierHermiteGait448::default_humanoid();
        let npcs = make_test_npcs(10_000);
        pipeline.upload_crowd_gait(queue, &gait);

        // 1. Run 8 consecutive zero-readback GPU-resident frames for N = 10,000 NPCs.
        let pool_metrics_before = pipeline.buffer_pool_metrics().expect("pool metrics");
        let reallocs_before = pipeline.resident_realloc_count();
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let t_batch_start = Instant::now();
        for frame in 0..8u32 {
            let params = CrowdAnimParamsGpu {
                npc_count: 10_000,
                joints_per_npc: 1,
                dt: 1.0 / 60.0,
                time_s: (frame as f32) * (1.0 / 60.0),
            };
            pipeline.upload_crowd_inputs(queue, &npcs, &params);
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("test_zero_readback_10k_crowd_pga"),
            });
            pipeline.encode_crowd_pga_pass(&mut encoder, 10_000);
            queue.submit(Some(encoder.finish()));
        }
        let encode_submit_us = t_batch_start.elapsed().as_secs_f64() * 1e6 / 8.0;
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let gpu_sync_us = t_batch_start.elapsed().as_secs_f64() * 1e6 / 8.0;

        if let Some(err) = pollster::block_on(scope.pop()) {
            panic!("zero-readback 10k crowd PGA pass validation error: {err}");
        }
        let pool_metrics_after = pipeline.buffer_pool_metrics().expect("pool metrics");
        let pool_delta = pool_metrics_after.delta_since(pool_metrics_before);
        assert_eq!(
            pool_delta,
            GpuAllocMetrics::default(),
            "zero-readback path must not touch the synchronous readback buffer pool"
        );
        assert_eq!(
            pipeline.resident_realloc_count(),
            reallocs_before,
            "8 consecutive 10k frames must reuse persistent GPU buffers with zero reallocations"
        );
        assert!(
            pipeline.output_buffer().size() >= (10_000 * std::mem::size_of::<PgaMotor3D>()) as u64
        );

        println!(
            "[metal-10k-pga-zero-readback] encode+submit={encode_submit_us:.1} us/frame | gpu_synced={gpu_sync_us:.1} us/frame | reallocs={} | readbacks=0",
            pipeline.resident_realloc_count()
        );

        // 2. Output parity against the existing readback path (`dispatch_10k_npcs`).
        let reference = pipeline
            .dispatch_10k_npcs(device, queue, &npcs, &gait, 1.0 / 60.0, 0.35)
            .expect("reference 10k readback dispatch must succeed");

        let parity_params = CrowdAnimParamsGpu {
            npc_count: 10_000,
            joints_per_npc: 1,
            dt: 1.0 / 60.0,
            time_s: 0.35,
        };
        pipeline.upload_crowd_inputs(queue, &npcs, &parity_params);
        let out_bytes = (10_000 * std::mem::size_of::<PgaMotor3D>()) as u64;
        let verify_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test_resident_parity_staging"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let scope_parity = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("test_resident_parity_encoder"),
        });
        pipeline.clear_resident_inertial_history(&mut encoder);
        pipeline.encode_crowd_pga_pass(&mut encoder, 10_000);
        encoder.copy_buffer_to_buffer(pipeline.output_buffer(), 0, &verify_staging, 0, out_bytes);
        queue.submit(Some(encoder.finish()));
        if let Some(err) = pollster::block_on(scope_parity.pop()) {
            panic!("parity check validation error: {err}");
        }
        let resident_out = read_mapped_pod::<PgaMotor3D>(device, &verify_staging, 10_000)
            .expect("test parity staging readback");
        assert_eq!(resident_out.len(), reference.len());
        assert_eq!(
            resident_out, reference,
            "GPU-resident encode_crowd_pga_pass output must match dispatch_10k_npcs bit-for-bit"
        );
        for (i, motor) in resident_out.iter().enumerate() {
            assert_unit_motor(motor, i);
        }

        // 3. Grow-on-demand check (> 10,000 NPCs grows once, then reuses).
        let npcs_12k = make_test_npcs(12_000);
        let params_12k = CrowdAnimParamsGpu {
            npc_count: 12_000,
            joints_per_npc: 1,
            dt: 1.0 / 60.0,
            time_s: 0.5,
        };
        let scope_grow = device.push_error_scope(wgpu::ErrorFilter::Validation);
        pipeline.upload_crowd_inputs(queue, &npcs_12k, &params_12k);
        assert_eq!(pipeline.resident_realloc_count(), 1);
        assert!(pipeline.resident_npc_capacity() >= 12_000);
        assert!(pipeline.resident_joint_capacity() >= 12_000);
        let mut enc_grow = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("test_resident_grow_12k"),
        });
        pipeline.encode_crowd_pga_pass(&mut enc_grow, 12_000);
        queue.submit(Some(enc_grow.finish()));

        // Repeat 12k frame must not reallocate.
        pipeline.upload_crowd_inputs(queue, &npcs_12k, &params_12k);
        assert_eq!(pipeline.resident_realloc_count(), 1);
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        if let Some(err) = pollster::block_on(scope_grow.pop()) {
            panic!("12k grow-on-demand validation error: {err}");
        }
    }
}
