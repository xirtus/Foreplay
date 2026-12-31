// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// Zero-upload GPU anatomy capsule poser (`GpuCapsulePoser`), shared by
// `NedoClothBatchGpu` (hero cloth) and `CrowdClothLodBatchGpu` (wrap LOD cloth).
//
// Portability & limits invariants:
// - Strictly within `wgpu::Limits::default()`: 1 uniform + 4 storage buffers
//   (4/8 SB), 0 B workgroup SRAM, `@workgroup_size(256, 1, 1)`, zero `shader-f16`.
// - Zero-copy compatible with `MovingMusclesBatchGpu::bone_affines_buffer()`
//   (`BoneAffine`, 48 B) and `MovingMusclesBatchGpu::pctrl_buffer()`
//   (`PersonReadCtrl`, 288 B stride = 72 u32 = 18 vec4<f32>, `place_c0/c1/c2`
//   at vec4 offsets 0..=2 with columns in `.xyz` and translation in `.w`).

struct PoseCapsUniforms {
    n_people: u32,
    n_caps: u32,
    n_bones: u32,
    person_offset: u32,
    pctrl_stride_u32: u32,
    use_pctrl: u32,
    _p0: u32,
    _p1: u32,
} // 32 bytes

struct RestCapsule {
    a_rad: vec4<f32>, // xyz = rest endpoint A, w = radius
    b_xyz: vec3<f32>, // xyz = rest endpoint B
    bone_idx: u32,    // clamped skeleton bone index
} // 32 bytes

struct BoneAffine {
    // Row-major 3x4 pose-space bone affine (matches `muscles_read_gpu.wgsl::BoneAffine`).
    r0: vec4<f32>,
    r1: vec4<f32>,
    r2: vec4<f32>,
} // 48 bytes

struct GpuCapsule {
    // xyz = posed endpoint A, w = radius.
    a_rad: vec4<f32>,
    // xyz = posed endpoint B, w = 0.0.
    b_pad: vec4<f32>,
} // 32 bytes

@group(0) @binding(0) var<uniform> u_pc: PoseCapsUniforms;
@group(0) @binding(1) var<storage, read> rest_caps: array<RestCapsule>;
@group(0) @binding(2) var<storage, read> bones: array<BoneAffine>;
@group(0) @binding(3) var<storage, read> pctrl_raw: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> out_caps: array<GpuCapsule>;

@compute @workgroup_size(256, 1, 1)
fn pose_capsules(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = u_pc.n_people * u_pc.n_caps;
    if (idx >= total || u_pc.n_caps == 0u || u_pc.n_bones == 0u) {
        return;
    }

    let lp = idx / u_pc.n_caps;
    let gp = u_pc.person_offset + lp;
    let rc = rest_caps[idx];
    let bi = min(rc.bone_idx, u_pc.n_bones - 1u);
    let m = bones[gp * u_pc.n_bones + bi];

    let a4 = vec4<f32>(rc.a_rad.xyz, 1.0);
    let b4 = vec4<f32>(rc.b_xyz, 1.0);
    var a = vec3<f32>(dot(m.r0, a4), dot(m.r1, a4), dot(m.r2, a4));
    var b = vec3<f32>(dot(m.r0, b4), dot(m.r1, b4), dot(m.r2, b4));

    if (u_pc.use_pctrl != 0u) {
        let base_v4 = gp * (u_pc.pctrl_stride_u32 >> 2u);
        let c0 = pctrl_raw[base_v4 + 0u];
        let c1 = pctrl_raw[base_v4 + 1u];
        let c2 = pctrl_raw[base_v4 + 2u];
        let t = vec3<f32>(c0.w, c1.w, c2.w);
        a = c0.xyz * a.x + c1.xyz * a.y + c2.xyz * a.z + t;
        b = c0.xyz * b.x + c1.xyz * b.y + c2.xyz * b.z + t;
    }

    out_caps[idx] = GpuCapsule(vec4<f32>(a, rc.a_rad.w), vec4<f32>(b, 0.0));
}
