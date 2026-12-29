// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// Single-dispatch GPU skin-wrap + analytic multi-capsule SDF clamp for crowd
// LOD cloth (`CrowdClothLodBatchGpu`).
//
// Portability & limits invariants:
// - Strictly within `wgpu::Limits::default()`: 1 uniform + 5 storage buffers
//   (5/8 SB), 0 B workgroup SRAM, `@workgroup_size(256, 1, 1)`, zero `shader-f16`.
// - Zero-copy compatible with `MovingMusclesBatchGpu::bone_affines_buffer()`
//   (`BoneAffine`, 48 B) and `MovingMusclesBatchGpu::pctrl_buffer()`
//   (`PersonReadCtrl`, 288 B stride = 72 u32 = 18 vec4<f32>, `place_c0/c1/c2`
//   at vec4 offsets 0..=2 with columns in `.xyz` and translation in `.w`).

struct WrapUniforms {
    n_wrap: u32,
    n_hero: u32,
    n_verts_tpl: u32,
    n_bones: u32,
    n_caps: u32,
    pctrl_stride_u32: u32,
    use_pctrl: u32,
    bone_person_offset: u32,
    body_margin: f32,
    _p0: f32,
    _p1: f32,
    _p2: f32,
}; // 48 bytes

struct WrapTemplateVert {
    // xyz = rest-pose position (un-posed from dressing_pose),
    // w   = fabric thickness (>= 0.0) for free cloth vertices, or -1.0 if pinned.
    rest_thick: vec4<f32>,
    // Top-4 Genny skeleton bone indices copied from nearest dressing-pose body vertex.
    bones: vec4<u32>,
    // Normalized linear-blend skinning weights (sum == 1.0).
    weights: vec4<f32>,
}; // 48 bytes

struct BoneAffine {
    // Row-major 3x4 pose-space bone affine (matches `muscles_read_gpu.wgsl::BoneAffine`).
    r0: vec4<f32>,
    r1: vec4<f32>,
    r2: vec4<f32>,
}; // 48 bytes

struct GpuCapsule {
    // xyz = segment endpoint A, w = capsule radius.
    a_rad: vec4<f32>,
    // xyz = segment endpoint B, w = 0.0.
    b_pad: vec4<f32>,
}; // 32 bytes

@group(0) @binding(0) var<uniform> u_wrap: WrapUniforms;
@group(0) @binding(1) var<storage, read> tpl_verts: array<WrapTemplateVert>;
@group(0) @binding(2) var<storage, read> bones: array<BoneAffine>;
@group(0) @binding(3) var<storage, read> pctrl_raw: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> capsules: array<GpuCapsule>;
@group(0) @binding(5) var<storage, read_write> out_pos: array<vec4<f32>>;

fn normalize_or_zero(v: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    if (l2 > 1.0e-24 && l2 < 1.0e38) {
        return v * inverseSqrt(l2);
    }
    return vec3<f32>(0.0);
}

// Resolves penetration against one capsule (`radius + margin`).
// Returns `vec4(resolved_pos, hit_flag)` where `hit_flag == 1.0` if pushed.
fn resolve_one_capsule(pos: vec3<f32>, cap: GpuCapsule, margin: f32) -> vec4<f32> {
    let a = cap.a_rad.xyz;
    let b = cap.b_pad.xyz;
    let goal_r = max(cap.a_rad.w + margin, 0.0);
    let ab = b - a;
    let ab2 = dot(ab, ab);
    var seg_t = 0.0;
    if (ab2 > 1.0e-10) {
        seg_t = clamp(dot(pos - a, ab) / ab2, 0.0, 1.0);
    }
    let closest = a + ab * seg_t;
    let diff = pos - closest;
    let d2 = dot(diff, diff);
    if (d2 < goal_r * goal_r) {
        // 1 um guard offsets f32 inverseSqrt rounding so post-push penetration is strictly 0.
        let push_r = goal_r + 1.0e-6;
        if (d2 > 1.0e-12) {
            return vec4<f32>(closest + diff * (push_r * inverseSqrt(d2)), 1.0);
        }
        var axis_n = vec3<f32>(0.0, 0.0, 1.0);
        if (ab2 > 1.0e-10) {
            let ab_n = ab * inverseSqrt(ab2);
            let ortho = select(
                vec3<f32>(1.0, 0.0, 0.0),
                vec3<f32>(0.0, 0.0, 1.0),
                abs(ab_n.z) < 0.9,
            );
            axis_n = normalize_or_zero(cross(ab_n, ortho));
        }
        return vec4<f32>(closest + axis_n * push_r, 1.0);
    }
    return vec4<f32>(pos, 0.0);
}

@compute @workgroup_size(256, 1, 1)
fn cloth_lod_wrap(@builtin(global_invocation_id) gid: vec3<u32>) {
    let gv = gid.x;
    let total_wrap = u_wrap.n_wrap * u_wrap.n_verts_tpl;
    if (gv >= total_wrap) {
        return;
    }

    let wi = gv / u_wrap.n_verts_tpl;
    let vi = gv % u_wrap.n_verts_tpl;
    let tpl = tpl_verts[vi];

    let bone_person = u_wrap.bone_person_offset + wi;
    let bone_base = bone_person * u_wrap.n_bones;
    let p4 = vec4<f32>(tpl.rest_thick.xyz, 1.0);

    var r0 = vec4<f32>(0.0);
    var r1 = vec4<f32>(0.0);
    var r2 = vec4<f32>(0.0);
    let w = tpl.weights;
    let b = tpl.bones;
    if (w.x > 0.0) {
        let m0 = bones[bone_base + b.x];
        r0 = r0 + m0.r0 * w.x;
        r1 = r1 + m0.r1 * w.x;
        r2 = r2 + m0.r2 * w.x;
    }
    if (w.y > 0.0) {
        let m1 = bones[bone_base + b.y];
        r0 = r0 + m1.r0 * w.y;
        r1 = r1 + m1.r1 * w.y;
        r2 = r2 + m1.r2 * w.y;
    }
    if (w.z > 0.0) {
        let m2 = bones[bone_base + b.z];
        r0 = r0 + m2.r0 * w.z;
        r1 = r1 + m2.r1 * w.z;
        r2 = r2 + m2.r2 * w.z;
    }
    if (w.w > 0.0) {
        let m3 = bones[bone_base + b.w];
        r0 = r0 + m3.r0 * w.w;
        r1 = r1 + m3.r1 * w.w;
        r2 = r2 + m3.r2 * w.w;
    }

    var pos = vec3<f32>(dot(r0, p4), dot(r1, p4), dot(r2, p4));

    if (u_wrap.use_pctrl != 0u) {
        let person_idx = u_wrap.n_hero + wi;
        let base_v4 = person_idx * (u_wrap.pctrl_stride_u32 >> 2u);
        let c0 = pctrl_raw[base_v4 + 0u];
        let c1 = pctrl_raw[base_v4 + 1u];
        let c2 = pctrl_raw[base_v4 + 2u];
        pos = c0.xyz * pos.x + c1.xyz * pos.y + c2.xyz * pos.z + vec3<f32>(c0.w, c1.w, c2.w);
    }

    if (tpl.rest_thick.w >= 0.0 && u_wrap.n_caps > 0u) {
        let c_base = wi * u_wrap.n_caps;
        let margin = tpl.rest_thick.w + u_wrap.body_margin;
        for (var sweep = 0u; sweep < 32u; sweep = sweep + 1u) {
            var hit = false;
            for (var ci = 0u; ci < u_wrap.n_caps; ci = ci + 1u) {
                let res = resolve_one_capsule(pos, capsules[c_base + ci], margin);
                pos = res.xyz;
                if (res.w > 0.5) {
                    hit = true;
                }
            }
            if (!hit) {
                break;
            }
        }
    }

    out_pos[gv] = vec4<f32>(pos, 1.0);
}
