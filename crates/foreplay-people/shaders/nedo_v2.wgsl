// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// Portable WGSL compute solver for real #1070 NEDO0001 (113,574-param LearnedOptimizer,
// W=96, MLP=384, depth=1) and zero-readback #1058 GPU cloth simulation with vertex-gather
// CSR Savile energy gradients and analytic 17-capsule body collision.
//
// Hard portability invariants:
// - Strictly <= 8 storage buffers per shader stage (max used here: 7) within wgpu::Limits::default().
// - Strictly <= 16,384 B workgroup storage per entry point (max used here: 8,192 B).
// - Zero shader-f16 extension required (100% portable Metal M5, Vulkan RTX 3070, WebGPU).
// - Zero ptr<storage, ...> function parameters; zero atomics; uniform workgroup barriers.

const NEDO_WIDTH: u32 = 96u;
const NEDO_WIDTH4: u32 = 24u;
const NEDO_MLP: u32 = 384u;
const LN_EPS_F32: f32 = 1.0e-5;
const MIN_LOG_SCALE: f32 = -20.0;
const F32_TINY: f32 = 1.1754945e-38;
const FRAC_1_SQRT_2: f32 = 0.7071067811865476;

// Exact flat parameter offsets matching savile::nedo::OFFSETS (113,574 f32 = 454,296 B,
// zero-padded by +2 f32 to 113,576 f32 = 454,304 B on GPU for 16-byte vec4 alignment).
// Linear weights are uploaded pre-transposed [in_d, out_d] at the exact same offsets.
const OFF_ENC0_W4: u32 = 0u;      // 0 / 4, [9, 96] = 216 vec4
const OFF_ENC0_B4: u32 = 216u;    // 864 / 4, [96] = 24 vec4
const OFF_DIR1_W4: u32 = 25920u;  // 103680 / 4, [96, 3] = 72 vec4
const OFF_DIR1_B4: u32 = 25992u;  // 103968 / 4, [3] in .xyz
const OFF_SCL0_W: u32 = 103971u;  // [96, 96]
const OFF_SCL0_B: u32 = 113187u;  // [96]
const OFF_SCL1_W: u32 = 113283u;  // [96, 3]
const OFF_SCL1_B: u32 = 113571u;  // [3]

struct NedoUniforms {
    n_people: u32,
    n_verts_tpl: u32,
    n_comp_tpl: u32,
    total_verts: u32,
    total_comps: u32,
    person_off: u32,
    vert_off: u32,
    comp_off: u32,
} // 32 bytes

struct GemmUniforms {
    rows: u32,
    in_d: u32,
    out_d: u32,
    w_off: u32,
    b_off: u32,
    act_kind: u32, // 0=store, 1=res_add, 2=silu, 3=gelu
    src_row_off: u32,
    dst_row_off: u32,
} // 32 bytes

struct ClothSimUniforms {
    n_people: u32,
    n_verts_tpl: u32,
    n_comp_tpl: u32,
    n_hinges_tpl: u32,
    total_verts: u32,
    total_comps: u32,
    n_caps: u32,
    reset_log_scale: u32,
    dt: f32,
    inv_dt: f32,
    inv_dt2: f32,
    vel_decay_dt: f32,
    grav_dt2_x: f32,
    grav_dt2_y: f32,
    grav_dt2_z: f32,
    body_margin: f32,
    init_log_scale: f32,
    _p0: f32,
    _p1: f32,
    _p2: f32,
} // 80 bytes

struct GpuWeave {
    ids: vec4<u32>,      // x=a, y=b, z=c, w=0
    uv: vec4<f32>,       // x=u.x, y=u.y, z=v.x, w=v.y
    inv_soft: vec4<f32>, // x=1/soft[0], y=1/soft[1], z=1/soft[2], w=0
} // 48 bytes

struct GpuHinge {
    ids: vec4<u32>,    // x=i0, y=i1, z=i2, w=i3
    k: vec4<f32>,      // x=k0, y=k1, z=k2, w=k3
    params: vec4<f32>, // x=1/soft, y=area, z=crease[0], w=crease[1]
} // 48 bytes

struct GpuCapsule {
    a_rad: vec4<f32>, // xyz=A, w=radius
    b_pad: vec4<f32>, // xyz=B, w=0
} // 32 bytes

// ---------- Math helpers ----------

fn safe_tanh(x: f32) -> f32 {
    return tanh(clamp(x, -15.0, 15.0));
}

fn safe_tanh_v3(x: vec3<f32>) -> vec3<f32> {
    return tanh(clamp(x, vec3<f32>(-15.0), vec3<f32>(15.0)));
}

fn soft_clip_v3(x: vec3<f32>) -> vec3<f32> {
    return 10.0 * safe_tanh_v3(x * 0.1);
}

fn silu(x: f32) -> f32 {
    let xc = clamp(x, -80.0, 80.0);
    return x / (1.0 + exp(-xc));
}

fn silu_v4(x: vec4<f32>) -> vec4<f32> {
    let xc = clamp(x, vec4<f32>(-80.0), vec4<f32>(80.0));
    return x / (vec4<f32>(1.0) + exp(-xc));
}

// Abramowitz & Stegun 7.1.26 matching savile::nedo::erf_approx_f32 (max err < 1.5e-7).
fn erf_approx_v4(x: vec4<f32>) -> vec4<f32> {
    let s = select(vec4<f32>(1.0), vec4<f32>(-1.0), x < vec4<f32>(0.0));
    let ax = abs(x);
    let t = vec4<f32>(1.0) / (vec4<f32>(1.0) + ax * 0.3275911);
    var poly = t * 1.0614054 - vec4<f32>(1.453152);
    poly = fma(poly, t, vec4<f32>(1.4214137));
    poly = fma(poly, t, vec4<f32>(-0.28449674));
    poly = fma(poly, t, vec4<f32>(0.2548296));
    poly = poly * t;
    let ex = exp(-min(ax * ax, vec4<f32>(87.0)));
    return s * (vec4<f32>(1.0) - poly * ex);
}

fn gelu_exact_v4(x: vec4<f32>) -> vec4<f32> {
    return (x * 0.5) * (vec4<f32>(1.0) + erf_approx_v4(x * FRAC_1_SQRT_2));
}

fn apply_act_v4(x: vec4<f32>, act_kind: u32) -> vec4<f32> {
    if (act_kind == 2u) {
        return silu_v4(x);
    }
    if (act_kind == 3u) {
        return gelu_exact_v4(x);
    }
    return x;
}

fn normalize_or_zero(v: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    if (l2 > 1.0e-24 && l2 < 1.0e38) {
        return v * inverseSqrt(l2);
    }
    return vec3<f32>(0.0);
}

// Resolves penetration against one capsule (`max(radius + margin, 0.0)`).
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
        // 1 um guard offsets f32 inverseSqrt rounding so post-push penetration is strictly 0
        // and isolated-capsule hits early-out on the next sweep instead of bouncing.
        let push_r = goal_r + 1.0e-6;
        if (d2 > 1.0e-12) {
            return vec4<f32>(closest + diff * (push_r * inverseSqrt(d2)), 1.0);
        }
        var axis_n = vec3<f32>(0.0, 0.0, 1.0);
        if (ab2 > 1.0e-10) {
            let ab_n = ab * inverseSqrt(ab2);
            let ortho = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(ab_n.z) < 0.9);
            axis_n = normalize_or_zero(cross(ab_n, ortho));
        }
        return vec4<f32>(closest + axis_n * push_r, 1.0);
    }
    return vec4<f32>(pos, 0.0);
}

// ============================================================================
// PART A: NedoNetGpu (113,574-param LearnedOptimizer, W=96, MLP=384, depth=1)
// ============================================================================

// ---------- Pass A1: nedo_rms_reduce (5 storage buffers, 3,072 B shared) ----------
@group(0) @binding(0) var<uniform> u_rms: NedoUniforms;
@group(0) @binding(1) var<storage, read> rms_vinfo: array<u32>;
@group(0) @binding(2) var<storage, read> rms_cptr: array<u32>;
@group(0) @binding(3) var<storage, read> rms_cverts: array<u32>;
@group(0) @binding(4) var<storage, read> rms_grad: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> rms_comp_sr: array<vec4<f32>>;

var<workgroup> sh_rms_max: array<f32, 256>;
var<workgroup> sh_rms_cnt: array<u32, 256>;
var<workgroup> sh_rms_sq: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn nedo_rms_reduce(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let gcid = wid.x;
    let valid = gcid < u_rms.total_comps;
    var p_base = 0u;
    var c_start = 0u;
    var c_len = 0u;
    if (valid) {
        let p = gcid / u_rms.n_comp_tpl;
        let lc = gcid % u_rms.n_comp_tpl;
        p_base = p * u_rms.n_verts_tpl;
        c_start = rms_cptr[lc];
        c_len = rms_cptr[lc + 1u] - c_start;
    }

    var local_max = 0.0;
    var local_cnt = 0u;
    var k = lid.x;
    while (k < c_len) {
        let lv = rms_cverts[c_start + k];
        let is_pin = (rms_vinfo[lv] >> 31u) != 0u;
        if (!is_pin) {
            local_cnt = local_cnt + 1u;
            let ag = abs(rms_grad[p_base + lv].xyz);
            local_max = max(local_max, max(ag.x, max(ag.y, ag.z)));
        }
        k = k + 256u;
    }

    let tid = lid.x;
    sh_rms_max[tid] = local_max;
    sh_rms_cnt[tid] = local_cnt;
    workgroupBarrier();

    for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            sh_rms_max[tid] = max(sh_rms_max[tid], sh_rms_max[tid + stride]);
            sh_rms_cnt[tid] = sh_rms_cnt[tid] + sh_rms_cnt[tid + stride];
        }
        workgroupBarrier();
    }

    let peak = sh_rms_max[0];
    let free_cnt = sh_rms_cnt[0];
    let inv_peak = select(1.0, 1.0 / max(peak, F32_TINY), peak > 0.0);

    var local_sq = 0.0;
    k = lid.x;
    while (k < c_len) {
        let lv = rms_cverts[c_start + k];
        let is_pin = (rms_vinfo[lv] >> 31u) != 0u;
        if (!is_pin) {
            let sg = rms_grad[p_base + lv].xyz * inv_peak;
            local_sq = local_sq + dot(sg, sg);
        }
        k = k + 256u;
    }

    sh_rms_sq[tid] = local_sq;
    workgroupBarrier();

    for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            sh_rms_sq[tid] = sh_rms_sq[tid] + sh_rms_sq[tid + stride];
        }
        workgroupBarrier();
    }

    if (valid && tid == 0u) {
        let denom = max(f32(free_cnt * 3u), 1.0);
        let mean_sq = max(sh_rms_sq[0] / denom, F32_TINY);
        let rms_val = max(peak * sqrt(mean_sq), F32_TINY);
        let prev = rms_comp_sr[gcid];
        rms_comp_sr[gcid] = vec4<f32>(prev.xyz, rms_val);
    }
}

// ---------- Pass A2: nedo_encode0 (9->96 + SiLU, vec4, 7 storage buffers, 3,840 B shared) ----------
@group(0) @binding(0) var<uniform> u_e0: NedoUniforms;
@group(0) @binding(1) var<storage, read> e0_weights: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> e0_vinfo: array<u32>;
@group(0) @binding(3) var<storage, read> e0_grad: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> e0_last_g: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> e0_last_u: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> e0_comp_sr: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> e0_dst: array<vec4<f32>>;

var<workgroup> sh_e0_w: array<vec4<f32>, 216>; // 9 * 24 vec4 (3,456 B)
var<workgroup> sh_e0_b: array<vec4<f32>, 24>;  // 24 vec4 (384 B)

@compute @workgroup_size(8, 32, 1)
fn nedo_encode0(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lx = lid.x;
    let ly = lid.y;
    let tid = ly * 8u + lx;

    if (tid < 216u) {
        sh_e0_w[tid] = e0_weights[OFF_ENC0_W4 + tid];
    }
    if (tid < 24u) {
        sh_e0_b[tid] = e0_weights[OFF_ENC0_B4 + tid];
    }
    workgroupBarrier();

    let gv = wid.x * 32u + ly;
    if (gv >= u_e0.total_verts) {
        return;
    }

    let p = gv / u_e0.n_verts_tpl;
    let lv = gv % u_e0.n_verts_tpl;
    let vi = e0_vinfo[lv];
    let lc = vi & 0x7FFFFFFFu;
    let is_pin = (vi >> 31u) != 0u;
    let sr = e0_comp_sr[u_e0.comp_off + p * u_e0.n_comp_tpl + lc];
    let rms_v = vec3<f32>(sr.w);
    let us = max(exp(clamp(sr.xyz, vec3<f32>(-87.0), vec3<f32>(87.0))), vec3<f32>(F32_TINY));

    let gv_g = u_e0.vert_off + gv;
    let rg = select(e0_grad[gv_g].xyz, vec3<f32>(0.0), is_pin);
    let lg = select(e0_last_g[gv_g].xyz, vec3<f32>(0.0), is_pin);
    let lu = select(e0_last_u[gv_g].xyz, vec3<f32>(0.0), is_pin);

    let f012 = soft_clip_v3(rg / rms_v);
    let f345 = soft_clip_v3(lg / rms_v);
    let f678 = soft_clip_v3(lu / us);

    let c0 = lx;
    let c1 = lx + 8u;
    let c2 = lx + 16u;

    var s0 = sh_e0_b[c0];
    var s1 = sh_e0_b[c1];
    var s2 = sh_e0_b[c2];

    let fx0 = vec4<f32>(f012.x);
    s0 = fma(fx0, sh_e0_w[0u * 24u + c0], s0);
    s1 = fma(fx0, sh_e0_w[0u * 24u + c1], s1);
    s2 = fma(fx0, sh_e0_w[0u * 24u + c2], s2);

    let fx1 = vec4<f32>(f012.y);
    s0 = fma(fx1, sh_e0_w[1u * 24u + c0], s0);
    s1 = fma(fx1, sh_e0_w[1u * 24u + c1], s1);
    s2 = fma(fx1, sh_e0_w[1u * 24u + c2], s2);

    let fx2 = vec4<f32>(f012.z);
    s0 = fma(fx2, sh_e0_w[2u * 24u + c0], s0);
    s1 = fma(fx2, sh_e0_w[2u * 24u + c1], s1);
    s2 = fma(fx2, sh_e0_w[2u * 24u + c2], s2);

    let fx3 = vec4<f32>(f345.x);
    s0 = fma(fx3, sh_e0_w[3u * 24u + c0], s0);
    s1 = fma(fx3, sh_e0_w[3u * 24u + c1], s1);
    s2 = fma(fx3, sh_e0_w[3u * 24u + c2], s2);

    let fx4 = vec4<f32>(f345.y);
    s0 = fma(fx4, sh_e0_w[4u * 24u + c0], s0);
    s1 = fma(fx4, sh_e0_w[4u * 24u + c1], s1);
    s2 = fma(fx4, sh_e0_w[4u * 24u + c2], s2);

    let fx5 = vec4<f32>(f345.z);
    s0 = fma(fx5, sh_e0_w[5u * 24u + c0], s0);
    s1 = fma(fx5, sh_e0_w[5u * 24u + c1], s1);
    s2 = fma(fx5, sh_e0_w[5u * 24u + c2], s2);

    let fx6 = vec4<f32>(f678.x);
    s0 = fma(fx6, sh_e0_w[6u * 24u + c0], s0);
    s1 = fma(fx6, sh_e0_w[6u * 24u + c1], s1);
    s2 = fma(fx6, sh_e0_w[6u * 24u + c2], s2);

    let fx7 = vec4<f32>(f678.y);
    s0 = fma(fx7, sh_e0_w[7u * 24u + c0], s0);
    s1 = fma(fx7, sh_e0_w[7u * 24u + c1], s1);
    s2 = fma(fx7, sh_e0_w[7u * 24u + c2], s2);

    let fx8 = vec4<f32>(f678.z);
    s0 = fma(fx8, sh_e0_w[8u * 24u + c0], s0);
    s1 = fma(fx8, sh_e0_w[8u * 24u + c1], s1);
    s2 = fma(fx8, sh_e0_w[8u * 24u + c2], s2);

    let dst_base4 = gv * NEDO_WIDTH4;
    e0_dst[dst_base4 + c0] = silu_v4(s0);
    e0_dst[dst_base4 + c1] = silu_v4(s1);
    e0_dst[dst_base4 + c2] = silu_v4(s2);
}

// ---------- Pass A3: nedo_gemm_tiled (vec4 BM=64, BN=64, BK=16; 3 storage buffers, 8,192 B shared) ----------
// Serves enc1 [96->96], b_proj [96->96 + res], b_mlp0 [96->384 + gelu],
// b_mlp1 [384->96 + res], and dir0 [96->96 + silu] with chunked row offsets.
// All in_d, out_d, w_off, and b_off are compile-time asserted multiples of 4.
@group(0) @binding(0) var<uniform> u_gm: GemmUniforms;
@group(0) @binding(1) var<storage, read> gm_weights: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> gm_src: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> gm_dst: array<vec4<f32>>;

var<workgroup> sh_gm_a: array<vec4<f32>, 256>; // 64 rows * 4 vec4 (16 K-cols) = 4,096 B
var<workgroup> sh_gm_b: array<vec4<f32>, 256>; // 16 K-rows * 16 vec4 (64 N-cols) = 4,096 B

@compute @workgroup_size(16, 16, 1)
fn nedo_gemm_tiled(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tx = lid.x;
    let ty = lid.y;
    let tid = ty * 16u + tx;

    let in_d4 = u_gm.in_d >> 2u;
    let out_d4 = u_gm.out_d >> 2u;
    let w_off4 = u_gm.w_off >> 2u;
    let b_off4 = u_gm.b_off >> 2u;

    let tile_m = wid.y * 64u;
    let tile_n4 = wid.x * 16u;

    // Cooperative load coords: A = [64, 4 vec4], B = [16, 16 vec4].
    let ra = tid >> 2u;
    let ka4 = tid & 3u;
    let gr_a = tile_m + ra;
    let a_row_ok = gr_a < u_gm.rows;
    let a_row_base = (u_gm.src_row_off + gr_a) * in_d4;

    let kb = ty;
    let gc4_b = tile_n4 + tx;
    let b_col_ok = gc4_b < out_d4;

    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);

    let r0 = ty;
    let r1 = ty + 16u;
    let r2 = ty + 32u;
    let r3 = ty + 48u;
    let r0_4 = r0 * 4u;
    let r1_4 = r1 * 4u;
    let r2_4 = r2 * 4u;
    let r3_4 = r3 * 4u;

    for (var k0_4 = 0u; k0_4 < in_d4; k0_4 = k0_4 + 4u) {
        let gk4 = k0_4 + ka4;
        var va = vec4<f32>(0.0);
        if (a_row_ok && gk4 < in_d4) {
            va = gm_src[a_row_base + gk4];
        }
        sh_gm_a[tid] = va;

        let gk = (k0_4 << 2u) + kb;
        var vb = vec4<f32>(0.0);
        if (gk < u_gm.in_d && b_col_ok) {
            vb = gm_weights[w_off4 + gk * out_d4 + gc4_b];
        }
        sh_gm_b[tid] = vb;

        workgroupBarrier();

        for (var k4 = 0u; k4 < 4u; k4 = k4 + 1u) {
            let a0 = sh_gm_a[r0_4 + k4];
            let a1 = sh_gm_a[r1_4 + k4];
            let a2 = sh_gm_a[r2_4 + k4];
            let a3 = sh_gm_a[r3_4 + k4];
            let bk_base = (k4 << 6u) + tx;

            let b0 = sh_gm_b[bk_base];
            acc0 = fma(vec4<f32>(a0.x), b0, acc0);
            acc1 = fma(vec4<f32>(a1.x), b0, acc1);
            acc2 = fma(vec4<f32>(a2.x), b0, acc2);
            acc3 = fma(vec4<f32>(a3.x), b0, acc3);

            let b1 = sh_gm_b[bk_base + 16u];
            acc0 = fma(vec4<f32>(a0.y), b1, acc0);
            acc1 = fma(vec4<f32>(a1.y), b1, acc1);
            acc2 = fma(vec4<f32>(a2.y), b1, acc2);
            acc3 = fma(vec4<f32>(a3.y), b1, acc3);

            let b2 = sh_gm_b[bk_base + 32u];
            acc0 = fma(vec4<f32>(a0.z), b2, acc0);
            acc1 = fma(vec4<f32>(a1.z), b2, acc1);
            acc2 = fma(vec4<f32>(a2.z), b2, acc2);
            acc3 = fma(vec4<f32>(a3.z), b2, acc3);

            let b3 = sh_gm_b[bk_base + 48u];
            acc0 = fma(vec4<f32>(a0.w), b3, acc0);
            acc1 = fma(vec4<f32>(a1.w), b3, acc1);
            acc2 = fma(vec4<f32>(a2.w), b3, acc2);
            acc3 = fma(vec4<f32>(a3.w), b3, acc3);
        }

        workgroupBarrier();
    }

    if (!b_col_ok) {
        return;
    }

    let bias = gm_weights[b_off4 + gc4_b];
    let v0 = acc0 + bias;
    let v1 = acc1 + bias;
    let v2 = acc2 + bias;
    let v3 = acc3 + bias;

    let gr0 = tile_m + r0;
    let gr1 = tile_m + r1;
    let gr2 = tile_m + r2;
    let gr3 = tile_m + r3;

    if (u_gm.act_kind == 1u) {
        if (gr0 < u_gm.rows) {
            let idx = (u_gm.dst_row_off + gr0) * out_d4 + gc4_b;
            gm_dst[idx] = gm_dst[idx] + v0;
        }
        if (gr1 < u_gm.rows) {
            let idx = (u_gm.dst_row_off + gr1) * out_d4 + gc4_b;
            gm_dst[idx] = gm_dst[idx] + v1;
        }
        if (gr2 < u_gm.rows) {
            let idx = (u_gm.dst_row_off + gr2) * out_d4 + gc4_b;
            gm_dst[idx] = gm_dst[idx] + v2;
        }
        if (gr3 < u_gm.rows) {
            let idx = (u_gm.dst_row_off + gr3) * out_d4 + gc4_b;
            gm_dst[idx] = gm_dst[idx] + v3;
        }
    } else {
        if (gr0 < u_gm.rows) {
            gm_dst[(u_gm.dst_row_off + gr0) * out_d4 + gc4_b] = apply_act_v4(v0, u_gm.act_kind);
        }
        if (gr1 < u_gm.rows) {
            gm_dst[(u_gm.dst_row_off + gr1) * out_d4 + gc4_b] = apply_act_v4(v1, u_gm.act_kind);
        }
        if (gr2 < u_gm.rows) {
            gm_dst[(u_gm.dst_row_off + gr2) * out_d4 + gc4_b] = apply_act_v4(v2, u_gm.act_kind);
        }
        if (gr3 < u_gm.rows) {
            gm_dst[(u_gm.dst_row_off + gr3) * out_d4 + gc4_b] = apply_act_v4(v3, u_gm.act_kind);
        }
    }
}

// ---------- Pass A4: nedo_layernorm (W=96, vec4, 3 storage buffers, 2,048 B shared) ----------
@group(0) @binding(0) var<uniform> u_ln: GemmUniforms;
@group(0) @binding(1) var<storage, read> ln_weights: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> ln_src: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> ln_dst: array<vec4<f32>>;

var<workgroup> sh_ln_sum: array<f32, 256>;
var<workgroup> sh_ln_var: array<f32, 256>;

@compute @workgroup_size(8, 32, 1)
fn nedo_layernorm(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lx = lid.x;
    let ly = lid.y;
    let gv = wid.x * 32u + ly;
    let valid = gv < u_ln.rows;
    let base4 = gv * NEDO_WIDTH4;
    let c0 = lx;
    let c1 = lx + 8u;
    let c2 = lx + 16u;

    var v0 = vec4<f32>(0.0);
    var v1 = vec4<f32>(0.0);
    var v2 = vec4<f32>(0.0);
    if (valid) {
        v0 = ln_src[base4 + c0];
        v1 = ln_src[base4 + c1];
        v2 = ln_src[base4 + c2];
    }

    let row_base = ly * 8u;
    sh_ln_sum[row_base + lx] = dot(v0 + v1 + v2, vec4<f32>(1.0));
    workgroupBarrier();

    let s01 = sh_ln_sum[row_base + 0u] + sh_ln_sum[row_base + 1u];
    let s23 = sh_ln_sum[row_base + 2u] + sh_ln_sum[row_base + 3u];
    let s45 = sh_ln_sum[row_base + 4u] + sh_ln_sum[row_base + 5u];
    let s67 = sh_ln_sum[row_base + 6u] + sh_ln_sum[row_base + 7u];
    let mean = ((s01 + s23) + (s45 + s67)) * (1.0 / 96.0);
    let mean_v = vec4<f32>(mean);

    let d0 = v0 - mean_v;
    let d1 = v1 - mean_v;
    let d2 = v2 - mean_v;

    sh_ln_var[row_base + lx] = dot(d0, d0) + dot(d1, d1) + dot(d2, d2);
    workgroupBarrier();

    let q01 = sh_ln_var[row_base + 0u] + sh_ln_var[row_base + 1u];
    let q23 = sh_ln_var[row_base + 2u] + sh_ln_var[row_base + 3u];
    let q45 = sh_ln_var[row_base + 4u] + sh_ln_var[row_base + 5u];
    let q67 = sh_ln_var[row_base + 6u] + sh_ln_var[row_base + 7u];
    let inv_std = inverseSqrt(((q01 + q23) + (q45 + q67)) * (1.0 / 96.0) + LN_EPS_F32);

    if (valid) {
        let w_off4 = u_ln.w_off >> 2u;
        let b_off4 = u_ln.b_off >> 2u;
        ln_dst[base4 + c0] = fma(d0 * inv_std, ln_weights[w_off4 + c0], ln_weights[b_off4 + c0]);
        ln_dst[base4 + c1] = fma(d1 * inv_std, ln_weights[w_off4 + c1], ln_weights[b_off4 + c1]);
        ln_dst[base4 + c2] = fma(d2 * inv_std, ln_weights[w_off4 + c2], ln_weights[b_off4 + c2]);
    }
}

// ---------- Pass A5: nedo_graph_mean (1-ring CSR neighbor mean, vec4, 4 storage buffers) ----------
@group(0) @binding(0) var<uniform> u_gr: NedoUniforms;
@group(0) @binding(1) var<storage, read> gr_row_ptr: array<u32>;
@group(0) @binding(2) var<storage, read> gr_neighbors: array<u32>;
@group(0) @binding(3) var<storage, read> gr_src: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> gr_dst: array<vec4<f32>>;

@compute @workgroup_size(8, 32, 1)
fn nedo_graph_mean(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let gv = wid.x * 32u + lid.y;
    if (gv >= u_gr.total_verts) {
        return;
    }
    let p = gv / u_gr.n_verts_tpl;
    let lv = gv % u_gr.n_verts_tpl;
    let p_base = p * u_gr.n_verts_tpl;
    let e_start = gr_row_ptr[lv];
    let e_end = gr_row_ptr[lv + 1u];

    let c0 = lid.x;
    let c1 = lid.x + 8u;
    let c2 = lid.x + 16u;
    var s0 = vec4<f32>(0.0);
    var s1 = vec4<f32>(0.0);
    var s2 = vec4<f32>(0.0);
    for (var e = e_start; e < e_end; e = e + 1u) {
        let nb_base4 = (p_base + gr_neighbors[e]) * NEDO_WIDTH4;
        s0 = s0 + gr_src[nb_base4 + c0];
        s1 = s1 + gr_src[nb_base4 + c1];
        s2 = s2 + gr_src[nb_base4 + c2];
    }
    if (e_end > e_start) {
        let inv_deg = 1.0 / f32(e_end - e_start);
        s0 = s0 * inv_deg;
        s1 = s1 * inv_deg;
        s2 = s2 * inv_deg;
    }
    let dst_base4 = gv * NEDO_WIDTH4;
    gr_dst[dst_base4 + c0] = s0;
    gr_dst[dst_base4 + c1] = s1;
    gr_dst[dst_base4 + c2] = s2;
}

// ---------- Pass A6: nedo_dir1_tanh ([96->3] + tanh, vec4, 3 storage buffers, 5,264 B shared) ----------
@group(0) @binding(0) var<uniform> u_d1: NedoUniforms;
@group(0) @binding(1) var<storage, read> d1_weights: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> d1_src: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> d1_dst: array<vec4<f32>>;

var<workgroup> sh_d1_wx: array<vec4<f32>, 24>;
var<workgroup> sh_d1_wy: array<vec4<f32>, 24>;
var<workgroup> sh_d1_wz: array<vec4<f32>, 24>;
var<workgroup> sh_d1_b: vec4<f32>;
var<workgroup> sh_d1_red: array<vec4<f32>, 256>;

@compute @workgroup_size(8, 32, 1)
fn nedo_dir1_tanh(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lx = lid.x;
    let ly = lid.y;
    let tid = ly * 8u + lx;

    if (tid < 24u) {
        let b4 = OFF_DIR1_W4 + tid * 3u;
        let q0 = d1_weights[b4];
        let q1 = d1_weights[b4 + 1u];
        let q2 = d1_weights[b4 + 2u];
        sh_d1_wx[tid] = vec4<f32>(q0.x, q0.w, q1.z, q2.y);
        sh_d1_wy[tid] = vec4<f32>(q0.y, q1.x, q1.w, q2.z);
        sh_d1_wz[tid] = vec4<f32>(q0.z, q1.y, q2.x, q2.w);
    }
    if (tid == 0u) {
        sh_d1_b = d1_weights[OFF_DIR1_B4];
    }
    workgroupBarrier();

    let gv = wid.x * 32u + ly;
    let valid = gv < u_d1.total_verts;
    let c0 = lx;
    let c1 = lx + 8u;
    let c2 = lx + 16u;
    var acc = vec3<f32>(0.0);
    if (valid) {
        let base4 = gv * NEDO_WIDTH4;
        let v0 = d1_src[base4 + c0];
        let v1 = d1_src[base4 + c1];
        let v2 = d1_src[base4 + c2];
        acc = vec3<f32>(
            dot(v0, sh_d1_wx[c0]) + dot(v1, sh_d1_wx[c1]) + dot(v2, sh_d1_wx[c2]),
            dot(v0, sh_d1_wy[c0]) + dot(v1, sh_d1_wy[c1]) + dot(v2, sh_d1_wy[c2]),
            dot(v0, sh_d1_wz[c0]) + dot(v1, sh_d1_wz[c1]) + dot(v2, sh_d1_wz[c2]),
        );
    }

    let row_base = ly * 8u;
    sh_d1_red[row_base + lx] = vec4<f32>(acc, 0.0);
    workgroupBarrier();

    if (valid && lx == 0u) {
        let r01 = sh_d1_red[row_base + 0u].xyz + sh_d1_red[row_base + 1u].xyz;
        let r23 = sh_d1_red[row_base + 2u].xyz + sh_d1_red[row_base + 3u].xyz;
        let r45 = sh_d1_red[row_base + 4u].xyz + sh_d1_red[row_base + 5u].xyz;
        let r67 = sh_d1_red[row_base + 6u].xyz + sh_d1_red[row_base + 7u].xyz;
        let sum3 = ((r01 + r23) + (r45 + r67)) + sh_d1_b.xyz;
        d1_dst[u_d1.vert_off + gv] = vec4<f32>(safe_tanh_v3(sum3), 0.0);
    }
}

// ---------- Pass A7: nedo_pool_scale (per-component pool + scale_head, 6 storage buffers, 784 B shared) ----------
@group(0) @binding(0) var<uniform> u_ps: NedoUniforms;
@group(0) @binding(1) var<storage, read> ps_weights: array<f32>;
@group(0) @binding(2) var<storage, read> ps_cptr: array<u32>;
@group(0) @binding(3) var<storage, read> ps_cverts: array<u32>;
@group(0) @binding(4) var<storage, read> ps_src: array<f32>;
@group(0) @binding(5) var<storage, read_write> ps_comp_sr: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> ps_alpha: array<f32>;

var<workgroup> sh_ps_pool: array<f32, 96>;
var<workgroup> sh_ps_h: array<f32, 96>;
var<workgroup> sh_ps_raw: array<f32, 4>;

@compute @workgroup_size(96, 1, 1)
fn nedo_pool_scale(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let gcid = wid.x;
    let c = lid.x;
    let valid = gcid < u_ps.total_comps;

    var pooled_c = 0.0;
    if (valid) {
        let p = gcid / u_ps.n_comp_tpl;
        let lc = gcid % u_ps.n_comp_tpl;
        let p_base = p * u_ps.n_verts_tpl;
        let c_start = ps_cptr[lc];
        let c_end = ps_cptr[lc + 1u];
        let c_len = max(c_end - c_start, 1u);
        var acc = 0.0;
        for (var k = c_start; k < c_end; k = k + 1u) {
            let gv = p_base + ps_cverts[k];
            acc = acc + ps_src[gv * NEDO_WIDTH + c];
        }
        pooled_c = acc / f32(c_len);
    }
    sh_ps_pool[c] = pooled_c;
    workgroupBarrier();

    var h_acc = ps_weights[OFF_SCL0_B + c];
    for (var k = 0u; k < NEDO_WIDTH; k = k + 1u) {
        h_acc = fma(sh_ps_pool[k], ps_weights[OFF_SCL0_W + k * NEDO_WIDTH + c], h_acc);
    }
    sh_ps_h[c] = silu(h_acc);
    workgroupBarrier();

    if (c < 3u) {
        var raw = ps_weights[OFF_SCL1_B + c];
        for (var k = 0u; k < NEDO_WIDTH; k = k + 1u) {
            raw = fma(sh_ps_h[k], ps_weights[OFF_SCL1_W + k * 3u + c], raw);
        }
        sh_ps_raw[c] = raw;
    }
    workgroupBarrier();

    if (valid && c == 0u) {
        let gcid_g = u_ps.comp_off + gcid;
        let cur = ps_comp_sr[gcid_g];
        let ctrl = 2.0 * vec3<f32>(
            safe_tanh(sh_ps_raw[0] * 0.5),
            safe_tanh(sh_ps_raw[1] * 0.5),
            safe_tanh(sh_ps_raw[2] * 0.5),
        ) - vec3<f32>(1.0);
        let ls = clamp(cur.xyz + ctrl, vec3<f32>(MIN_LOG_SCALE), vec3<f32>(10.0));
        ps_comp_sr[gcid_g] = vec4<f32>(ls, cur.w);
        ps_alpha[gcid_g] = exp(clamp((ls.x + ls.y + ls.z) * (1.0 / 3.0), -87.0, 87.0));
    }
}

// ---------- Pass A8: nedo_apply_moves (scale * dir + history update, 7 storage buffers) ----------
@group(0) @binding(0) var<uniform> u_am: NedoUniforms;
@group(0) @binding(1) var<storage, read> am_vinfo: array<u32>;
@group(0) @binding(2) var<storage, read> am_comp_sr: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> am_dir: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> am_grad: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> am_moves: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> am_last_g: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> am_last_u: array<vec4<f32>>;

@compute @workgroup_size(256, 1, 1)
fn nedo_apply_moves(@builtin(global_invocation_id) id: vec3<u32>) {
    let gv = id.x;
    if (gv >= u_am.total_verts) {
        return;
    }
    let p = gv / u_am.n_verts_tpl;
    let lv = gv % u_am.n_verts_tpl;
    let vi = am_vinfo[lv];
    let lc = vi & 0x7FFFFFFFu;
    let is_pin = (vi >> 31u) != 0u;
    let ls = am_comp_sr[p * u_am.n_comp_tpl + lc].xyz;
    let step_s = exp(clamp(ls, vec3<f32>(-87.0), vec3<f32>(87.0)));
    let mv = step_s * am_dir[gv].xyz;
    am_moves[gv] = vec4<f32>(mv, 0.0);
    am_last_u[gv] = vec4<f32>(mv, 0.0);
    let rg = select(am_grad[gv].xyz, vec3<f32>(0.0), is_pin);
    am_last_g[gv] = vec4<f32>(rg, 0.0);
}

// ============================================================================
// PART B: NedoClothBatchGpu (Savile Energy/Grad + Analytic Capsule Collision)
// ============================================================================

// ---------- Pass B1: cloth_prep_verts (x_start, y_pred, optional log_scale reset; 6 storage buffers) ----------
@group(0) @binding(0) var<uniform> u_cp: ClothSimUniforms;
@group(0) @binding(1) var<storage, read> cp_vphys: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> cp_x_cur: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> cp_vel: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> cp_x_start: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> cp_y_pred: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> cp_comp_sr: array<vec4<f32>>;

@compute @workgroup_size(256, 1, 1)
fn cloth_prep_verts(@builtin(global_invocation_id) id: vec3<u32>) {
    let gv = id.x;
    if (gv < u_cp.total_comps && u_cp.reset_log_scale != 0u) {
        let prev = cp_comp_sr[gv];
        cp_comp_sr[gv] = vec4<f32>(u_cp.init_log_scale, u_cp.init_log_scale, u_cp.init_log_scale, prev.w);
    }
    if (gv >= u_cp.total_verts) {
        return;
    }
    let lv = gv % u_cp.n_verts_tpl;
    let light = cp_vphys[lv].x;
    let x0 = cp_x_cur[gv].xyz;
    cp_x_start[gv] = vec4<f32>(x0, 0.0);
    if (light > 0.0) {
        let v0 = cp_vel[gv].xyz;
        let g_dt2 = vec3<f32>(u_cp.grav_dt2_x, u_cp.grav_dt2_y, u_cp.grav_dt2_z);
        cp_y_pred[gv] = vec4<f32>(x0 + v0 * u_cp.vel_decay_dt + g_dt2, 0.0);
    } else {
        cp_y_pred[gv] = vec4<f32>(x0, 0.0);
    }
}

// ---------- Pass B2: cloth_prep_hinges (frozen hinge_n0 per frame; 3 storage buffers) ----------
@group(0) @binding(0) var<uniform> u_ch: ClothSimUniforms;
@group(0) @binding(1) var<storage, read> ch_x_cur: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> ch_hinges: array<GpuHinge>;
@group(0) @binding(3) var<storage, read_write> ch_n0_set: array<vec4<f32>>;

@compute @workgroup_size(256, 1, 1)
fn cloth_prep_hinges(@builtin(global_invocation_id) id: vec3<u32>) {
    let gh = id.x;
    let total_h = u_ch.n_people * u_ch.n_hinges_tpl;
    if (gh >= total_h) {
        return;
    }
    let p = gh / u_ch.n_hinges_tpl;
    let hi = gh % u_ch.n_hinges_tpl;
    let p_base = p * u_ch.n_verts_tpl;
    let h = ch_hinges[hi];
    let a = ch_x_cur[p_base + h.ids.x].xyz;
    let b = ch_x_cur[p_base + h.ids.y].xyz;
    let c = ch_x_cur[p_base + h.ids.z].xyz;
    let d = ch_x_cur[p_base + h.ids.w].xyz;
    let n0 = normalize_or_zero(cross(b - a, c - a) + cross(d - a, b - a));
    let cur_set = ch_n0_set[gh].w;
    ch_n0_set[gh] = vec4<f32>(n0, cur_set);
}

// ---------- Pass B3: cloth_grad_weave (inertia + anisotropic weft/warp/shear; 7 storage buffers) ----------
@group(0) @binding(0) var<uniform> u_gw: ClothSimUniforms;
@group(0) @binding(1) var<storage, read> gw_x_cur: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> gw_y_pred: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> gw_vphys: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> gw_weaves: array<GpuWeave>;
@group(0) @binding(5) var<storage, read> gw_inc_ptr: array<u32>;
@group(0) @binding(6) var<storage, read> gw_inc_ent: array<u32>;
@group(0) @binding(7) var<storage, read_write> gw_grad: array<vec4<f32>>;

@compute @workgroup_size(256, 1, 1)
fn cloth_grad_weave(@builtin(global_invocation_id) id: vec3<u32>) {
    let gv = id.x;
    if (gv >= u_gw.total_verts) {
        return;
    }
    let lv = gv % u_gw.n_verts_tpl;
    let light = gw_vphys[lv].x;
    if (light <= 0.0) {
        gw_grad[gv] = vec4<f32>(0.0);
        return;
    }
    let p = gv / u_gw.n_verts_tpl;
    let p_base = p * u_gw.n_verts_tpl;

    let x_i = gw_x_cur[gv].xyz;
    let y_i = gw_y_pred[gv].xyz;
    var g_acc = (x_i - y_i) * (u_gw.inv_dt2 / light);

    let i_start = gw_inc_ptr[lv];
    let i_end = gw_inc_ptr[lv + 1u];
    for (var idx = i_start; idx < i_end; idx = idx + 1u) {
        let entry = gw_inc_ent[idx];
        let wi = entry >> 2u;
        let corner = entry & 3u;
        let w = gw_weaves[wi];
        let xa = gw_x_cur[p_base + w.ids.x].xyz;
        let xb = gw_x_cur[p_base + w.ids.y].xyz;
        let xc = gw_x_cur[p_base + w.ids.z].xyz;
        let e1 = xb - xa;
        let e2 = xc - xa;

        // Weft stretch (with 3x compression buckling compliance when len < 1.0).
        let fu = e1 * w.uv.x + e2 * w.uv.y;
        let lu = length(fu);
        let ku = select(w.inv_soft.x, w.inv_soft.x * (1.0 / 3.0), lu < 1.0);
        let du = select(vec3<f32>(0.0), fu / max(lu, 1.0e-12), lu > 1.0e-12);
        let cu = ku * (lu - 1.0);
        let gu1 = du * (cu * w.uv.x);
        let gu2 = du * (cu * w.uv.y);

        // Warp stretch (with 3x compression buckling compliance when len < 1.0).
        let fv = e1 * w.uv.z + e2 * w.uv.w;
        let lvv = length(fv);
        let kv = select(w.inv_soft.y, w.inv_soft.y * (1.0 / 3.0), lvv < 1.0);
        let dv = select(vec3<f32>(0.0), fv / max(lvv, 1.0e-12), lvv > 1.0e-12);
        let cv = kv * (lvv - 1.0);
        let gv1 = dv * (cv * w.uv.z);
        let gv2 = dv * (cv * w.uv.w);

        // Bias shear: 0.5 * k_uv * (f_u . f_v)^2.
        let sh = dot(fu, fv);
        let cs = w.inv_soft.z * sh;
        let gs1 = (fv * w.uv.x + fu * w.uv.z) * cs;
        let gs2 = (fv * w.uv.y + fu * w.uv.w) * cs;

        let g1 = gu1 + gv1 + gs1;
        let g2 = gu2 + gv2 + gs2;
        if (corner == 0u) {
            g_acc = g_acc - (g1 + g2);
        } else if (corner == 1u) {
            g_acc = g_acc + g1;
        } else {
            g_acc = g_acc + g2;
        }
    }
    gw_grad[gv] = vec4<f32>(g_acc, 0.0);
}

// ---------- Pass B4: cloth_grad_hinge (Bergou quadratic bending; 7 storage buffers) ----------
@group(0) @binding(0) var<uniform> u_gh: ClothSimUniforms;
@group(0) @binding(1) var<storage, read> gh_x_cur: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> gh_vphys: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> gh_hinges: array<GpuHinge>;
@group(0) @binding(4) var<storage, read> gh_inc_ptr: array<u32>;
@group(0) @binding(5) var<storage, read> gh_inc_ent: array<u32>;
@group(0) @binding(6) var<storage, read> gh_n0_set: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> gh_grad: array<vec4<f32>>;

@compute @workgroup_size(256, 1, 1)
fn cloth_grad_hinge(@builtin(global_invocation_id) id: vec3<u32>) {
    let gv = id.x;
    if (gv >= u_gh.total_verts) {
        return;
    }
    let lv = gv % u_gh.n_verts_tpl;
    if (gh_vphys[lv].x <= 0.0) {
        return;
    }
    let p = gv / u_gh.n_verts_tpl;
    let p_base = p * u_gh.n_verts_tpl;
    let h_base = p * u_gh.n_hinges_tpl;

    var g_acc = vec3<f32>(0.0);
    let i_start = gh_inc_ptr[lv];
    let i_end = gh_inc_ptr[lv + 1u];
    for (var idx = i_start; idx < i_end; idx = idx + 1u) {
        let entry = gh_inc_ent[idx];
        let hi = entry >> 2u;
        let corner = entry & 3u;
        let h = gh_hinges[hi];
        let p0 = gh_x_cur[p_base + h.ids.x].xyz;
        let p1 = gh_x_cur[p_base + h.ids.y].xyz;
        let p2 = gh_x_cur[p_base + h.ids.z].xyz;
        let p3 = gh_x_cur[p_base + h.ids.w].xyz;
        let n0_set = gh_n0_set[h_base + hi];
        let k_sum = h.k.x + h.k.y + h.k.z + h.k.w;
        let r = (p1 - p0) * h.k.y + (p2 - p0) * h.k.z + (p3 - p0) * h.k.w + p0 * k_sum - n0_set.xyz * n0_set.w;
        var kj = h.k.x;
        if (corner == 1u) {
            kj = h.k.y;
        } else if (corner == 2u) {
            kj = h.k.z;
        } else if (corner == 3u) {
            kj = h.k.w;
        }
        g_acc = g_acc + r * (h.params.x * kj);
    }
    gh_grad[gv] = vec4<f32>(gh_grad[gv].xyz + g_acc, 0.0);
}

// ---------- Pass B5: cloth_capsule_collide_update (x += dx + 16-sweep early-out capsule SDF; 4 storage buffers) ----------
@group(0) @binding(0) var<uniform> u_cc: ClothSimUniforms;
@group(0) @binding(1) var<storage, read> cc_vphys: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> cc_moves: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> cc_caps: array<GpuCapsule>;
@group(0) @binding(4) var<storage, read_write> cc_x_cur: array<vec4<f32>>;

@compute @workgroup_size(256, 1, 1)
fn cloth_capsule_collide_update(@builtin(global_invocation_id) id: vec3<u32>) {
    let gv = id.x;
    if (gv >= u_cc.total_verts) {
        return;
    }
    let lv = gv % u_cc.n_verts_tpl;
    let vp = cc_vphys[lv];
    if (vp.x <= 0.0) {
        return;
    }
    var pos = cc_x_cur[gv].xyz + cc_moves[gv].xyz;
    if (u_cc.n_caps > 0u) {
        let p = gv / u_cc.n_verts_tpl;
        let c_base = p * u_cc.n_caps;
        let margin = vp.y + u_cc.body_margin;
        for (var sweep = 0u; sweep < 16u; sweep = sweep + 1u) {
            var hit = false;
            for (var c = 0u; c < u_cc.n_caps; c = c + 1u) {
                let res = resolve_one_capsule(pos, cc_caps[c_base + c], margin);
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
    cc_x_cur[gv] = vec4<f32>(pos, 0.0);
}

// ---------- Pass B6: cloth_project_capsules (initial clearance without dx; 3 storage buffers) ----------
@group(0) @binding(0) var<uniform> u_pc: ClothSimUniforms;
@group(0) @binding(1) var<storage, read> pc_vphys: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> pc_caps: array<GpuCapsule>;
@group(0) @binding(3) var<storage, read_write> pc_x_cur: array<vec4<f32>>;

@compute @workgroup_size(256, 1, 1)
fn cloth_project_capsules(@builtin(global_invocation_id) id: vec3<u32>) {
    let gv = id.x;
    if (gv >= u_pc.total_verts || u_pc.n_caps == 0u) {
        return;
    }
    let lv = gv % u_pc.n_verts_tpl;
    let vp = pc_vphys[lv];
    if (vp.x <= 0.0) {
        return;
    }
    let p = gv / u_pc.n_verts_tpl;
    let c_base = p * u_pc.n_caps;
    let margin = vp.y + u_pc.body_margin;
    var pos = pc_x_cur[gv].xyz;
    for (var sweep = 0u; sweep < 16u; sweep = sweep + 1u) {
        var hit = false;
        for (var c = 0u; c < u_pc.n_caps; c = c + 1u) {
            let res = resolve_one_capsule(pos, pc_caps[c_base + c], margin);
            pos = res.xyz;
            if (res.w > 0.5) {
                hit = true;
            }
        }
        if (!hit) {
            break;
        }
    }
    pc_x_cur[gv] = vec4<f32>(pos, 0.0);
}

// ---------- Pass B7: cloth_finalize_vel (implicit-Euler velocity update; 4 storage buffers) ----------
@group(0) @binding(0) var<uniform> u_fv: ClothSimUniforms;
@group(0) @binding(1) var<storage, read> fv_vphys: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> fv_x_start: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> fv_x_cur: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> fv_vel: array<vec4<f32>>;

@compute @workgroup_size(256, 1, 1)
fn cloth_finalize_vel(@builtin(global_invocation_id) id: vec3<u32>) {
    let gv = id.x;
    if (gv >= u_fv.total_verts) {
        return;
    }
    let lv = gv % u_fv.n_verts_tpl;
    if (fv_vphys[lv].x <= 0.0) {
        fv_vel[gv] = vec4<f32>(0.0);
        return;
    }
    let v = (fv_x_cur[gv].xyz - fv_x_start[gv].xyz) * u_fv.inv_dt;
    fv_vel[gv] = vec4<f32>(v, 0.0);
}

// ---------- Pass B8: cloth_update_creases (Savile plastic crease yield rule; 3 storage buffers) ----------
@group(0) @binding(0) var<uniform> u_uc: ClothSimUniforms;
@group(0) @binding(1) var<storage, read> uc_x_cur: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> uc_hinges: array<GpuHinge>;
@group(0) @binding(3) var<storage, read_write> uc_n0_set: array<vec4<f32>>;

@compute @workgroup_size(256, 1, 1)
fn cloth_update_creases(@builtin(global_invocation_id) id: vec3<u32>) {
    let gh = id.x;
    let total_h = u_uc.n_people * u_uc.n_hinges_tpl;
    if (gh >= total_h) {
        return;
    }
    let p = gh / u_uc.n_hinges_tpl;
    let hi = gh % u_uc.n_hinges_tpl;
    let p_base = p * u_uc.n_verts_tpl;
    let h = uc_hinges[hi];
    let a = uc_x_cur[p_base + h.ids.x].xyz;
    let b = uc_x_cur[p_base + h.ids.y].xyz;
    let c = uc_x_cur[p_base + h.ids.z].xyz;
    let d = uc_x_cur[p_base + h.ids.w].xyz;
    let k_sum = h.k.x + h.k.y + h.k.z + h.k.w;
    let off = (b - a) * h.k.y + (c - a) * h.k.z + (d - a) * h.k.w + a * k_sum;
    let up = normalize_or_zero(cross(b - a, c - a) + cross(d - a, b - a));
    let bent = dot(off, up);
    let most = h.params.z * h.params.y * (1.0 / 3.0);
    let prev = uc_n0_set[gh];
    var cur_set = prev.w;
    let diff = bent - cur_set;
    if (abs(diff) > most) {
        let sgn = select(1.0, -1.0, diff < 0.0);
        let go = diff - most * sgn;
        let next_set = cur_set + go * (u_uc.dt * 6.0);
        let share = h.params.w * abs(bent);
        let lim = max(share, abs(cur_set));
        if (abs(next_set) > abs(cur_set)) {
            cur_set = clamp(next_set, -lim, lim);
        } else {
            cur_set = next_set;
        }
        uc_n0_set[gh] = vec4<f32>(prev.xyz, cur_set);
    }
}
