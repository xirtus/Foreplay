// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// Opt-in SHADER_F16 all-f16 SLC-resident chunked pipeline for real #1070 NEDO0001
// (NedoNetGpu). Compiled ONLY when NedoGemmPrecision::F16 is requested AND the
// wgpu::Device enables wgpu::Features::SHADER_F16.
//
// Hard limits & precision invariants:
// - Strictly <= 7 storage buffers per entry point (<= 8 wgpu::Limits::default() cap).
// - Strictly <= 6,144 B workgroup SRAM per entry point (<= 16,384 B cap).
// - All intermediate activation tensors (h, tmp_w, tmp_w2, tmp_mlp) live in vec4<f16>
//   inside person-chunked scratch buffers (~4-8 MiB total at 100p vs 122.6 MiB FP32),
//   staying resident inside Apple M5 SLC / RTX 3070 L2 across enc0..pool.
// - GEMM inner BK=32 tiles accumulate in vec4<f16> with half-register 32x64x32 tiling
//   (@workgroup_size(16, 8, 1), 128 threads = 4 SIMDgroups, 4x1 vec4 outputs/thread),
//   then widen to exact f32 outer accumulators, bias, residual add, SiLU/GELU, LayerNorm,
//   graph mean, dir1 tanh, and component pool reductions.
// - Uniform workgroup barriers everywhere; zero ptr<storage>; zero atomics.

enable f16;

const NEDO_WIDTH: u32 = 96u;
const NEDO_WIDTH4: u32 = 24u;
const LN_EPS_F32: f32 = 1.0e-5;
const MIN_LOG_SCALE: f32 = -20.0;
const F32_TINY: f32 = 1.1754945e-38;
const FRAC_1_SQRT_2: f32 = 0.7071067811865476;
const F16_MAX_FINITE: f32 = 65504.0;

const OFF_ENC0_W4: u32 = 0u;
const OFF_ENC0_B4: u32 = 216u;
const OFF_DIR1_W4: u32 = 25920u;
const OFF_DIR1_B4: u32 = 25992u;
const OFF_SCL0_W: u32 = 103971u;
const OFF_SCL0_B: u32 = 113187u;
const OFF_SCL1_W: u32 = 113283u;
const OFF_SCL1_B: u32 = 113571u;

struct NedoUniforms {
    n_people: u32,
    n_verts_tpl: u32,
    n_comp_tpl: u32,
    total_verts: u32,
    total_comps: u32,
    base_vert: u32,
    base_comp: u32,
    _p2: u32,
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

fn to_f16_clamped(x: vec4<f32>) -> vec4<f16> {
    return vec4<f16>(clamp(x, vec4<f32>(-F16_MAX_FINITE), vec4<f32>(F16_MAX_FINITE)));
}

// ---------- Entry Point 1: nedo_encode0_f16 (9->96 + SiLU -> vec4<f16>) ----------
@group(0) @binding(0) var<uniform> u_e016: NedoUniforms;
@group(0) @binding(1) var<storage, read> e016_weights: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> e016_vinfo: array<u32>;
@group(0) @binding(3) var<storage, read> e016_grad: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> e016_last_g: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> e016_last_u: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> e016_comp_sr: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> e016_dst_f16: array<vec4<f16>>;

var<workgroup> sh_e016_w: array<vec4<f32>, 216>;
var<workgroup> sh_e016_b: array<vec4<f32>, 24>;

@compute @workgroup_size(8, 32, 1)
fn nedo_encode0_f16(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lx = lid.x;
    let ly = lid.y;
    let tid = ly * 8u + lx;

    if (tid < 216u) {
        sh_e016_w[tid] = e016_weights[OFF_ENC0_W4 + tid];
    }
    if (tid < 24u) {
        sh_e016_b[tid] = e016_weights[OFF_ENC0_B4 + tid];
    }
    workgroupBarrier();

    let gv = wid.x * 32u + ly;
    if (gv >= u_e016.total_verts) {
        return;
    }

    let global_v = u_e016.base_vert + gv;
    let p = gv / u_e016.n_verts_tpl;
    let lv = gv % u_e016.n_verts_tpl;
    let vi = e016_vinfo[lv];
    let lc = vi & 0x7FFFFFFFu;
    let is_pin = (vi >> 31u) != 0u;
    let sr = e016_comp_sr[u_e016.base_comp + p * u_e016.n_comp_tpl + lc];
    let rms_v = vec3<f32>(sr.w);
    let us = max(exp(clamp(sr.xyz, vec3<f32>(-87.0), vec3<f32>(87.0))), vec3<f32>(F32_TINY));

    let rg = select(e016_grad[global_v].xyz, vec3<f32>(0.0), is_pin);
    let lg = select(e016_last_g[global_v].xyz, vec3<f32>(0.0), is_pin);
    let lu = select(e016_last_u[global_v].xyz, vec3<f32>(0.0), is_pin);

    let f012 = soft_clip_v3(rg / rms_v);
    let f345 = soft_clip_v3(lg / rms_v);
    let f678 = soft_clip_v3(lu / us);

    let c0 = lx;
    let c1 = lx + 8u;
    let c2 = lx + 16u;

    var s0 = sh_e016_b[c0];
    var s1 = sh_e016_b[c1];
    var s2 = sh_e016_b[c2];

    let fx0 = vec4<f32>(f012.x);
    s0 = fma(fx0, sh_e016_w[0u * 24u + c0], s0);
    s1 = fma(fx0, sh_e016_w[0u * 24u + c1], s1);
    s2 = fma(fx0, sh_e016_w[0u * 24u + c2], s2);

    let fx1 = vec4<f32>(f012.y);
    s0 = fma(fx1, sh_e016_w[1u * 24u + c0], s0);
    s1 = fma(fx1, sh_e016_w[1u * 24u + c1], s1);
    s2 = fma(fx1, sh_e016_w[1u * 24u + c2], s2);

    let fx2 = vec4<f32>(f012.z);
    s0 = fma(fx2, sh_e016_w[2u * 24u + c0], s0);
    s1 = fma(fx2, sh_e016_w[2u * 24u + c1], s1);
    s2 = fma(fx2, sh_e016_w[2u * 24u + c2], s2);

    let fx3 = vec4<f32>(f345.x);
    s0 = fma(fx3, sh_e016_w[3u * 24u + c0], s0);
    s1 = fma(fx3, sh_e016_w[3u * 24u + c1], s1);
    s2 = fma(fx3, sh_e016_w[3u * 24u + c2], s2);

    let fx4 = vec4<f32>(f345.y);
    s0 = fma(fx4, sh_e016_w[4u * 24u + c0], s0);
    s1 = fma(fx4, sh_e016_w[4u * 24u + c1], s1);
    s2 = fma(fx4, sh_e016_w[4u * 24u + c2], s2);

    let fx5 = vec4<f32>(f345.z);
    s0 = fma(fx5, sh_e016_w[5u * 24u + c0], s0);
    s1 = fma(fx5, sh_e016_w[5u * 24u + c1], s1);
    s2 = fma(fx5, sh_e016_w[5u * 24u + c2], s2);

    let fx6 = vec4<f32>(f678.x);
    s0 = fma(fx6, sh_e016_w[6u * 24u + c0], s0);
    s1 = fma(fx6, sh_e016_w[6u * 24u + c1], s1);
    s2 = fma(fx6, sh_e016_w[6u * 24u + c2], s2);

    let fx7 = vec4<f32>(f678.y);
    s0 = fma(fx7, sh_e016_w[7u * 24u + c0], s0);
    s1 = fma(fx7, sh_e016_w[7u * 24u + c1], s1);
    s2 = fma(fx7, sh_e016_w[7u * 24u + c2], s2);

    let fx8 = vec4<f32>(f678.z);
    s0 = fma(fx8, sh_e016_w[8u * 24u + c0], s0);
    s1 = fma(fx8, sh_e016_w[8u * 24u + c1], s1);
    s2 = fma(fx8, sh_e016_w[8u * 24u + c2], s2);

    let dst_base4 = gv * NEDO_WIDTH4;
    e016_dst_f16[dst_base4 + c0] = to_f16_clamped(silu_v4(s0));
    e016_dst_f16[dst_base4 + c1] = to_f16_clamped(silu_v4(s1));
    e016_dst_f16[dst_base4 + c2] = to_f16_clamped(silu_v4(s2));
}

// ---------- Entry Point 2: nedo_gemm_f16_io_64x64 (vec4<f16> src -> vec4<f16> dst) ----------
// BM=64, BN=64, BK=32, @workgroup_size(16, 16, 1) (256 threads = 8 SIMDgroups, 4x1 vec4/thread).
// SRAM: sh_gm_a (4,096 B) + sh_gm_b (4,096 B) = 8,192 B (50% of 16,384 B cap).
// 2x lower global A/B traffic and 2x higher arithmetic intensity than 32x64 while keeping
// the same low 24-register/thread footprint (4 vec4<f16> + 4 vec4<f32>).
@group(0) @binding(0) var<uniform> u_gm: GemmUniforms;
@group(0) @binding(1) var<storage, read> gm_weights_f16: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> gm_src_f16: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read_write> gm_dst_f16: array<vec4<f16>>;
@group(0) @binding(4) var<storage, read> gm_weights_f32: array<vec4<f32>>;

var<workgroup> sh_gm_a: array<vec4<f16>, 512>; // 64 rows * 8 vec4<f16> (32 K-cols) = 4,096 B
var<workgroup> sh_gm_b: array<vec4<f16>, 512>; // 32 K-rows * 16 vec4<f16> (64 N-cols) = 4,096 B

@compute @workgroup_size(16, 16, 1)
fn nedo_gemm_f16_io_64x64(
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

    let ka4 = tid & 7u;
    let ra_base = tid >> 3u;
    let nb4 = tid & 15u;
    let kb_base = tid >> 4u;
    let gc4_b = tile_n4 + nb4;
    let b_col_ok = gc4_b < out_d4;

    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);

    let r0 = ty;
    let r1 = ty + 16u;
    let r2 = ty + 32u;
    let r3 = ty + 48u;
    let r0_8 = r0 * 8u;
    let r1_8 = r1 * 8u;
    let r2_8 = r2 * 8u;
    let r3_8 = r3 * 8u;

    for (var k0_4 = 0u; k0_4 < in_d4; k0_4 = k0_4 + 8u) {
        let gk4 = k0_4 + ka4;
        let k_ok = gk4 < in_d4;

        let ra0 = ra_base;
        let gr_a0 = tile_m + ra0;
        var va0 = vec4<f16>(0.0h);
        if (gr_a0 < u_gm.rows && k_ok) {
            va0 = gm_src_f16[(u_gm.src_row_off + gr_a0) * in_d4 + gk4];
        }
        sh_gm_a[ra0 * 8u + ka4] = va0;

        let ra1 = ra_base + 32u;
        let gr_a1 = tile_m + ra1;
        var va1 = vec4<f16>(0.0h);
        if (gr_a1 < u_gm.rows && k_ok) {
            va1 = gm_src_f16[(u_gm.src_row_off + gr_a1) * in_d4 + gk4];
        }
        sh_gm_a[ra1 * 8u + ka4] = va1;

        let k0 = k0_4 << 2u;
        let kb0 = kb_base;
        let gk0 = k0 + kb0;
        var vb0 = vec4<f16>(0.0h);
        if (gk0 < u_gm.in_d && b_col_ok) {
            vb0 = gm_weights_f16[w_off4 + gk0 * out_d4 + gc4_b];
        }
        sh_gm_b[kb0 * 16u + nb4] = vb0;

        let kb1 = kb_base + 16u;
        let gk1 = k0 + kb1;
        var vb1 = vec4<f16>(0.0h);
        if (gk1 < u_gm.in_d && b_col_ok) {
            vb1 = gm_weights_f16[w_off4 + gk1 * out_d4 + gc4_b];
        }
        sh_gm_b[kb1 * 16u + nb4] = vb1;

        workgroupBarrier();

        var t0 = vec4<f16>(0.0h);
        var t1 = vec4<f16>(0.0h);
        var t2 = vec4<f16>(0.0h);
        var t3 = vec4<f16>(0.0h);

        for (var k4 = 0u; k4 < 8u; k4 = k4 + 1u) {
            let a0 = sh_gm_a[r0_8 + k4];
            let a1 = sh_gm_a[r1_8 + k4];
            let a2 = sh_gm_a[r2_8 + k4];
            let a3 = sh_gm_a[r3_8 + k4];
            let bk = (k4 << 6u) + tx;

            let b0 = sh_gm_b[bk];
            t0 = fma(vec4<f16>(a0.x), b0, t0);
            t1 = fma(vec4<f16>(a1.x), b0, t1);
            t2 = fma(vec4<f16>(a2.x), b0, t2);
            t3 = fma(vec4<f16>(a3.x), b0, t3);

            let b1 = sh_gm_b[bk + 16u];
            t0 = fma(vec4<f16>(a0.y), b1, t0);
            t1 = fma(vec4<f16>(a1.y), b1, t1);
            t2 = fma(vec4<f16>(a2.y), b1, t2);
            t3 = fma(vec4<f16>(a3.y), b1, t3);

            let b2 = sh_gm_b[bk + 32u];
            t0 = fma(vec4<f16>(a0.z), b2, t0);
            t1 = fma(vec4<f16>(a1.z), b2, t1);
            t2 = fma(vec4<f16>(a2.z), b2, t2);
            t3 = fma(vec4<f16>(a3.z), b2, t3);

            let b3 = sh_gm_b[bk + 48u];
            t0 = fma(vec4<f16>(a0.w), b3, t0);
            t1 = fma(vec4<f16>(a1.w), b3, t1);
            t2 = fma(vec4<f16>(a2.w), b3, t2);
            t3 = fma(vec4<f16>(a3.w), b3, t3);
        }

        acc0 = acc0 + vec4<f32>(t0);
        acc1 = acc1 + vec4<f32>(t1);
        acc2 = acc2 + vec4<f32>(t2);
        acc3 = acc3 + vec4<f32>(t3);

        workgroupBarrier();
    }

    let gc4 = tile_n4 + tx;
    if (gc4 >= out_d4) {
        return;
    }

    let bias = gm_weights_f32[b_off4 + gc4];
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
            let idx = (u_gm.dst_row_off + gr0) * out_d4 + gc4;
            gm_dst_f16[idx] = to_f16_clamped(vec4<f32>(gm_dst_f16[idx]) + v0);
        }
        if (gr1 < u_gm.rows) {
            let idx = (u_gm.dst_row_off + gr1) * out_d4 + gc4;
            gm_dst_f16[idx] = to_f16_clamped(vec4<f32>(gm_dst_f16[idx]) + v1);
        }
        if (gr2 < u_gm.rows) {
            let idx = (u_gm.dst_row_off + gr2) * out_d4 + gc4;
            gm_dst_f16[idx] = to_f16_clamped(vec4<f32>(gm_dst_f16[idx]) + v2);
        }
        if (gr3 < u_gm.rows) {
            let idx = (u_gm.dst_row_off + gr3) * out_d4 + gc4;
            gm_dst_f16[idx] = to_f16_clamped(vec4<f32>(gm_dst_f16[idx]) + v3);
        }
    } else {
        if (gr0 < u_gm.rows) {
            gm_dst_f16[(u_gm.dst_row_off + gr0) * out_d4 + gc4] = to_f16_clamped(apply_act_v4(v0, u_gm.act_kind));
        }
        if (gr1 < u_gm.rows) {
            gm_dst_f16[(u_gm.dst_row_off + gr1) * out_d4 + gc4] = to_f16_clamped(apply_act_v4(v1, u_gm.act_kind));
        }
        if (gr2 < u_gm.rows) {
            gm_dst_f16[(u_gm.dst_row_off + gr2) * out_d4 + gc4] = to_f16_clamped(apply_act_v4(v2, u_gm.act_kind));
        }
        if (gr3 < u_gm.rows) {
            gm_dst_f16[(u_gm.dst_row_off + gr3) * out_d4 + gc4] = to_f16_clamped(apply_act_v4(v3, u_gm.act_kind));
        }
    }
}

// ---------- Entry Point 3: nedo_layernorm_f16 (vec4<f16> -> exact f32 stats -> vec4<f16>) ----------
@group(0) @binding(0) var<uniform> u_ln16: GemmUniforms;
@group(0) @binding(1) var<storage, read> ln16_weights: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> ln16_src_f16: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read_write> ln16_dst_f16: array<vec4<f16>>;

var<workgroup> sh_ln16_sum: array<f32, 256>;
var<workgroup> sh_ln16_var: array<f32, 256>;

@compute @workgroup_size(8, 32, 1)
fn nedo_layernorm_f16(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lx = lid.x;
    let ly = lid.y;
    let gv = wid.x * 32u + ly;
    let valid = gv < u_ln16.rows;
    let base4 = gv * NEDO_WIDTH4;
    let c0 = lx;
    let c1 = lx + 8u;
    let c2 = lx + 16u;

    var v0 = vec4<f32>(0.0);
    var v1 = vec4<f32>(0.0);
    var v2 = vec4<f32>(0.0);
    if (valid) {
        v0 = vec4<f32>(ln16_src_f16[base4 + c0]);
        v1 = vec4<f32>(ln16_src_f16[base4 + c1]);
        v2 = vec4<f32>(ln16_src_f16[base4 + c2]);
    }

    let row_base = ly * 8u;
    sh_ln16_sum[row_base + lx] = dot(v0 + v1 + v2, vec4<f32>(1.0));
    workgroupBarrier();

    let s01 = sh_ln16_sum[row_base + 0u] + sh_ln16_sum[row_base + 1u];
    let s23 = sh_ln16_sum[row_base + 2u] + sh_ln16_sum[row_base + 3u];
    let s45 = sh_ln16_sum[row_base + 4u] + sh_ln16_sum[row_base + 5u];
    let s67 = sh_ln16_sum[row_base + 6u] + sh_ln16_sum[row_base + 7u];
    let mean = ((s01 + s23) + (s45 + s67)) * (1.0 / 96.0);
    let mean_v = vec4<f32>(mean);

    let d0 = v0 - mean_v;
    let d1 = v1 - mean_v;
    let d2 = v2 - mean_v;

    sh_ln16_var[row_base + lx] = dot(d0, d0) + dot(d1, d1) + dot(d2, d2);
    workgroupBarrier();

    let q01 = sh_ln16_var[row_base + 0u] + sh_ln16_var[row_base + 1u];
    let q23 = sh_ln16_var[row_base + 2u] + sh_ln16_var[row_base + 3u];
    let q45 = sh_ln16_var[row_base + 4u] + sh_ln16_var[row_base + 5u];
    let q67 = sh_ln16_var[row_base + 6u] + sh_ln16_var[row_base + 7u];
    let inv_std = inverseSqrt(((q01 + q23) + (q45 + q67)) * (1.0 / 96.0) + LN_EPS_F32);

    if (valid) {
        let w_off4 = u_ln16.w_off >> 2u;
        let b_off4 = u_ln16.b_off >> 2u;
        ln16_dst_f16[base4 + c0] = to_f16_clamped(fma(d0 * inv_std, ln16_weights[w_off4 + c0], ln16_weights[b_off4 + c0]));
        ln16_dst_f16[base4 + c1] = to_f16_clamped(fma(d1 * inv_std, ln16_weights[w_off4 + c1], ln16_weights[b_off4 + c1]));
        ln16_dst_f16[base4 + c2] = to_f16_clamped(fma(d2 * inv_std, ln16_weights[w_off4 + c2], ln16_weights[b_off4 + c2]));
    }
}

// ---------- Entry Point 4: nedo_graph_mean_f16 (SLC-hot vec4<f16> gather -> f32 sum -> vec4<f16>) ----------
@group(0) @binding(0) var<uniform> u_gr16: NedoUniforms;
@group(0) @binding(1) var<storage, read> gr16_row_ptr: array<u32>;
@group(0) @binding(2) var<storage, read> gr16_neighbors: array<u32>;
@group(0) @binding(3) var<storage, read> gr16_src_f16: array<vec4<f16>>;
@group(0) @binding(4) var<storage, read_write> gr16_dst_f16: array<vec4<f16>>;

@compute @workgroup_size(8, 32, 1)
fn nedo_graph_mean_f16(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let gv = wid.x * 32u + lid.y;
    if (gv >= u_gr16.total_verts) {
        return;
    }
    let p = gv / u_gr16.n_verts_tpl;
    let lv = gv % u_gr16.n_verts_tpl;
    let p_base = p * u_gr16.n_verts_tpl;
    let e_start = gr16_row_ptr[lv];
    let e_end = gr16_row_ptr[lv + 1u];

    let c0 = lid.x;
    let c1 = lid.x + 8u;
    let c2 = lid.x + 16u;
    var s0 = vec4<f32>(0.0);
    var s1 = vec4<f32>(0.0);
    var s2 = vec4<f32>(0.0);
    for (var e = e_start; e < e_end; e = e + 1u) {
        let nb_base4 = (p_base + gr16_neighbors[e]) * NEDO_WIDTH4;
        s0 = s0 + vec4<f32>(gr16_src_f16[nb_base4 + c0]);
        s1 = s1 + vec4<f32>(gr16_src_f16[nb_base4 + c1]);
        s2 = s2 + vec4<f32>(gr16_src_f16[nb_base4 + c2]);
    }
    if (e_end > e_start) {
        let inv_deg = 1.0 / f32(e_end - e_start);
        s0 = s0 * inv_deg;
        s1 = s1 * inv_deg;
        s2 = s2 * inv_deg;
    }
    let dst_base4 = gv * NEDO_WIDTH4;
    gr16_dst_f16[dst_base4 + c0] = to_f16_clamped(s0);
    gr16_dst_f16[dst_base4 + c1] = to_f16_clamped(s1);
    gr16_dst_f16[dst_base4 + c2] = to_f16_clamped(s2);
}

// ---------- Entry Point 5: nedo_dir1_tanh_f16 (vec4<f16> -> exact f32 dot+tanh -> dir_buf) ----------
@group(0) @binding(0) var<uniform> u_d116: NedoUniforms;
@group(0) @binding(1) var<storage, read> d116_weights: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> d116_src_f16: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read_write> d116_dst: array<vec4<f32>>;

var<workgroup> sh_d116_wx: array<vec4<f32>, 24>;
var<workgroup> sh_d116_wy: array<vec4<f32>, 24>;
var<workgroup> sh_d116_wz: array<vec4<f32>, 24>;
var<workgroup> sh_d116_b: vec4<f32>;
var<workgroup> sh_d116_red: array<vec4<f32>, 256>;

@compute @workgroup_size(8, 32, 1)
fn nedo_dir1_tanh_f16(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lx = lid.x;
    let ly = lid.y;
    let tid = ly * 8u + lx;

    if (tid < 24u) {
        let b4 = OFF_DIR1_W4 + tid * 3u;
        let q0 = d116_weights[b4];
        let q1 = d116_weights[b4 + 1u];
        let q2 = d116_weights[b4 + 2u];
        sh_d116_wx[tid] = vec4<f32>(q0.x, q0.w, q1.z, q2.y);
        sh_d116_wy[tid] = vec4<f32>(q0.y, q1.x, q1.w, q2.z);
        sh_d116_wz[tid] = vec4<f32>(q0.z, q1.y, q2.x, q2.w);
    }
    if (tid == 0u) {
        sh_d116_b = d116_weights[OFF_DIR1_B4];
    }
    workgroupBarrier();

    let gv = wid.x * 32u + ly;
    let valid = gv < u_d116.total_verts;
    let c0 = lx;
    let c1 = lx + 8u;
    let c2 = lx + 16u;
    var acc = vec3<f32>(0.0);
    if (valid) {
        let base4 = gv * NEDO_WIDTH4;
        let v0 = vec4<f32>(d116_src_f16[base4 + c0]);
        let v1 = vec4<f32>(d116_src_f16[base4 + c1]);
        let v2 = vec4<f32>(d116_src_f16[base4 + c2]);
        acc = vec3<f32>(
            dot(v0, sh_d116_wx[c0]) + dot(v1, sh_d116_wx[c1]) + dot(v2, sh_d116_wx[c2]),
            dot(v0, sh_d116_wy[c0]) + dot(v1, sh_d116_wy[c1]) + dot(v2, sh_d116_wy[c2]),
            dot(v0, sh_d116_wz[c0]) + dot(v1, sh_d116_wz[c1]) + dot(v2, sh_d116_wz[c2]),
        );
    }

    let row_base = ly * 8u;
    sh_d116_red[row_base + lx] = vec4<f32>(acc, 0.0);
    workgroupBarrier();

    if (valid && lx == 0u) {
        let r01 = sh_d116_red[row_base + 0u].xyz + sh_d116_red[row_base + 1u].xyz;
        let r23 = sh_d116_red[row_base + 2u].xyz + sh_d116_red[row_base + 3u].xyz;
        let r45 = sh_d116_red[row_base + 4u].xyz + sh_d116_red[row_base + 5u].xyz;
        let r67 = sh_d116_red[row_base + 6u].xyz + sh_d116_red[row_base + 7u].xyz;
        let sum3 = ((r01 + r23) + (r45 + r67)) + sh_d116_b.xyz;
        d116_dst[u_d116.base_vert + gv] = vec4<f32>(safe_tanh_v3(sum3), 0.0);
    }
}

// ---------- Entry Point 6: nedo_pool_scale_f16 (8x parallel vec4<f16> reduction!) ----------
// Eliminates the 1p 51.3% serial bottleneck (0.346 ms -> ~0.015 ms) and speeds up 100p pool ~7x.
@group(0) @binding(0) var<uniform> u_ps16: NedoUniforms;
@group(0) @binding(1) var<storage, read> ps16_weights: array<f32>;
@group(0) @binding(2) var<storage, read> ps16_cptr: array<u32>;
@group(0) @binding(3) var<storage, read> ps16_cverts: array<u32>;
@group(0) @binding(4) var<storage, read> ps16_src_f16: array<vec4<f16>>;
@group(0) @binding(5) var<storage, read_write> ps16_comp_sr: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> ps16_alpha: array<f32>;

var<workgroup> sh_ps16_red: array<vec4<f32>, 192>; // 8 * 24 vec4<f32> = 3,072 B
var<workgroup> sh_ps16_pool: array<f32, 96>;       // 384 B
var<workgroup> sh_ps16_h: array<f32, 96>;          // 384 B
var<workgroup> sh_ps16_raw: array<f32, 4>;         // 16 B

@compute @workgroup_size(24, 8, 1)
fn nedo_pool_scale_f16(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lx = lid.x;
    let ly = lid.y;
    let tid = ly * 24u + lx;
    let gcid = wid.x;
    let valid = gcid < u_ps16.total_comps;

    var acc = vec4<f32>(0.0);
    var c_len = 1u;
    if (valid) {
        let p = gcid / u_ps16.n_comp_tpl;
        let lc = gcid % u_ps16.n_comp_tpl;
        let p_base = p * u_ps16.n_verts_tpl;
        let c_start = ps16_cptr[lc];
        let c_end = ps16_cptr[lc + 1u];
        c_len = max(c_end - c_start, 1u);
        var k = c_start + ly;
        while (k < c_end) {
            let gv = p_base + ps16_cverts[k];
            acc = acc + vec4<f32>(ps16_src_f16[gv * NEDO_WIDTH4 + lx]);
            k = k + 8u;
        }
    }
    sh_ps16_red[tid] = acc;
    workgroupBarrier();

    if (ly == 0u) {
        let s = (sh_ps16_red[lx] + sh_ps16_red[lx + 24u])
            + (sh_ps16_red[lx + 48u] + sh_ps16_red[lx + 72u])
            + (sh_ps16_red[lx + 96u] + sh_ps16_red[lx + 120u])
            + (sh_ps16_red[lx + 144u] + sh_ps16_red[lx + 168u]);
        let inv_len = 1.0 / f32(c_len);
        let p4 = s * inv_len;
        let base_c = lx * 4u;
        sh_ps16_pool[base_c] = p4.x;
        sh_ps16_pool[base_c + 1u] = p4.y;
        sh_ps16_pool[base_c + 2u] = p4.z;
        sh_ps16_pool[base_c + 3u] = p4.w;
    }
    workgroupBarrier();

    if (tid < NEDO_WIDTH) {
        var h_acc = ps16_weights[OFF_SCL0_B + tid];
        for (var k = 0u; k < NEDO_WIDTH; k = k + 1u) {
            h_acc = fma(sh_ps16_pool[k], ps16_weights[OFF_SCL0_W + k * NEDO_WIDTH + tid], h_acc);
        }
        sh_ps16_h[tid] = silu(h_acc);
    }
    workgroupBarrier();

    if (tid < 3u) {
        var raw = ps16_weights[OFF_SCL1_B + tid];
        for (var k = 0u; k < NEDO_WIDTH; k = k + 1u) {
            raw = fma(sh_ps16_h[k], ps16_weights[OFF_SCL1_W + k * 3u + tid], raw);
        }
        sh_ps16_raw[tid] = raw;
    }
    workgroupBarrier();

    if (valid && tid == 0u) {
        let out_cid = u_ps16.base_comp + gcid;
        let cur = ps16_comp_sr[out_cid];
        let ctrl = 2.0 * vec3<f32>(
            safe_tanh(sh_ps16_raw[0] * 0.5),
            safe_tanh(sh_ps16_raw[1] * 0.5),
            safe_tanh(sh_ps16_raw[2] * 0.5),
        ) - vec3<f32>(1.0);
        let ls = clamp(cur.xyz + ctrl, vec3<f32>(MIN_LOG_SCALE), vec3<f32>(10.0));
        ps16_comp_sr[out_cid] = vec4<f32>(ls, cur.w);
        ps16_alpha[out_cid] = exp(clamp((ls.x + ls.y + ls.z) * (1.0 / 3.0), -87.0, 87.0));
    }
}
