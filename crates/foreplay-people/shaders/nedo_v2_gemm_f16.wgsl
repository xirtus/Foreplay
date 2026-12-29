// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// Opt-in SHADER_F16 exact-tile GEMM for real #1070 NEDO0001 (NedoNetGpu).
// Compiled ONLY when NedoGemmPrecision::F16 is requested AND the wgpu::Device
// enables wgpu::Features::SHADER_F16.
//
// Hard limits & precision invariants:
// - 4 storage buffers per entry point (<= 8 wgpu::Limits::default() cap):
//   0: u_gm (uniform), 1: gm_weights_f16 (ro), 2: gm_src / gm_src_f16 (ro),
//   3: gm_dst / gm_dst_f16 (rw), 4: gm_weights_f32 (ro, exact f32 bias).
// - 6,144 B workgroup SRAM (<= 16,384 B cap):
//   sh_gm_a = 512 * vec4<f16> (4,096 B, 64x32 tile),
//   sh_gm_b = 256 * vec4<f16> (2,048 B, 32x32 tile).
// - BM=64, BN=32, BK=32 with @workgroup_size(4, 16, 1) (64 threads = 2 M5 SIMDgroups):
//   exact tiling for out_d in {96, 384} (3 and 12 WGs, 100% lane utilization, zero idle
//   threads) and 4x2 vec4<f16> (32 outputs/thread) for 2x ALU-to-SRAM reuse on sh_gm_a.
// - Three entry points eliminate SLC spill on tmp_mlp (4,096 * 384 * 2 B = 3.15 MB):
//   * nedo_gemm_tiled_f16         (f32 -> f32: enc1, b_proj, dir0)
//   * nedo_gemm_tiled_f16_out_f16 (f32 -> f16: b_mlp0 exact f32 bias+GELU -> vec4<f16>)
//   * nedo_gemm_tiled_f16_in_f16  (f16 -> f32: b_mlp1 direct vec4<f16> read -> f32 res_add)
// - Inner BK=32 tile accumulates in vec4<f16> (dual-rate FP16 FMA), then widens
//   into vec4<f32> outer accumulators once per K-tile; bias, residual add, and
//   SiLU/GELU activations execute strictly in f32 (never exp/erf in f16).
// - Uniform workgroup barriers everywhere; zero ptr<storage>; zero atomics.

enable f16;

const FRAC_1_SQRT_2: f32 = 0.7071067811865476;
const F16_MAX_FINITE: f32 = 65504.0;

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

// Each entry point statically uses exactly one binding per slot 0..=4 (1 uniform + 4 storage).
@group(0) @binding(0) var<uniform> u_gm: GemmUniforms;
@group(0) @binding(1) var<storage, read> gm_weights_f16: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> gm_src: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> gm_dst: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> gm_weights_f32: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> gm_src_f16: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read_write> gm_dst_f16: array<vec4<f16>>;

var<workgroup> sh_gm_a: array<vec4<f16>, 512>; // 64 rows * 8 vec4<f16> (32 K-cols) = 4,096 B
var<workgroup> sh_gm_b: array<vec4<f16>, 256>; // 32 K-rows * 8 vec4<f16> (32 N-cols) = 2,048 B

// ---------- Entry Point 1: f32 src -> f32 dst (enc1, b_proj, dir0) ----------
@compute @workgroup_size(4, 16, 1)
fn nedo_gemm_tiled_f16(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tx = lid.x;
    let ty = lid.y;
    let tid = ty * 4u + tx;

    let in_d4 = u_gm.in_d >> 2u;
    let out_d4 = u_gm.out_d >> 2u;
    let w_off4 = u_gm.w_off >> 2u;
    let b_off4 = u_gm.b_off >> 2u;

    let tile_m = wid.y * 64u;
    let tile_n4 = wid.x * 8u;

    // Cooperative coalesced loads:
    // A = [64 rows, 8 vec4<f16>] -> 64 threads * 8 loads/thread.
    let ka4 = tid & 7u;
    let ra_base = tid >> 3u;

    // B = [32 K-rows, 8 vec4<f16>] -> 64 threads * 4 loads/thread.
    let nb4 = tid & 7u;
    let kb_base = tid >> 3u;
    let gc4_b = tile_n4 + nb4;
    let b_col_ok = gc4_b < out_d4;

    var acc0_lo = vec4<f32>(0.0);
    var acc1_lo = vec4<f32>(0.0);
    var acc2_lo = vec4<f32>(0.0);
    var acc3_lo = vec4<f32>(0.0);
    var acc0_hi = vec4<f32>(0.0);
    var acc1_hi = vec4<f32>(0.0);
    var acc2_hi = vec4<f32>(0.0);
    var acc3_hi = vec4<f32>(0.0);

    let r0 = ty;
    let r1 = ty + 16u;
    let r2 = ty + 32u;
    let r3 = ty + 48u;
    let r0_8 = r0 * 8u;
    let r1_8 = r1 * 8u;
    let r2_8 = r2 * 8u;
    let r3_8 = r3 * 8u;
    let n4_lo = tx * 2u;

    let f16_lo = vec4<f32>(-F16_MAX_FINITE);
    let f16_hi = vec4<f32>(F16_MAX_FINITE);

    for (var k0_4 = 0u; k0_4 < in_d4; k0_4 = k0_4 + 8u) {
        let gk4 = k0_4 + ka4;
        let k_ok = gk4 < in_d4;
        for (var i = 0u; i < 8u; i = i + 1u) {
            let ra = ra_base + i * 8u;
            let gr_a = tile_m + ra;
            var va = vec4<f16>(0.0h);
            if (gr_a < u_gm.rows && k_ok) {
                va = vec4<f16>(clamp(gm_src[(u_gm.src_row_off + gr_a) * in_d4 + gk4], f16_lo, f16_hi));
            }
            sh_gm_a[ra * 8u + ka4] = va;
        }

        let k0 = k0_4 << 2u;
        for (var i = 0u; i < 4u; i = i + 1u) {
            let kb = kb_base + i * 8u;
            let gk = k0 + kb;
            var vb = vec4<f16>(0.0h);
            if (gk < u_gm.in_d && b_col_ok) {
                vb = gm_weights_f16[w_off4 + gk * out_d4 + gc4_b];
            }
            sh_gm_b[kb * 8u + nb4] = vb;
        }

        workgroupBarrier();

        var t0_lo = vec4<f16>(0.0h);
        var t1_lo = vec4<f16>(0.0h);
        var t2_lo = vec4<f16>(0.0h);
        var t3_lo = vec4<f16>(0.0h);
        var t0_hi = vec4<f16>(0.0h);
        var t1_hi = vec4<f16>(0.0h);
        var t2_hi = vec4<f16>(0.0h);
        var t3_hi = vec4<f16>(0.0h);

        for (var k4 = 0u; k4 < 8u; k4 = k4 + 1u) {
            let a0 = sh_gm_a[r0_8 + k4];
            let a1 = sh_gm_a[r1_8 + k4];
            let a2 = sh_gm_a[r2_8 + k4];
            let a3 = sh_gm_a[r3_8 + k4];
            let bk_base = (k4 << 5u) + n4_lo;

            let b0_lo = sh_gm_b[bk_base];
            let b0_hi = sh_gm_b[bk_base + 1u];
            t0_lo = fma(vec4<f16>(a0.x), b0_lo, t0_lo);
            t1_lo = fma(vec4<f16>(a1.x), b0_lo, t1_lo);
            t2_lo = fma(vec4<f16>(a2.x), b0_lo, t2_lo);
            t3_lo = fma(vec4<f16>(a3.x), b0_lo, t3_lo);
            t0_hi = fma(vec4<f16>(a0.x), b0_hi, t0_hi);
            t1_hi = fma(vec4<f16>(a1.x), b0_hi, t1_hi);
            t2_hi = fma(vec4<f16>(a2.x), b0_hi, t2_hi);
            t3_hi = fma(vec4<f16>(a3.x), b0_hi, t3_hi);

            let b1_lo = sh_gm_b[bk_base + 8u];
            let b1_hi = sh_gm_b[bk_base + 9u];
            t0_lo = fma(vec4<f16>(a0.y), b1_lo, t0_lo);
            t1_lo = fma(vec4<f16>(a1.y), b1_lo, t1_lo);
            t2_lo = fma(vec4<f16>(a2.y), b1_lo, t2_lo);
            t3_lo = fma(vec4<f16>(a3.y), b1_lo, t3_lo);
            t0_hi = fma(vec4<f16>(a0.y), b1_hi, t0_hi);
            t1_hi = fma(vec4<f16>(a1.y), b1_hi, t1_hi);
            t2_hi = fma(vec4<f16>(a2.y), b1_hi, t2_hi);
            t3_hi = fma(vec4<f16>(a3.y), b1_hi, t3_hi);

            let b2_lo = sh_gm_b[bk_base + 16u];
            let b2_hi = sh_gm_b[bk_base + 17u];
            t0_lo = fma(vec4<f16>(a0.z), b2_lo, t0_lo);
            t1_lo = fma(vec4<f16>(a1.z), b2_lo, t1_lo);
            t2_lo = fma(vec4<f16>(a2.z), b2_lo, t2_lo);
            t3_lo = fma(vec4<f16>(a3.z), b2_lo, t3_lo);
            t0_hi = fma(vec4<f16>(a0.z), b2_hi, t0_hi);
            t1_hi = fma(vec4<f16>(a1.z), b2_hi, t1_hi);
            t2_hi = fma(vec4<f16>(a2.z), b2_hi, t2_hi);
            t3_hi = fma(vec4<f16>(a3.z), b2_hi, t3_hi);

            let b3_lo = sh_gm_b[bk_base + 24u];
            let b3_hi = sh_gm_b[bk_base + 25u];
            t0_lo = fma(vec4<f16>(a0.w), b3_lo, t0_lo);
            t1_lo = fma(vec4<f16>(a1.w), b3_lo, t1_lo);
            t2_lo = fma(vec4<f16>(a2.w), b3_lo, t2_lo);
            t3_lo = fma(vec4<f16>(a3.w), b3_lo, t3_lo);
            t0_hi = fma(vec4<f16>(a0.w), b3_hi, t0_hi);
            t1_hi = fma(vec4<f16>(a1.w), b3_hi, t1_hi);
            t2_hi = fma(vec4<f16>(a2.w), b3_hi, t2_hi);
            t3_hi = fma(vec4<f16>(a3.w), b3_hi, t3_hi);
        }

        acc0_lo = acc0_lo + vec4<f32>(t0_lo);
        acc1_lo = acc1_lo + vec4<f32>(t1_lo);
        acc2_lo = acc2_lo + vec4<f32>(t2_lo);
        acc3_lo = acc3_lo + vec4<f32>(t3_lo);
        acc0_hi = acc0_hi + vec4<f32>(t0_hi);
        acc1_hi = acc1_hi + vec4<f32>(t1_hi);
        acc2_hi = acc2_hi + vec4<f32>(t2_hi);
        acc3_hi = acc3_hi + vec4<f32>(t3_hi);

        workgroupBarrier();
    }

    let gr0 = tile_m + r0;
    let gr1 = tile_m + r1;
    let gr2 = tile_m + r2;
    let gr3 = tile_m + r3;
    let gc4_0 = tile_n4 + n4_lo;
    let gc4_1 = gc4_0 + 1u;

    if (gc4_0 < out_d4) {
        let bias0 = gm_weights_f32[b_off4 + gc4_0];
        let v0 = acc0_lo + bias0;
        let v1 = acc1_lo + bias0;
        let v2 = acc2_lo + bias0;
        let v3 = acc3_lo + bias0;
        if (u_gm.act_kind == 1u) {
            if (gr0 < u_gm.rows) {
                let idx = (u_gm.dst_row_off + gr0) * out_d4 + gc4_0;
                gm_dst[idx] = gm_dst[idx] + v0;
            }
            if (gr1 < u_gm.rows) {
                let idx = (u_gm.dst_row_off + gr1) * out_d4 + gc4_0;
                gm_dst[idx] = gm_dst[idx] + v1;
            }
            if (gr2 < u_gm.rows) {
                let idx = (u_gm.dst_row_off + gr2) * out_d4 + gc4_0;
                gm_dst[idx] = gm_dst[idx] + v2;
            }
            if (gr3 < u_gm.rows) {
                let idx = (u_gm.dst_row_off + gr3) * out_d4 + gc4_0;
                gm_dst[idx] = gm_dst[idx] + v3;
            }
        } else {
            if (gr0 < u_gm.rows) {
                gm_dst[(u_gm.dst_row_off + gr0) * out_d4 + gc4_0] = apply_act_v4(v0, u_gm.act_kind);
            }
            if (gr1 < u_gm.rows) {
                gm_dst[(u_gm.dst_row_off + gr1) * out_d4 + gc4_0] = apply_act_v4(v1, u_gm.act_kind);
            }
            if (gr2 < u_gm.rows) {
                gm_dst[(u_gm.dst_row_off + gr2) * out_d4 + gc4_0] = apply_act_v4(v2, u_gm.act_kind);
            }
            if (gr3 < u_gm.rows) {
                gm_dst[(u_gm.dst_row_off + gr3) * out_d4 + gc4_0] = apply_act_v4(v3, u_gm.act_kind);
            }
        }
    }

    if (gc4_1 < out_d4) {
        let bias1 = gm_weights_f32[b_off4 + gc4_1];
        let v0 = acc0_hi + bias1;
        let v1 = acc1_hi + bias1;
        let v2 = acc2_hi + bias1;
        let v3 = acc3_hi + bias1;
        if (u_gm.act_kind == 1u) {
            if (gr0 < u_gm.rows) {
                let idx = (u_gm.dst_row_off + gr0) * out_d4 + gc4_1;
                gm_dst[idx] = gm_dst[idx] + v0;
            }
            if (gr1 < u_gm.rows) {
                let idx = (u_gm.dst_row_off + gr1) * out_d4 + gc4_1;
                gm_dst[idx] = gm_dst[idx] + v1;
            }
            if (gr2 < u_gm.rows) {
                let idx = (u_gm.dst_row_off + gr2) * out_d4 + gc4_1;
                gm_dst[idx] = gm_dst[idx] + v2;
            }
            if (gr3 < u_gm.rows) {
                let idx = (u_gm.dst_row_off + gr3) * out_d4 + gc4_1;
                gm_dst[idx] = gm_dst[idx] + v3;
            }
        } else {
            if (gr0 < u_gm.rows) {
                gm_dst[(u_gm.dst_row_off + gr0) * out_d4 + gc4_1] = apply_act_v4(v0, u_gm.act_kind);
            }
            if (gr1 < u_gm.rows) {
                gm_dst[(u_gm.dst_row_off + gr1) * out_d4 + gc4_1] = apply_act_v4(v1, u_gm.act_kind);
            }
            if (gr2 < u_gm.rows) {
                gm_dst[(u_gm.dst_row_off + gr2) * out_d4 + gc4_1] = apply_act_v4(v2, u_gm.act_kind);
            }
            if (gr3 < u_gm.rows) {
                gm_dst[(u_gm.dst_row_off + gr3) * out_d4 + gc4_1] = apply_act_v4(v3, u_gm.act_kind);
            }
        }
    }
}

// ---------- Entry Point 2: f32 src -> f16 dst (b_mlp0 into SLC-resident tmp_mlp) ----------
@compute @workgroup_size(4, 16, 1)
fn nedo_gemm_tiled_f16_out_f16(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tx = lid.x;
    let ty = lid.y;
    let tid = ty * 4u + tx;

    let in_d4 = u_gm.in_d >> 2u;
    let out_d4 = u_gm.out_d >> 2u;
    let w_off4 = u_gm.w_off >> 2u;
    let b_off4 = u_gm.b_off >> 2u;

    let tile_m = wid.y * 64u;
    let tile_n4 = wid.x * 8u;

    let ka4 = tid & 7u;
    let ra_base = tid >> 3u;

    let nb4 = tid & 7u;
    let kb_base = tid >> 3u;
    let gc4_b = tile_n4 + nb4;
    let b_col_ok = gc4_b < out_d4;

    var acc0_lo = vec4<f32>(0.0);
    var acc1_lo = vec4<f32>(0.0);
    var acc2_lo = vec4<f32>(0.0);
    var acc3_lo = vec4<f32>(0.0);
    var acc0_hi = vec4<f32>(0.0);
    var acc1_hi = vec4<f32>(0.0);
    var acc2_hi = vec4<f32>(0.0);
    var acc3_hi = vec4<f32>(0.0);

    let r0 = ty;
    let r1 = ty + 16u;
    let r2 = ty + 32u;
    let r3 = ty + 48u;
    let r0_8 = r0 * 8u;
    let r1_8 = r1 * 8u;
    let r2_8 = r2 * 8u;
    let r3_8 = r3 * 8u;
    let n4_lo = tx * 2u;

    let f16_lo = vec4<f32>(-F16_MAX_FINITE);
    let f16_hi = vec4<f32>(F16_MAX_FINITE);

    for (var k0_4 = 0u; k0_4 < in_d4; k0_4 = k0_4 + 8u) {
        let gk4 = k0_4 + ka4;
        let k_ok = gk4 < in_d4;
        for (var i = 0u; i < 8u; i = i + 1u) {
            let ra = ra_base + i * 8u;
            let gr_a = tile_m + ra;
            var va = vec4<f16>(0.0h);
            if (gr_a < u_gm.rows && k_ok) {
                va = vec4<f16>(clamp(gm_src[(u_gm.src_row_off + gr_a) * in_d4 + gk4], f16_lo, f16_hi));
            }
            sh_gm_a[ra * 8u + ka4] = va;
        }

        let k0 = k0_4 << 2u;
        for (var i = 0u; i < 4u; i = i + 1u) {
            let kb = kb_base + i * 8u;
            let gk = k0 + kb;
            var vb = vec4<f16>(0.0h);
            if (gk < u_gm.in_d && b_col_ok) {
                vb = gm_weights_f16[w_off4 + gk * out_d4 + gc4_b];
            }
            sh_gm_b[kb * 8u + nb4] = vb;
        }

        workgroupBarrier();

        var t0_lo = vec4<f16>(0.0h);
        var t1_lo = vec4<f16>(0.0h);
        var t2_lo = vec4<f16>(0.0h);
        var t3_lo = vec4<f16>(0.0h);
        var t0_hi = vec4<f16>(0.0h);
        var t1_hi = vec4<f16>(0.0h);
        var t2_hi = vec4<f16>(0.0h);
        var t3_hi = vec4<f16>(0.0h);

        for (var k4 = 0u; k4 < 8u; k4 = k4 + 1u) {
            let a0 = sh_gm_a[r0_8 + k4];
            let a1 = sh_gm_a[r1_8 + k4];
            let a2 = sh_gm_a[r2_8 + k4];
            let a3 = sh_gm_a[r3_8 + k4];
            let bk_base = (k4 << 5u) + n4_lo;

            let b0_lo = sh_gm_b[bk_base];
            let b0_hi = sh_gm_b[bk_base + 1u];
            t0_lo = fma(vec4<f16>(a0.x), b0_lo, t0_lo);
            t1_lo = fma(vec4<f16>(a1.x), b0_lo, t1_lo);
            t2_lo = fma(vec4<f16>(a2.x), b0_lo, t2_lo);
            t3_lo = fma(vec4<f16>(a3.x), b0_lo, t3_lo);
            t0_hi = fma(vec4<f16>(a0.x), b0_hi, t0_hi);
            t1_hi = fma(vec4<f16>(a1.x), b0_hi, t1_hi);
            t2_hi = fma(vec4<f16>(a2.x), b0_hi, t2_hi);
            t3_hi = fma(vec4<f16>(a3.x), b0_hi, t3_hi);

            let b1_lo = sh_gm_b[bk_base + 8u];
            let b1_hi = sh_gm_b[bk_base + 9u];
            t0_lo = fma(vec4<f16>(a0.y), b1_lo, t0_lo);
            t1_lo = fma(vec4<f16>(a1.y), b1_lo, t1_lo);
            t2_lo = fma(vec4<f16>(a2.y), b1_lo, t2_lo);
            t3_lo = fma(vec4<f16>(a3.y), b1_lo, t3_lo);
            t0_hi = fma(vec4<f16>(a0.y), b1_hi, t0_hi);
            t1_hi = fma(vec4<f16>(a1.y), b1_hi, t1_hi);
            t2_hi = fma(vec4<f16>(a2.y), b1_hi, t2_hi);
            t3_hi = fma(vec4<f16>(a3.y), b1_hi, t3_hi);

            let b2_lo = sh_gm_b[bk_base + 16u];
            let b2_hi = sh_gm_b[bk_base + 17u];
            t0_lo = fma(vec4<f16>(a0.z), b2_lo, t0_lo);
            t1_lo = fma(vec4<f16>(a1.z), b2_lo, t1_lo);
            t2_lo = fma(vec4<f16>(a2.z), b2_lo, t2_lo);
            t3_lo = fma(vec4<f16>(a3.z), b2_lo, t3_lo);
            t0_hi = fma(vec4<f16>(a0.z), b2_hi, t0_hi);
            t1_hi = fma(vec4<f16>(a1.z), b2_hi, t1_hi);
            t2_hi = fma(vec4<f16>(a2.z), b2_hi, t2_hi);
            t3_hi = fma(vec4<f16>(a3.z), b2_hi, t3_hi);

            let b3_lo = sh_gm_b[bk_base + 24u];
            let b3_hi = sh_gm_b[bk_base + 25u];
            t0_lo = fma(vec4<f16>(a0.w), b3_lo, t0_lo);
            t1_lo = fma(vec4<f16>(a1.w), b3_lo, t1_lo);
            t2_lo = fma(vec4<f16>(a2.w), b3_lo, t2_lo);
            t3_lo = fma(vec4<f16>(a3.w), b3_lo, t3_lo);
            t0_hi = fma(vec4<f16>(a0.w), b3_hi, t0_hi);
            t1_hi = fma(vec4<f16>(a1.w), b3_hi, t1_hi);
            t2_hi = fma(vec4<f16>(a2.w), b3_hi, t2_hi);
            t3_hi = fma(vec4<f16>(a3.w), b3_hi, t3_hi);
        }

        acc0_lo = acc0_lo + vec4<f32>(t0_lo);
        acc1_lo = acc1_lo + vec4<f32>(t1_lo);
        acc2_lo = acc2_lo + vec4<f32>(t2_lo);
        acc3_lo = acc3_lo + vec4<f32>(t3_lo);
        acc0_hi = acc0_hi + vec4<f32>(t0_hi);
        acc1_hi = acc1_hi + vec4<f32>(t1_hi);
        acc2_hi = acc2_hi + vec4<f32>(t2_hi);
        acc3_hi = acc3_hi + vec4<f32>(t3_hi);

        workgroupBarrier();
    }

    let gr0 = tile_m + r0;
    let gr1 = tile_m + r1;
    let gr2 = tile_m + r2;
    let gr3 = tile_m + r3;
    let gc4_0 = tile_n4 + n4_lo;
    let gc4_1 = gc4_0 + 1u;

    if (gc4_0 < out_d4) {
        let bias0 = gm_weights_f32[b_off4 + gc4_0];
        let v0 = acc0_lo + bias0;
        let v1 = acc1_lo + bias0;
        let v2 = acc2_lo + bias0;
        let v3 = acc3_lo + bias0;
        if (u_gm.act_kind == 1u) {
            if (gr0 < u_gm.rows) {
                let idx = (u_gm.dst_row_off + gr0) * out_d4 + gc4_0;
                gm_dst_f16[idx] = to_f16_clamped(vec4<f32>(gm_dst_f16[idx]) + v0);
            }
            if (gr1 < u_gm.rows) {
                let idx = (u_gm.dst_row_off + gr1) * out_d4 + gc4_0;
                gm_dst_f16[idx] = to_f16_clamped(vec4<f32>(gm_dst_f16[idx]) + v1);
            }
            if (gr2 < u_gm.rows) {
                let idx = (u_gm.dst_row_off + gr2) * out_d4 + gc4_0;
                gm_dst_f16[idx] = to_f16_clamped(vec4<f32>(gm_dst_f16[idx]) + v2);
            }
            if (gr3 < u_gm.rows) {
                let idx = (u_gm.dst_row_off + gr3) * out_d4 + gc4_0;
                gm_dst_f16[idx] = to_f16_clamped(vec4<f32>(gm_dst_f16[idx]) + v3);
            }
        } else {
            if (gr0 < u_gm.rows) {
                gm_dst_f16[(u_gm.dst_row_off + gr0) * out_d4 + gc4_0] = to_f16_clamped(apply_act_v4(v0, u_gm.act_kind));
            }
            if (gr1 < u_gm.rows) {
                gm_dst_f16[(u_gm.dst_row_off + gr1) * out_d4 + gc4_0] = to_f16_clamped(apply_act_v4(v1, u_gm.act_kind));
            }
            if (gr2 < u_gm.rows) {
                gm_dst_f16[(u_gm.dst_row_off + gr2) * out_d4 + gc4_0] = to_f16_clamped(apply_act_v4(v2, u_gm.act_kind));
            }
            if (gr3 < u_gm.rows) {
                gm_dst_f16[(u_gm.dst_row_off + gr3) * out_d4 + gc4_0] = to_f16_clamped(apply_act_v4(v3, u_gm.act_kind));
            }
        }
    }

    if (gc4_1 < out_d4) {
        let bias1 = gm_weights_f32[b_off4 + gc4_1];
        let v0 = acc0_hi + bias1;
        let v1 = acc1_hi + bias1;
        let v2 = acc2_hi + bias1;
        let v3 = acc3_hi + bias1;
        if (u_gm.act_kind == 1u) {
            if (gr0 < u_gm.rows) {
                let idx = (u_gm.dst_row_off + gr0) * out_d4 + gc4_1;
                gm_dst_f16[idx] = to_f16_clamped(vec4<f32>(gm_dst_f16[idx]) + v0);
            }
            if (gr1 < u_gm.rows) {
                let idx = (u_gm.dst_row_off + gr1) * out_d4 + gc4_1;
                gm_dst_f16[idx] = to_f16_clamped(vec4<f32>(gm_dst_f16[idx]) + v1);
            }
            if (gr2 < u_gm.rows) {
                let idx = (u_gm.dst_row_off + gr2) * out_d4 + gc4_1;
                gm_dst_f16[idx] = to_f16_clamped(vec4<f32>(gm_dst_f16[idx]) + v2);
            }
            if (gr3 < u_gm.rows) {
                let idx = (u_gm.dst_row_off + gr3) * out_d4 + gc4_1;
                gm_dst_f16[idx] = to_f16_clamped(vec4<f32>(gm_dst_f16[idx]) + v3);
            }
        } else {
            if (gr0 < u_gm.rows) {
                gm_dst_f16[(u_gm.dst_row_off + gr0) * out_d4 + gc4_1] = to_f16_clamped(apply_act_v4(v0, u_gm.act_kind));
            }
            if (gr1 < u_gm.rows) {
                gm_dst_f16[(u_gm.dst_row_off + gr1) * out_d4 + gc4_1] = to_f16_clamped(apply_act_v4(v1, u_gm.act_kind));
            }
            if (gr2 < u_gm.rows) {
                gm_dst_f16[(u_gm.dst_row_off + gr2) * out_d4 + gc4_1] = to_f16_clamped(apply_act_v4(v2, u_gm.act_kind));
            }
            if (gr3 < u_gm.rows) {
                gm_dst_f16[(u_gm.dst_row_off + gr3) * out_d4 + gc4_1] = to_f16_clamped(apply_act_v4(v3, u_gm.act_kind));
            }
        }
    }
}

// ---------- Entry Point 3: f16 src -> f32 dst (b_mlp1 direct vec4<f16> read -> f32 res_add) ----------
@compute @workgroup_size(4, 16, 1)
fn nedo_gemm_tiled_f16_in_f16(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tx = lid.x;
    let ty = lid.y;
    let tid = ty * 4u + tx;

    let in_d4 = u_gm.in_d >> 2u;
    let out_d4 = u_gm.out_d >> 2u;
    let w_off4 = u_gm.w_off >> 2u;
    let b_off4 = u_gm.b_off >> 2u;

    let tile_m = wid.y * 64u;
    let tile_n4 = wid.x * 8u;

    let ka4 = tid & 7u;
    let ra_base = tid >> 3u;

    let nb4 = tid & 7u;
    let kb_base = tid >> 3u;
    let gc4_b = tile_n4 + nb4;
    let b_col_ok = gc4_b < out_d4;

    var acc0_lo = vec4<f32>(0.0);
    var acc1_lo = vec4<f32>(0.0);
    var acc2_lo = vec4<f32>(0.0);
    var acc3_lo = vec4<f32>(0.0);
    var acc0_hi = vec4<f32>(0.0);
    var acc1_hi = vec4<f32>(0.0);
    var acc2_hi = vec4<f32>(0.0);
    var acc3_hi = vec4<f32>(0.0);

    let r0 = ty;
    let r1 = ty + 16u;
    let r2 = ty + 32u;
    let r3 = ty + 48u;
    let r0_8 = r0 * 8u;
    let r1_8 = r1 * 8u;
    let r2_8 = r2 * 8u;
    let r3_8 = r3 * 8u;
    let n4_lo = tx * 2u;

    for (var k0_4 = 0u; k0_4 < in_d4; k0_4 = k0_4 + 8u) {
        let gk4 = k0_4 + ka4;
        let k_ok = gk4 < in_d4;
        for (var i = 0u; i < 8u; i = i + 1u) {
            let ra = ra_base + i * 8u;
            let gr_a = tile_m + ra;
            var va = vec4<f16>(0.0h);
            if (gr_a < u_gm.rows && k_ok) {
                va = gm_src_f16[(u_gm.src_row_off + gr_a) * in_d4 + gk4];
            }
            sh_gm_a[ra * 8u + ka4] = va;
        }

        let k0 = k0_4 << 2u;
        for (var i = 0u; i < 4u; i = i + 1u) {
            let kb = kb_base + i * 8u;
            let gk = k0 + kb;
            var vb = vec4<f16>(0.0h);
            if (gk < u_gm.in_d && b_col_ok) {
                vb = gm_weights_f16[w_off4 + gk * out_d4 + gc4_b];
            }
            sh_gm_b[kb * 8u + nb4] = vb;
        }

        workgroupBarrier();

        var t0_lo = vec4<f16>(0.0h);
        var t1_lo = vec4<f16>(0.0h);
        var t2_lo = vec4<f16>(0.0h);
        var t3_lo = vec4<f16>(0.0h);
        var t0_hi = vec4<f16>(0.0h);
        var t1_hi = vec4<f16>(0.0h);
        var t2_hi = vec4<f16>(0.0h);
        var t3_hi = vec4<f16>(0.0h);

        for (var k4 = 0u; k4 < 8u; k4 = k4 + 1u) {
            let a0 = sh_gm_a[r0_8 + k4];
            let a1 = sh_gm_a[r1_8 + k4];
            let a2 = sh_gm_a[r2_8 + k4];
            let a3 = sh_gm_a[r3_8 + k4];
            let bk_base = (k4 << 5u) + n4_lo;

            let b0_lo = sh_gm_b[bk_base];
            let b0_hi = sh_gm_b[bk_base + 1u];
            t0_lo = fma(vec4<f16>(a0.x), b0_lo, t0_lo);
            t1_lo = fma(vec4<f16>(a1.x), b0_lo, t1_lo);
            t2_lo = fma(vec4<f16>(a2.x), b0_lo, t2_lo);
            t3_lo = fma(vec4<f16>(a3.x), b0_lo, t3_lo);
            t0_hi = fma(vec4<f16>(a0.x), b0_hi, t0_hi);
            t1_hi = fma(vec4<f16>(a1.x), b0_hi, t1_hi);
            t2_hi = fma(vec4<f16>(a2.x), b0_hi, t2_hi);
            t3_hi = fma(vec4<f16>(a3.x), b0_hi, t3_hi);

            let b1_lo = sh_gm_b[bk_base + 8u];
            let b1_hi = sh_gm_b[bk_base + 9u];
            t0_lo = fma(vec4<f16>(a0.y), b1_lo, t0_lo);
            t1_lo = fma(vec4<f16>(a1.y), b1_lo, t1_lo);
            t2_lo = fma(vec4<f16>(a2.y), b1_lo, t2_lo);
            t3_lo = fma(vec4<f16>(a3.y), b1_lo, t3_lo);
            t0_hi = fma(vec4<f16>(a0.y), b1_hi, t0_hi);
            t1_hi = fma(vec4<f16>(a1.y), b1_hi, t1_hi);
            t2_hi = fma(vec4<f16>(a2.y), b1_hi, t2_hi);
            t3_hi = fma(vec4<f16>(a3.y), b1_hi, t3_hi);

            let b2_lo = sh_gm_b[bk_base + 16u];
            let b2_hi = sh_gm_b[bk_base + 17u];
            t0_lo = fma(vec4<f16>(a0.z), b2_lo, t0_lo);
            t1_lo = fma(vec4<f16>(a1.z), b2_lo, t1_lo);
            t2_lo = fma(vec4<f16>(a2.z), b2_lo, t2_lo);
            t3_lo = fma(vec4<f16>(a3.z), b2_lo, t3_lo);
            t0_hi = fma(vec4<f16>(a0.z), b2_hi, t0_hi);
            t1_hi = fma(vec4<f16>(a1.z), b2_hi, t1_hi);
            t2_hi = fma(vec4<f16>(a2.z), b2_hi, t2_hi);
            t3_hi = fma(vec4<f16>(a3.z), b2_hi, t3_hi);

            let b3_lo = sh_gm_b[bk_base + 24u];
            let b3_hi = sh_gm_b[bk_base + 25u];
            t0_lo = fma(vec4<f16>(a0.w), b3_lo, t0_lo);
            t1_lo = fma(vec4<f16>(a1.w), b3_lo, t1_lo);
            t2_lo = fma(vec4<f16>(a2.w), b3_lo, t2_lo);
            t3_lo = fma(vec4<f16>(a3.w), b3_lo, t3_lo);
            t0_hi = fma(vec4<f16>(a0.w), b3_hi, t0_hi);
            t1_hi = fma(vec4<f16>(a1.w), b3_hi, t1_hi);
            t2_hi = fma(vec4<f16>(a2.w), b3_hi, t2_hi);
            t3_hi = fma(vec4<f16>(a3.w), b3_hi, t3_hi);
        }

        acc0_lo = acc0_lo + vec4<f32>(t0_lo);
        acc1_lo = acc1_lo + vec4<f32>(t1_lo);
        acc2_lo = acc2_lo + vec4<f32>(t2_lo);
        acc3_lo = acc3_lo + vec4<f32>(t3_lo);
        acc0_hi = acc0_hi + vec4<f32>(t0_hi);
        acc1_hi = acc1_hi + vec4<f32>(t1_hi);
        acc2_hi = acc2_hi + vec4<f32>(t2_hi);
        acc3_hi = acc3_hi + vec4<f32>(t3_hi);

        workgroupBarrier();
    }

    let gr0 = tile_m + r0;
    let gr1 = tile_m + r1;
    let gr2 = tile_m + r2;
    let gr3 = tile_m + r3;
    let gc4_0 = tile_n4 + n4_lo;
    let gc4_1 = gc4_0 + 1u;

    if (gc4_0 < out_d4) {
        let bias0 = gm_weights_f32[b_off4 + gc4_0];
        let v0 = acc0_lo + bias0;
        let v1 = acc1_lo + bias0;
        let v2 = acc2_lo + bias0;
        let v3 = acc3_lo + bias0;
        if (u_gm.act_kind == 1u) {
            if (gr0 < u_gm.rows) {
                let idx = (u_gm.dst_row_off + gr0) * out_d4 + gc4_0;
                gm_dst[idx] = gm_dst[idx] + v0;
            }
            if (gr1 < u_gm.rows) {
                let idx = (u_gm.dst_row_off + gr1) * out_d4 + gc4_0;
                gm_dst[idx] = gm_dst[idx] + v1;
            }
            if (gr2 < u_gm.rows) {
                let idx = (u_gm.dst_row_off + gr2) * out_d4 + gc4_0;
                gm_dst[idx] = gm_dst[idx] + v2;
            }
            if (gr3 < u_gm.rows) {
                let idx = (u_gm.dst_row_off + gr3) * out_d4 + gc4_0;
                gm_dst[idx] = gm_dst[idx] + v3;
            }
        } else {
            if (gr0 < u_gm.rows) {
                gm_dst[(u_gm.dst_row_off + gr0) * out_d4 + gc4_0] = apply_act_v4(v0, u_gm.act_kind);
            }
            if (gr1 < u_gm.rows) {
                gm_dst[(u_gm.dst_row_off + gr1) * out_d4 + gc4_0] = apply_act_v4(v1, u_gm.act_kind);
            }
            if (gr2 < u_gm.rows) {
                gm_dst[(u_gm.dst_row_off + gr2) * out_d4 + gc4_0] = apply_act_v4(v2, u_gm.act_kind);
            }
            if (gr3 < u_gm.rows) {
                gm_dst[(u_gm.dst_row_off + gr3) * out_d4 + gc4_0] = apply_act_v4(v3, u_gm.act_kind);
            }
        }
    }

    if (gc4_1 < out_d4) {
        let bias1 = gm_weights_f32[b_off4 + gc4_1];
        let v0 = acc0_hi + bias1;
        let v1 = acc1_hi + bias1;
        let v2 = acc2_hi + bias1;
        let v3 = acc3_hi + bias1;
        if (u_gm.act_kind == 1u) {
            if (gr0 < u_gm.rows) {
                let idx = (u_gm.dst_row_off + gr0) * out_d4 + gc4_1;
                gm_dst[idx] = gm_dst[idx] + v0;
            }
            if (gr1 < u_gm.rows) {
                let idx = (u_gm.dst_row_off + gr1) * out_d4 + gc4_1;
                gm_dst[idx] = gm_dst[idx] + v1;
            }
            if (gr2 < u_gm.rows) {
                let idx = (u_gm.dst_row_off + gr2) * out_d4 + gc4_1;
                gm_dst[idx] = gm_dst[idx] + v2;
            }
            if (gr3 < u_gm.rows) {
                let idx = (u_gm.dst_row_off + gr3) * out_d4 + gc4_1;
                gm_dst[idx] = gm_dst[idx] + v3;
            }
        } else {
            if (gr0 < u_gm.rows) {
                gm_dst[(u_gm.dst_row_off + gr0) * out_d4 + gc4_1] = apply_act_v4(v0, u_gm.act_kind);
            }
            if (gr1 < u_gm.rows) {
                gm_dst[(u_gm.dst_row_off + gr1) * out_d4 + gc4_1] = apply_act_v4(v1, u_gm.act_kind);
            }
            if (gr2 < u_gm.rows) {
                gm_dst[(u_gm.dst_row_off + gr2) * out_d4 + gc4_1] = apply_act_v4(v2, u_gm.act_kind);
            }
            if (gr3 < u_gm.rows) {
                gm_dst[(u_gm.dst_row_off + gr3) * out_d4 + gc4_1] = apply_act_v4(v3, u_gm.act_kind);
            }
        }
    }
}
