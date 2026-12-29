// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// Metal 4 (`MTLLanguageVersion4_0`) Neural Accelerator kernels using
// `mpp::tensor_ops::matmul2d` for 10,000-agent Instinct MLP inference.
// Requires Apple Silicon GPU family Apple10+ (M5) on macOS 26/27+.

#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct Params {
    uint agent_count;
    uint H;
    uint out_dim;
    uint N_pad;
};

static inline half fast_silu_h(half x) {
    float xf = float(x);
    return half(xf / (1.0f + fast::exp(-clamp(xf, -80.0f, 80.0f))));
}

// L0: fused z-score input normalization + matmul2d + bias + SiLU -> [N_pad, H] half.
// Input raw_in is [N, 18] f32 row-major; W0 is padded [32, H] half row-major.
kernel void m4_l0_h(
    device const float* raw_in [[buffer(0)]],
    device const float* norm_ms [[buffer(1)]],
    device half* W_ptr [[buffer(2)]],
    device const half* B [[buffer(3)]],
    device half* out_ptr [[buffer(4)]],
    constant Params& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    constexpr int M = 64;
    constexpr int NT = 128;
    constexpr int K0 = 32;
    uint m_base = tgid.y * M;
    uint n_base = tgid.x * NT;

    threadgroup half x_tg[M * K0];
    for (uint i = tid; i < M * K0; i += 128) {
        uint r = i >> 5;
        uint c = i & 31;
        uint a = m_base + r;
        x_tg[i] = (a < p.agent_count && c < 18)
            ? half((raw_in[a * 18 + c] - norm_ms[c]) * norm_ms[18 + c])
            : 0.0h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tX = tensor<threadgroup half, extents<int32_t, K0, M>, tensor_inline>(
        x_tg, extents<int32_t, K0, M>());
    auto W = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        W_ptr, dextents<int32_t, 2>((int32_t)p.H, K0));
    auto tW = W.slice<NT, K0>(n_base, 0);
    constexpr auto desc = matmul2d_descriptor(M, NT, K0, false, false, true);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c = op.get_destination_cooperative_tensor<decltype(tX), decltype(tW), half>();
    op.run(tX, tW, c);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c.get_capacity(); ++i) {
        if (c.is_valid_element(i)) {
            auto idx = c.get_multidimensional_index(i);
            c[i] = fast_silu_h(c[i] + B[n_base + idx[0]]);
        }
    }
    auto Out = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        out_ptr, dextents<int32_t, 2>((int32_t)p.H, (int32_t)p.N_pad));
    auto tO = Out.slice<NT, M>(n_base, m_base);
    c.store(tO);
}

// L1: dynamic_extent matmul2d + bias + SiLU -> [N_pad, H] half.
// W1 is [H, H] half row-major (transposed from row-major [out, in]).
kernel void m4_l1_h(
    device half* A_ptr [[buffer(0)]],
    device half* W_ptr [[buffer(1)]],
    device const half* B [[buffer(2)]],
    device half* out_ptr [[buffer(3)]],
    constant Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    constexpr int M = 64;
    constexpr int NT = 128;
    uint m_base = tgid.y * M;
    uint n_base = tgid.x * NT;

    auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        A_ptr, dextents<int32_t, 2>((int32_t)p.H, (int32_t)p.N_pad));
    auto W = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        W_ptr, dextents<int32_t, 2>((int32_t)p.H, (int32_t)p.H));
    auto tA = A.slice<dynamic_extent, M>(0, m_base);
    auto tW = W.slice<NT, dynamic_extent>(n_base, 0);
    constexpr auto desc = matmul2d_descriptor(
        M, NT, static_cast<int>(dynamic_extent), false, false, true);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c = op.get_destination_cooperative_tensor<decltype(tA), decltype(tW), half>();
    op.run(tA, tW, c);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c.get_capacity(); ++i) {
        if (c.is_valid_element(i)) {
            auto idx = c.get_multidimensional_index(i);
            c[i] = fast_silu_h(c[i] + B[n_base + idx[0]]);
        }
    }
    auto Out = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        out_ptr, dextents<int32_t, 2>((int32_t)p.H, (int32_t)p.N_pad));
    auto tO = Out.slice<NT, M>(n_base, m_base);
    c.store(tO);
}

// L2 (half out): [N_pad, H] @ [H, 144] -> [N_pad, 144] half (lowest bandwidth).
kernel void m4_l2_h_n48(
    device half* A_ptr [[buffer(0)]],
    device half* W_ptr [[buffer(1)]],
    device const half* B [[buffer(2)]],
    device half* out_ptr [[buffer(3)]],
    constant Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    constexpr int M = 64;
    constexpr int NT = 48;
    uint m_base = tgid.y * M;
    uint n_base = tgid.x * NT;

    auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        A_ptr, dextents<int32_t, 2>((int32_t)p.H, (int32_t)p.N_pad));
    auto W = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        W_ptr, dextents<int32_t, 2>(144, (int32_t)p.H));
    auto tA = A.slice<dynamic_extent, M>(0, m_base);
    auto tW = W.slice<NT, dynamic_extent>(n_base, 0);
    constexpr auto desc = matmul2d_descriptor(
        M, NT, static_cast<int>(dynamic_extent), false, false, true);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c = op.get_destination_cooperative_tensor<decltype(tA), decltype(tW), half>();
    op.run(tA, tW, c);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c.get_capacity(); ++i) {
        if (c.is_valid_element(i)) {
            auto idx = c.get_multidimensional_index(i);
            c[i] = c[i] + B[n_base + idx[0]];
        }
    }
    auto Out = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        out_ptr, dextents<int32_t, 2>(144, (int32_t)p.N_pad));
    auto tO = Out.slice<NT, M>(n_base, m_base);
    c.store(tO);
}

// L2 (direct packed f32 out): [N_pad, H] @ [H, 144] -> [N, 132] f32 row-major.
kernel void m4_l2_h_fout(
    device half* A_ptr [[buffer(0)]],
    device half* W_ptr [[buffer(1)]],
    device const half* B [[buffer(2)]],
    device float* out_ptr [[buffer(3)]],
    constant Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    constexpr int M = 64;
    constexpr int NT = 72;
    uint m_base = tgid.y * M;
    uint n_base = tgid.x * NT;

    auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        A_ptr, dextents<int32_t, 2>((int32_t)p.H, (int32_t)p.N_pad));
    auto W = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        W_ptr, dextents<int32_t, 2>(144, (int32_t)p.H));
    auto tA = A.slice<dynamic_extent, M>(0, m_base);
    auto tW = W.slice<NT, dynamic_extent>(n_base, 0);
    constexpr auto desc = matmul2d_descriptor(
        M, NT, static_cast<int>(dynamic_extent), false, false, true);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c = op.get_destination_cooperative_tensor<decltype(tA), decltype(tW), half>();
    op.run(tA, tW, c);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c.get_capacity(); ++i) {
        if (c.is_valid_element(i)) {
            auto idx = c.get_multidimensional_index(i);
            uint a = m_base + idx[1];
            uint col = n_base + idx[0];
            if (a < p.agent_count && col < 132) {
                out_ptr[a * 132 + col] = float(c[i]) + float(B[col]);
            }
        }
    }
}
