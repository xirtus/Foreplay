// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// Wave 15 Moonshot: Fused Metal 4 (`MTLLanguageVersion4_0`)
// `MLP -> Ortho6D -> 22-bone FK -> GENNY 222-bone (dense & 32-unique LUT) 3x4 affine`
// kernels for Apple Silicon GPU family Apple10+ (M5) on macOS 26/27+.

#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

constant uint INSTINCT_JOINTS = 22u;
constant uint GENNY_UNIQUE_SLOTS = 32u;
constant uint GENNY_BONES = 222u;

struct MlpParams {
    uint agent_count;
    uint H;
    uint out_dim;
    uint N_pad;
};

struct FilmLayerParams {
    // 4 rows x 3 float4s matching StyleVector::DIM = 12, STYLE_RANK = 4.
    float4 proj[12];
    uint per_agent; // 0 = broadcast styles[0..11], 1 = per-agent styles[a*12..]
    uint pad0;
    uint pad1;
    uint pad2;
};

struct GennyFkMeta {
    // 22-joint Instinct hierarchy: parent in 0..21 or -1 for Hips (identity root).
    // Padded to 24 ints (96 B) for exact 16-byte float4 alignment matching Rust #[repr(C)].
    int parent22[24];
    // Rest-head offset relative to Instinct parent (or Hips).
    float4 rest_off22[22];
    // Rest-head position for each of the 22 Instinct joints (used for 22-bone affine output).
    float4 rest_head22[22];
    // 32 unique GENNY linked slots (matching foreplay-motion/src/body.rs::GENNY).
    int slot_parent[32];    // parent slot index in 0..31, or -1 for slot 0 (root/sacrum)
    int slot_joint_a[32];   // Instinct joint in 0..21, or -1 for Hips identity
    int slot_joint_b[32];   // Instinct joint in 0..21, or -1 for Hips identity
    float slot_blend_t[32]; // slerp parameter between joint_a and joint_b
    // Rest-head position (xyz) for each unique GENNY slot.
    float4 slot_rest_head[32];
    // Rest-head offset relative to slot_parent (xyz).
    float4 slot_off[32];
    // Orthonormal BodyDriver::copy_turns rest alignment A_s (columns 0, 1, 2 packed as float4).
    // R_s = W_src * A_s, matching crates/foreplay-motion/src/body.rs::BodyDriver::copy_turns.
    float4 slot_align_c0[32];
    float4 slot_align_c1[32];
    float4 slot_align_c2[32];
    // Exact 222 -> 32 ancestor-slot LUT (padded to 224 bytes for 16-byte alignment).
    uchar bone_to_slot[224];
    // Exact topological max depths (computed on CPU from skeleton hierarchy).
    uint depth22;
    uint depth32;
    uint pad0;
    uint pad1;
};

static inline half fast_silu_h(half x) {
    float xf = float(x);
    return half(xf / (1.0f + fast::exp(-clamp(xf, -80.0f, 80.0f))));
}

// ---------------------------------------------------------------------------
// Shared MLP Layers (unchanged fast Metal 4 Neural Accelerator L0/L1/L2)
// ---------------------------------------------------------------------------

kernel void m4_l0_h(
    device const float* raw_in [[buffer(0)]],
    device const float* norm_ms [[buffer(1)]],
    device half* W_ptr [[buffer(2)]],
    device const half* B [[buffer(3)]],
    device half* out_ptr [[buffer(4)]],
    constant MlpParams& p [[buffer(5)]],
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

kernel void m4_l1_h(
    device half* A_ptr [[buffer(0)]],
    device half* W_ptr [[buffer(1)]],
    device const half* B [[buffer(2)]],
    device half* out_ptr [[buffer(3)]],
    constant MlpParams& p [[buffer(4)]],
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

kernel void m4_l2_h_n48(
    device half* A_ptr [[buffer(0)]],
    device half* W_ptr [[buffer(1)]],
    device const half* B [[buffer(2)]],
    device half* out_ptr [[buffer(3)]],
    constant MlpParams& p [[buffer(4)]],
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

kernel void m4_l2_h_fout(
    device half* A_ptr [[buffer(0)]],
    device half* W_ptr [[buffer(1)]],
    device const half* B [[buffer(2)]],
    device float* out_ptr [[buffer(3)]],
    constant MlpParams& p [[buffer(4)]],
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

// ---------------------------------------------------------------------------
// Exact SO(3) / Ortho6D / Quaternion Slerp / SIMD-Shuffle FK Primitives
// ---------------------------------------------------------------------------

static inline float3 norm3_or(float3 v, float3 fallback) {
    float len2 = dot(v, v);
    if (len2 > 1e-12f && isfinite(len2)) {
        return v * rsqrt(len2);
    }
    return fallback;
}

static inline float3x3 ortho6d_to_mat3(float3 a_in, float3 b_in) {
    float3 a = norm3_or(a_in, float3(1.0f, 0.0f, 0.0f));
    float3 c = norm3_or(cross(a, b_in), float3(0.0f, 0.0f, 1.0f));
    float3 b_o = cross(c, a);
    return float3x3(a, b_o, c);
}

static inline float4 mat3_to_quat(float3x3 m) {
    // Column-major m[col][row]; matches glam/bevy_math Quat::from_mat3.
    float m00 = m[0].x, m10 = m[0].y, m20 = m[0].z;
    float m01 = m[1].x, m11 = m[1].y, m21 = m[1].z;
    float m02 = m[2].x, m12 = m[2].y, m22 = m[2].z;
    float trace = m00 + m11 + m22;
    float4 q;
    if (trace > 0.0f) {
        float s = sqrt(trace + 1.0f) * 2.0f;
        float inv = 1.0f / s;
        q = float4((m21 - m12) * inv, (m02 - m20) * inv, (m10 - m01) * inv, 0.25f * s);
    } else if (m00 > m11 && m00 > m22) {
        float s = sqrt(max(1.0f + m00 - m11 - m22, 1e-12f)) * 2.0f;
        float inv = 1.0f / s;
        q = float4(0.25f * s, (m01 + m10) * inv, (m02 + m20) * inv, (m21 - m12) * inv);
    } else if (m11 > m22) {
        float s = sqrt(max(1.0f + m11 - m00 - m22, 1e-12f)) * 2.0f;
        float inv = 1.0f / s;
        q = float4((m01 + m10) * inv, 0.25f * s, (m12 + m21) * inv, (m02 - m20) * inv);
    } else {
        float s = sqrt(max(1.0f + m22 - m00 - m11, 1e-12f)) * 2.0f;
        float inv = 1.0f / s;
        q = float4((m02 + m20) * inv, (m12 + m21) * inv, 0.25f * s, (m10 - m01) * inv);
    }
    float len2 = dot(q, q);
    return (len2 > 1e-12f) ? (q * rsqrt(len2)) : float4(0.0f, 0.0f, 0.0f, 1.0f);
}

static inline float3x3 quat_to_mat3(float4 q) {
    float x = q.x, y = q.y, z = q.z, w = q.w;
    float x2 = x + x, y2 = y + y, z2 = z + z;
    float xx = x * x2, xy = x * y2, xz = x * z2;
    float yy = y * y2, yz = y * z2, zz = z * z2;
    float wx = w * x2, wy = w * y2, wz = w * z2;
    return float3x3(
        float3(1.0f - (yy + zz), xy + wz, xz - wy),
        float3(xy - wz, 1.0f - (xx + zz), yz + wx),
        float3(xz + wy, yz - wx, 1.0f - (xx + yy))
    );
}

// Exact shortest-arc quaternion SLERP (matches CPU f32 & body.rs::copy_turns).
static inline float3x3 mat3_slerp(float3x3 ma, float3x3 mb, float t) {
    float4 qa = mat3_to_quat(ma);
    float4 qb = mat3_to_quat(mb);
    float d = dot(qa, qb);
    if (d < 0.0f) {
        qb = -qb;
        d = -d;
    }
    d = clamp(d, -1.0f, 1.0f);
    float4 q;
    if (d > 0.9995f) {
        q = mix(qa, qb, t);
    } else {
        float theta = acos(d);
        float s = sin(theta);
        float inv_s = 1.0f / max(s, 1e-8f);
        float wa = sin((1.0f - t) * theta) * inv_s;
        float wb = sin(t * theta) * inv_s;
        q = qa * wa + qb * wb;
    }
    float len2 = dot(q, q);
    q = (len2 > 1e-12f) ? (q * rsqrt(len2)) : float4(0.0f, 0.0f, 0.0f, 1.0f);
    return quat_to_mat3(q);
}

static inline float3x3 mat3_id() {
    return float3x3(
        float3(1.0f, 0.0f, 0.0f),
        float3(0.0f, 1.0f, 0.0f),
        float3(0.0f, 0.0f, 1.0f)
    );
}

static inline float3 simd_bcast_f3(float3 v, ushort lane) {
    return float3(simd_shuffle(v.x, lane), simd_shuffle(v.y, lane), simd_shuffle(v.z, lane));
}

static inline float3x3 simd_bcast_m3(float3x3 m, ushort lane) {
    return float3x3(
        simd_bcast_f3(m[0], lane),
        simd_bcast_f3(m[1], lane),
        simd_bcast_f3(m[2], lane)
    );
}

static inline void affine_rows(
    float3x3 R,
    float3 t,
    thread float4& r0,
    thread float4& r1,
    thread float4& r2)
{
    r0 = float4(R[0].x, R[1].x, R[2].x, t.x);
    r1 = float4(R[0].y, R[1].y, R[2].y, t.y);
    r2 = float4(R[0].z, R[1].z, R[2].z, t.z);
}

// Compute 22-bone parent-order FK purely in SIMDgroup registers via O(log D)
// rigid-monoid pointer jumping (3 shuffle doublings cover depth 8 > depth22=6).
static inline void fk22_simd(
    float3x3 L,
    uint lane,
    constant GennyFkMeta& meta,
    thread float3x3& W,
    thread float3& P)
{
    int par = (lane < INSTINCT_JOINTS) ? meta.parent22[lane] : -1;
    float3 off = (lane < INSTINCT_JOINTS) ? meta.rest_off22[lane].xyz : float3(0.0f);
    W = (lane < INSTINCT_JOINTS) ? L : mat3_id();
    P = (lane < INSTINCT_JOINTS && par < 0) ? meta.rest_head22[lane].xyz : off;

    // ceil(log2(6)) = 3 steps handle all trees of depth <= 7.
    for (uint step = 0; step < 3u; ++step) {
        ushort src_lane = (par >= 0) ? (ushort)par : (ushort)22;
        float3x3 Wp = simd_bcast_m3(W, src_lane);
        float3 Pp = simd_bcast_f3(P, src_lane);
        int gp = simd_shuffle(par, src_lane);
        if (par >= 0) {
            P = Pp + Wp * P;
            W = Wp * W;
            par = gp;
        }
    }
}

// Expand 22-bone FK (lanes 0..21) into 32 unique GENNY slots (lanes 0..31) via
// shortest-arc quaternion slerp, BodyDriver::copy_turns rest alignment
// (`R = Wsrc * align`), and O(log D) pointer jumping
// (4 shuffle doublings cover depth 16 > depth32=13).
static inline void expand_genny32_simd(
    float3x3 W22,
    uint lane,
    constant GennyFkMeta& meta,
    thread float4& r0,
    thread float4& r1,
    thread float4& r2)
{
    int ja = meta.slot_joint_a[lane];
    int jb = meta.slot_joint_b[lane];
    float t = meta.slot_blend_t[lane];
    ushort la = (ja >= 0) ? (ushort)ja : (ushort)22;
    ushort lb = (jb >= 0) ? (ushort)jb : (ushort)22;

    float3x3 Wa = simd_bcast_m3(W22, la);
    float3x3 Wb = simd_bcast_m3(W22, lb);
    float3x3 Wsrc = (ja == jb || t <= 0.0f) ? Wa : ((t >= 1.0f) ? Wb : mat3_slerp(Wa, Wb, t));

    float3x3 A = float3x3(
        meta.slot_align_c0[lane].xyz,
        meta.slot_align_c1[lane].xyz,
        meta.slot_align_c2[lane].xyz
    );
    float3x3 R = Wsrc * A;

    int par = meta.slot_parent[lane];
    ushort sp_lane = (par >= 0) ? (ushort)par : (ushort)0;
    float3 off = meta.slot_off[lane].xyz;
    float3 h = meta.slot_rest_head[lane].xyz;
    float3x3 Rp = simd_bcast_m3(R, sp_lane);
    float3 P = (par < 0) ? h : (Rp * off);

    // ceil(log2(13)) = 4 steps handle all trees of depth <= 15.
    for (uint step = 0; step < 4u; ++step) {
        ushort src_lane = (par >= 0) ? (ushort)par : (ushort)0;
        float3 Pp = simd_bcast_f3(P, src_lane);
        int gp = simd_shuffle(par, src_lane);
        if (par >= 0) {
            P = Pp + P;
            par = gp;
        }
    }
    float3 trans = P - R * h;
    affine_rows(R, trans, r0, r1, r2);
}

static inline void store_32u_coalesced(
    uint a,
    uint lane,
    float4 r0,
    float4 r1,
    float4 r2,
    threadgroup float4* sg_slots,
    device float4* out4)
{
    sg_slots[lane * 3 + 0] = r0;
    sg_slots[lane * 3 + 1] = r1;
    sg_slots[lane * 3 + 2] = r2;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    device float4* dst = out4 + a * (GENNY_UNIQUE_SLOTS * 3u);
    dst[lane]      = sg_slots[lane];
    dst[lane + 32] = sg_slots[lane + 32];
    dst[lane + 64] = sg_slots[lane + 64];
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

static inline void store_22_coalesced(
    uint a,
    uint lane,
    float4 r0,
    float4 r1,
    float4 r2,
    threadgroup float4* sg_slots,
    device float4* out4)
{
    if (lane < INSTINCT_JOINTS) {
        sg_slots[lane * 3 + 0] = r0;
        sg_slots[lane * 3 + 1] = r1;
        sg_slots[lane * 3 + 2] = r2;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    device float4* dst = out4 + a * (INSTINCT_JOINTS * 3u);
    // 22 * 3 = 66 float4s.
    dst[lane] = sg_slots[lane];
    dst[lane + 32] = sg_slots[lane + 32];
    if (lane < 2u) {
        dst[lane + 64] = sg_slots[lane + 64];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

static inline void store_222_coalesced(
    uint a,
    uint lane,
    float4 r0,
    float4 r1,
    float4 r2,
    threadgroup float4* sg_slots,
    constant GennyFkMeta& meta,
    device float4* out4)
{
    sg_slots[lane * 3 + 0] = r0;
    sg_slots[lane * 3 + 1] = r1;
    sg_slots[lane * 3 + 2] = r2;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    device float4* dst = out4 + a * (GENNY_BONES * 3u);
    // 222 * 3 = 666 float4s; (w * 43691u) >> 17 == w / 3 exactly for all w in [0, 666).
    for (uint w = lane; w < 640u; w += 32u) {
        uint b = (w * 43691u) >> 17;
        uint comp = w - b * 3u;
        uint slot = (uint)meta.bone_to_slot[b];
        dst[w] = sg_slots[slot * 3u + comp];
    }
    if (lane < 26u) {
        uint w = 640u + lane;
        uint b = (w * 43691u) >> 17;
        uint comp = w - b * 3u;
        uint slot = (uint)meta.bone_to_slot[b];
        dst[w] = sg_slots[slot * 3u + comp];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

// ---------------------------------------------------------------------------
// Separate Companion FK Kernels (Baseline f32 input & Bet F2a/F3a half input)
// Dispatch: 4 agents per threadgroup (128 threads = 4 SIMDgroups).
// ---------------------------------------------------------------------------

kernel void fk_sep_f32_22(
    device const float* pose_in [[buffer(0)]],
    constant GennyFkMeta& meta [[buffer(1)]],
    device float4* out4 [[buffer(2)]],
    constant uint& agent_count [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float4 sg_buf[4][32 * 3];
    uint a = tgid * 4u + sg_id;
    if (a >= agent_count) return;

    device const float* p = pose_in + a * 132u;
    float3x3 L = mat3_id();
    if (lane < INSTINCT_JOINTS) {
        uint off = lane * 6u;
        L = ortho6d_to_mat3(
            float3(p[off + 0], p[off + 1], p[off + 2]),
            float3(p[off + 3], p[off + 4], p[off + 5])
        );
    }
    float3x3 W;
    float3 P;
    fk22_simd(L, lane, meta, W, P);
    float4 r0 = float4(0.0f), r1 = float4(0.0f), r2 = float4(0.0f);
    if (lane < INSTINCT_JOINTS) {
        float3 h = meta.rest_head22[lane].xyz;
        affine_rows(W, P - W * h, r0, r1, r2);
    }
    store_22_coalesced(a, lane, r0, r1, r2, sg_buf[sg_id], out4);
}

kernel void fk_sep_f32_32u(
    device const float* pose_in [[buffer(0)]],
    constant GennyFkMeta& meta [[buffer(1)]],
    device float4* out4 [[buffer(2)]],
    constant uint& agent_count [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float4 sg_buf[4][32 * 3];
    uint a = tgid * 4u + sg_id;
    if (a >= agent_count) return;

    device const float* p = pose_in + a * 132u;
    float3x3 L = mat3_id();
    if (lane < INSTINCT_JOINTS) {
        uint off = lane * 6u;
        L = ortho6d_to_mat3(
            float3(p[off + 0], p[off + 1], p[off + 2]),
            float3(p[off + 3], p[off + 4], p[off + 5])
        );
    }
    float3x3 W;
    float3 P;
    fk22_simd(L, lane, meta, W, P);
    float4 r0, r1, r2;
    expand_genny32_simd(W, lane, meta, r0, r1, r2);
    store_32u_coalesced(a, lane, r0, r1, r2, sg_buf[sg_id], out4);
}

kernel void fk_sep_f32_222(
    device const float* pose_in [[buffer(0)]],
    constant GennyFkMeta& meta [[buffer(1)]],
    device float4* out4 [[buffer(2)]],
    constant uint& agent_count [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float4 sg_buf[4][32 * 3];
    uint a = tgid * 4u + sg_id;
    if (a >= agent_count) return;

    device const float* p = pose_in + a * 132u;
    float3x3 L = mat3_id();
    if (lane < INSTINCT_JOINTS) {
        uint off = lane * 6u;
        L = ortho6d_to_mat3(
            float3(p[off + 0], p[off + 1], p[off + 2]),
            float3(p[off + 3], p[off + 4], p[off + 5])
        );
    }
    float3x3 W;
    float3 P;
    fk22_simd(L, lane, meta, W, P);
    float4 r0, r1, r2;
    expand_genny32_simd(W, lane, meta, r0, r1, r2);
    store_222_coalesced(a, lane, r0, r1, r2, sg_buf[sg_id], meta, out4);
}

kernel void fk_comp_h_22(
    device const half* pose_in [[buffer(0)]],
    constant GennyFkMeta& meta [[buffer(1)]],
    device float4* out4 [[buffer(2)]],
    constant uint& agent_count [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float4 sg_buf[4][32 * 3];
    uint a = tgid * 4u + sg_id;
    if (a >= agent_count) return;

    device const half* p = pose_in + a * 144u;
    float3x3 L = mat3_id();
    if (lane < INSTINCT_JOINTS) {
        uint off = lane * 6u;
        L = ortho6d_to_mat3(
            float3(float(p[off + 0]), float(p[off + 1]), float(p[off + 2])),
            float3(float(p[off + 3]), float(p[off + 4]), float(p[off + 5]))
        );
    }
    float3x3 W;
    float3 P;
    fk22_simd(L, lane, meta, W, P);
    float4 r0 = float4(0.0f), r1 = float4(0.0f), r2 = float4(0.0f);
    if (lane < INSTINCT_JOINTS) {
        float3 h = meta.rest_head22[lane].xyz;
        affine_rows(W, P - W * h, r0, r1, r2);
    }
    store_22_coalesced(a, lane, r0, r1, r2, sg_buf[sg_id], out4);
}

kernel void fk_comp_h_32u(
    device const half* pose_in [[buffer(0)]],
    constant GennyFkMeta& meta [[buffer(1)]],
    device float4* out4 [[buffer(2)]],
    constant uint& agent_count [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float4 sg_buf[4][32 * 3];
    uint a = tgid * 4u + sg_id;
    if (a >= agent_count) return;

    device const half* p = pose_in + a * 144u;
    float3x3 L = mat3_id();
    if (lane < INSTINCT_JOINTS) {
        uint off = lane * 6u;
        L = ortho6d_to_mat3(
            float3(float(p[off + 0]), float(p[off + 1]), float(p[off + 2])),
            float3(float(p[off + 3]), float(p[off + 4]), float(p[off + 5]))
        );
    }
    float3x3 W;
    float3 P;
    fk22_simd(L, lane, meta, W, P);
    float4 r0, r1, r2;
    expand_genny32_simd(W, lane, meta, r0, r1, r2);
    store_32u_coalesced(a, lane, r0, r1, r2, sg_buf[sg_id], out4);
}

kernel void fk_comp_h_222(
    device const half* pose_in [[buffer(0)]],
    constant GennyFkMeta& meta [[buffer(1)]],
    device float4* out4 [[buffer(2)]],
    constant uint& agent_count [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float4 sg_buf[4][32 * 3];
    uint a = tgid * 4u + sg_id;
    if (a >= agent_count) return;

    device const half* p = pose_in + a * 144u;
    float3x3 L = mat3_id();
    if (lane < INSTINCT_JOINTS) {
        uint off = lane * 6u;
        L = ortho6d_to_mat3(
            float3(float(p[off + 0]), float(p[off + 1]), float(p[off + 2])),
            float3(float(p[off + 3]), float(p[off + 4]), float(p[off + 5]))
        );
    }
    float3x3 W;
    float3 P;
    fk22_simd(L, lane, meta, W, P);
    float4 r0, r1, r2;
    expand_genny32_simd(W, lane, meta, r0, r1, r2);
    store_222_coalesced(a, lane, r0, r1, r2, sg_buf[sg_id], meta, out4);
}

// ---------------------------------------------------------------------------
// Fused L2 Epilogue -> Ortho6D -> 22-bone FK -> {22, 32u, 222} Skin Palette
// Zero 132-float intermediate DRAM write or read!
// ---------------------------------------------------------------------------

template <int M, uint MODE>
static inline void m4_l2_epilogue_impl(
    device half* A_ptr,
    device half* W_ptr,
    device const half* B,
    constant GennyFkMeta& meta,
    device float4* out4,
    constant MlpParams& p,
    uint2 tgid,
    uint sg_id,
    uint lane,
    threadgroup half* pose_tg,
    threadgroup float4* sg_buf)
{
    constexpr int NT = 72;
    uint m_base = tgid.y * M;

    auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        A_ptr, dextents<int32_t, 2>((int32_t)p.H, (int32_t)p.N_pad));
    auto W = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        W_ptr, dextents<int32_t, 2>(144, (int32_t)p.H));
    auto tA = A.slice<dynamic_extent, M>(0, m_base);
    constexpr auto desc = matmul2d_descriptor(
        M, NT, static_cast<int>(dynamic_extent), false, false, true);
    matmul2d<desc, execution_simdgroups<4>> op;

    // Two NT=72 tiles cover all 132 outputs (cols 0..71 = joints 0..11; 72..131 = joints 12..21).
    for (int tile = 0; tile < 2; ++tile) {
        int n_base = tile * NT;
        auto tW = W.slice<NT, dynamic_extent>(n_base, 0);
        auto c = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW), half>();
        op.run(tA, tW, c);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c.get_capacity(); ++i) {
            if (c.is_valid_element(i)) {
                auto idx = c.get_multidimensional_index(i);
                uint col = (uint)(n_base + idx[0]);
                if (col < 132u) {
                    pose_tg[idx[1] * 132u + col] = c[i] + B[col];
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint la = sg_id; la < (uint)M; la += 4u) {
        uint a = m_base + la;
        if (a >= p.agent_count) continue;

        threadgroup const half* pv = pose_tg + la * 132u;
        float3x3 L = mat3_id();
        if (lane < INSTINCT_JOINTS) {
            uint off = lane * 6u;
            L = ortho6d_to_mat3(
                float3(float(pv[off + 0]), float(pv[off + 1]), float(pv[off + 2])),
                float3(float(pv[off + 3]), float(pv[off + 4]), float(pv[off + 5]))
            );
        }
        float3x3 W22;
        float3 P22;
        fk22_simd(L, lane, meta, W22, P22);

        if (MODE == 0u) {
            float4 r0 = float4(0.0f), r1 = float4(0.0f), r2 = float4(0.0f);
            if (lane < INSTINCT_JOINTS) {
                float3 h = meta.rest_head22[lane].xyz;
                affine_rows(W22, P22 - W22 * h, r0, r1, r2);
            }
            store_22_coalesced(a, lane, r0, r1, r2, sg_buf + sg_id * 96u, out4);
        } else if (MODE == 1u) {
            float4 r0, r1, r2;
            expand_genny32_simd(W22, lane, meta, r0, r1, r2);
            store_32u_coalesced(a, lane, r0, r1, r2, sg_buf + sg_id * 96u, out4);
        } else {
            float4 r0, r1, r2;
            expand_genny32_simd(W22, lane, meta, r0, r1, r2);
            store_222_coalesced(a, lane, r0, r1, r2, sg_buf + sg_id * 96u, meta, out4);
        }
    }
}

// M=64 epilogue variants (pose_tg = 16.5 KiB + sg_buf = 6.0 KiB = 22.5 KiB <= 32 KiB)
kernel void m4_l2_epi_m64_22(
    device half* A_ptr [[buffer(0)]],
    device half* W_ptr [[buffer(1)]],
    device const half* B [[buffer(2)]],
    constant GennyFkMeta& meta [[buffer(3)]],
    device float4* out4 [[buffer(4)]],
    constant MlpParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half pose_tg[64 * 132];
    threadgroup float4 sg_buf[4 * 96];
    m4_l2_epilogue_impl<64, 0u>(A_ptr, W_ptr, B, meta, out4, p, tgid, sg_id, lane, pose_tg, sg_buf);
}

kernel void m4_l2_epi_m64_32u(
    device half* A_ptr [[buffer(0)]],
    device half* W_ptr [[buffer(1)]],
    device const half* B [[buffer(2)]],
    constant GennyFkMeta& meta [[buffer(3)]],
    device float4* out4 [[buffer(4)]],
    constant MlpParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half pose_tg[64 * 132];
    threadgroup float4 sg_buf[4 * 96];
    m4_l2_epilogue_impl<64, 1u>(A_ptr, W_ptr, B, meta, out4, p, tgid, sg_id, lane, pose_tg, sg_buf);
}

kernel void m4_l2_epi_m64_222(
    device half* A_ptr [[buffer(0)]],
    device half* W_ptr [[buffer(1)]],
    device const half* B [[buffer(2)]],
    constant GennyFkMeta& meta [[buffer(3)]],
    device float4* out4 [[buffer(4)]],
    constant MlpParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half pose_tg[64 * 132];
    threadgroup float4 sg_buf[4 * 96];
    m4_l2_epilogue_impl<64, 2u>(A_ptr, W_ptr, B, meta, out4, p, tgid, sg_id, lane, pose_tg, sg_buf);
}

// M=32 epilogue variants (pose_tg = 8.25 KiB + sg_buf = 6.0 KiB = 14.25 KiB <= 32 KiB)
kernel void m4_l2_epi_m32_22(
    device half* A_ptr [[buffer(0)]],
    device half* W_ptr [[buffer(1)]],
    device const half* B [[buffer(2)]],
    constant GennyFkMeta& meta [[buffer(3)]],
    device float4* out4 [[buffer(4)]],
    constant MlpParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half pose_tg[32 * 132];
    threadgroup float4 sg_buf[4 * 96];
    m4_l2_epilogue_impl<32, 0u>(A_ptr, W_ptr, B, meta, out4, p, tgid, sg_id, lane, pose_tg, sg_buf);
}

kernel void m4_l2_epi_m32_32u(
    device half* A_ptr [[buffer(0)]],
    device half* W_ptr [[buffer(1)]],
    device const half* B [[buffer(2)]],
    constant GennyFkMeta& meta [[buffer(3)]],
    device float4* out4 [[buffer(4)]],
    constant MlpParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half pose_tg[32 * 132];
    threadgroup float4 sg_buf[4 * 96];
    m4_l2_epilogue_impl<32, 1u>(A_ptr, W_ptr, B, meta, out4, p, tgid, sg_id, lane, pose_tg, sg_buf);
}

kernel void m4_l2_epi_m32_222(
    device half* A_ptr [[buffer(0)]],
    device half* W_ptr [[buffer(1)]],
    device const half* B [[buffer(2)]],
    constant GennyFkMeta& meta [[buffer(3)]],
    device float4* out4 [[buffer(4)]],
    constant MlpParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half pose_tg[32 * 132];
    threadgroup float4 sg_buf[4 * 96];
    m4_l2_epilogue_impl<32, 2u>(A_ptr, W_ptr, B, meta, out4, p, tgid, sg_id, lane, pose_tg, sg_buf);
}

// ---------------------------------------------------------------------------
// FP32-Accumulator Metal 4 MLP + Fused Epilogue Variants (half I/O, float acc)
// Targets end-to-end affine max_abs_err <= 1e-2 vs CPU f32 reference.
// ---------------------------------------------------------------------------

kernel void m4_l0_f(
    device const float* raw_in [[buffer(0)]],
    device const float* norm_ms [[buffer(1)]],
    device half* W_ptr [[buffer(2)]],
    device const half* B [[buffer(3)]],
    device half* out_ptr [[buffer(4)]],
    constant MlpParams& p [[buffer(5)]],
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
    constexpr auto desc = matmul2d_descriptor(M, NT, K0, false, false, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c = op.get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
    op.run(tX, tW, c);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c.get_capacity(); ++i) {
        if (c.is_valid_element(i)) {
            auto idx = c.get_multidimensional_index(i);
            float xf = c[i] + float(B[n_base + idx[0]]);
            float y = xf / (1.0f + fast::exp(-clamp(xf, -80.0f, 80.0f)));
            out_ptr[(m_base + idx[1]) * p.H + (n_base + idx[0])] = half(y);
        }
    }
}

kernel void m4_l1_f(
    device half* A_ptr [[buffer(0)]],
    device half* W_ptr [[buffer(1)]],
    device const half* B [[buffer(2)]],
    device half* out_ptr [[buffer(3)]],
    constant MlpParams& p [[buffer(4)]],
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
        M, NT, static_cast<int>(dynamic_extent), false, false, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c = op.get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
    op.run(tA, tW, c);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c.get_capacity(); ++i) {
        if (c.is_valid_element(i)) {
            auto idx = c.get_multidimensional_index(i);
            float xf = c[i] + float(B[n_base + idx[0]]);
            float y = xf / (1.0f + fast::exp(-clamp(xf, -80.0f, 80.0f)));
            out_ptr[(m_base + idx[1]) * p.H + (n_base + idx[0])] = half(y);
        }
    }
}

static inline bool is_finite_bits(float x) {
    return (as_type<uint>(x) & 0x7F800000u) != 0x7F800000u;
}

static inline bool is_nan_bits(float x) {
    uint u = as_type<uint>(x);
    return (u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u;
}

static inline float stable_sigmoid(float x) {
    if (!is_finite_bits(x)) {
        if (is_nan_bits(x)) {
            return 0.5f;
        }
        return ((as_type<uint>(x) & 0x80000000u) == 0u) ? 1.0f : 0.0f;
    }
    if (x >= 0.0f) {
        float e = exp(-min(x, 80.0f));
        return 1.0f / (1.0f + e);
    }
    float e = exp(max(x, -80.0f));
    return e / (1.0f + e);
}

static inline float4 normalize_phase_contact(float4 raw) {
    float sin_p = 0.0f;
    float cos_p = 1.0f;
    if (is_finite_bits(raw.x) && is_finite_bits(raw.y)) {
        float m = max(fabs(raw.x), fabs(raw.y));
        if (m > 1e-6f) {
            // Exact power-of-2 exponent scaling (no division, immune to -ffast-math 1/FLT_MAX flush).
            int exp_m = int((as_type<uint>(m) >> 23) & 0xFFu) - 127;
            int shift = clamp(-exp_m, -126, 126);
            float sc = as_type<float>(uint(127 + shift) << 23);
            float sx = raw.x * sc;
            float sy = raw.y * sc;
            float inv = rsqrt(sx * sx + sy * sy);
            sin_p = sx * inv;
            cos_p = sy * inv;
        }
    }
    return float4(sin_p, cos_p, stable_sigmoid(raw.z), stable_sigmoid(raw.w));
}

static inline float4 eval_film_latent(
    device const float* styles,
    uint agent_idx,
    constant FilmLayerParams& film)
{
    uint base = (film.per_agent != 0u) ? (agent_idx * 12u) : 0u;
    float4 s0 = float4(styles[base + 0u], styles[base + 1u], styles[base + 2u], styles[base + 3u]);
    float4 s1 = float4(styles[base + 4u], styles[base + 5u], styles[base + 6u], styles[base + 7u]);
    float4 s2 = float4(styles[base + 8u], styles[base + 9u], styles[base + 10u], styles[base + 11u]);
    return float4(
        dot(film.proj[0], s0) + dot(film.proj[1], s1) + dot(film.proj[2], s2),
        dot(film.proj[3], s0) + dot(film.proj[4], s1) + dot(film.proj[5], s2),
        dot(film.proj[6], s0) + dot(film.proj[7], s1) + dot(film.proj[8], s2),
        dot(film.proj[9], s0) + dot(film.proj[10], s1) + dot(film.proj[11], s2)
    );
}

template <uint MODE, typename PoseT>
static inline void run_fk_and_store_from_pose(
    uint a,
    uint sg_id,
    uint lane,
    threadgroup const PoseT* pv,
    constant GennyFkMeta& meta,
    device float4* out4,
    threadgroup float4* sg_buf)
{
    float3x3 L = mat3_id();
    if (lane < INSTINCT_JOINTS) {
        uint off = lane * 6u;
        L = ortho6d_to_mat3(
            float3(float(pv[off + 0]), float(pv[off + 1]), float(pv[off + 2])),
            float3(float(pv[off + 3]), float(pv[off + 4]), float(pv[off + 5]))
        );
    }
    float3x3 W22;
    float3 P22;
    fk22_simd(L, lane, meta, W22, P22);

    if (MODE == 0u) {
        float4 r0 = float4(0.0f), r1 = float4(0.0f), r2 = float4(0.0f);
        if (lane < INSTINCT_JOINTS) {
            float3 h = meta.rest_head22[lane].xyz;
            affine_rows(W22, P22 - W22 * h, r0, r1, r2);
        }
        store_22_coalesced(a, lane, r0, r1, r2, sg_buf + sg_id * 96u, out4);
    } else if (MODE == 1u) {
        float4 r0, r1, r2;
        expand_genny32_simd(W22, lane, meta, r0, r1, r2);
        store_32u_coalesced(a, lane, r0, r1, r2, sg_buf + sg_id * 96u, out4);
    } else {
        float4 r0, r1, r2;
        expand_genny32_simd(W22, lane, meta, r0, r1, r2);
        store_222_coalesced(a, lane, r0, r1, r2, sg_buf + sg_id * 96u, meta, out4);
    }
}

template <int M, uint MODE, typename PoseT>
static inline void m4_l2_epilogue_facc_impl(
    device half* A_ptr,
    device half* W_ptr,
    device const half* B,
    constant GennyFkMeta& meta,
    device float4* out4,
    constant MlpParams& p,
    uint2 tgid,
    uint sg_id,
    uint lane,
    threadgroup PoseT* pose_tg,
    threadgroup float4* sg_buf)
{
    constexpr int NT = 72;
    uint m_base = tgid.y * M;

    auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        A_ptr, dextents<int32_t, 2>((int32_t)p.H, (int32_t)p.N_pad));
    auto W = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        W_ptr, dextents<int32_t, 2>(144, (int32_t)p.H));
    auto tA = A.slice<dynamic_extent, M>(0, m_base);
    constexpr auto desc = matmul2d_descriptor(
        M, NT, static_cast<int>(dynamic_extent), false, false, false);
    matmul2d<desc, execution_simdgroups<4>> op;

    for (int tile = 0; tile < 2; ++tile) {
        int n_base = tile * NT;
        auto tW = W.slice<NT, dynamic_extent>(n_base, 0);
        auto c = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
        op.run(tA, tW, c);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c.get_capacity(); ++i) {
            if (c.is_valid_element(i)) {
                auto idx = c.get_multidimensional_index(i);
                uint col = (uint)(n_base + idx[0]);
                if (col < 132u) {
                    pose_tg[idx[1] * 132u + col] = PoseT(c[i] + float(B[col]));
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint la = sg_id; la < (uint)M; la += 4u) {
        uint a = m_base + la;
        if (a >= p.agent_count) continue;
        run_fk_and_store_from_pose<MODE, PoseT>(
            a, sg_id, lane, pose_tg + la * 132u, meta, out4, sg_buf);
    }
}

template <int M, uint MODE>
static inline void m4_l2_epilogue_facc_fp04_impl(
    device half* A_ptr,
    device half* W_ptr,
    device const half* B,
    constant GennyFkMeta& meta,
    device float4* out4,
    device float4* out_aux,
    constant MlpParams& p,
    uint2 tgid,
    uint sg_id,
    uint lane,
    threadgroup float* pose_tg,
    threadgroup float* aux_tg,
    threadgroup float4* sg_buf)
{
    if (p.agent_count == 0u) return;
    constexpr int NT = 72;
    uint m_base = tgid.y * M;

    auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        A_ptr, dextents<int32_t, 2>((int32_t)p.H, (int32_t)p.N_pad));
    auto W = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        W_ptr, dextents<int32_t, 2>(144, (int32_t)p.H));
    auto tA = A.slice<dynamic_extent, M>(0, m_base);
    constexpr auto desc = matmul2d_descriptor(
        M, NT, static_cast<int>(dynamic_extent), false, false, false);
    matmul2d<desc, execution_simdgroups<4>> op;

    // Two NT=72 tiles cover all 144 padded outputs: [0..132) pose + [132..136) PhaseContactAux.
    for (int tile = 0; tile < 2; ++tile) {
        int n_base = tile * NT;
        auto tW = W.slice<NT, dynamic_extent>(n_base, 0);
        auto c = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
        op.run(tA, tW, c);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c.get_capacity(); ++i) {
            if (c.is_valid_element(i)) {
                auto idx = c.get_multidimensional_index(i);
                uint col = (uint)(n_base + idx[0]);
                if (col < 132u) {
                    pose_tg[idx[1] * 132u + col] = c[i] + float(B[col]);
                } else if (col < 136u) {
                    aux_tg[idx[1] * 4u + (col - 132u)] = c[i] + float(B[col]);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint la = sg_id; la < (uint)M; la += 4u) {
        uint a = m_base + la;
        if (a >= p.agent_count) continue;
        if (lane == 0u) {
            float4 raw_aux = float4(
                aux_tg[la * 4u + 0u],
                aux_tg[la * 4u + 1u],
                aux_tg[la * 4u + 2u],
                aux_tg[la * 4u + 3u]
            );
            out_aux[a] = normalize_phase_contact(raw_aux);
        }
        run_fk_and_store_from_pose<MODE, float>(
            a, sg_id, lane, pose_tg + la * 132u, meta, out4, sg_buf);
    }
}

kernel void m4_l2_epi_f_m64_22(
    device half* A_ptr [[buffer(0)]],
    device half* W_ptr [[buffer(1)]],
    device const half* B [[buffer(2)]],
    constant GennyFkMeta& meta [[buffer(3)]],
    device float4* out4 [[buffer(4)]],
    constant MlpParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half pose_tg[64 * 132];
    threadgroup float4 sg_buf[4 * 96];
    m4_l2_epilogue_facc_impl<64, 0u, half>(A_ptr, W_ptr, B, meta, out4, p, tgid, sg_id, lane, pose_tg, sg_buf);
}

kernel void m4_l2_epi_f_m64_32u(
    device half* A_ptr [[buffer(0)]],
    device half* W_ptr [[buffer(1)]],
    device const half* B [[buffer(2)]],
    constant GennyFkMeta& meta [[buffer(3)]],
    device float4* out4 [[buffer(4)]],
    constant MlpParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half pose_tg[64 * 132];
    threadgroup float4 sg_buf[4 * 96];
    m4_l2_epilogue_facc_impl<64, 1u, half>(A_ptr, W_ptr, B, meta, out4, p, tgid, sg_id, lane, pose_tg, sg_buf);
}

kernel void m4_l2_epi_f_m64_222(
    device half* A_ptr [[buffer(0)]],
    device half* W_ptr [[buffer(1)]],
    device const half* B [[buffer(2)]],
    constant GennyFkMeta& meta [[buffer(3)]],
    device float4* out4 [[buffer(4)]],
    constant MlpParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half pose_tg[64 * 132];
    threadgroup float4 sg_buf[4 * 96];
    m4_l2_epilogue_facc_impl<64, 2u, half>(A_ptr, W_ptr, B, meta, out4, p, tgid, sg_id, lane, pose_tg, sg_buf);
}

kernel void m4_l2_epi_f_m32_22(
    device half* A_ptr [[buffer(0)]],
    device half* W_ptr [[buffer(1)]],
    device const half* B [[buffer(2)]],
    constant GennyFkMeta& meta [[buffer(3)]],
    device float4* out4 [[buffer(4)]],
    constant MlpParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    // M=32 keeps full float pose_tg (16.5 KiB) + sg_buf (6.0 KiB) = 22.5 KiB <= 32 KiB.
    threadgroup float pose_tg[32 * 132];
    threadgroup float4 sg_buf[4 * 96];
    m4_l2_epilogue_facc_impl<32, 0u, float>(A_ptr, W_ptr, B, meta, out4, p, tgid, sg_id, lane, pose_tg, sg_buf);
}

kernel void m4_l2_epi_f_m32_32u(
    device half* A_ptr [[buffer(0)]],
    device half* W_ptr [[buffer(1)]],
    device const half* B [[buffer(2)]],
    constant GennyFkMeta& meta [[buffer(3)]],
    device float4* out4 [[buffer(4)]],
    constant MlpParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float pose_tg[32 * 132];
    threadgroup float4 sg_buf[4 * 96];
    m4_l2_epilogue_facc_impl<32, 1u, float>(A_ptr, W_ptr, B, meta, out4, p, tgid, sg_id, lane, pose_tg, sg_buf);
}

kernel void m4_l2_epi_f_m32_222(
    device half* A_ptr [[buffer(0)]],
    device half* W_ptr [[buffer(1)]],
    device const half* B [[buffer(2)]],
    constant GennyFkMeta& meta [[buffer(3)]],
    device float4* out4 [[buffer(4)]],
    constant MlpParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float pose_tg[32 * 132];
    threadgroup float4 sg_buf[4 * 96];
    m4_l2_epilogue_facc_impl<32, 2u, float>(A_ptr, W_ptr, B, meta, out4, p, tgid, sg_id, lane, pose_tg, sg_buf);
}

kernel void m4_l2_f_n48(
    device half* A_ptr [[buffer(0)]],
    device half* W_ptr [[buffer(1)]],
    device const half* B [[buffer(2)]],
    device half* out_ptr [[buffer(3)]],
    constant MlpParams& p [[buffer(4)]],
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
        M, NT, static_cast<int>(dynamic_extent), false, false, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c = op.get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
    op.run(tA, tW, c);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c.get_capacity(); ++i) {
        if (c.is_valid_element(i)) {
            auto idx = c.get_multidimensional_index(i);
            out_ptr[(m_base + idx[1]) * 144u + (n_base + idx[0])] = half(c[i] + float(B[n_base + idx[0]]));
        }
    }
}

kernel void m4_l2_f_fout(
    device half* A_ptr [[buffer(0)]],
    device half* W_ptr [[buffer(1)]],
    device const half* B [[buffer(2)]],
    device float* out_ptr [[buffer(3)]],
    constant MlpParams& p [[buffer(4)]],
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
        M, NT, static_cast<int>(dynamic_extent), false, false, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c = op.get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
    op.run(tA, tW, c);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c.get_capacity(); ++i) {
        if (c.is_valid_element(i)) {
            auto idx = c.get_multidimensional_index(i);
            uint a = m_base + idx[1];
            uint col = n_base + idx[0];
            if (a < p.agent_count && col < 132u) {
                out_ptr[a * 132u + col] = c[i] + float(B[col]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// FPINST04 (136-dim padded to 144) Single-Pass Mega-Kernels
// Outputs BOTH GpuBoneAffine3x4[22|32|222] AND normalized PhaseContactAux[4]
// with zero extra matmul tiles, zero extra barriers, and IntRW = 0.
// ---------------------------------------------------------------------------

kernel void m4_l2_epi_f_m32_22_fp04(
    device half* A_ptr [[buffer(0)]],
    device half* W_ptr [[buffer(1)]],
    device const half* B [[buffer(2)]],
    constant GennyFkMeta& meta [[buffer(3)]],
    device float4* out4 [[buffer(4)]],
    device float4* out_aux [[buffer(5)]],
    constant MlpParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float pose_tg[32 * 132];
    threadgroup float aux_tg[32 * 4];
    threadgroup float4 sg_buf[4 * 96];
    m4_l2_epilogue_facc_fp04_impl<32, 0u>(
        A_ptr, W_ptr, B, meta, out4, out_aux, p, tgid, sg_id, lane, pose_tg, aux_tg, sg_buf);
}

kernel void m4_l2_epi_f_m32_32u_fp04(
    device half* A_ptr [[buffer(0)]],
    device half* W_ptr [[buffer(1)]],
    device const half* B [[buffer(2)]],
    constant GennyFkMeta& meta [[buffer(3)]],
    device float4* out4 [[buffer(4)]],
    device float4* out_aux [[buffer(5)]],
    constant MlpParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    // 16.5 KiB (pose_tg) + 0.5 KiB (aux_tg) + 6.0 KiB (sg_buf) = 23.0 KiB <= 32 KiB.
    threadgroup float pose_tg[32 * 132];
    threadgroup float aux_tg[32 * 4];
    threadgroup float4 sg_buf[4 * 96];
    m4_l2_epilogue_facc_fp04_impl<32, 1u>(
        A_ptr, W_ptr, B, meta, out4, out_aux, p, tgid, sg_id, lane, pose_tg, aux_tg, sg_buf);
}

kernel void m4_l2_epi_f_m32_222_fp04(
    device half* A_ptr [[buffer(0)]],
    device half* W_ptr [[buffer(1)]],
    device const half* B [[buffer(2)]],
    constant GennyFkMeta& meta [[buffer(3)]],
    device float4* out4 [[buffer(4)]],
    device float4* out_aux [[buffer(5)]],
    constant MlpParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float pose_tg[32 * 132];
    threadgroup float aux_tg[32 * 4];
    threadgroup float4 sg_buf[4 * 96];
    m4_l2_epilogue_facc_fp04_impl<32, 2u>(
        A_ptr, W_ptr, B, meta, out4, out_aux, p, tgid, sg_id, lane, pose_tg, aux_tg, sg_buf);
}

// ---------------------------------------------------------------------------
// Optional Rank-4 FiLM StyleVector (12-D) Hidden Layer Kernels (FP32-acc)
// Zero extra compute passes; caller uses m4_l0_f/m4_l1_f when disabled.
// ---------------------------------------------------------------------------

kernel void m4_l0_f_film(
    device const float* raw_in [[buffer(0)]],
    device const float* norm_ms [[buffer(1)]],
    device half* W_ptr [[buffer(2)]],
    device const half* B [[buffer(3)]],
    device half* out_ptr [[buffer(4)]],
    constant MlpParams& p [[buffer(5)]],
    device const float* styles [[buffer(6)]],
    device const float* gamma_basis [[buffer(7)]],
    device const float* beta_basis [[buffer(8)]],
    constant FilmLayerParams& film [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (p.agent_count == 0u) return;
    constexpr int M = 64;
    constexpr int NT = 128;
    constexpr int K0 = 32;
    uint m_base = tgid.y * M;
    uint n_base = tgid.x * NT;

    threadgroup half x_tg[M * K0];
    threadgroup float4 z_tg[M];
    for (uint i = tid; i < M * K0; i += 128) {
        uint r = i >> 5;
        uint c = i & 31;
        uint a = m_base + r;
        x_tg[i] = (a < p.agent_count && c < 18)
            ? half((raw_in[a * 18 + c] - norm_ms[c]) * norm_ms[18 + c])
            : 0.0h;
    }
    if (tid < (uint)M) {
        uint a = min(m_base + tid, p.agent_count - 1u);
        z_tg[tid] = eval_film_latent(styles, a, film);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tX = tensor<threadgroup half, extents<int32_t, K0, M>, tensor_inline>(
        x_tg, extents<int32_t, K0, M>());
    auto W = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        W_ptr, dextents<int32_t, 2>((int32_t)p.H, K0));
    auto tW = W.slice<NT, K0>(n_base, 0);
    constexpr auto desc = matmul2d_descriptor(M, NT, K0, false, false, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c = op.get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
    op.run(tX, tW, c);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c.get_capacity(); ++i) {
        if (c.is_valid_element(i)) {
            auto idx = c.get_multidimensional_index(i);
            uint row = m_base + idx[1];
            uint col = n_base + idx[0];
            if (row < p.N_pad && col < p.H) {
                float4 z = z_tg[idx[1]];
                float g = 1.0f + z.x * gamma_basis[col]
                               + z.y * gamma_basis[p.H + col]
                               + z.z * gamma_basis[2u * p.H + col]
                               + z.w * gamma_basis[3u * p.H + col];
                float bt =       z.x * beta_basis[col]
                               + z.y * beta_basis[p.H + col]
                               + z.z * beta_basis[2u * p.H + col]
                               + z.w * beta_basis[3u * p.H + col];
                float xf = (c[i] + float(B[col])) * g + bt;
                float y = xf / (1.0f + fast::exp(-clamp(xf, -80.0f, 80.0f)));
                out_ptr[row * p.H + col] = half(y);
            }
        }
    }
}

kernel void m4_l1_f_film(
    device half* A_ptr [[buffer(0)]],
    device half* W_ptr [[buffer(1)]],
    device const half* B [[buffer(2)]],
    device half* out_ptr [[buffer(3)]],
    constant MlpParams& p [[buffer(4)]],
    device const float* styles [[buffer(5)]],
    device const float* gamma_basis [[buffer(6)]],
    device const float* beta_basis [[buffer(7)]],
    constant FilmLayerParams& film [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (p.agent_count == 0u) return;
    constexpr int M = 64;
    constexpr int NT = 128;
    uint m_base = tgid.y * M;
    uint n_base = tgid.x * NT;

    threadgroup float4 z_tg[M];
    if (tid < (uint)M) {
        uint a = min(m_base + tid, p.agent_count - 1u);
        z_tg[tid] = eval_film_latent(styles, a, film);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        A_ptr, dextents<int32_t, 2>((int32_t)p.H, (int32_t)p.N_pad));
    auto W = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        W_ptr, dextents<int32_t, 2>((int32_t)p.H, (int32_t)p.H));
    auto tA = A.slice<dynamic_extent, M>(0, m_base);
    auto tW = W.slice<NT, dynamic_extent>(n_base, 0);
    constexpr auto desc = matmul2d_descriptor(
        M, NT, static_cast<int>(dynamic_extent), false, false, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c = op.get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
    op.run(tA, tW, c);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c.get_capacity(); ++i) {
        if (c.is_valid_element(i)) {
            auto idx = c.get_multidimensional_index(i);
            uint row = m_base + idx[1];
            uint col = n_base + idx[0];
            if (row < p.N_pad && col < p.H) {
                float4 z = z_tg[idx[1]];
                float g = 1.0f + z.x * gamma_basis[col]
                               + z.y * gamma_basis[p.H + col]
                               + z.z * gamma_basis[2u * p.H + col]
                               + z.w * gamma_basis[3u * p.H + col];
                float bt =       z.x * beta_basis[col]
                               + z.y * beta_basis[p.H + col]
                               + z.z * beta_basis[2u * p.H + col]
                               + z.w * beta_basis[3u * p.H + col];
                float xf = (c[i] + float(B[col])) * g + bt;
                float y = xf / (1.0f + fast::exp(-clamp(xf, -80.0f, 80.0f)));
                out_ptr[row * p.H + col] = half(y);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kintsugi Gold: Branch-Free Threadgroup-Cached Broadcast FiLM Kernels
// Caches broadcast gamma/beta (128 floats each = 1.0 KiB, NO z_tg, NO branch)
// once per column instead of recomputing z 64x and reading global basis 8x
// per output element. `m4_l0_f_film`/`m4_l1_f_film` stay untouched for
// per-agent FiLM (zero regression on per-agent mode).
// ---------------------------------------------------------------------------

static inline void load_broadcast_film_tg(
    device const float* styles,
    device const float* gamma_basis,
    device const float* beta_basis,
    constant FilmLayerParams& film,
    uint h,
    uint n_base,
    uint tid,
    uint lane,
    threadgroup float* g_tg,
    threadgroup float* bt_tg)
{
    float4 z_bc = float4(0.0f);
    if (lane == 0u) {
        z_bc = eval_film_latent(styles, 0u, film);
    }
    z_bc = float4(
        simd_shuffle(z_bc.x, 0),
        simd_shuffle(z_bc.y, 0),
        simd_shuffle(z_bc.z, 0),
        simd_shuffle(z_bc.w, 0)
    );
    uint col = n_base + tid;
    if (tid < 128u && col < h) {
        g_tg[tid] = 1.0f + z_bc.x * gamma_basis[col]
                         + z_bc.y * gamma_basis[h + col]
                         + z_bc.z * gamma_basis[2u * h + col]
                         + z_bc.w * gamma_basis[3u * h + col];
        bt_tg[tid] =       z_bc.x * beta_basis[col]
                         + z_bc.y * beta_basis[h + col]
                         + z_bc.z * beta_basis[2u * h + col]
                         + z_bc.w * beta_basis[3u * h + col];
    }
}

kernel void m4_l0_f_film_bc(
    device const float* raw_in [[buffer(0)]],
    device const float* norm_ms [[buffer(1)]],
    device half* W_ptr [[buffer(2)]],
    device const half* B [[buffer(3)]],
    device half* out_ptr [[buffer(4)]],
    constant MlpParams& p [[buffer(5)]],
    device const float* styles [[buffer(6)]],
    device const float* gamma_basis [[buffer(7)]],
    device const float* beta_basis [[buffer(8)]],
    constant FilmLayerParams& film [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (p.agent_count == 0u) return;
    constexpr int M = 64;
    constexpr int NT = 128;
    constexpr int K0 = 32;
    uint m_base = tgid.y * M;
    uint n_base = tgid.x * NT;

    threadgroup half x_tg[M * K0];
    threadgroup float g_tg[NT];
    threadgroup float bt_tg[NT];
    for (uint i = tid; i < M * K0; i += 128) {
        uint r = i >> 5;
        uint c = i & 31;
        uint a = m_base + r;
        x_tg[i] = (a < p.agent_count && c < 18)
            ? half((raw_in[a * 18 + c] - norm_ms[c]) * norm_ms[18 + c])
            : 0.0h;
    }
    load_broadcast_film_tg(styles, gamma_basis, beta_basis, film, p.H, n_base, tid, lane, g_tg, bt_tg);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tX = tensor<threadgroup half, extents<int32_t, K0, M>, tensor_inline>(
        x_tg, extents<int32_t, K0, M>());
    auto W = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        W_ptr, dextents<int32_t, 2>((int32_t)p.H, K0));
    auto tW = W.slice<NT, K0>(n_base, 0);
    constexpr auto desc = matmul2d_descriptor(M, NT, K0, false, false, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c = op.get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
    op.run(tX, tW, c);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c.get_capacity(); ++i) {
        if (c.is_valid_element(i)) {
            auto idx = c.get_multidimensional_index(i);
            uint row = m_base + idx[1];
            uint col = n_base + idx[0];
            if (row < p.N_pad && col < p.H) {
                float xf = (c[i] + float(B[col])) * g_tg[idx[0]] + bt_tg[idx[0]];
                float y = xf / (1.0f + fast::exp(-clamp(xf, -80.0f, 80.0f)));
                out_ptr[row * p.H + col] = half(y);
            }
        }
    }
}

kernel void m4_l1_f_film_bc(
    device half* A_ptr [[buffer(0)]],
    device half* W_ptr [[buffer(1)]],
    device const half* B [[buffer(2)]],
    device half* out_ptr [[buffer(3)]],
    constant MlpParams& p [[buffer(4)]],
    device const float* styles [[buffer(5)]],
    device const float* gamma_basis [[buffer(6)]],
    device const float* beta_basis [[buffer(7)]],
    constant FilmLayerParams& film [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (p.agent_count == 0u) return;
    constexpr int M = 64;
    constexpr int NT = 128;
    uint m_base = tgid.y * M;
    uint n_base = tgid.x * NT;

    threadgroup float g_tg[NT];
    threadgroup float bt_tg[NT];
    load_broadcast_film_tg(styles, gamma_basis, beta_basis, film, p.H, n_base, tid, lane, g_tg, bt_tg);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        A_ptr, dextents<int32_t, 2>((int32_t)p.H, (int32_t)p.N_pad));
    auto W = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        W_ptr, dextents<int32_t, 2>((int32_t)p.H, (int32_t)p.H));
    auto tA = A.slice<dynamic_extent, M>(0, m_base);
    auto tW = W.slice<NT, dynamic_extent>(n_base, 0);
    constexpr auto desc = matmul2d_descriptor(
        M, NT, static_cast<int>(dynamic_extent), false, false, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c = op.get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
    op.run(tA, tW, c);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c.get_capacity(); ++i) {
        if (c.is_valid_element(i)) {
            auto idx = c.get_multidimensional_index(i);
            uint row = m_base + idx[1];
            uint col = n_base + idx[0];
            if (row < p.N_pad && col < p.H) {
                float xf = (c[i] + float(B[col])) * g_tg[idx[0]] + bt_tg[idx[0]];
                float y = xf / (1.0f + fast::exp(-clamp(xf, -80.0f, 80.0f)));
                out_ptr[row * p.H + col] = half(y);
            }
        }
    }
}

kernel void test_normalize_phase_contact(
    device const float4* raw_in [[buffer(0)]],
    device float4* out_norm [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < count) {
        out_norm[tid] = normalize_phase_contact(raw_in[tid]);
    }
}
