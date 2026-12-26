// SPDX-License-Identifier: MPL-2.0
//! `Looped-Organ K=3` Denoiser + `CFG-Spectral` (`M9_r001` + `tc19`)
//! (`foreplay-render::rays_house::soma_looped_cfg_denoise`, `MPL-2.0`, zero `unsafe`).
//!
//! Reuses **ONE** L2-resident `128 B` bilateral filter block ([`LoopedOrganWeights`])
//! `K ∈ [1, 3]` times inside `var<workgroup>` (`10×10` halo tile, `6,400 B` shared memory,
//! `0` extra G-buffer VRAM), followed by zero-train `CFG-Spectral` detail recovery:
//! `hdr = clamp((1.0 + lam) * guided_k - lam * raw_in, vec3(0.0), vec3(hdr_cap))`
//! with `lam` strictly clamped to `[0.0, 0.5]` (per `tc19`, values above `0.75` degrade).

#![forbid(unsafe_code)]

use std::mem::size_of;

use bytemuck::{Pod, Zeroable};

use crate::rays_house::RaysHouseSurface;
use crate::rays_house::soma_fwht_kivi::{pack_f16x2, unpack_f16x2};

/// Output tile edge length processed per `@workgroup_size(8, 8, 1)` workgroup.
pub const LOOPED_CFG_TILE_SIDE: usize = 8;
/// Tile edge length including the 1-pixel shared halo border (`8 + 2`).
pub const LOOPED_CFG_HALO_SIDE: usize = LOOPED_CFG_TILE_SIDE + 2;
/// Total pixels held in one workgroup halo tile (`10 × 10 = 100`).
pub const LOOPED_CFG_HALO_PIXELS: usize = LOOPED_CFG_HALO_SIDE * LOOPED_CFG_HALO_SIDE;
/// Total workgroup shared memory bytes (`4 × 100 × 16 B = 6,400 B`).
pub const LOOPED_CFG_WORKGROUP_SHARED_BYTES: usize =
    4 * LOOPED_CFG_HALO_PIXELS * size_of::<[f32; 4]>();
/// Minimum looped filter iterations (`K`).
pub const LOOPED_CFG_MIN_K: u32 = 1;
/// Maximum looped filter iterations (`K`).
pub const LOOPED_CFG_MAX_K: u32 = 3;
/// Maximum safe `CFG-Spectral` guidance weight `lambda` (clamped per `tc19`).
pub const LOOPED_CFG_MAX_LAMBDA: f32 = 0.5;
/// Default plane-to-point distance sigma for edge stopping.
pub const LOOPED_CFG_DEFAULT_PLANE_SIGMA: f32 = 0.08;
/// Default normal dot-product power for crease preservation.
pub const LOOPED_CFG_DEFAULT_NORMAL_POW: f32 = 32.0;
/// Maximum finite IEEE-754 `f16` value (`65504.0`).
pub const LOOPED_CFG_DEFAULT_HDR_CAP: f32 = 65_504.0;

const _: () = assert!(LOOPED_CFG_WORKGROUP_SHARED_BYTES == 6_400);

/// L2-resident `128 B` bilateral filter block reused identically across all `K ∈ [1, 3]` passes.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct LoopedOrganWeights {
    /// 8 bilateral neighbor taps packed as `[dx, dy, spatial_weight, reserved]`.
    pub taps: [[f32; 4]; 8],
}

const _: () = assert!(size_of::<LoopedOrganWeights>() == 128);

impl Default for LoopedOrganWeights {
    fn default() -> Self {
        Self::default_bilateral()
    }
}

impl LoopedOrganWeights {
    /// Canonical 8-neighbor edge-preserving bilateral kernel (4 axial + 4 diagonal taps).
    /// Center self-tap has implicit weight `1.0`.
    #[must_use]
    pub const fn default_bilateral() -> Self {
        const AXIAL: f32 = 0.75;
        const DIAG: f32 = 0.50;
        Self {
            taps: [
                [-1.0, 0.0, AXIAL, 0.0],
                [1.0, 0.0, AXIAL, 0.0],
                [0.0, -1.0, AXIAL, 0.0],
                [0.0, 1.0, AXIAL, 0.0],
                [-1.0, -1.0, DIAG, 0.0],
                [1.0, -1.0, DIAG, 0.0],
                [-1.0, 1.0, DIAG, 0.0],
                [1.0, 1.0, DIAG, 0.0],
            ],
        }
    }
}

/// Uniform parameters (`64 B`) for [`WGSL_LOOPED_CFG_DENOISE`] and [`denoise_looped_cfg_cpu`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct LoopedCfgUniforms {
    /// `[width, height, k_iters, reserved]`. `k_iters` is clamped to `[1, 3]`.
    pub dims: [u32; 4],
    /// `[lambda, plane_sigma, normal_pow, hdr_cap]`. `lambda` is clamped to `[0.0, 0.5]`.
    pub cfg: [f32; 4],
    /// Reserved 16-byte padding (`0.0`).
    pub pad0: [f32; 4],
    /// Reserved 16-byte padding (`0.0`).
    pub pad1: [f32; 4],
}

const _: () = assert!(size_of::<LoopedCfgUniforms>() == 64);

impl Default for LoopedCfgUniforms {
    fn default() -> Self {
        Self::new(
            0,
            0,
            LOOPED_CFG_MAX_K,
            0.25,
            LOOPED_CFG_DEFAULT_PLANE_SIGMA,
            LOOPED_CFG_DEFAULT_NORMAL_POW,
            LOOPED_CFG_DEFAULT_HDR_CAP,
        )
    }
}

impl LoopedCfgUniforms {
    /// Construct sanitized uniforms with `k_iters` clamped to `[1, 3]` and `lambda` to `[0.0, 0.5]`.
    #[must_use]
    pub fn new(
        width: u32,
        height: u32,
        k_iters: u32,
        lambda: f32,
        plane_sigma: f32,
        normal_pow: f32,
        hdr_cap: f32,
    ) -> Self {
        Self {
            dims: [width, height, k_iters, 0],
            cfg: [lambda, plane_sigma, normal_pow, hdr_cap],
            pad0: [0.0; 4],
            pad1: [0.0; 4],
        }
        .sanitized()
    }

    /// Return a copy with all parameters strictly clamped to finite, safe operating bounds.
    #[must_use]
    pub fn sanitized(self) -> Self {
        let k_iters = self.dims[2].clamp(LOOPED_CFG_MIN_K, LOOPED_CFG_MAX_K);
        let lambda = clean_finite(self.cfg[0]).clamp(0.0, LOOPED_CFG_MAX_LAMBDA);
        let plane_sigma = clean_finite(self.cfg[1]).max(1e-4);
        let normal_pow = clean_finite(self.cfg[2]).clamp(0.0, 128.0);
        let hdr_cap = clean_finite(self.cfg[3]).clamp(0.0, LOOPED_CFG_DEFAULT_HDR_CAP);
        Self {
            dims: [self.dims[0], self.dims[1], k_iters, 0],
            cfg: [lambda, plane_sigma, normal_pow, hdr_cap],
            pad0: [0.0; 4],
            pad1: [0.0; 4],
        }
    }
}

#[inline]
fn clean_finite(x: f32) -> f32 {
    if x.is_finite() { x } else { 0.0 }
}

#[inline]
fn clamp_f16_finite(x: f32) -> f32 {
    clean_finite(x).clamp(-LOOPED_CFG_DEFAULT_HDR_CAP, LOOPED_CFG_DEFAULT_HDR_CAP)
}

#[inline]
fn clamp_rgb_finite(rgb: [f32; 3], hdr_cap: f32) -> [f32; 3] {
    let cap = clean_finite(hdr_cap).clamp(0.0, LOOPED_CFG_DEFAULT_HDR_CAP);
    [
        clean_finite(rgb[0]).clamp(0.0, cap),
        clean_finite(rgb[1]).clamp(0.0, cap),
        clean_finite(rgb[2]).clamp(0.0, cap),
    ]
}

#[inline]
fn safe_normalize(v: [f32; 3]) -> [f32; 3] {
    let x = clean_finite(v[0]);
    let y = clean_finite(v[1]);
    let z = clean_finite(v[2]);
    let len2 = x * x + y * y + z * z;
    if len2 > 1e-12 && len2.is_finite() {
        let inv = len2.sqrt().recip();
        [x * inv, y * inv, z * inv]
    } else {
        [0.0, 0.0, 1.0]
    }
}

/// Pack an HDR `RGBA` pixel into two little-endian `f16x2` words matching WGSL `pack2x16float`,
/// clamping safely to `[-65504.0, 65504.0]` with zero NaN/Inf.
#[inline]
#[must_use]
pub fn pack_hdr_fp16x4(rgba: [f32; 4]) -> [u32; 2] {
    [
        pack_f16x2(clamp_f16_finite(rgba[0]), clamp_f16_finite(rgba[1])),
        pack_f16x2(clamp_f16_finite(rgba[2]), clamp_f16_finite(rgba[3])),
    ]
}

/// Unpack two little-endian `f16x2` words into an HDR `RGBA` pixel.
#[inline]
#[must_use]
pub fn unpack_hdr_fp16x4(packed: [u32; 2]) -> [f32; 4] {
    let (r, g) = unpack_f16x2(packed[0]);
    let (b, a) = unpack_f16x2(packed[1]);
    [r, g, b, a]
}

/// Exact tile-matched CPU reference for [`WGSL_LOOPED_CFG_DENOISE`].
///
/// Mirrors the `@workgroup_size(8, 8, 1)` `10×10` halo tile, fixed-halo `ping`/`pong` reuse
/// across `K ∈ [1, 3]` passes, bilateral plane/normal edge stopping, and `CFG-Spectral`
/// recovery with `lambda` clamped to `[0.0, 0.5]`.
#[must_use]
pub fn denoise_looped_cfg_cpu(
    surfaces: &[RaysHouseSurface],
    noisy_hdr: &[[f32; 4]],
    uniforms: LoopedCfgUniforms,
    weights: LoopedOrganWeights,
) -> Vec<[f32; 4]> {
    let u = uniforms.sanitized();
    let w = u.dims[0] as usize;
    let h = u.dims[1] as usize;
    let total = match w.checked_mul(h) {
        Some(n) if n > 0 => n,
        _ => return Vec::new(),
    };
    if surfaces.len() < total || noisy_hdr.len() < total {
        return Vec::new();
    }

    let k_iters = u.dims[2];
    let lam = u.cfg[0];
    let plane_sigma = u.cfg[1];
    let normal_pow = u.cfg[2];
    let hdr_cap = u.cfg[3];
    let inv_2sig2 = 1.0 / (2.0 * plane_sigma * plane_sigma).max(1e-6);

    let mut out = vec![[0.0_f32; 4]; total];
    let wi = w as i32;
    let hi = h as i32;

    let tiles_x = w.div_ceil(LOOPED_CFG_TILE_SIDE);
    let tiles_y = h.div_ceil(LOOPED_CFG_TILE_SIDE);

    let mut wg_ping = [[0.0_f32; 4]; LOOPED_CFG_HALO_PIXELS];
    let mut wg_pong = [[0.0_f32; 4]; LOOPED_CFG_HALO_PIXELS];
    let mut wg_pos_depth = [[0.0_f32; 4]; LOOPED_CFG_HALO_PIXELS];
    let mut wg_normal_rough = [[0.0_f32; 4]; LOOPED_CFG_HALO_PIXELS];
    let mut wg_raw = [[0.0_f32; 4]; LOOPED_CFG_HALO_PIXELS];

    for tile_y in 0..tiles_y {
        let origin_y = (tile_y * LOOPED_CFG_TILE_SIDE) as i32 - 1;
        for tile_x in 0..tiles_x {
            let origin_x = (tile_x * LOOPED_CFG_TILE_SIDE) as i32 - 1;

            // Cooperative 10x10 halo tile load (clamped at image boundaries).
            for ly in 0..LOOPED_CFG_HALO_SIDE {
                let gy = (origin_y + ly as i32).clamp(0, hi - 1) as usize;
                for lx in 0..LOOPED_CFG_HALO_SIDE {
                    let gx = (origin_x + lx as i32).clamp(0, wi - 1) as usize;
                    let gidx = gy * w + gx;
                    let li = ly * LOOPED_CFG_HALO_SIDE + lx;
                    let raw = noisy_hdr[gidx];
                    let rgb = clamp_rgb_finite([raw[0], raw[1], raw[2]], hdr_cap);
                    let col = [rgb[0], rgb[1], rgb[2], clamp_f16_finite(raw[3])];
                    let surf = surfaces[gidx];
                    wg_ping[li] = col;
                    wg_pong[li] = col;
                    wg_raw[li] = col;
                    wg_pos_depth[li] = surf.pos_depth;
                    wg_normal_rough[li] = surf.normal_roughness;
                }
            }

            // Looped-Organ K passes reusing the single 128 B bilateral weight block.
            for iter in 0..k_iters {
                let read_from_ping = (iter & 1) == 0;
                for ly in 1..=LOOPED_CFG_TILE_SIDE {
                    for lx in 1..=LOOPED_CFG_TILE_SIDE {
                        let ci = ly * LOOPED_CFG_HALO_SIDE + lx;
                        let raw_in = if read_from_ping {
                            wg_ping[ci]
                        } else {
                            wg_pong[ci]
                        };
                        let c_pd = wg_pos_depth[ci];
                        let is_surface = c_pd[3].is_finite() && c_pd[3] >= 0.0;
                        let guided = if is_surface {
                            let c_n = safe_normalize([
                                wg_normal_rough[ci][0],
                                wg_normal_rough[ci][1],
                                wg_normal_rough[ci][2],
                            ]);
                            let mut acc = [raw_in[0], raw_in[1], raw_in[2]];
                            let mut w_sum = 1.0_f32;
                            for tap in &weights.taps {
                                let sw = clean_finite(tap[2]).max(0.0);
                                let dx = clean_finite(tap[0]).round().clamp(-1.0, 1.0) as i32;
                                let dy = clean_finite(tap[1]).round().clamp(-1.0, 1.0) as i32;
                                let qx = (lx as i32 + dx) as usize;
                                let qy = (ly as i32 + dy) as usize;
                                let qi = qy * LOOPED_CFG_HALO_SIDE + qx;
                                let q_pd = wg_pos_depth[qi];
                                if !q_pd[3].is_finite() || q_pd[3] < 0.0 || sw <= 0.0 {
                                    continue;
                                }
                                let q_n = safe_normalize([
                                    wg_normal_rough[qi][0],
                                    wg_normal_rough[qi][1],
                                    wg_normal_rough[qi][2],
                                ]);
                                let dp = [
                                    clean_finite(q_pd[0]) - clean_finite(c_pd[0]),
                                    clean_finite(q_pd[1]) - clean_finite(c_pd[1]),
                                    clean_finite(q_pd[2]) - clean_finite(c_pd[2]),
                                ];
                                let plane_dist =
                                    (c_n[0] * dp[0] + c_n[1] * dp[1] + c_n[2] * dp[2]).abs();
                                let w_plane = (-(plane_dist * plane_dist) * inv_2sig2).exp();
                                let ndotn = (c_n[0] * q_n[0] + c_n[1] * q_n[1] + c_n[2] * q_n[2])
                                    .clamp(0.0, 1.0);
                                let w_norm = if ndotn > 1e-5 {
                                    ndotn.max(1e-6).powf(normal_pow)
                                } else {
                                    0.0
                                };
                                let wt = clean_finite(sw * w_plane * w_norm);
                                let q_col = if read_from_ping {
                                    wg_ping[qi]
                                } else {
                                    wg_pong[qi]
                                };
                                acc[0] += wt * q_col[0];
                                acc[1] += wt * q_col[1];
                                acc[2] += wt * q_col[2];
                                w_sum += wt;
                            }
                            if w_sum > 1e-6 {
                                let inv = w_sum.recip();
                                [acc[0] * inv, acc[1] * inv, acc[2] * inv]
                            } else {
                                [raw_in[0], raw_in[1], raw_in[2]]
                            }
                        } else {
                            [raw_in[0], raw_in[1], raw_in[2]]
                        };

                        let out_px = [guided[0], guided[1], guided[2], raw_in[3]];
                        if read_from_ping {
                            wg_pong[ci] = out_px;
                        } else {
                            wg_ping[ci] = out_px;
                        }
                    }
                }
            }

            // CFG-Spectral detail recovery on the 8x8 tile interior.
            let final_from_pong = (k_iters & 1) == 1;
            for ly in 1..=LOOPED_CFG_TILE_SIDE {
                let gy = tile_y * LOOPED_CFG_TILE_SIDE + (ly - 1);
                if gy >= h {
                    continue;
                }
                for lx in 1..=LOOPED_CFG_TILE_SIDE {
                    let gx = tile_x * LOOPED_CFG_TILE_SIDE + (lx - 1);
                    if gx >= w {
                        continue;
                    }
                    let ci = ly * LOOPED_CFG_HALO_SIDE + lx;
                    let guided_final = if final_from_pong {
                        wg_pong[ci]
                    } else {
                        wg_ping[ci]
                    };
                    let raw = wg_raw[ci];
                    let cfg_rgb = [
                        (1.0 + lam) * guided_final[0] - lam * raw[0],
                        (1.0 + lam) * guided_final[1] - lam * raw[1],
                        (1.0 + lam) * guided_final[2] - lam * raw[2],
                    ];
                    let clamped = clamp_rgb_finite(cfg_rgb, hdr_cap);
                    out[gy * w + gx] = [clamped[0], clamped[1], clamped[2], raw[3]];
                }
            }
        }
    }

    out
}

/// Compute RGB peak signal-to-noise ratio (dB) between `pred` and `truth` HDR buffers.
///
/// Uses `peak = max(1.0, max_finite_truth_rgb)`. Returns `f32::INFINITY` when MSE is zero
/// and `0.0` for empty/mismatched slices.
#[must_use]
pub fn compute_psnr_db(pred: &[[f32; 4]], truth: &[[f32; 4]]) -> f32 {
    let n = pred.len().min(truth.len());
    if n == 0 {
        return 0.0;
    }
    let mut mse_sum = 0.0_f64;
    let mut peak = 1.0_f64;
    for i in 0..n {
        for c in 0..3 {
            let p = f64::from(clean_finite(pred[i][c]));
            let t = f64::from(clean_finite(truth[i][c]));
            peak = peak.max(t);
            let d = p - t;
            mse_sum += d * d;
        }
    }
    let mse = mse_sum / ((n * 3) as f64);
    if mse <= 0.0 {
        return f32::INFINITY;
    }
    (20.0 * peak.log10() - 10.0 * mse.log10()) as f32
}

/// Self-contained WGSL compute shader for `Looped-Organ K=3` + `CFG-Spectral` denoising.
///
/// Workgroup shared memory budget: `4 × 100 × 16 B = 6,400 B` (`10×10` halo tile).
/// Output buffer stores `pack2x16float`-packed `f16x4` RGBA words safely clamped to
/// `[-65504.0, 65504.0]` with zero NaN/Inf.
pub const WGSL_LOOPED_CFG_DENOISE: &str = r#"
struct LoopedCfgUniforms {
    dims: vec4<u32>,
    cfg: vec4<f32>,
    pad0: vec4<f32>,
    pad1: vec4<f32>,
};

struct LoopedOrganWeights {
    taps: array<vec4<f32>, 8>,
};

struct RaysHouseSurface {
    pos_depth: vec4<f32>,
    normal_roughness: vec4<f32>,
    albedo_metallic: vec4<f32>,
    motion_flags_id: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: LoopedCfgUniforms;
@group(0) @binding(1) var<uniform> w: LoopedOrganWeights;
@group(0) @binding(2) var<storage, read> curr_surf: array<RaysHouseSurface>;
@group(0) @binding(3) var<storage, read> noisy_hdr: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> out_fp16_hdr: array<vec2<u32>>;

const F16_MAX_FINITE: f32 = 65504.0;
const TILE_SIDE: u32 = 8u;
const HALO_SIDE: u32 = 10u;
const HALO_COUNT: u32 = 100u;
const TAP_COUNT: u32 = 8u;

// 4 x 100 x 16 B = 6,400 B total workgroup shared memory.
var<workgroup> wg_ping: array<vec4<f32>, 100>;
var<workgroup> wg_pong: array<vec4<f32>, 100>;
var<workgroup> wg_pos_depth: array<vec4<f32>, 100>;
var<workgroup> wg_normal_rough: array<vec4<f32>, 100>;

fn clean_finite(x: f32) -> f32 {
    let is_fin = (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
    return select(0.0, x, is_fin);
}

fn clamp_f16_finite(x: f32) -> f32 {
    return clamp(clean_finite(x), -F16_MAX_FINITE, F16_MAX_FINITE);
}

fn clamp_rgb_finite(rgb: vec3<f32>, hdr_cap: f32) -> vec3<f32> {
    let cap = clamp(clean_finite(hdr_cap), 0.0, F16_MAX_FINITE);
    return vec3<f32>(
        clamp(clean_finite(rgb.x), 0.0, cap),
        clamp(clean_finite(rgb.y), 0.0, cap),
        clamp(clean_finite(rgb.z), 0.0, cap),
    );
}

fn safe_normalize(v: vec3<f32>) -> vec3<f32> {
    let c = vec3<f32>(clean_finite(v.x), clean_finite(v.y), clean_finite(v.z));
    let len2 = dot(c, c);
    if (len2 > 1e-12 && (bitcast<u32>(len2) & 0x7f800000u) != 0x7f800000u) {
        return c * inverseSqrt(len2);
    }
    return vec3<f32>(0.0, 0.0, 1.0);
}

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
) {
    let has_image = (u.dims.x > 0u) && (u.dims.y > 0u);
    let img_w = i32(max(u.dims.x, 1u));
    let img_h = i32(max(u.dims.y, 1u));
    let k_iters = clamp(u.dims.z, 1u, 3u);
    let lam = clamp(clean_finite(u.cfg.x), 0.0, 0.5);
    let plane_sigma = max(clean_finite(u.cfg.y), 1e-4);
    let normal_pow = clamp(clean_finite(u.cfg.z), 0.0, 128.0);
    let hdr_cap = clamp(clean_finite(u.cfg.w), 0.0, F16_MAX_FINITE);
    let inv_2sig2 = 1.0 / max(2.0 * plane_sigma * plane_sigma, 1e-6);

    let origin_x = i32(wg_id.x * TILE_SIDE) - 1;
    let origin_y = i32(wg_id.y * TILE_SIDE) - 1;

    // Cooperative 10x10 halo tile load across 64 threads (at most 2 loads/thread).
    var idx = lidx;
    loop {
        if (idx >= HALO_COUNT) {
            break;
        }
        let ty = i32(idx / HALO_SIDE);
        let tx = i32(idx % HALO_SIDE);
        let gx = clamp(origin_x + tx, 0, img_w - 1);
        let gy = clamp(origin_y + ty, 0, img_h - 1);
        let gidx = u32(gy) * max(u.dims.x, 1u) + u32(gx);
        var col = vec4<f32>(0.0);
        var pd = vec4<f32>(0.0, 0.0, 0.0, -1.0);
        var nr = vec4<f32>(0.0, 0.0, 1.0, 1.0);
        if (has_image) {
            let raw_c = noisy_hdr[gidx];
            col = vec4<f32>(clamp_rgb_finite(raw_c.xyz, hdr_cap), clamp_f16_finite(raw_c.w));
            let s = curr_surf[gidx];
            pd = s.pos_depth;
            nr = s.normal_roughness;
        }
        wg_ping[idx] = col;
        wg_pong[idx] = col;
        wg_pos_depth[idx] = pd;
        wg_normal_rough[idx] = nr;
        idx = idx + 64u;
    }
    workgroupBarrier();

    let lx = lid.x + 1u;
    let ly = lid.y + 1u;
    let center_idx = ly * HALO_SIDE + lx;
    let raw_in = wg_ping[center_idx];
    let c_pd = wg_pos_depth[center_idx];
    let c_depth_fin = (bitcast<u32>(c_pd.w) & 0x7f800000u) != 0x7f800000u;
    let is_surface = c_depth_fin && (c_pd.w >= 0.0);
    let c_nr = wg_normal_rough[center_idx];
    let c_n = safe_normalize(c_nr.xyz);
    let c_pos = vec3<f32>(clean_finite(c_pd.x), clean_finite(c_pd.y), clean_finite(c_pd.z));

    // Uniform-control-flow looped bilateral block reused K in [1, 3] times.
    for (var iter = 0u; iter < k_iters; iter = iter + 1u) {
        let read_from_ping = (iter & 1u) == 0u;
        let curr_in = select(wg_pong[center_idx], wg_ping[center_idx], read_from_ping);
        var acc_rgb = curr_in.xyz;
        var w_sum = 1.0;

        if (is_surface) {
            for (var t = 0u; t < TAP_COUNT; t = t + 1u) {
                let tap = w.taps[t];
                let sw = max(clean_finite(tap.z), 0.0);
                let dx = clamp(i32(round(clean_finite(tap.x))), -1, 1);
                let dy = clamp(i32(round(clean_finite(tap.y))), -1, 1);
                let qx = i32(lx) + dx;
                let qy = i32(ly) + dy;
                let q_idx = u32(qy * i32(HALO_SIDE) + qx);
                let q_pd = wg_pos_depth[q_idx];
                let q_depth_fin = (bitcast<u32>(q_pd.w) & 0x7f800000u) != 0x7f800000u;
                if (!q_depth_fin || q_pd.w < 0.0 || sw <= 0.0) {
                    continue;
                }
                let q_nr = wg_normal_rough[q_idx];
                let q_n = safe_normalize(q_nr.xyz);
                let q_pos = vec3<f32>(clean_finite(q_pd.x), clean_finite(q_pd.y), clean_finite(q_pd.z));
                let dp = q_pos - c_pos;
                let plane_dist = abs(dot(c_n, dp));
                let w_plane = exp(-(plane_dist * plane_dist) * inv_2sig2);
                let ndotn = clamp(dot(c_n, q_n), 0.0, 1.0);
                let w_norm = select(0.0, pow(max(ndotn, 1e-6), normal_pow), ndotn > 1e-5);
                let wt = clean_finite(sw * w_plane * w_norm);
                let q_col = select(wg_pong[q_idx], wg_ping[q_idx], read_from_ping);
                acc_rgb = acc_rgb + q_col.xyz * wt;
                w_sum = w_sum + wt;
            }
        }

        let guided = select(curr_in.xyz, acc_rgb / max(w_sum, 1e-6), is_surface && w_sum > 1e-6);
        if (read_from_ping) {
            wg_pong[center_idx] = vec4<f32>(guided, curr_in.w);
        } else {
            wg_ping[center_idx] = vec4<f32>(guided, curr_in.w);
        }
        workgroupBarrier();
    }

    // Zero-train CFG-Spectral detail recovery (lambda strictly in [0.0, 0.5]).
    let final_from_pong = (k_iters & 1u) == 1u;
    let guided_final = select(wg_ping[center_idx].xyz, wg_pong[center_idx].xyz, final_from_pong);
    let cfg_raw = (1.0 + lam) * guided_final - lam * raw_in.xyz;
    let cfg_hdr = clamp_rgb_finite(cfg_raw, hdr_cap);
    let a_out = clamp_f16_finite(raw_in.w);

    let out_x = wg_id.x * TILE_SIDE + lid.x;
    let out_y = wg_id.y * TILE_SIDE + lid.y;
    if (has_image && out_x < u.dims.x && out_y < u.dims.y) {
        let out_idx = out_y * u.dims.x + out_x;
        out_fp16_hdr[out_idx] = vec2<u32>(
            pack2x16float(vec2<f32>(clamp_f16_finite(cfg_hdr.x), clamp_f16_finite(cfg_hdr.y))),
            pack2x16float(vec2<f32>(clamp_f16_finite(cfg_hdr.z), a_out)),
        );
    }
}
"#;

/// Lazy `wgpu 30` compute runner for [`WGSL_LOOPED_CFG_DENOISE`] with persistent pooled GPU
/// buffers (zero per-frame allocations at steady-state resolution).
#[derive(Debug, Default)]
pub struct LoopedCfgDenoiseGpuRunner {
    bgl: Option<wgpu::BindGroupLayout>,
    pipeline: Option<wgpu::ComputePipeline>,
    uniform_buf: Option<wgpu::Buffer>,
    weights_buf: Option<wgpu::Buffer>,
    surface_buf: Option<wgpu::Buffer>,
    noisy_buf: Option<wgpu::Buffer>,
    output_buf: Option<wgpu::Buffer>,
    readback_buf: Option<wgpu::Buffer>,
    bind_group: Option<wgpu::BindGroup>,
    pixel_capacity: usize,
}

impl LoopedCfgDenoiseGpuRunner {
    /// Create an empty runner; the pipeline and buffers are initialized lazily on first use.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Lazily compile the [`WGSL_LOOPED_CFG_DENOISE`] compute pipeline and bind group layout.
    pub fn ensure_pipeline(&mut self, device: &wgpu::Device) {
        if self.pipeline.is_some() && self.bgl.is_some() {
            return;
        }
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("soma_looped_cfg_denoise_wgsl"),
            source: wgpu::ShaderSource::Wgsl(WGSL_LOOPED_CFG_DENOISE.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("soma_looped_cfg_denoise_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("soma_looped_cfg_denoise_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("soma_looped_cfg_denoise_pipeline"),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        self.bgl = Some(bgl);
        self.pipeline = Some(pipeline);
        self.bind_group = None;
    }

    fn ensure_buffers(&mut self, device: &wgpu::Device, pixel_count: usize) -> Result<(), String> {
        self.ensure_pipeline(device);

        let req_px = pixel_count.max(1);
        let mut rebind = false;

        if self.uniform_buf.is_none() {
            self.uniform_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("soma_looped_cfg_uniforms"),
                size: size_of::<LoopedCfgUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            rebind = true;
        }
        if self.weights_buf.is_none() {
            self.weights_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("soma_looped_cfg_weights"),
                size: size_of::<LoopedOrganWeights>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            rebind = true;
        }

        if self.surface_buf.is_none()
            || self.noisy_buf.is_none()
            || self.output_buf.is_none()
            || self.readback_buf.is_none()
            || req_px > self.pixel_capacity
        {
            let new_cap = if self.pixel_capacity == 0 {
                req_px
            } else {
                req_px.max(self.pixel_capacity.saturating_mul(2))
            };
            let surf_bytes = new_cap
                .checked_mul(size_of::<RaysHouseSurface>())
                .ok_or_else(|| "looped cfg surface buffer size overflow".to_string())?
                as u64;
            let noisy_bytes = new_cap
                .checked_mul(size_of::<[f32; 4]>())
                .ok_or_else(|| "looped cfg noisy buffer size overflow".to_string())?
                as u64;
            let out_bytes = new_cap
                .checked_mul(size_of::<[u32; 2]>())
                .ok_or_else(|| "looped cfg output buffer size overflow".to_string())?
                as u64;

            self.surface_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("soma_looped_cfg_surfaces"),
                size: surf_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.noisy_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("soma_looped_cfg_noisy_hdr"),
                size: noisy_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.output_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("soma_looped_cfg_out_fp16"),
                size: out_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
            self.readback_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("soma_looped_cfg_readback"),
                size: out_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.pixel_capacity = new_cap;
            rebind = true;
        }

        if rebind || self.bind_group.is_none() {
            let bgl = self
                .bgl
                .as_ref()
                .ok_or_else(|| "looped cfg bind group layout missing".to_string())?;
            let uniform_buf = self
                .uniform_buf
                .as_ref()
                .ok_or_else(|| "looped cfg uniform buffer missing".to_string())?;
            let weights_buf = self
                .weights_buf
                .as_ref()
                .ok_or_else(|| "looped cfg weights buffer missing".to_string())?;
            let surface_buf = self
                .surface_buf
                .as_ref()
                .ok_or_else(|| "looped cfg surface buffer missing".to_string())?;
            let noisy_buf = self
                .noisy_buf
                .as_ref()
                .ok_or_else(|| "looped cfg noisy buffer missing".to_string())?;
            let output_buf = self
                .output_buf
                .as_ref()
                .ok_or_else(|| "looped cfg output buffer missing".to_string())?;
            self.bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("soma_looped_cfg_denoise_bg"),
                layout: bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: weights_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: surface_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: noisy_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: output_buf.as_entire_binding(),
                    },
                ],
            }));
        }

        Ok(())
    }

    /// Dispatch `Looped-Organ K` + `CFG-Spectral` denoising on the GPU and read back packed
    /// `f16x4` RGBA words (`[u32; 2]` per pixel).
    pub fn run_fp16(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uniforms: LoopedCfgUniforms,
        weights: LoopedOrganWeights,
        surfaces: &[RaysHouseSurface],
        noisy_hdr: &[[f32; 4]],
    ) -> Result<Vec<[u32; 2]>, String> {
        let width = uniforms.dims[0] as usize;
        let height = uniforms.dims[1] as usize;
        let pixel_count = width
            .checked_mul(height)
            .ok_or_else(|| "looped cfg pixel count overflow".to_string())?;
        if pixel_count == 0 {
            return Ok(Vec::new());
        }
        if surfaces.len() < pixel_count {
            return Err(format!(
                "looped cfg surfaces len {} < expected {pixel_count}",
                surfaces.len()
            ));
        }
        if noisy_hdr.len() < pixel_count {
            return Err(format!(
                "looped cfg noisy_hdr len {} < expected {pixel_count}",
                noisy_hdr.len()
            ));
        }

        let safe_uniforms = uniforms.sanitized();
        self.ensure_buffers(device, pixel_count)?;

        let pipeline = self
            .pipeline
            .as_ref()
            .ok_or_else(|| "looped cfg compute pipeline missing".to_string())?;
        let bind_group = self
            .bind_group
            .as_ref()
            .ok_or_else(|| "looped cfg bind group missing".to_string())?;
        let uniform_buf = self
            .uniform_buf
            .as_ref()
            .ok_or_else(|| "looped cfg uniform buffer missing".to_string())?;
        let weights_buf = self
            .weights_buf
            .as_ref()
            .ok_or_else(|| "looped cfg weights buffer missing".to_string())?;
        let surface_buf = self
            .surface_buf
            .as_ref()
            .ok_or_else(|| "looped cfg surface buffer missing".to_string())?;
        let noisy_buf = self
            .noisy_buf
            .as_ref()
            .ok_or_else(|| "looped cfg noisy buffer missing".to_string())?;
        let output_buf = self
            .output_buf
            .as_ref()
            .ok_or_else(|| "looped cfg output buffer missing".to_string())?;
        let readback_buf = self
            .readback_buf
            .as_ref()
            .ok_or_else(|| "looped cfg readback buffer missing".to_string())?;

        queue.write_buffer(uniform_buf, 0, bytemuck::bytes_of(&safe_uniforms));
        queue.write_buffer(weights_buf, 0, bytemuck::bytes_of(&weights));
        queue.write_buffer(
            surface_buf,
            0,
            bytemuck::cast_slice(&surfaces[..pixel_count]),
        );
        queue.write_buffer(
            noisy_buf,
            0,
            bytemuck::cast_slice(&noisy_hdr[..pixel_count]),
        );

        let out_bytes = pixel_count
            .checked_mul(size_of::<[u32; 2]>())
            .ok_or_else(|| "looped cfg output byte size overflow".to_string())?
            as u64;
        let groups_x = safe_uniforms.dims[0].div_ceil(LOOPED_CFG_TILE_SIDE as u32);
        let groups_y = safe_uniforms.dims[1].div_ceil(LOOPED_CFG_TILE_SIDE as u32);

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("soma_looped_cfg_denoise_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("soma_looped_cfg_denoise_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.dispatch_workgroups(groups_x, groups_y, 1);
        }
        encoder.copy_buffer_to_buffer(output_buf, 0, readback_buf, 0, out_bytes);
        queue.submit(Some(encoder.finish()));

        readback_u32_pairs(device, readback_buf, out_bytes)
    }

    /// Dispatch `Looped-Organ K` + `CFG-Spectral` denoising on the GPU and unpack to `[f32; 4]`.
    pub fn run_hdr(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uniforms: LoopedCfgUniforms,
        weights: LoopedOrganWeights,
        surfaces: &[RaysHouseSurface],
        noisy_hdr: &[[f32; 4]],
    ) -> Result<Vec<[f32; 4]>, String> {
        let packed = self.run_fp16(device, queue, uniforms, weights, surfaces, noisy_hdr)?;
        Ok(packed.into_iter().map(unpack_hdr_fp16x4).collect())
    }
}

fn readback_u32_pairs(
    device: &wgpu::Device,
    readback_buf: &wgpu::Buffer,
    byte_len: u64,
) -> Result<Vec<[u32; 2]>, String> {
    if byte_len == 0 {
        return Ok(Vec::new());
    }
    let slice = readback_buf.slice(..byte_len);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| format!("looped cfg device.poll failed: {e:?}"))?;
    rx.recv()
        .map_err(|e| format!("looped cfg map_async channel closed: {e}"))?
        .map_err(|e| format!("looped cfg map_async failed: {e:?}"))?;
    let mapped = match slice.get_mapped_range() {
        Ok(view) => view,
        Err(e) => {
            readback_buf.unmap();
            return Err(format!("looped cfg get_mapped_range failed: {e:?}"));
        }
    };
    let out: Vec<[u32; 2]> = bytemuck::cast_slice(&mapped).to_vec();
    drop(mapped);
    readback_buf.unmap();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_normal_approx(state: &mut u64) -> f32 {
        let mut sum = 0.0_f32;
        for _ in 0..6 {
            *state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((*state >> 32) as u32) as f32 / (u32::MAX as f32);
            sum += u - 0.5;
        }
        sum * 1.414_213_5
    }

    fn build_step_edge_crease_fixture(
        width: usize,
        height: usize,
        noise_sigma: f32,
    ) -> (Vec<RaysHouseSurface>, Vec<[f32; 4]>, Vec<[f32; 4]>) {
        let mut surfaces = Vec::with_capacity(width * height);
        let mut truth = Vec::with_capacity(width * height);
        let mut noisy = Vec::with_capacity(width * height);
        let mut state = 0x504D_A117_1009_2026_u64;
        let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;

        for y in 0..height {
            for x in 0..width {
                let (z, n, base) = if x < width / 2 {
                    if y < height / 2 {
                        (2.0_f32, [0.0, 0.0, 1.0], [0.28_f32, 0.34, 0.42])
                    } else {
                        (2.0_f32, [0.0, inv_sqrt2, inv_sqrt2], [0.55_f32, 0.42, 0.30])
                    }
                } else if y < height / 2 {
                    (3.0_f32, [inv_sqrt2, 0.0, inv_sqrt2], [0.78_f32, 0.68, 0.52])
                } else {
                    (3.0_f32, [0.0, 0.0, 1.0], [0.18_f32, 0.52, 0.44])
                };
                let grad = 0.08 * ((x as f32) * 0.45).sin() * ((y as f32) * 0.45).cos();
                let gt = [
                    (base[0] + grad).clamp(0.0, 1.0),
                    (base[1] + grad).clamp(0.0, 1.0),
                    (base[2] + grad).clamp(0.0, 1.0),
                    1.0,
                ];
                let ns = [
                    (gt[0] + noise_sigma * lcg_normal_approx(&mut state)).max(0.0),
                    (gt[1] + noise_sigma * lcg_normal_approx(&mut state)).max(0.0),
                    (gt[2] + noise_sigma * lcg_normal_approx(&mut state)).max(0.0),
                    1.0,
                ];
                surfaces.push(RaysHouseSurface {
                    pos_depth: [x as f32 * 0.1, y as f32 * 0.1, z, z],
                    normal_roughness: [n[0], n[1], n[2], 0.5],
                    albedo_metallic: [base[0], base[1], base[2], 0.0],
                    motion_flags_id: [0.0, 0.0, 0.0, 1.0],
                });
                truth.push(gt);
                noisy.push(ns);
            }
        }
        (surfaces, truth, noisy)
    }

    #[test]
    fn wgsl_looped_cfg_denoise_validates_in_naga() {
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

        let module = wgpu::naga::front::wgsl::parse_str(WGSL_LOOPED_CFG_DENOISE)
            .expect("WGSL_LOOPED_CFG_DENOISE must parse cleanly in naga");
        let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
        validator
            .validate(&module)
            .expect("WGSL_LOOPED_CFG_DENOISE must validate cleanly in naga");
    }

    #[test]
    fn looped_k3_cfg_beats_k1_on_noisy_step_edge_fixture() {
        const W: usize = 32;
        const H: usize = 32;
        let (surfaces, truth, noisy) = build_step_edge_crease_fixture(W, H, 0.20);
        let weights = LoopedOrganWeights::default_bilateral();

        let u_k1 = LoopedCfgUniforms::new(
            W as u32,
            H as u32,
            1,
            0.0,
            LOOPED_CFG_DEFAULT_PLANE_SIGMA,
            LOOPED_CFG_DEFAULT_NORMAL_POW,
            LOOPED_CFG_DEFAULT_HDR_CAP,
        );
        let u_k3_cfg = LoopedCfgUniforms::new(
            W as u32,
            H as u32,
            3,
            0.25,
            LOOPED_CFG_DEFAULT_PLANE_SIGMA,
            LOOPED_CFG_DEFAULT_NORMAL_POW,
            LOOPED_CFG_DEFAULT_HDR_CAP,
        );

        let out_k1 = denoise_looped_cfg_cpu(&surfaces, &noisy, u_k1, weights);
        let out_k3_cfg = denoise_looped_cfg_cpu(&surfaces, &noisy, u_k3_cfg, weights);
        assert_eq!(out_k1.len(), W * H);
        assert_eq!(out_k3_cfg.len(), W * H);
        assert!(
            out_k3_cfg.iter().all(|px| px.iter().all(|v| v.is_finite())
                && px[0] >= 0.0
                && px[1] >= 0.0
                && px[2] >= 0.0),
            "K=3 CFG output must be finite and non-negative"
        );

        let psnr_k1 = compute_psnr_db(&out_k1, &truth);
        let psnr_k3_cfg = compute_psnr_db(&out_k3_cfg, &truth);
        assert!(
            psnr_k3_cfg - psnr_k1 >= 0.5,
            "K=3 lam=0.25 must beat K=1 lam=0.0 by >= +0.5 dB (k1={psnr_k1:.3}, k3_cfg={psnr_k3_cfg:.3}, delta={:+.3})",
            psnr_k3_cfg - psnr_k1
        );

        // Verify strict parameter clamping (tc19 lambda <= 0.5, k in [1, 3]).
        let clamped = LoopedCfgUniforms::new(W as u32, H as u32, 9, 1.5, -1.0, f32::NAN, 999_999.0);
        assert_eq!(clamped.dims[2], LOOPED_CFG_MAX_K);
        assert!((clamped.cfg[0] - LOOPED_CFG_MAX_LAMBDA).abs() <= f32::EPSILON);
        assert!(clamped.cfg[1] > 0.0);
        assert_eq!(clamped.cfg[2], 0.0);
        assert!((clamped.cfg[3] - LOOPED_CFG_DEFAULT_HDR_CAP).abs() <= f32::EPSILON);
    }

    #[test]
    fn looped_cfg_gpu_matches_cpu_parity_on_metal() {
        let rd = crate::WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (rd.device(), rd.queue()) else {
            eprintln!(
                "skipping looped_cfg_gpu_matches_cpu_parity_on_metal: no wgpu adapter available"
            );
            return;
        };

        const W: usize = 32;
        const H: usize = 32;
        let (mut surfaces, _truth, noisy) = build_step_edge_crease_fixture(W, H, 0.20);
        // Include a sky pixel to verify miss pass-through parity alongside surfaces.
        surfaces[0].pos_depth[3] = -1.0;

        let weights = LoopedOrganWeights::default_bilateral();
        let mut runner = LoopedCfgDenoiseGpuRunner::new();
        runner.ensure_pipeline(device);

        for lam in [0.0_f32, 0.25_f32, 0.5_f32] {
            let uniforms = LoopedCfgUniforms::new(
                W as u32,
                H as u32,
                3,
                lam,
                LOOPED_CFG_DEFAULT_PLANE_SIGMA,
                LOOPED_CFG_DEFAULT_NORMAL_POW,
                LOOPED_CFG_DEFAULT_HDR_CAP,
            );
            let cpu = denoise_looped_cfg_cpu(&surfaces, &noisy, uniforms, weights);
            let gpu = runner
                .run_hdr(device, queue, uniforms, weights, &surfaces, &noisy)
                .expect("GPU Looped-Organ CFG denoise dispatch failed");
            assert_eq!(gpu.len(), cpu.len());

            let mut max_abs = 0.0_f32;
            for (i, (g, c)) in gpu.iter().zip(cpu.iter()).enumerate() {
                assert!(
                    g.iter().all(|v| v.is_finite()),
                    "lam={lam} px={i}: GPU output must be finite, got {g:?}"
                );
                assert!(
                    g[0] >= 0.0 && g[1] >= 0.0 && g[2] >= 0.0,
                    "lam={lam} px={i}: GPU HDR RGB must be non-negative, got {g:?}"
                );
                for ch in 0..4 {
                    max_abs = max_abs.max((g[ch] - c[ch]).abs());
                }
            }
            assert!(
                max_abs <= 5e-3,
                "lam={lam}: GPU vs CPU max_abs must be <= 5e-3, got {max_abs}"
            );
        }

        // Verify extreme/non-finite HDR inputs sanitize safely to finite non-negative f16 values.
        let mut noisy_extreme = noisy;
        noisy_extreme[5] = [100_000.0, f32::NAN, f32::INFINITY, 1.0];
        noisy_extreme[6] = [-12.0, 0.5, f32::NEG_INFINITY, 1.0];
        let u_extreme = LoopedCfgUniforms::new(
            W as u32,
            H as u32,
            3,
            0.5,
            LOOPED_CFG_DEFAULT_PLANE_SIGMA,
            LOOPED_CFG_DEFAULT_NORMAL_POW,
            LOOPED_CFG_DEFAULT_HDR_CAP,
        );
        let gpu_extreme = runner
            .run_hdr(device, queue, u_extreme, weights, &surfaces, &noisy_extreme)
            .expect("GPU extreme-HDR sanitization dispatch failed");
        assert!(gpu_extreme.iter().all(|px| {
            px.iter()
                .all(|v| v.is_finite() && v.abs() <= LOOPED_CFG_DEFAULT_HDR_CAP)
                && px[0] >= 0.0
                && px[1] >= 0.0
                && px[2] >= 0.0
        }));
    }
}
