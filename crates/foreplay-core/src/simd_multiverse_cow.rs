//! V2 4-Wide SIMD SoA Batch Kernels & `O(1)` `Arc`-Paged Copy-on-Write (`CoW`) Multiverse World Forker.
//!
//! Clean-room `MPL-2.0` substrate for `foreplay-core` (`Waves 21 & 23`: `#179–#181`, `#263–#271`):
//! 1. **4-Wide SIMD-Friendly SoA Transform & Bounds Arena ([`SimdSoaTransformArena`]):**
//!    16 contiguous `f32` columns (`64` bytes per entity stride across streams) processed in
//!    explicit 4-wide lane chunks (`as_chunks::<4>()`) with zero `unsafe`, enabling LLVM to emit
//!    NEON `float32x4_t` / SSE-AVX2 packed instructions for:
//!    - [`SimdSoaTransformArena::batch_integrate_kinematics_4wide`] (`100,000` entities/sweep),
//!    - [`SimdSoaTransformArena::batch_frustum_cull_aabb_6planes_4wide`] (branchless 6-plane p-vertex
//!      test packing `64` visibility bits per `u64` word),
//!    - [`SimdSoaTransformArena::batch_compose_world_mat4_4wide`] (branchless normalized quaternion
//!      + translation -> column-major `[f32; 16]`).
//! 2. **`O(1)` `Arc`-Paged Copy-on-Write (`CoW`) Multiverse Forker:**
//!    [`MultiverseCowWorld`] stores entity states inside immutable `64`-entity
//!    `Arc<MultiversePage64>` cache pages (~`4 KiB` per page). [`MultiverseCowWorld::fork`] clones
//!    only the `Arc` page directory (`O(N / 64)` pointer increments, zero entity copying), while
//!    [`MultiverseCowWorld::mutate_entity`] calls `Arc::make_mut` exclusively on the modified page.
//!    [`diff_timelines`] skips pointer-identical `Arc::ptr_eq` pages in `O(1)`, and
//!    [`MultiverseTreeManager::collapse_reality_to_branch`] collapses speculative multiverse
//!    superpositions into canonical reality in one atomic switch.
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::rollback::DeterministicStateHasher;

/// Explicit SIMD lane width for 4-wide unrolled SoA kernels (`float32x4_t` / `xmm`).
pub const SIMD_SOA_LANE_WIDTH: usize = 4;

/// Fixed entity capacity per Copy-on-Write multiverse page (`64` entities × `64 B` = `4,096 B` page).
pub const MULTIVERSE_PAGE_SIZE: usize = 64;

#[inline(always)]
const fn splitmix64_next(x: u64) -> u64 {
    let z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

// ============================================================================
// Part 1: 4-Wide Unrolled SIMD-Friendly SoA Batch Kernels (#179–#181)
// ============================================================================

/// Convenience input/snapshot view for a single entity inside [`SimdSoaTransformArena`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SimdSoaEntityInput {
    pub position: [f32; 3],
    pub velocity: [f32; 3],
    pub acceleration: [f32; 3],
    /// Quaternion stored in `[w, x, y, z]` order matching the SoA `qw, qx, qy, qz` streams.
    pub quat_wxyz: [f32; 4],
    pub half_extents: [f32; 3],
}

impl Default for SimdSoaEntityInput {
    fn default() -> Self {
        Self {
            position: [0.0, 0.0, 0.0],
            velocity: [0.0, 0.0, 0.0],
            acceleration: [0.0, 0.0, 0.0],
            quat_wxyz: [1.0, 0.0, 0.0, 0.0],
            half_extents: [0.5, 0.5, 0.5],
        }
    }
}

/// 64-byte logical-stride Structure-of-Arrays (SoA) transform, kinematics, and AABB arena.
///
/// The 16 contiguous `Vec<f32>` streams yield 64 bytes per entity across columns (`16 * 4 B`),
/// eliminating AoS padding/gather overhead and allowing LLVM to auto-vectorize 4-wide chunks
/// (`as_chunks::<4>()`) into NEON `4s` or x86 AVX2/SSE vector registers with zero `unsafe`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SimdSoaTransformArena {
    pub px: Vec<f32>,
    pub py: Vec<f32>,
    pub pz: Vec<f32>,
    pub vx: Vec<f32>,
    pub vy: Vec<f32>,
    pub vz: Vec<f32>,
    pub ax: Vec<f32>,
    pub ay: Vec<f32>,
    pub az: Vec<f32>,
    pub qw: Vec<f32>,
    pub qx: Vec<f32>,
    pub qy: Vec<f32>,
    pub qz: Vec<f32>,
    pub half_x: Vec<f32>,
    pub half_y: Vec<f32>,
    pub half_z: Vec<f32>,
}

impl SimdSoaTransformArena {
    /// Creates an empty SoA arena.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty SoA arena pre-allocated for `capacity` entities across all 16 streams.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            px: Vec::with_capacity(capacity),
            py: Vec::with_capacity(capacity),
            pz: Vec::with_capacity(capacity),
            vx: Vec::with_capacity(capacity),
            vy: Vec::with_capacity(capacity),
            vz: Vec::with_capacity(capacity),
            ax: Vec::with_capacity(capacity),
            ay: Vec::with_capacity(capacity),
            az: Vec::with_capacity(capacity),
            qw: Vec::with_capacity(capacity),
            qx: Vec::with_capacity(capacity),
            qy: Vec::with_capacity(capacity),
            qz: Vec::with_capacity(capacity),
            half_x: Vec::with_capacity(capacity),
            half_y: Vec::with_capacity(capacity),
            half_z: Vec::with_capacity(capacity),
        }
    }

    /// Active entity count (minimum length across all 16 SoA streams so kernels never panic).
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.px
            .len()
            .min(self.py.len())
            .min(self.pz.len())
            .min(self.vx.len())
            .min(self.vy.len())
            .min(self.vz.len())
            .min(self.ax.len())
            .min(self.ay.len())
            .min(self.az.len())
            .min(self.qw.len())
            .min(self.qx.len())
            .min(self.qy.len())
            .min(self.qz.len())
            .min(self.half_x.len())
            .min(self.half_y.len())
            .min(self.half_z.len())
    }

    /// Returns `true` when the arena contains no entities.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Reserves capacity for `additional` more entities across all 16 SoA streams.
    pub fn reserve(&mut self, additional: usize) {
        self.px.reserve(additional);
        self.py.reserve(additional);
        self.pz.reserve(additional);
        self.vx.reserve(additional);
        self.vy.reserve(additional);
        self.vz.reserve(additional);
        self.ax.reserve(additional);
        self.ay.reserve(additional);
        self.az.reserve(additional);
        self.qw.reserve(additional);
        self.qx.reserve(additional);
        self.qy.reserve(additional);
        self.qz.reserve(additional);
        self.half_x.reserve(additional);
        self.half_y.reserve(additional);
        self.half_z.reserve(additional);
    }

    /// Clears all 16 SoA streams without freeing backing capacity.
    pub fn clear(&mut self) {
        self.px.clear();
        self.py.clear();
        self.pz.clear();
        self.vx.clear();
        self.vy.clear();
        self.vz.clear();
        self.ax.clear();
        self.ay.clear();
        self.az.clear();
        self.qw.clear();
        self.qx.clear();
        self.qy.clear();
        self.qz.clear();
        self.half_x.clear();
        self.half_y.clear();
        self.half_z.clear();
    }

    /// Appends one entity across all 16 SoA columns and returns its dense index.
    pub fn push_entity(&mut self, input: SimdSoaEntityInput) -> usize {
        let idx = self.len();
        self.px.push(input.position[0]);
        self.py.push(input.position[1]);
        self.pz.push(input.position[2]);
        self.vx.push(input.velocity[0]);
        self.vy.push(input.velocity[1]);
        self.vz.push(input.velocity[2]);
        self.ax.push(input.acceleration[0]);
        self.ay.push(input.acceleration[1]);
        self.az.push(input.acceleration[2]);
        self.qw.push(input.quat_wxyz[0]);
        self.qx.push(input.quat_wxyz[1]);
        self.qy.push(input.quat_wxyz[2]);
        self.qz.push(input.quat_wxyz[3]);
        self.half_x.push(input.half_extents[0]);
        self.half_y.push(input.half_extents[1]);
        self.half_z.push(input.half_extents[2]);
        idx
    }

    /// Reads back a single entity snapshot at `idx`.
    #[must_use]
    pub fn get_entity(&self, idx: usize) -> Option<SimdSoaEntityInput> {
        if idx >= self.len() {
            return None;
        }
        Some(SimdSoaEntityInput {
            position: [self.px[idx], self.py[idx], self.pz[idx]],
            velocity: [self.vx[idx], self.vy[idx], self.vz[idx]],
            acceleration: [self.ax[idx], self.ay[idx], self.az[idx]],
            quat_wxyz: [self.qw[idx], self.qx[idx], self.qy[idx], self.qz[idx]],
            half_extents: [self.half_x[idx], self.half_y[idx], self.half_z[idx]],
        })
    }

    /// 4-wide explicit lane-unrolled semi-implicit Euler kinematic integration with linear damping.
    ///
    /// Sweeps X, Y, and Z SoA columns linearly across `as_chunks::<4>()` slices so LLVM emits
    /// packed 4-lane vector instructions with zero `unsafe`, followed by an exact scalar tail for
    /// `len % 4` remainder entities.
    pub fn batch_integrate_kinematics_4wide(&mut self, dt: f32, damping: f32) {
        let n = self.len();
        if n == 0 {
            return;
        }
        let safe_dt = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };
        let safe_damping = if damping.is_finite() {
            damping.clamp(0.0, 1.0)
        } else {
            1.0
        };

        integrate_axis_4wide(
            &mut self.px[..n],
            &mut self.vx[..n],
            &self.ax[..n],
            safe_dt,
            safe_damping,
        );
        integrate_axis_4wide(
            &mut self.py[..n],
            &mut self.vy[..n],
            &self.ay[..n],
            safe_dt,
            safe_damping,
        );
        integrate_axis_4wide(
            &mut self.pz[..n],
            &mut self.vz[..n],
            &self.az[..n],
            safe_dt,
            safe_damping,
        );
    }

    /// Reference scalar kinematic integration matching [`Self::batch_integrate_kinematics_4wide`]
    /// bit-for-bit across all entity counts.
    pub fn batch_integrate_kinematics_scalar(&mut self, dt: f32, damping: f32) {
        let n = self.len();
        let safe_dt = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };
        let safe_damping = if damping.is_finite() {
            damping.clamp(0.0, 1.0)
        } else {
            1.0
        };
        for i in 0..n {
            let vx_new = (self.vx[i] + self.ax[i] * safe_dt) * safe_damping;
            let vy_new = (self.vy[i] + self.ay[i] * safe_dt) * safe_damping;
            let vz_new = (self.vz[i] + self.az[i] * safe_dt) * safe_damping;
            self.vx[i] = vx_new;
            self.vy[i] = vy_new;
            self.vz[i] = vz_new;
            self.px[i] += vx_new * safe_dt;
            self.py[i] += vy_new * safe_dt;
            self.pz[i] += vz_new * safe_dt;
        }
    }

    /// Branchless 4-wide AABB p-vertex frustum cull across 6 planes `[nx, ny, nz, d]`.
    ///
    /// Planes use the inward half-space convention `nx * x + ny * y + nz * z + d >= 0.0`.
    /// Packs `64` visibility bits per `u64` word into `out_visible_mask` (LSB = entity `0` in the
    /// 64-entity word) and returns the total count of visible entities.
    pub fn batch_frustum_cull_aabb_6planes_4wide(
        &self,
        planes: &[[f32; 4]; 6],
        out_visible_mask: &mut [u64],
    ) -> usize {
        out_visible_mask.fill(0);
        let n = self.len();
        let testable = n.min(out_visible_mask.len().saturating_mul(64));
        if testable == 0 {
            return 0;
        }

        let prep = PreparedFrustumPlanes::from_planes(planes);

        let (px_chunks, px_tail) = self.px[..testable].as_chunks::<4>();
        let (py_chunks, py_tail) = self.py[..testable].as_chunks::<4>();
        let (pz_chunks, pz_tail) = self.pz[..testable].as_chunks::<4>();
        let (hx_chunks, hx_tail) = self.half_x[..testable].as_chunks::<4>();
        let (hy_chunks, hy_tail) = self.half_y[..testable].as_chunks::<4>();
        let (hz_chunks, hz_tail) = self.half_z[..testable].as_chunks::<4>();

        let total_chunks = px_chunks.len();
        let full_words = total_chunks / 16;

        // Fast path: assemble complete 64-entity visibility words (16 x 4-wide chunks) in register.
        for (word_idx, dst) in out_visible_mask.iter_mut().take(full_words).enumerate() {
            let base = word_idx * 16;
            let mut word = 0_u64;
            for c in 0..16 {
                let ci = base + c;
                let nibble = eval_aabb_6planes_4wide(
                    &prep,
                    AabbBlock4 {
                        px: px_chunks[ci],
                        py: py_chunks[ci],
                        pz: pz_chunks[ci],
                        hx: hx_chunks[ci],
                        hy: hy_chunks[ci],
                        hz: hz_chunks[ci],
                    },
                );
                word |= nibble << (c * 4);
            }
            *dst = word;
        }

        // Remaining 4-wide chunks belonging to the final partial 64-entity word.
        let rem_base = full_words * 16;
        if rem_base < total_chunks {
            let mut word = 0_u64;
            for (c, ci) in (rem_base..total_chunks).enumerate() {
                let nibble = eval_aabb_6planes_4wide(
                    &prep,
                    AabbBlock4 {
                        px: px_chunks[ci],
                        py: py_chunks[ci],
                        pz: pz_chunks[ci],
                        hx: hx_chunks[ci],
                        hy: hy_chunks[ci],
                        hz: hz_chunks[ci],
                    },
                );
                word |= nibble << (c * 4);
            }
            out_visible_mask[full_words] = word;
        }

        // Scalar tail for `testable % 4` entities using the exact same arithmetic order.
        let tail_start = total_chunks * 4;
        for tail_offset in 0..px_tail.len() {
            let vis = eval_aabb_6planes_scalar(
                &prep,
                px_tail[tail_offset],
                py_tail[tail_offset],
                pz_tail[tail_offset],
                hx_tail[tail_offset],
                hy_tail[tail_offset],
                hz_tail[tail_offset],
            );
            let entity_idx = tail_start + tail_offset;
            out_visible_mask[entity_idx / 64] |= u64::from(vis) << (entity_idx % 64);
        }

        let used_words = testable.div_ceil(64);
        out_visible_mask[..used_words]
            .iter()
            .map(|w| w.count_ones() as usize)
            .sum()
    }

    /// Scalar reference 6-plane AABB frustum cull matching
    /// [`Self::batch_frustum_cull_aabb_6planes_4wide`] bit-for-bit.
    pub fn batch_frustum_cull_aabb_6planes_scalar(
        &self,
        planes: &[[f32; 4]; 6],
        out_visible_mask: &mut [u64],
    ) -> usize {
        out_visible_mask.fill(0);
        let n = self.len();
        let testable = n.min(out_visible_mask.len().saturating_mul(64));
        if testable == 0 {
            return 0;
        }

        let prep = PreparedFrustumPlanes::from_planes(planes);
        let mut visible_count = 0_usize;
        for idx in 0..testable {
            let vis = eval_aabb_6planes_scalar(
                &prep,
                self.px[idx],
                self.py[idx],
                self.pz[idx],
                self.half_x[idx],
                self.half_y[idx],
                self.half_z[idx],
            );
            if vis {
                out_visible_mask[idx / 64] |= 1_u64 << (idx % 64);
                visible_count += 1;
            }
        }
        visible_count
    }

    /// 4-wide explicit lane-unrolled rigid transform composition (`[f32; 16]` column-major `Mat4`).
    ///
    /// Normalizes each entity's `[qw, qx, qy, qz]` quaternion branchlessly (falling back to the
    /// identity rotation when norm squared `<= 1e-12`) and writes column-major TRS-without-scale
    /// matrices into `out_matrices`.
    pub fn batch_compose_world_mat4_4wide(&self, out_matrices: &mut [[f32; 16]]) {
        let n = self.len().min(out_matrices.len());
        if n == 0 {
            return;
        }

        let (px_c, px_t) = self.px[..n].as_chunks::<4>();
        let (py_c, py_t) = self.py[..n].as_chunks::<4>();
        let (pz_c, pz_t) = self.pz[..n].as_chunks::<4>();
        let (qw_c, qw_t) = self.qw[..n].as_chunks::<4>();
        let (qx_c, qx_t) = self.qx[..n].as_chunks::<4>();
        let (qy_c, qy_t) = self.qy[..n].as_chunks::<4>();
        let (qz_c, qz_t) = self.qz[..n].as_chunks::<4>();
        let (out_c, out_t) = out_matrices[..n].as_chunks_mut::<4>();

        for i in 0..out_c.len() {
            let px = px_c[i];
            let py = py_c[i];
            let pz = pz_c[i];
            let qw = qw_c[i];
            let qx = qx_c[i];
            let qy = qy_c[i];
            let qz = qz_c[i];

            out_c[i] = compose_mat4_4wide_chunk(px, py, pz, qw, qx, qy, qz);
        }

        for i in 0..out_t.len() {
            out_t[i] = compose_mat4_lane(
                px_t[i], py_t[i], pz_t[i], qw_t[i], qx_t[i], qy_t[i], qz_t[i],
            );
        }
    }

    /// Scalar reference matrix composition matching [`Self::batch_compose_world_mat4_4wide`]
    /// bit-for-bit.
    pub fn batch_compose_world_mat4_scalar(&self, out_matrices: &mut [[f32; 16]]) {
        let n = self.len().min(out_matrices.len());
        for (i, out) in out_matrices[..n].iter_mut().enumerate() {
            *out = compose_mat4_lane(
                self.px[i], self.py[i], self.pz[i], self.qw[i], self.qx[i], self.qy[i], self.qz[i],
            );
        }
    }
}

/// Extracts 6 normalized inward-facing frustum planes (`[nx, ny, nz, d]`) from a column-major
/// view-projection matrix using the Gribb-Hartmann method.
#[must_use]
pub fn frustum_planes_from_view_proj(vp: &[f32; 16]) -> [[f32; 4]; 6] {
    // Rows of column-major matrix `vp` (col c, row r -> vp[c * 4 + r])
    let row0 = [vp[0], vp[4], vp[8], vp[12]];
    let row1 = [vp[1], vp[5], vp[9], vp[13]];
    let row2 = [vp[2], vp[6], vp[10], vp[14]];
    let row3 = [vp[3], vp[7], vp[11], vp[15]];

    let raw = [
        // Left: row3 + row0
        [
            row3[0] + row0[0],
            row3[1] + row0[1],
            row3[2] + row0[2],
            row3[3] + row0[3],
        ],
        // Right: row3 - row0
        [
            row3[0] - row0[0],
            row3[1] - row0[1],
            row3[2] - row0[2],
            row3[3] - row0[3],
        ],
        // Bottom: row3 + row1
        [
            row3[0] + row1[0],
            row3[1] + row1[1],
            row3[2] + row1[2],
            row3[3] + row1[3],
        ],
        // Top: row3 - row1
        [
            row3[0] - row1[0],
            row3[1] - row1[1],
            row3[2] - row1[2],
            row3[3] - row1[3],
        ],
        // Near: row2 (DirectX/wgpu 0..=1 depth clip: z >= 0 -> row2 >= 0)
        row2,
        // Far: row3 - row2
        [
            row3[0] - row2[0],
            row3[1] - row2[1],
            row3[2] - row2[2],
            row3[3] - row2[3],
        ],
    ];

    let mut out = [[0.0_f32; 4]; 6];
    for (dst, src) in out.iter_mut().zip(raw.iter()) {
        let len = (src[0] * src[0] + src[1] * src[1] + src[2] * src[2]).sqrt();
        if len > 1e-12 {
            let inv = 1.0 / len;
            *dst = [src[0] * inv, src[1] * inv, src[2] * inv, src[3] * inv];
        } else {
            *dst = *src;
        }
    }
    out
}

#[inline(always)]
fn integrate_axis_4wide(p: &mut [f32], v: &mut [f32], a: &[f32], dt: f32, damping: f32) {
    let (p_chunks, p_tail) = p.as_chunks_mut::<4>();
    let (v_chunks, v_tail) = v.as_chunks_mut::<4>();
    let (a_chunks, a_tail) = a.as_chunks::<4>();

    for ((pc, vc), ac) in p_chunks
        .iter_mut()
        .zip(v_chunks.iter_mut())
        .zip(a_chunks.iter())
    {
        let v0 = (vc[0] + ac[0] * dt) * damping;
        let v1 = (vc[1] + ac[1] * dt) * damping;
        let v2 = (vc[2] + ac[2] * dt) * damping;
        let v3 = (vc[3] + ac[3] * dt) * damping;

        vc[0] = v0;
        vc[1] = v1;
        vc[2] = v2;
        vc[3] = v3;

        pc[0] += v0 * dt;
        pc[1] += v1 * dt;
        pc[2] += v2 * dt;
        pc[3] += v3 * dt;
    }

    for ((ps, vs), &acs) in p_tail.iter_mut().zip(v_tail.iter_mut()).zip(a_tail.iter()) {
        let v_new = (*vs + acs * dt) * damping;
        *vs = v_new;
        *ps += v_new * dt;
    }
}

#[derive(Clone, Copy)]
struct PreparedFrustumPlanes {
    nx: [f32; 6],
    ny: [f32; 6],
    nz: [f32; 6],
    d: [f32; 6],
    abs_nx: [f32; 6],
    abs_ny: [f32; 6],
    abs_nz: [f32; 6],
}

impl PreparedFrustumPlanes {
    #[inline]
    fn from_planes(planes: &[[f32; 4]; 6]) -> Self {
        let mut nx = [0.0_f32; 6];
        let mut ny = [0.0_f32; 6];
        let mut nz = [0.0_f32; 6];
        let mut d = [0.0_f32; 6];
        let mut abs_nx = [0.0_f32; 6];
        let mut abs_ny = [0.0_f32; 6];
        let mut abs_nz = [0.0_f32; 6];
        for i in 0..6 {
            nx[i] = planes[i][0];
            ny[i] = planes[i][1];
            nz[i] = planes[i][2];
            d[i] = planes[i][3];
            abs_nx[i] = nx[i].abs();
            abs_ny[i] = ny[i].abs();
            abs_nz[i] = nz[i].abs();
        }
        Self {
            nx,
            ny,
            nz,
            d,
            abs_nx,
            abs_ny,
            abs_nz,
        }
    }
}

#[derive(Clone, Copy)]
struct AabbBlock4 {
    px: [f32; 4],
    py: [f32; 4],
    pz: [f32; 4],
    hx: [f32; 4],
    hy: [f32; 4],
    hz: [f32; 4],
}

#[inline(always)]
fn plane_pass_4wide(planes: &PreparedFrustumPlanes, p: usize, b: AabbBlock4) -> [u32; 4] {
    let nx = planes.nx[p];
    let ny = planes.ny[p];
    let nz = planes.nz[p];
    let d = planes.d[p];
    let anx = planes.abs_nx[p];
    let any = planes.abs_ny[p];
    let anz = planes.abs_nz[p];

    let c0 = b.px[0] * nx + b.py[0] * ny + b.pz[0] * nz + d;
    let c1 = b.px[1] * nx + b.py[1] * ny + b.pz[1] * nz + d;
    let c2 = b.px[2] * nx + b.py[2] * ny + b.pz[2] * nz + d;
    let c3 = b.px[3] * nx + b.py[3] * ny + b.pz[3] * nz + d;

    let e0 = b.hx[0] * anx + b.hy[0] * any + b.hz[0] * anz;
    let e1 = b.hx[1] * anx + b.hy[1] * any + b.hz[1] * anz;
    let e2 = b.hx[2] * anx + b.hy[2] * any + b.hz[2] * anz;
    let e3 = b.hx[3] * anx + b.hy[3] * any + b.hz[3] * anz;

    [
        u32::from((c0 + e0) >= 0.0),
        u32::from((c1 + e1) >= 0.0),
        u32::from((c2 + e2) >= 0.0),
        u32::from((c3 + e3) >= 0.0),
    ]
}

#[inline(always)]
fn eval_aabb_6planes_4wide(planes: &PreparedFrustumPlanes, b: AabbBlock4) -> u64 {
    let mut pass = plane_pass_4wide(planes, 0, b);
    for p in 1..6 {
        let next = plane_pass_4wide(planes, p, b);
        pass[0] &= next[0];
        pass[1] &= next[1];
        pass[2] &= next[2];
        pass[3] &= next[3];
    }
    u64::from(pass[0] | (pass[1] << 1) | (pass[2] << 2) | (pass[3] << 3))
}

#[inline(always)]
fn eval_aabb_6planes_scalar(
    planes: &PreparedFrustumPlanes,
    px: f32,
    py: f32,
    pz: f32,
    hx: f32,
    hy: f32,
    hz: f32,
) -> bool {
    let mut pass = true;
    for p in 0..6 {
        let c = px * planes.nx[p] + py * planes.ny[p] + pz * planes.nz[p] + planes.d[p];
        let e = hx * planes.abs_nx[p] + hy * planes.abs_ny[p] + hz * planes.abs_nz[p];
        pass &= (c + e) >= 0.0;
    }
    pass
}

#[inline(always)]
fn compose_mat4_4wide_chunk(
    px: [f32; 4],
    py: [f32; 4],
    pz: [f32; 4],
    qw: [f32; 4],
    qx: [f32; 4],
    qy: [f32; 4],
    qz: [f32; 4],
) -> [[f32; 16]; 4] {
    let mut len_sq = [0.0_f32; 4];
    let mut safe_len_sq = [0.0_f32; 4];
    for k in 0..4 {
        len_sq[k] = qw[k] * qw[k] + qx[k] * qx[k] + qy[k] * qy[k] + qz[k] * qz[k];
        let valid = (len_sq[k] > 1e-12) & (len_sq[k] < 1e30);
        safe_len_sq[k] = if valid { len_sq[k] } else { 1.0 };
    }

    let mut inv_len = [0.0_f32; 4];
    for k in 0..4 {
        inv_len[k] = 1.0_f32 / safe_len_sq[k].sqrt();
    }

    let mut nw = [0.0_f32; 4];
    let mut nx = [0.0_f32; 4];
    let mut ny = [0.0_f32; 4];
    let mut nz = [0.0_f32; 4];
    for k in 0..4 {
        let valid = (len_sq[k] > 1e-12) & (len_sq[k] < 1e30);
        nw[k] = if valid { qw[k] * inv_len[k] } else { 1.0 };
        nx[k] = if valid { qx[k] * inv_len[k] } else { 0.0 };
        ny[k] = if valid { qy[k] * inv_len[k] } else { 0.0 };
        nz[k] = if valid { qz[k] * inv_len[k] } else { 0.0 };
    }

    let mut m0 = [0.0_f32; 4];
    let mut m1 = [0.0_f32; 4];
    let mut m2 = [0.0_f32; 4];
    let mut m4 = [0.0_f32; 4];
    let mut m5 = [0.0_f32; 4];
    let mut m6 = [0.0_f32; 4];
    let mut m8 = [0.0_f32; 4];
    let mut m9 = [0.0_f32; 4];
    let mut m10 = [0.0_f32; 4];

    for k in 0..4 {
        let x2 = nx[k] + nx[k];
        let y2 = ny[k] + ny[k];
        let z2 = nz[k] + nz[k];

        let xx = nx[k] * x2;
        let xy = nx[k] * y2;
        let xz = nx[k] * z2;
        let yy = ny[k] * y2;
        let yz = ny[k] * z2;
        let zz = nz[k] * z2;
        let wx = nw[k] * x2;
        let wy = nw[k] * y2;
        let wz = nw[k] * z2;

        m0[k] = 1.0 - (yy + zz);
        m1[k] = xy + wz;
        m2[k] = xz - wy;
        m4[k] = xy - wz;
        m5[k] = 1.0 - (xx + zz);
        m6[k] = yz + wx;
        m8[k] = xz + wy;
        m9[k] = yz - wx;
        m10[k] = 1.0 - (xx + yy);
    }

    [
        [
            m0[0], m1[0], m2[0], 0.0, m4[0], m5[0], m6[0], 0.0, m8[0], m9[0], m10[0], 0.0, px[0],
            py[0], pz[0], 1.0,
        ],
        [
            m0[1], m1[1], m2[1], 0.0, m4[1], m5[1], m6[1], 0.0, m8[1], m9[1], m10[1], 0.0, px[1],
            py[1], pz[1], 1.0,
        ],
        [
            m0[2], m1[2], m2[2], 0.0, m4[2], m5[2], m6[2], 0.0, m8[2], m9[2], m10[2], 0.0, px[2],
            py[2], pz[2], 1.0,
        ],
        [
            m0[3], m1[3], m2[3], 0.0, m4[3], m5[3], m6[3], 0.0, m8[3], m9[3], m10[3], 0.0, px[3],
            py[3], pz[3], 1.0,
        ],
    ]
}

#[inline(always)]
fn compose_mat4_lane(px: f32, py: f32, pz: f32, qw: f32, qx: f32, qy: f32, qz: f32) -> [f32; 16] {
    let len_sq = qw * qw + qx * qx + qy * qy + qz * qz;
    let valid = len_sq > 1e-12 && len_sq < 1e30;
    let safe_len_sq = if valid { len_sq } else { 1.0 };
    let inv_len = 1.0_f32 / safe_len_sq.sqrt();

    let nw = if valid { qw * inv_len } else { 1.0 };
    let nx = if valid { qx * inv_len } else { 0.0 };
    let ny = if valid { qy * inv_len } else { 0.0 };
    let nz = if valid { qz * inv_len } else { 0.0 };

    let x2 = nx + nx;
    let y2 = ny + ny;
    let z2 = nz + nz;

    let xx = nx * x2;
    let xy = nx * y2;
    let xz = nx * z2;
    let yy = ny * y2;
    let yz = ny * z2;
    let zz = nz * z2;
    let wx = nw * x2;
    let wy = nw * y2;
    let wz = nw * z2;

    [
        1.0 - (yy + zz),
        xy + wz,
        xz - wy,
        0.0,
        xy - wz,
        1.0 - (xx + zz),
        yz + wx,
        0.0,
        xz + wy,
        yz - wx,
        1.0 - (xx + yy),
        0.0,
        px,
        py,
        pz,
        1.0,
    ]
}

// ============================================================================
// Part 2: O(1) Arc-Paged Copy-on-Write (CoW) Multiverse World Forker (#263–#271)
// ============================================================================

/// Fixed-size 64-byte deterministic entity snapshot stored inside [`MultiversePage64`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MultiverseEntityState {
    pub entity_id: u64,
    pub position: [f32; 3],
    pub velocity: [f32; 3],
    pub acceleration: [f32; 3],
    pub stamina: f32,
    pub hp: i32,
    pub max_hp: i32,
    pub flags: u32,
    pub active: bool,
}

impl Default for MultiverseEntityState {
    fn default() -> Self {
        Self {
            entity_id: 0,
            position: [0.0, 0.0, 0.0],
            velocity: [0.0, 0.0, 0.0],
            acceleration: [0.0, 0.0, 0.0],
            stamina: 100.0,
            hp: 100,
            max_hp: 100,
            flags: 0,
            active: false,
        }
    }
}

impl MultiverseEntityState {
    /// Returns `true` when this entity has non-zero linear velocity or acceleration.
    #[inline]
    #[must_use]
    pub fn has_motion(&self) -> bool {
        self.active
            && (self.velocity[0] != 0.0
                || self.velocity[1] != 0.0
                || self.velocity[2] != 0.0
                || self.acceleration[0] != 0.0
                || self.acceleration[1] != 0.0
                || self.acceleration[2] != 0.0)
    }

    #[inline]
    fn bit_eq(&self, other: &Self) -> bool {
        self.entity_id == other.entity_id
            && self.position[0].to_bits() == other.position[0].to_bits()
            && self.position[1].to_bits() == other.position[1].to_bits()
            && self.position[2].to_bits() == other.position[2].to_bits()
            && self.velocity[0].to_bits() == other.velocity[0].to_bits()
            && self.velocity[1].to_bits() == other.velocity[1].to_bits()
            && self.velocity[2].to_bits() == other.velocity[2].to_bits()
            && self.acceleration[0].to_bits() == other.acceleration[0].to_bits()
            && self.acceleration[1].to_bits() == other.acceleration[1].to_bits()
            && self.acceleration[2].to_bits() == other.acceleration[2].to_bits()
            && self.stamina.to_bits() == other.stamina.to_bits()
            && self.hp == other.hp
            && self.max_hp == other.max_hp
            && self.flags == other.flags
            && self.active == other.active
    }
}

/// Immutable-by-default 64-entity cache page (`~4 KiB`) shared via `Arc` across forked timelines.
///
/// Only when an entity inside this page is mutated via [`MultiverseCowWorld::mutate_entity`]
/// does `Arc::make_mut` detach and copy this 64-entity block, leaving all untouched world pages
/// zero-copy shared.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiversePage64 {
    pub entries: [MultiverseEntityState; MULTIVERSE_PAGE_SIZE],
    pub occupied_mask: u64,
}

impl Default for MultiversePage64 {
    fn default() -> Self {
        Self {
            entries: [MultiverseEntityState::default(); MULTIVERSE_PAGE_SIZE],
            occupied_mask: 0,
        }
    }
}

impl MultiversePage64 {
    /// Returns `true` if `slot` (`0..64`) is marked occupied.
    #[inline]
    #[must_use]
    pub const fn is_occupied(&self, slot: usize) -> bool {
        slot < MULTIVERSE_PAGE_SIZE && (self.occupied_mask & (1_u64 << slot)) != 0
    }

    /// Number of occupied entities in this 64-slot page.
    #[inline]
    #[must_use]
    pub const fn occupied_count(&self) -> usize {
        self.occupied_mask.count_ones() as usize
    }

    /// Checks read-only whether any entity in this page has active motion (`vel != 0 || acc != 0`).
    #[inline]
    #[must_use]
    pub fn any_moving_entity(&self) -> bool {
        let mut mask = self.occupied_mask;
        while mask != 0 {
            let slot = mask.trailing_zeros() as usize;
            if self.entries[slot].has_motion() {
                return true;
            }
            mask &= mask - 1;
        }
        false
    }
}

/// Deterministic action applied during [`MultiverseCowWorld::step_branch_deterministic`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum MultiverseAction {
    /// Advances tick & integrates only pages containing moving entities without applying external impulses.
    Noop,
    /// Adds `delta_vel` to `entity_idx`'s velocity (detaching only its owning 64-entity page) and integrates moving pages.
    ImpulseEntity {
        entity_idx: usize,
        delta_vel: [f32; 3],
    },
    /// Sets `entity_idx`'s acceleration and optional stamina delta, detaching only its owning page.
    SetEntityControl {
        entity_idx: usize,
        acceleration: [f32; 3],
        stamina_delta: f32,
        flags_or: u32,
    },
    /// Applies melee/projectile damage to `entity_idx`, clamping HP at `0`.
    DamageEntity { entity_idx: usize, damage: i32 },
    /// Applies a deterministic sequence of sub-actions within the same tick.
    Batch(Vec<MultiverseAction>),
}

/// Copy-on-Write (`CoW`) multiverse simulation world stored as `Arc<MultiversePage64>` pages.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiverseCowWorld {
    pages: Vec<Arc<MultiversePage64>>,
    /// Bitset tracking pages that have been mutated or contain active motion (`1` bit per page).
    moving_page_words: Vec<u64>,
    entity_count: usize,
    pub tick: u64,
    pub rng_seed: u64,
    pub dt: f32,
    pub damping: f32,
}

impl Default for MultiverseCowWorld {
    fn default() -> Self {
        Self::new(0xDEAD_BEEF_CAFE_BABE)
    }
}

impl MultiverseCowWorld {
    /// Creates an empty CoW multiverse world with deterministic RNG seed and `60 Hz` step `dt`.
    #[must_use]
    pub fn new(rng_seed: u64) -> Self {
        Self {
            pages: Vec::new(),
            moving_page_words: Vec::new(),
            entity_count: 0,
            tick: 0,
            rng_seed,
            dt: 1.0 / 60.0,
            damping: 0.98,
        }
    }

    /// Materializes a CoW world from an initial slice of [`MultiverseEntityState`] records,
    /// packing `64` entities per `Arc<MultiversePage64>`.
    #[must_use]
    pub fn from_entities(entities: &[MultiverseEntityState], rng_seed: u64) -> Self {
        let num_pages = entities.len().div_ceil(MULTIVERSE_PAGE_SIZE);
        let mut pages = Vec::with_capacity(num_pages);
        let mut moving_page_words = vec![0_u64; num_pages.div_ceil(64)];
        for (page_idx, chunk) in entities.chunks(MULTIVERSE_PAGE_SIZE).enumerate() {
            let mut page = MultiversePage64::default();
            let mut any_motion = false;
            for (slot, &ent) in chunk.iter().enumerate() {
                page.entries[slot] = ent;
                page.occupied_mask |= 1_u64 << slot;
                any_motion |= ent.has_motion();
            }
            if any_motion {
                moving_page_words[page_idx / 64] |= 1_u64 << (page_idx % 64);
            }
            pages.push(Arc::new(page));
        }
        Self {
            pages,
            moving_page_words,
            entity_count: entities.len(),
            tick: 0,
            rng_seed,
            dt: 1.0 / 60.0,
            damping: 0.98,
        }
    }

    /// Total entity capacity/count registered in this world.
    #[inline]
    #[must_use]
    pub const fn entity_count(&self) -> usize {
        self.entity_count
    }

    /// Total number of `64`-entity pages in the page directory (`N / 64` rounded up).
    #[inline]
    #[must_use]
    pub fn page_count(&self) -> usize {
        self.pages.len()
    }

    /// Returns a read-only reference to the page directory for zero-copy inspection and `Arc::ptr_eq` checks.
    #[inline]
    #[must_use]
    pub fn pages(&self) -> &[Arc<MultiversePage64>] {
        &self.pages
    }

    /// `O(1)`-entity-copy multiverse fork: clones only the `Vec<Arc<MultiversePage64>>` directory
    /// (`O(N / 64)` atomic refcount increments, zero `4 KiB` page copies).
    #[inline]
    #[must_use]
    pub fn fork(&self) -> Self {
        Self {
            pages: self.pages.clone(),
            moving_page_words: self.moving_page_words.clone(),
            entity_count: self.entity_count,
            tick: self.tick,
            rng_seed: self.rng_seed,
            dt: self.dt,
            damping: self.damping,
        }
    }

    #[inline]
    fn mark_page_potentially_moving(&mut self, page_idx: usize) {
        let word_idx = page_idx / 64;
        if word_idx >= self.moving_page_words.len() {
            self.moving_page_words.resize(word_idx + 1, 0);
        }
        self.moving_page_words[word_idx] |= 1_u64 << (page_idx % 64);
    }

    /// Appends a new entity to the tail page (detaching only the last page via `Arc::make_mut` or
    /// allocating a new page when crossing a 64-entity boundary) and returns its dense index.
    pub fn push_entity(&mut self, state: MultiverseEntityState) -> usize {
        let idx = self.entity_count;
        let page_idx = idx / MULTIVERSE_PAGE_SIZE;
        let slot_idx = idx % MULTIVERSE_PAGE_SIZE;
        if page_idx >= self.pages.len() {
            self.pages.push(Arc::new(MultiversePage64::default()));
        }
        let page = Arc::make_mut(&mut self.pages[page_idx]);
        page.entries[slot_idx] = state;
        page.occupied_mask |= 1_u64 << slot_idx;
        if state.has_motion() {
            self.mark_page_potentially_moving(page_idx);
        }
        self.entity_count += 1;
        idx
    }

    /// Read-only access to entity `idx` with zero page copying.
    #[inline]
    #[must_use]
    pub fn get_entity(&self, idx: usize) -> Option<&MultiverseEntityState> {
        if idx >= self.entity_count {
            return None;
        }
        let page_idx = idx / MULTIVERSE_PAGE_SIZE;
        let slot_idx = idx % MULTIVERSE_PAGE_SIZE;
        let page = self.pages.get(page_idx)?;
        if page.is_occupied(slot_idx) {
            Some(&page.entries[slot_idx])
        } else {
            None
        }
    }

    /// Copy-on-Write mutable handle to entity `idx`.
    ///
    /// Uses `Arc::make_mut(&mut self.pages[page_idx])` so **only** the single 64-entity page
    /// owning `idx` is detached and copied when shared; all other world pages remain untouched
    /// (`Arc::ptr_eq` stays `true`).
    #[inline]
    pub fn mutate_entity(&mut self, idx: usize) -> Option<&mut MultiverseEntityState> {
        if idx >= self.entity_count {
            return None;
        }
        let page_idx = idx / MULTIVERSE_PAGE_SIZE;
        let slot_idx = idx % MULTIVERSE_PAGE_SIZE;
        self.mark_page_potentially_moving(page_idx);
        let page = Arc::make_mut(&mut self.pages[page_idx]);
        page.occupied_mask |= 1_u64 << slot_idx;
        Some(&mut page.entries[slot_idx])
    }

    /// Counts how many `64`-entity pages are pointer-identical (`Arc::ptr_eq`) between `self` and `other`.
    #[must_use]
    pub fn shared_page_count(&self, other: &Self) -> usize {
        self.pages
            .iter()
            .zip(other.pages.iter())
            .filter(|(a, b)| Arc::ptr_eq(a, b))
            .count()
    }

    /// Returns the fraction in `[0.0, 1.0]` of pages shared via `Arc::ptr_eq` with `other`.
    #[must_use]
    pub fn shared_page_ratio(&self, other: &Self) -> f32 {
        let total = self.pages.len().max(other.pages.len());
        if total == 0 {
            return 1.0;
        }
        (self.shared_page_count(other) as f32) / (total as f32)
    }

    /// Applies `action` and advances deterministic simulation by `ticks` steps.
    ///
    /// Preserves zero-copy CoW sharing on static/sleeping pages: uses `moving_page_words` bitset
    /// to visit only pages flagged with active motion in `O(active_pages)` time, only calling
    /// `Arc::make_mut` on pages targeted by `action` or containing moving actors.
    pub fn step_branch_deterministic(&mut self, ticks: u64, action: &MultiverseAction) {
        self.apply_action_once(action);
        let safe_dt = if self.dt.is_finite() && self.dt > 0.0 {
            self.dt
        } else {
            0.0
        };
        let safe_damping = if self.damping.is_finite() {
            self.damping.clamp(0.0, 1.0)
        } else {
            1.0
        };

        for _ in 0..ticks {
            self.tick = self.tick.saturating_add(1);
            self.rng_seed = splitmix64_next(self.rng_seed ^ self.tick);

            for word_idx in 0..self.moving_page_words.len() {
                let mut active_bits = self.moving_page_words[word_idx];
                while active_bits != 0 {
                    let bit = active_bits.trailing_zeros() as usize;
                    active_bits &= active_bits - 1;
                    let page_idx = word_idx * 64 + bit;
                    if page_idx >= self.pages.len() {
                        self.moving_page_words[word_idx] &= !(1_u64 << bit);
                        continue;
                    }
                    if !self.pages[page_idx].any_moving_entity() {
                        self.moving_page_words[word_idx] &= !(1_u64 << bit);
                        continue;
                    }
                    let page = Arc::make_mut(&mut self.pages[page_idx]);
                    let mut mask = page.occupied_mask;
                    while mask != 0 {
                        let slot = mask.trailing_zeros() as usize;
                        let ent = &mut page.entries[slot];
                        if ent.has_motion() {
                            ent.velocity[0] =
                                (ent.velocity[0] + ent.acceleration[0] * safe_dt) * safe_damping;
                            ent.velocity[1] =
                                (ent.velocity[1] + ent.acceleration[1] * safe_dt) * safe_damping;
                            ent.velocity[2] =
                                (ent.velocity[2] + ent.acceleration[2] * safe_dt) * safe_damping;
                            ent.position[0] += ent.velocity[0] * safe_dt;
                            ent.position[1] += ent.velocity[1] * safe_dt;
                            ent.position[2] += ent.velocity[2] * safe_dt;
                        }
                        mask &= mask - 1;
                    }
                }
            }
        }
    }

    fn apply_action_once(&mut self, action: &MultiverseAction) {
        match action {
            MultiverseAction::Noop => {}
            MultiverseAction::ImpulseEntity {
                entity_idx,
                delta_vel,
            } => {
                if let Some(ent) = self.mutate_entity(*entity_idx) {
                    ent.active = true;
                    ent.velocity[0] += delta_vel[0];
                    ent.velocity[1] += delta_vel[1];
                    ent.velocity[2] += delta_vel[2];
                }
            }
            MultiverseAction::SetEntityControl {
                entity_idx,
                acceleration,
                stamina_delta,
                flags_or,
            } => {
                if let Some(ent) = self.mutate_entity(*entity_idx) {
                    ent.active = true;
                    ent.acceleration = *acceleration;
                    ent.stamina = (ent.stamina + *stamina_delta).clamp(0.0, 100.0);
                    ent.flags |= *flags_or;
                }
            }
            MultiverseAction::DamageEntity { entity_idx, damage } => {
                if let Some(ent) = self.mutate_entity(*entity_idx) {
                    ent.hp = (ent.hp - *damage).max(0);
                }
            }
            MultiverseAction::Batch(actions) => {
                for sub in actions {
                    self.apply_action_once(sub);
                }
            }
        }
    }

    /// Exports entity kinematics and positions into a [`SimdSoaTransformArena`] for SIMD culling/rendering.
    pub fn export_to_simd_arena(
        &self,
        arena: &mut SimdSoaTransformArena,
        default_half_extent: f32,
    ) {
        arena.clear();
        arena.reserve(self.entity_count);
        let half = [default_half_extent; 3];
        for page in &self.pages {
            let mut mask = page.occupied_mask;
            while mask != 0 {
                let slot = mask.trailing_zeros() as usize;
                let ent = &page.entries[slot];
                arena.push_entity(SimdSoaEntityInput {
                    position: ent.position,
                    velocity: ent.velocity,
                    acceleration: ent.acceleration,
                    quat_wxyz: [1.0, 0.0, 0.0, 0.0],
                    half_extents: half,
                });
                mask &= mask - 1;
            }
        }
    }

    /// Computes a deterministic 64-bit FNV-1a state hash across tick, RNG seed, and all occupied entities.
    #[must_use]
    pub fn state_hash(&self) -> u64 {
        let mut h = DeterministicStateHasher::new();
        h.write_u64(self.tick);
        h.write_u64(self.rng_seed);
        h.write_u64(self.entity_count as u64);
        for (page_idx, page) in self.pages.iter().enumerate() {
            h.write_u64(page_idx as u64);
            h.write_u64(page.occupied_mask);
            let mut mask = page.occupied_mask;
            while mask != 0 {
                let slot = mask.trailing_zeros() as usize;
                let ent = &page.entries[slot];
                h.write_u64(ent.entity_id);
                for c in ent.position {
                    h.write_f64(f64::from(c));
                }
                for c in ent.velocity {
                    h.write_f64(f64::from(c));
                }
                for c in ent.acceleration {
                    h.write_f64(f64::from(c));
                }
                h.write_f64(f64::from(ent.stamina));
                h.write_u64(ent.hp as i64 as u64);
                h.write_u64(ent.max_hp as i64 as u64);
                h.write_u64(u64::from(ent.flags));
                h.write_u64(u64::from(ent.active));
                mask &= mask - 1;
            }
        }
        h.finish()
    }
}

/// Entity-level timeline difference detected between two multiverse branches.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TimelineEntityDelta {
    pub entity_index: usize,
    pub entity_id: u64,
    pub before: Option<MultiverseEntityState>,
    pub after: Option<MultiverseEntityState>,
}

/// Telemetry counters describing `O(1)` page skips during [`diff_timelines_with_stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimelineDiffStats {
    pub total_pages_compared: usize,
    pub pages_skipped_o1: usize,
    pub pages_scanned: usize,
    pub entities_changed: usize,
}

/// Computes exact per-entity differences between two multiverse worlds, skipping pointer-identical
/// `Arc::ptr_eq` 64-entity pages in `O(1)`.
#[must_use]
pub fn diff_timelines(
    branch_a: &MultiverseCowWorld,
    branch_b: &MultiverseCowWorld,
) -> Vec<TimelineEntityDelta> {
    diff_timelines_with_stats(branch_a, branch_b).0
}

/// Same as [`diff_timelines`], also returning [`TimelineDiffStats`] confirming how many
/// 64-entity pages were skipped in `O(1)` via `Arc::ptr_eq`.
#[must_use]
pub fn diff_timelines_with_stats(
    branch_a: &MultiverseCowWorld,
    branch_b: &MultiverseCowWorld,
) -> (Vec<TimelineEntityDelta>, TimelineDiffStats) {
    let max_pages = branch_a.page_count().max(branch_b.page_count());
    let mut deltas = Vec::new();
    let mut stats = TimelineDiffStats {
        total_pages_compared: max_pages,
        ..TimelineDiffStats::default()
    };

    for page_idx in 0..max_pages {
        let pa = branch_a.pages.get(page_idx);
        let pb = branch_b.pages.get(page_idx);

        match (pa, pb) {
            (Some(a), Some(b)) => {
                // O(1) pointer check skips all untouched pages across both timelines!
                if Arc::ptr_eq(a, b) {
                    stats.pages_skipped_o1 += 1;
                    continue;
                }
                stats.pages_scanned += 1;
                let union_mask = a.occupied_mask | b.occupied_mask;
                let mut mask = union_mask;
                while mask != 0 {
                    let slot = mask.trailing_zeros() as usize;
                    let occ_a = a.is_occupied(slot);
                    let occ_b = b.is_occupied(slot);
                    let before = if occ_a { Some(a.entries[slot]) } else { None };
                    let after = if occ_b { Some(b.entries[slot]) } else { None };
                    let changed = match (before, after) {
                        (Some(sa), Some(sb)) => !sa.bit_eq(&sb),
                        (None, None) => false,
                        _ => true,
                    };
                    if changed {
                        let entity_id = after.or(before).map_or(0, |s| s.entity_id);
                        deltas.push(TimelineEntityDelta {
                            entity_index: page_idx * MULTIVERSE_PAGE_SIZE + slot,
                            entity_id,
                            before,
                            after,
                        });
                    }
                    mask &= mask - 1;
                }
            }
            (Some(a), None) => {
                stats.pages_scanned += 1;
                let mut mask = a.occupied_mask;
                while mask != 0 {
                    let slot = mask.trailing_zeros() as usize;
                    let ent = a.entries[slot];
                    deltas.push(TimelineEntityDelta {
                        entity_index: page_idx * MULTIVERSE_PAGE_SIZE + slot,
                        entity_id: ent.entity_id,
                        before: Some(ent),
                        after: None,
                    });
                    mask &= mask - 1;
                }
            }
            (None, Some(b)) => {
                stats.pages_scanned += 1;
                let mut mask = b.occupied_mask;
                while mask != 0 {
                    let slot = mask.trailing_zeros() as usize;
                    let ent = b.entries[slot];
                    deltas.push(TimelineEntityDelta {
                        entity_index: page_idx * MULTIVERSE_PAGE_SIZE + slot,
                        entity_id: ent.entity_id,
                        before: None,
                        after: Some(ent),
                    });
                    mask &= mask - 1;
                }
            }
            (None, None) => {}
        }
    }

    stats.entities_changed = deltas.len();
    (deltas, stats)
}

/// Unique branch identifier within [`MultiverseTreeManager`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct BranchId(pub u64);

/// Errors returned by [`MultiverseTreeManager`].
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum MultiverseError {
    #[error("branch {0:?} not found in multiverse tree")]
    BranchNotFound(BranchId),
}

/// Metadata + CoW world handle stored per branch inside [`MultiverseTreeManager`].
#[derive(Clone, Debug, PartialEq)]
pub struct MultiverseBranchNode {
    pub id: BranchId,
    pub parent: Option<BranchId>,
    pub label: String,
    pub world: MultiverseCowWorld,
}

/// Receipt emitted by [`MultiverseTreeManager::collapse_reality_to_branch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RealityCollapseReceipt {
    pub collapsed_from: BranchId,
    pub collapsed_to: BranchId,
    pub pruned_branches: usize,
    pub final_tick: u64,
    pub final_state_hash: u64,
}

/// Multi-branch multiverse timeline manager supporting speculative `O(1)` CoW forks,
/// timeline diffing, and atomic reality collapse (`#263–#271`).
#[derive(Clone, Debug)]
pub struct MultiverseTreeManager {
    active_branch: BranchId,
    next_branch_id: u64,
    branches: BTreeMap<BranchId, MultiverseBranchNode>,
}

impl Default for MultiverseTreeManager {
    fn default() -> Self {
        Self::new(MultiverseCowWorld::default())
    }
}

impl MultiverseTreeManager {
    /// Initializes a multiverse tree with `initial_world` on canonical root branch `BranchId(0)`.
    #[must_use]
    pub fn new(initial_world: MultiverseCowWorld) -> Self {
        let root_id = BranchId(0);
        let mut branches = BTreeMap::new();
        branches.insert(
            root_id,
            MultiverseBranchNode {
                id: root_id,
                parent: None,
                label: "canonical".into(),
                world: initial_world,
            },
        );
        Self {
            active_branch: root_id,
            next_branch_id: 1,
            branches,
        }
    }

    /// Returns the currently active canonical [`BranchId`].
    #[inline]
    #[must_use]
    pub const fn active_branch_id(&self) -> BranchId {
        self.active_branch
    }

    /// Total number of live branches currently tracked in the multiverse tree.
    #[inline]
    #[must_use]
    pub fn branch_count(&self) -> usize {
        self.branches.len()
    }

    /// Read-only reference to the active canonical world.
    #[must_use]
    pub fn active_world(&self) -> &MultiverseCowWorld {
        &self.branches[&self.active_branch].world
    }

    /// Mutable reference to the active canonical world.
    #[must_use]
    pub fn active_world_mut(&mut self) -> &mut MultiverseCowWorld {
        &mut self
            .branches
            .get_mut(&self.active_branch)
            .expect("active branch must always exist")
            .world
    }

    /// Looks up a branch world by `id`.
    #[must_use]
    pub fn get_branch(&self, id: BranchId) -> Option<&MultiverseCowWorld> {
        self.branches.get(&id).map(|b| &b.world)
    }

    /// Mutably looks up a branch world by `id`.
    #[must_use]
    pub fn get_branch_mut(&mut self, id: BranchId) -> Option<&mut MultiverseCowWorld> {
        self.branches.get_mut(&id).map(|b| &mut b.world)
    }

    /// Forks a new speculative branch from `parent_id` via `O(N / 64)` `Arc` directory clone.
    pub fn fork_branch(
        &mut self,
        parent_id: BranchId,
        label: impl Into<String>,
    ) -> Result<BranchId, MultiverseError> {
        let forked_world = self
            .branches
            .get(&parent_id)
            .ok_or(MultiverseError::BranchNotFound(parent_id))?
            .world
            .fork();
        let id = BranchId(self.next_branch_id);
        self.next_branch_id += 1;
        self.branches.insert(
            id,
            MultiverseBranchNode {
                id,
                parent: Some(parent_id),
                label: label.into(),
                world: forked_world,
            },
        );
        Ok(id)
    }

    /// Forks `count` speculative parallel branches from `parent_id`.
    pub fn fork_many(
        &mut self,
        parent_id: BranchId,
        count: usize,
        prefix: &str,
    ) -> Result<Vec<BranchId>, MultiverseError> {
        let mut ids = Vec::with_capacity(count);
        for i in 0..count {
            ids.push(self.fork_branch(parent_id, format!("{prefix}_{i}"))?);
        }
        Ok(ids)
    }

    /// Steps a specific branch deterministically for `ticks` under `action` without hashing all pages,
    /// returning the branch's new simulation `tick`.
    pub fn step_branch_ticks(
        &mut self,
        branch_id: BranchId,
        ticks: u64,
        action: &MultiverseAction,
    ) -> Result<u64, MultiverseError> {
        let node = self
            .branches
            .get_mut(&branch_id)
            .ok_or(MultiverseError::BranchNotFound(branch_id))?;
        node.world.step_branch_deterministic(ticks, action);
        Ok(node.world.tick)
    }

    /// Steps a specific branch deterministically for `ticks` under `action`, returning its state hash.
    pub fn step_branch_deterministic(
        &mut self,
        branch_id: BranchId,
        ticks: u64,
        action: &MultiverseAction,
    ) -> Result<u64, MultiverseError> {
        let node = self
            .branches
            .get_mut(&branch_id)
            .ok_or(MultiverseError::BranchNotFound(branch_id))?;
        node.world.step_branch_deterministic(ticks, action);
        Ok(node.world.state_hash())
    }

    /// Diffs two live branches in the multiverse tree, skipping `Arc::ptr_eq` pages in `O(1)`.
    pub fn diff_branches(
        &self,
        branch_a: BranchId,
        branch_b: BranchId,
    ) -> Result<Vec<TimelineEntityDelta>, MultiverseError> {
        Ok(self.diff_branches_with_stats(branch_a, branch_b)?.0)
    }

    /// Diffs two live branches with telemetry confirming `O(1)` skipped pages.
    pub fn diff_branches_with_stats(
        &self,
        branch_a: BranchId,
        branch_b: BranchId,
    ) -> Result<(Vec<TimelineEntityDelta>, TimelineDiffStats), MultiverseError> {
        let a = self
            .get_branch(branch_a)
            .ok_or(MultiverseError::BranchNotFound(branch_a))?;
        let b = self
            .get_branch(branch_b)
            .ok_or(MultiverseError::BranchNotFound(branch_b))?;
        Ok(diff_timelines_with_stats(a, b))
    }

    /// Collapses reality onto `branch_id` (promoting it to canonical reality and pruning all
    /// superseded speculative sibling timelines).
    pub fn collapse_reality_to_branch(
        &mut self,
        branch_id: BranchId,
    ) -> Result<RealityCollapseReceipt, MultiverseError> {
        let mut chosen = self
            .branches
            .remove(&branch_id)
            .ok_or(MultiverseError::BranchNotFound(branch_id))?;
        let prev_active = self.active_branch;
        let pruned_branches = self.branches.len();
        self.branches.clear();

        chosen.parent = None;
        let final_tick = chosen.world.tick;
        let final_state_hash = chosen.world.state_hash();
        self.branches.insert(branch_id, chosen);
        self.active_branch = branch_id;

        Ok(RealityCollapseReceipt {
            collapsed_from: prev_active,
            collapsed_to: branch_id,
            pruned_branches,
            final_tick,
            final_state_hash,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::{EulerRot, Mat4, Quat, Vec3};

    fn make_test_arena(count: usize) -> SimdSoaTransformArena {
        let mut arena = SimdSoaTransformArena::with_capacity(count);
        for i in 0..count {
            let f = i as f32;
            let angle = (f * 0.013) % std::f32::consts::TAU;
            let q = Quat::from_euler(EulerRot::YXZ, angle, angle * 0.5, -angle * 0.25);
            arena.push_entity(SimdSoaEntityInput {
                position: [
                    ((i % 100) as f32) - 50.0,
                    ((i % 17) as f32) * 0.5 - 4.0,
                    -10.0 - ((i % 40) as f32),
                ],
                velocity: [
                    (f * 0.07).sin() * 4.0,
                    (f * 0.11).cos() * 2.0,
                    (f * 0.03).sin() * 3.0,
                ],
                acceleration: [0.1, -9.81, -0.05],
                quat_wxyz: [q.w, q.x, q.y, q.z],
                half_extents: [0.5 + (i % 3) as f32 * 0.25, 0.75, 0.5],
            });
        }
        arena
    }

    fn perspective_frustum_planes() -> [[f32; 4]; 6] {
        // Right-handed 0..=1 depth perspective matrix + right-handed look-at view matrix.
        let fov_y = 60.0_f32.to_radians();
        let aspect = 16.0_f32 / 9.0_f32;
        let z_near = 0.5_f32;
        let z_far = 60.0_f32;
        let f = 1.0_f32 / (0.5_f32 * fov_y).tan();
        let r = z_far / (z_near - z_far);
        let proj = Mat4::from_cols_array(&[
            f / aspect,
            0.0,
            0.0,
            0.0,
            0.0,
            f,
            0.0,
            0.0,
            0.0,
            0.0,
            r,
            -1.0,
            0.0,
            0.0,
            r * z_near,
            0.0,
        ]);

        let eye = Vec3::new(0.0, 2.0, 10.0);
        let center = Vec3::new(0.0, 0.0, -20.0);
        let fwd = (center - eye).normalize();
        let side = fwd.cross(Vec3::Y).normalize();
        let up = side.cross(fwd);
        let view = Mat4::from_cols_array(&[
            side.x,
            up.x,
            -fwd.x,
            0.0,
            side.y,
            up.y,
            -fwd.y,
            0.0,
            side.z,
            up.z,
            -fwd.z,
            0.0,
            -side.dot(eye),
            -up.dot(eye),
            fwd.dot(eye),
            1.0,
        ]);
        let vp = (proj * view).to_cols_array();
        frustum_planes_from_view_proj(&vp)
    }

    fn make_cow_entities(count: usize) -> Vec<MultiverseEntityState> {
        (0..count)
            .map(|i| MultiverseEntityState {
                entity_id: (i as u64) + 1,
                position: [i as f32 * 0.5, 0.0, 0.0],
                velocity: [0.0, 0.0, 0.0],
                acceleration: [0.0, 0.0, 0.0],
                stamina: 100.0,
                hp: 100,
                max_hp: 100,
                flags: 0,
                active: true,
            })
            .collect()
    }

    #[test]
    fn test_01_simd_kinematics_4wide_matches_scalar_bit_exact_1003_and_10000() {
        for &count in &[1_003_usize, 10_000_usize] {
            let mut simd = make_test_arena(count);
            let mut scalar = simd.clone();

            for _ in 0..5 {
                simd.batch_integrate_kinematics_4wide(1.0 / 60.0, 0.985);
                scalar.batch_integrate_kinematics_scalar(1.0 / 60.0, 0.985);
            }

            assert_eq!(simd.len(), count);
            for i in 0..count {
                assert_eq!(
                    simd.px[i].to_bits(),
                    scalar.px[i].to_bits(),
                    "px mismatch at {i}"
                );
                assert_eq!(
                    simd.py[i].to_bits(),
                    scalar.py[i].to_bits(),
                    "py mismatch at {i}"
                );
                assert_eq!(
                    simd.pz[i].to_bits(),
                    scalar.pz[i].to_bits(),
                    "pz mismatch at {i}"
                );
                assert_eq!(
                    simd.vx[i].to_bits(),
                    scalar.vx[i].to_bits(),
                    "vx mismatch at {i}"
                );
                assert_eq!(
                    simd.vy[i].to_bits(),
                    scalar.vy[i].to_bits(),
                    "vy mismatch at {i}"
                );
                assert_eq!(
                    simd.vz[i].to_bits(),
                    scalar.vz[i].to_bits(),
                    "vz mismatch at {i}"
                );
            }
        }
    }

    #[test]
    fn test_02_simd_frustum_cull_4wide_matches_scalar_bit_exact_1003_and_10000() {
        let planes = perspective_frustum_planes();
        for &count in &[1_usize, 3, 63, 64, 65, 1_003, 10_000] {
            let arena = make_test_arena(count);
            let words = count.div_ceil(64);
            let mut mask_4wide = vec![u64::MAX; words];
            let mut mask_scalar = vec![u64::MAX; words];

            let vis_4wide = arena.batch_frustum_cull_aabb_6planes_4wide(&planes, &mut mask_4wide);
            let vis_scalar =
                arena.batch_frustum_cull_aabb_6planes_scalar(&planes, &mut mask_scalar);

            assert_eq!(
                vis_4wide, vis_scalar,
                "visible count mismatch for n={count}"
            );
            assert_eq!(mask_4wide, mask_scalar, "bitmask mismatch for n={count}");
            assert!(vis_4wide > 0 && vis_4wide < count || count < 10);
        }
    }

    #[test]
    fn test_03_simd_frustum_cull_p_vertex_boundary_precision() {
        // Box spanning x=[-1, 1], y=[-1, 1], z=[-1, 1] tested against right-plane x <= 0 (-x >= 0)
        //Wait: plane -x - 0.5 >= 0 means x <= -0.5. AABB at px=0.2, hx=0.8 spans [-0.6, 1.0] -> overlaps!
        let mut arena = SimdSoaTransformArena::new();
        arena.push_entity(SimdSoaEntityInput {
            position: [0.2, 0.0, 0.0],
            half_extents: [0.8, 0.5, 0.5],
            ..Default::default()
        });
        // AABB at px=0.2, hx=0.5 spans [-0.3, 0.7] -> strictly > -0.5 -> culled!
        arena.push_entity(SimdSoaEntityInput {
            position: [0.2, 0.0, 0.0],
            half_extents: [0.5, 0.5, 0.5],
            ..Default::default()
        });

        let open_plane = [0.0, 0.0, 1.0, 100.0];
        let planes = [
            [-1.0, 0.0, 0.0, -0.5], // x <= -0.5
            open_plane,
            open_plane,
            open_plane,
            open_plane,
            open_plane,
        ];
        let mut mask = [0_u64; 1];
        let count = arena.batch_frustum_cull_aabb_6planes_4wide(&planes, &mut mask);
        assert_eq!(count, 1);
        assert_eq!(mask[0], 0b01);
    }

    #[test]
    fn test_04_simd_compose_world_mat4_4wide_matches_scalar_and_bevy_math() {
        let count = 1_003;
        let mut arena = make_test_arena(count);
        // Inject one degenerate zero quaternion to test branchless identity fallback.
        arena.qw[7] = 0.0;
        arena.qx[7] = 0.0;
        arena.qy[7] = 0.0;
        arena.qz[7] = 0.0;

        let mut mats_4wide = vec![[0.0_f32; 16]; count];
        let mut mats_scalar = vec![[0.0_f32; 16]; count];

        arena.batch_compose_world_mat4_4wide(&mut mats_4wide);
        arena.batch_compose_world_mat4_scalar(&mut mats_scalar);

        for i in 0..count {
            for k in 0..16 {
                assert_eq!(
                    mats_4wide[i][k].to_bits(),
                    mats_scalar[i][k].to_bits(),
                    "mat4 bit mismatch at entity {i} col {k}"
                );
            }
            if i != 7 {
                let q =
                    Quat::from_xyzw(arena.qx[i], arena.qy[i], arena.qz[i], arena.qw[i]).normalize();
                let p = Vec3::new(arena.px[i], arena.py[i], arena.pz[i]);
                let expected = Mat4::from_rotation_translation(q, p).to_cols_array();
                for k in 0..16 {
                    assert!(
                        (mats_4wide[i][k] - expected[k]).abs() < 1e-5,
                        "bevy_math mismatch at {i}[{k}]: got {} expected {}",
                        mats_4wide[i][k],
                        expected[k]
                    );
                }
            }
        }
        // Entity 7 fallback must be pure translation with identity rotation.
        assert_eq!(mats_4wide[7][0], 1.0);
        assert_eq!(mats_4wide[7][5], 1.0);
        assert_eq!(mats_4wide[7][10], 1.0);
        assert_eq!(mats_4wide[7][15], 1.0);
        assert_eq!(mats_4wide[7][12], arena.px[7]);
    }

    #[test]
    fn test_05_simd_100k_entity_sweep_executes_cleanly() {
        let mut arena = make_test_arena(100_000);
        arena.batch_integrate_kinematics_4wide(1.0 / 60.0, 0.99);
        let planes = perspective_frustum_planes();
        let mut mask = vec![0_u64; 100_000_usize.div_ceil(64)];
        let visible = arena.batch_frustum_cull_aabb_6planes_4wide(&planes, &mut mask);
        let mut mats = vec![[0.0_f32; 16]; 100_000];
        arena.batch_compose_world_mat4_4wide(&mut mats);
        assert!(visible > 0 && visible < 100_000);
        assert_eq!(mats[99_999][15], 1.0);
    }

    #[test]
    fn test_06_cow_fork_shares_100_percent_pages_before_mutation() {
        let entities = make_cow_entities(2_048); // 32 x 64-entity pages
        let root = MultiverseCowWorld::from_entities(&entities, 42);
        let fork = root.fork();

        assert_eq!(root.page_count(), 32);
        assert_eq!(root.shared_page_count(&fork), 32);
        assert_eq!(root.shared_page_ratio(&fork), 1.0);
        assert_eq!(root.state_hash(), fork.state_hash());
    }

    #[test]
    fn test_07_cow_32_branches_diverging_1_local_entity_share_over_95_percent_pages() {
        let entities = make_cow_entities(2_048); // 32 pages -> mutating 1 entity detaches 1/32 = 3.125%, sharing 31/32 = 96.875% (>95%)
        let root = MultiverseCowWorld::from_entities(&entities, 777);

        let mut branches = Vec::with_capacity(32);
        for b in 0..32 {
            let mut f = root.fork();
            f.step_branch_deterministic(
                10,
                &MultiverseAction::ImpulseEntity {
                    entity_idx: 5, // all inside page 0
                    delta_vel: [(b as f32) + 1.0, 0.0, 0.0],
                },
            );
            branches.push(f);
        }

        for (b, branch) in branches.iter().enumerate() {
            let ratio = root.shared_page_ratio(branch);
            assert!(
                ratio > 0.95,
                "branch {b} expected >95% shared Arc pages, got {ratio:.4}"
            );
            assert_eq!(root.shared_page_count(branch), 31);
            // Root entity 5 must remain completely untouched by branch mutations.
            assert_eq!(root.get_entity(5).unwrap().velocity[0], 0.0);
            assert!(branch.get_entity(5).unwrap().position[0] > 2.5);
        }

        // Across two sibling branches, pages 1..32 remain pointer-equal too.
        assert_eq!(branches[0].shared_page_count(&branches[1]), 31);
        assert!(branches[0].shared_page_ratio(&branches[1]) > 0.95);
    }

    #[test]
    fn test_08_cow_mutate_entity_isolated_to_single_page_even_at_page_boundary() {
        let entities = make_cow_entities(640); // 10 pages
        let root = MultiverseCowWorld::from_entities(&entities, 1);
        let mut fork = root.fork();

        // Entity 128 lives at slot 0 of page 2.
        fork.mutate_entity(128).unwrap().hp = 37;
        assert_eq!(root.shared_page_count(&fork), 9);
        assert!(!Arc::ptr_eq(&root.pages()[2], &fork.pages()[2]));
        for p in [0, 1, 3, 4, 5, 6, 7, 8, 9] {
            assert!(Arc::ptr_eq(&root.pages()[p], &fork.pages()[p]));
        }
        assert_eq!(root.get_entity(128).unwrap().hp, 100);
        assert_eq!(fork.get_entity(128).unwrap().hp, 37);
    }

    #[test]
    fn test_09_diff_timelines_o1_page_skip_exactness() {
        let entities = make_cow_entities(4_096); // 64 pages
        let mut mgr = MultiverseTreeManager::new(MultiverseCowWorld::from_entities(&entities, 99));
        let root_id = mgr.active_branch_id();

        let b_a = mgr.fork_branch(root_id, "timeline_a").unwrap();
        let b_b = mgr.fork_branch(root_id, "timeline_b").unwrap();

        // Modify entity 70 (page 1) in branch A and entity 2000 (page 31) in branch B.
        mgr.step_branch_deterministic(
            b_a,
            4,
            &MultiverseAction::DamageEntity {
                entity_idx: 70,
                damage: 25,
            },
        )
        .unwrap();
        mgr.step_branch_deterministic(
            b_b,
            4,
            &MultiverseAction::ImpulseEntity {
                entity_idx: 2000,
                delta_vel: [5.0, 0.0, -2.0],
            },
        )
        .unwrap();

        let (deltas, stats) = mgr.diff_branches_with_stats(b_a, b_b).unwrap();
        assert_eq!(stats.total_pages_compared, 64);
        assert_eq!(stats.pages_skipped_o1, 62);
        assert_eq!(stats.pages_scanned, 2);
        assert_eq!(stats.entities_changed, 2);
        assert_eq!(deltas[0].entity_index, 70);
        assert_eq!(deltas[0].before.unwrap().hp, 75);
        assert_eq!(deltas[0].after.unwrap().hp, 100);
        assert_eq!(deltas[1].entity_index, 2000);
        assert!(deltas[1].after.unwrap().velocity[0] > 0.0);
    }

    #[test]
    fn test_10_collapse_reality_to_branch_promotes_and_prunes_siblings() {
        let entities = make_cow_entities(512);
        let mut mgr = MultiverseTreeManager::new(MultiverseCowWorld::from_entities(&entities, 555));
        let root = mgr.active_branch_id();

        let forks = mgr.fork_many(root, 8, "precog").unwrap();
        assert_eq!(mgr.branch_count(), 9);

        let chosen = forks[5];
        let expected_hash = mgr
            .step_branch_deterministic(
                chosen,
                12,
                &MultiverseAction::ImpulseEntity {
                    entity_idx: 12,
                    delta_vel: [10.0, 0.0, 0.0],
                },
            )
            .unwrap();

        let receipt = mgr.collapse_reality_to_branch(chosen).unwrap();
        assert_eq!(receipt.collapsed_from, root);
        assert_eq!(receipt.collapsed_to, chosen);
        assert_eq!(receipt.pruned_branches, 8);
        assert_eq!(receipt.final_tick, 12);
        assert_eq!(receipt.final_state_hash, expected_hash);
        assert_eq!(mgr.branch_count(), 1);
        assert_eq!(mgr.active_branch_id(), chosen);
        assert_eq!(mgr.active_world().state_hash(), expected_hash);
        assert!(mgr.get_branch(root).is_none());
    }

    #[test]
    fn test_11_step_branch_deterministic_reproducible_across_runs() {
        let entities = make_cow_entities(256);
        let mut world_a = MultiverseCowWorld::from_entities(&entities, 12345);
        let mut world_b = world_a.fork();

        let script = MultiverseAction::Batch(vec![
            MultiverseAction::SetEntityControl {
                entity_idx: 9,
                acceleration: [4.0, -9.8, 1.5],
                stamina_delta: -15.0,
                flags_or: 0b101,
            },
            MultiverseAction::DamageEntity {
                entity_idx: 10,
                damage: 40,
            },
        ]);

        world_a.step_branch_deterministic(20, &script);
        world_b.step_branch_deterministic(20, &script);

        assert_eq!(world_a.state_hash(), world_b.state_hash());
        assert_eq!(diff_timelines(&world_a, &world_b), Vec::new());
    }

    #[test]
    fn test_12_cow_export_to_simd_arena_and_frustum_cull_integration() {
        let mut world = MultiverseCowWorld::from_entities(&make_cow_entities(300), 9);
        world.step_branch_deterministic(
            5,
            &MultiverseAction::ImpulseEntity {
                entity_idx: 1,
                delta_vel: [0.0, 0.0, -15.0],
            },
        );
        let mut arena = SimdSoaTransformArena::new();
        world.export_to_simd_arena(&mut arena, 0.5);
        assert_eq!(arena.len(), 300);
        assert_eq!(
            arena.pz[1].to_bits(),
            world.get_entity(1).unwrap().position[2].to_bits()
        );

        let planes = perspective_frustum_planes();
        let mut mask = vec![0_u64; 300_usize.div_ceil(64)];
        let visible = arena.batch_frustum_cull_aabb_6planes_4wide(&planes, &mut mask);
        assert!(visible > 0);
    }

    #[test]
    fn test_13_multiverse_error_handling_and_out_of_bounds_guards() {
        let mut world = MultiverseCowWorld::from_entities(&make_cow_entities(64), 1);
        assert!(world.get_entity(64).is_none());
        assert!(world.mutate_entity(64).is_none());
        assert_eq!(world.page_count(), 1);

        let mut mgr = MultiverseTreeManager::new(world);
        assert_eq!(
            mgr.fork_branch(BranchId(999), "missing"),
            Err(MultiverseError::BranchNotFound(BranchId(999)))
        );
        assert_eq!(
            mgr.collapse_reality_to_branch(BranchId(999)),
            Err(MultiverseError::BranchNotFound(BranchId(999)))
        );
    }
}
