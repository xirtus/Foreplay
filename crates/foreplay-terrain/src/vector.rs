// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Non-destructive post-erosion vector silhouette reshaping via differential
//! Poisson / Jacobi relaxation, preserving high-frequency eroded gullies & ridges.

use bevy_math::Vec2;
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

use crate::field::{HeightField, MaskField};

/// How a [`VectorMaskPolygon`] reshapes the post-erosion terrain silhouette.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VectorBlendMode {
    /// Smooth Poisson displacement targeting a relative elevation offset (`target_value` meters).
    #[default]
    AdditiveDelta,
    /// Moves the low-frequency macro silhouette to `target_value` (meters) while keeping
    /// high-frequency eroded gullies and ridges intact via differential Poisson detail injection.
    AbsoluteTarget,
    /// Raises low macro terrain up to at least `target_value` while preserving eroded detail.
    MaxRaise,
    /// Lowers high macro terrain down to at most `target_value` while preserving eroded detail.
    MinLower,
}

/// 2D closed polygon or open polyline vector mask for non-destructive terrain reshaping.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VectorMaskPolygon {
    /// World-space XZ polygon/polyline vertices.
    pub points: Vec<Vec2>,
    /// `true` for a closed area polygon; `false` for an open ridge/valley polyline stroke.
    pub closed: bool,
    /// Target relative offset (for `AdditiveDelta`) or target height in meters (for target modes).
    pub target_value: f32,
    /// Smooth transition / Poisson falloff collar radius outside the shape boundary (meters).
    pub falloff_radius: f32,
    /// Silhouette blend mode.
    pub blend_mode: VectorBlendMode,
    /// Fraction `[0.0, 1.0]` of eroded high-frequency detail preserved (`1.0` = full preservation).
    pub detail_preservation: f32,
}

impl Default for VectorMaskPolygon {
    fn default() -> Self {
        Self {
            points: vec![
                Vec2::new(192.0, 192.0),
                Vec2::new(320.0, 192.0),
                Vec2::new(320.0, 320.0),
                Vec2::new(192.0, 320.0),
            ],
            closed: true,
            target_value: 20.0,
            falloff_radius: 48.0,
            blend_mode: VectorBlendMode::AdditiveDelta,
            detail_preservation: 1.0,
        }
    }
}

impl VectorMaskPolygon {
    /// Convenience constructor for a closed additive delta polygon preserving 100% eroded detail.
    #[must_use]
    pub fn closed_delta(points: Vec<Vec2>, delta_m: f32, falloff_radius: f32) -> Self {
        Self {
            points,
            closed: true,
            target_value: delta_m,
            falloff_radius,
            blend_mode: VectorBlendMode::AdditiveDelta,
            detail_preservation: 1.0,
        }
    }

    /// Convenience constructor for a closed absolute-target polygon preserving eroded detail.
    #[must_use]
    pub fn closed_height(points: Vec<Vec2>, target_height_m: f32, falloff_radius: f32) -> Self {
        Self {
            points,
            closed: true,
            target_value: target_height_m,
            falloff_radius,
            blend_mode: VectorBlendMode::AbsoluteTarget,
            detail_preservation: 1.0,
        }
    }

    /// Convenience constructor for an open ridge/valley polyline stroke.
    #[must_use]
    pub fn open_stroke(
        points: Vec<Vec2>,
        target_value: f32,
        falloff_radius: f32,
        blend_mode: VectorBlendMode,
    ) -> Self {
        Self {
            points,
            closed: false,
            target_value,
            falloff_radius,
            blend_mode,
            detail_preservation: 1.0,
        }
    }
}

/// Configuration for the non-destructive post-erosion vector reshaping operator.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct VectorReshapeConfig {
    /// Ordered list of 2D vector mask shapes evaluated sequentially via Poisson-Jacobi blending.
    pub polygons: Vec<VectorMaskPolygon>,
}

/// Uniform payload for [`VECTOR_POISSON_JACOBI_WGSL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuVectorJacobiUniforms {
    /// `[width, height, pass_index, 0]`
    pub dims: [u32; 4],
    /// `[jacobi_omega, detail_preservation, 0.0, 0.0]`
    pub params: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuVectorJacobiUniforms>() == 32);

/// WGSL compute shader (`cs_vector_poisson_jacobi`) executing one ping-pong Jacobi
/// relaxation sweep for smooth differential Poisson silhouette blending.
pub const VECTOR_POISSON_JACOBI_WGSL: &str = r#"// MPL-2.0 Foreplay Terrain Differential Poisson-Jacobi Vector Reshape Shader
struct VectorJacobiUniforms {
    dims: vec4<u32>,
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_vec: VectorJacobiUniforms;
@group(0) @binding(1) var<storage, read> u_prev: array<f32>;
@group(0) @binding(2) var<storage, read> constraints: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> u_next: array<f32>;

fn read_u(ix: i32, iz: i32, w: i32, h: i32) -> f32 {
    let cx = clamp(ix, 0, w - 1);
    let cz = clamp(iz, 0, h - 1);
    return u_prev[u32(cz) * u32(w) + u32(cx)];
}

@compute @workgroup_size(8, 8, 1)
fn cs_vector_poisson_jacobi(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = i32(u_vec.dims.x);
    let h = i32(u_vec.dims.y);
    let x = i32(gid.x);
    let z = i32(gid.y);
    if (x >= w || z >= h) {
        return;
    }

    let idx = gid.y * u_vec.dims.x + gid.x;
    let c = constraints[idx];
    let target_delta = c.x;
    let pin_weight = clamp(c.y, 0.0, 1.0);
    let domain_active = c.z;

    if (domain_active < 0.5) {
        u_next[idx] = 0.0;
        return;
    }

    let u_c = read_u(x, z, w, h);
    let u_l = read_u(x - 1, z, w, h);
    let u_r = read_u(x + 1, z, w, h);
    let u_d = read_u(x, z - 1, w, h);
    let u_u = read_u(x, z + 1, w, h);

    let avg = 0.25 * (u_l + u_r + u_d + u_u);
    let omega = clamp(u_vec.params.x, 0.0, 1.0);
    let relaxed = mix(u_c, avg, omega);
    u_next[idx] = mix(relaxed, target_delta, pin_weight);
}
"#;

/// Apply non-destructive post-erosion vector reshaping via differential Poisson / Jacobi
/// relaxation, returning `(reshaped_heightfield, influence_mask)`.
///
/// Moving or editing vector polygons after erosion warps the macro silhouette smoothly while
/// preserving high-frequency eroded gullies, rills, and ridges without re-running erosion.
#[must_use]
pub fn apply_vector_reshape(
    eroded: &HeightField,
    config: &VectorReshapeConfig,
    iterations: u32,
) -> (HeightField, MaskField) {
    let w = eroded.width;
    let h = eroded.height;
    let len = w as usize * h as usize;
    let mut out = eroded.clone();
    let mut combined_mask = vec![0.0_f32; len];

    for poly in &config.polygons {
        apply_single_polygon(&mut out, &mut combined_mask, poly, iterations);
    }

    let mask_field = MaskField::from_f32("vector_reshape_mask", w, h, combined_mask)
        .expect("matching dimensions");
    (out, mask_field)
}

/// Compute signed distance from `p` to a closed or open [`VectorMaskPolygon`]:
/// negative inside closed polygons, `<= 0` on boundary, positive outside.
#[must_use]
pub fn signed_distance_to_polygon(p: Vec2, poly: &VectorMaskPolygon, cell_size: f32) -> f32 {
    let clean: Vec<Vec2> = poly
        .points
        .iter()
        .copied()
        .filter(|pt| pt.x.is_finite() && pt.y.is_finite())
        .collect();
    if clean.is_empty() {
        return f32::INFINITY;
    }
    if clean.len() == 1 {
        return (p - clean[0]).length() - 0.5 * cell_size;
    }
    if poly.closed && clean.len() >= 3 {
        let dist = min_distance_to_segments(&clean, true, p);
        if point_in_polygon(p, &clean) {
            -dist
        } else {
            dist
        }
    } else {
        let dist = min_distance_to_segments(&clean, false, p);
        dist - 0.5 * cell_size
    }
}

fn apply_single_polygon(
    hf: &mut HeightField,
    combined_mask: &mut [f32],
    poly: &VectorMaskPolygon,
    iterations: u32,
) {
    let clean: Vec<Vec2> = poly
        .points
        .iter()
        .copied()
        .filter(|pt| pt.x.is_finite() && pt.y.is_finite())
        .collect();
    if clean.is_empty() || !poly.target_value.is_finite() {
        return;
    }

    let w = hf.width as i32;
    let h = hf.height as i32;
    let cell_size = hf.cell_size.max(1e-4);
    let falloff = poly.falloff_radius.max(cell_size);
    let preserve = poly.detail_preservation.clamp(0.0, 1.0);

    // Compute tight world AABB expanded by falloff + relaxation collar.
    let mut min_p = Vec2::splat(f32::INFINITY);
    let mut max_p = Vec2::splat(f32::NEG_INFINITY);
    for &pt in &clean {
        min_p = min_p.min(pt);
        max_p = max_p.max(pt);
    }
    let pad_world = falloff + 4.0 * cell_size;
    let inv_cell = 1.0 / cell_size;
    let x0 =
        (libm::floorf(((min_p.x - pad_world) - hf.bounds_min.x) * inv_cell) as i32).clamp(0, w - 1);
    let x1 =
        (libm::ceilf(((max_p.x + pad_world) - hf.bounds_min.x) * inv_cell) as i32).clamp(0, w - 1);
    let z0 =
        (libm::floorf(((min_p.y - pad_world) - hf.bounds_min.y) * inv_cell) as i32).clamp(0, h - 1);
    let z1 =
        (libm::ceilf(((max_p.y + pad_world) - hf.bounds_min.y) * inv_cell) as i32).clamp(0, h - 1);
    if x0 > x1 || z0 > z1 {
        return;
    }

    let bw = (x1 - x0 + 1) as usize;
    let bh = (z1 - z0 + 1) as usize;
    let blen = bw * bh;

    // Extract local height patch and compute O(N) low-pass macro silhouette H_smooth
    // so eroded gullies & ridges G = H - H_smooth are preserved under absolute/target reshapes.
    let mut local_h = vec![0.0_f32; blen];
    for lz in 0..bh {
        let gz = (z0 + lz as i32) as usize;
        let row_src = gz * hf.width as usize;
        let row_dst = lz * bw;
        for lx in 0..bw {
            let gx = (x0 + lx as i32) as usize;
            local_h[row_dst + lx] = hf.data[row_src + gx];
        }
    }

    let blur_r = ((falloff / cell_size) * 0.45).round().clamp(5.0, 24.0) as usize;
    let local_smooth = lowpass_box2_clamped(&local_h, bw, bh, blur_r);

    // Initialize displacement field `u`, influence mask `m`, and Poisson-Jacobi constraints.
    let mut u_a = vec![0.0_f32; blen];
    let mut u_b = vec![0.0_f32; blen];
    let mut m_a = vec![0.0_f32; blen];
    let mut m_b = vec![0.0_f32; blen];
    let mut target_delta = vec![0.0_f32; blen];
    let mut pin_weight = vec![0.0_f32; blen];
    let mut active = vec![false; blen];

    for lz in 0..bh {
        let gz = (z0 + lz as i32) as u32;
        for lx in 0..bw {
            let gx = (x0 + lx as i32) as u32;
            let li = lz * bw + lx;
            let p = hf.cell_world_pos(gx, gz);
            let sd = signed_distance_to_polygon(p, poly, cell_size);

            if sd >= falloff {
                continue;
            }
            active[li] = true;

            let macro_h = local_smooth[li];
            let local_tgt = match poly.blend_mode {
                VectorBlendMode::AdditiveDelta => poly.target_value,
                VectorBlendMode::AbsoluteTarget => poly.target_value - macro_h,
                VectorBlendMode::MaxRaise => (poly.target_value - macro_h).max(0.0),
                VectorBlendMode::MinLower => (poly.target_value - macro_h).min(0.0),
            };
            target_delta[li] = local_tgt;

            if sd <= 0.0 {
                // Pin core tightly inside interior and gently near boundary for C^1 corners.
                pin_weight[li] = if sd <= -cell_size { 1.0 } else { 0.85 };
                u_a[li] = local_tgt;
                m_a[li] = 1.0;
            } else {
                // Harmonic falloff domain: initialize with quintic smoothstep so even low iteration
                // counts cover the collar, then let Jacobi relax toward \nabla^2 u = 0.
                let w0 = quintic_smooth(1.0 - sd / falloff);
                pin_weight[li] = 0.0;
                u_a[li] = local_tgt * w0;
                m_a[li] = w0;
            }
        }
    }

    // Jacobi Poisson relaxation iterations inside local bounding box.
    for _ in 0..iterations {
        for lz in 0..bh {
            let z_up = lz.saturating_sub(1);
            let z_dn = (lz + 1).min(bh - 1);
            for lx in 0..bw {
                let li = lz * bw + lx;
                if !active[li] {
                    u_b[li] = 0.0;
                    m_b[li] = 0.0;
                    continue;
                }
                let x_lt = lx.saturating_sub(1);
                let x_rt = (lx + 1).min(bw - 1);

                let avg_u = 0.25
                    * (u_a[lz * bw + x_lt]
                        + u_a[lz * bw + x_rt]
                        + u_a[z_up * bw + lx]
                        + u_a[z_dn * bw + lx]);
                let avg_m = 0.25
                    * (m_a[lz * bw + x_lt]
                        + m_a[lz * bw + x_rt]
                        + m_a[z_up * bw + lx]
                        + m_a[z_dn * bw + lx]);

                let pw = pin_weight[li];
                u_b[li] = pw * target_delta[li] + (1.0 - pw) * avg_u;
                m_b[li] = (pw + (1.0 - pw) * avg_m).clamp(0.0, 1.0);
            }
        }
        std::mem::swap(&mut u_a, &mut u_b);
        std::mem::swap(&mut m_a, &mut m_b);
    }

    // Re-inject differential detail G = H_cur - H_smooth according to `detail_preservation`.
    for lz in 0..bh {
        let gz = (z0 + lz as i32) as usize;
        let row_dst = gz * hf.width as usize;
        let row_src = lz * bw;
        for lx in 0..bw {
            let gx = (x0 + lx as i32) as usize;
            let li = row_src + lx;
            if !active[li] {
                continue;
            }
            let detail_g = local_h[li] - local_smooth[li];
            let mask_w = m_a[li].clamp(0.0, 1.0);
            let gi = row_dst + gx;
            hf.data[gi] = local_h[li] + u_a[li] - (1.0 - preserve) * mask_w * detail_g;
            combined_mask[gi] = combined_mask[gi].max(mask_w);
        }
    }
}

/// Two-pass separable clamp-padded box blur (triangular tent kernel) in `O(w * h)` time.
fn lowpass_box2_clamped(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if w == 0 || h == 0 || radius == 0 {
        return src.to_vec();
    }
    let mut cur = src.to_vec();
    let mut tmp = vec![0.0_f32; w * h];
    let mut out = vec![0.0_f32; w * h];

    for _pass in 0..2 {
        box_blur_horizontal(&cur, &mut tmp, w, h, radius);
        box_blur_vertical(&tmp, &mut out, w, h, radius);
        cur.copy_from_slice(&out);
    }
    cur
}

fn box_blur_horizontal(src: &[f32], dst: &mut [f32], w: usize, h: usize, radius: usize) {
    let span = (2 * radius + 1) as f32;
    let inv = 1.0 / span;
    let mut prefix = Vec::with_capacity(w + 1);
    for z in 0..h {
        let row = &src[z * w..(z + 1) * w];
        prefix.clear();
        prefix.push(0.0_f64);
        let mut acc = 0.0_f64;
        for &v in row {
            acc += f64::from(v);
            prefix.push(acc);
        }
        let dst_row = &mut dst[z * w..(z + 1) * w];
        for (x, dst_val) in dst_row.iter_mut().enumerate().take(w) {
            let lo = x as isize - radius as isize;
            let hi = x as isize + radius as isize;
            let left_clamp = (-lo).max(0) as usize;
            let right_clamp = (hi - (w as isize - 1)).max(0) as usize;
            let a = lo.max(0) as usize;
            let b = hi.min(w as isize - 1) as usize;
            let inner = prefix[b + 1] - prefix[a];
            let sum = inner
                + f64::from(row[0]) * left_clamp as f64
                + f64::from(row[w - 1]) * right_clamp as f64;
            *dst_val = (sum as f32) * inv;
        }
    }
}

fn box_blur_vertical(src: &[f32], dst: &mut [f32], w: usize, h: usize, radius: usize) {
    let span = (2 * radius + 1) as f32;
    let inv = 1.0 / span;
    let mut prefix = Vec::with_capacity(h + 1);
    for x in 0..w {
        prefix.clear();
        prefix.push(0.0_f64);
        let mut acc = 0.0_f64;
        for z in 0..h {
            acc += f64::from(src[z * w + x]);
            prefix.push(acc);
        }
        let top_val = src[x];
        let bot_val = src[(h - 1) * w + x];
        for z in 0..h {
            let lo = z as isize - radius as isize;
            let hi = z as isize + radius as isize;
            let top_clamp = (-lo).max(0) as usize;
            let bot_clamp = (hi - (h as isize - 1)).max(0) as usize;
            let a = lo.max(0) as usize;
            let b = hi.min(h as isize - 1) as usize;
            let inner = prefix[b + 1] - prefix[a];
            let sum = inner
                + f64::from(top_val) * top_clamp as f64
                + f64::from(bot_val) * bot_clamp as f64;
            dst[z * w + x] = (sum as f32) * inv;
        }
    }
}

#[inline]
fn quintic_smooth(t: f32) -> f32 {
    let c = t.clamp(0.0, 1.0);
    c * c * c * (c * (c * 6.0 - 15.0) + 10.0)
}

fn min_distance_to_segments(pts: &[Vec2], closed: bool, p: Vec2) -> f32 {
    let n = pts.len();
    let edge_count = if closed { n } else { n - 1 };
    let mut best_d2 = f32::INFINITY;
    for i in 0..edge_count {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        let ab = b - a;
        let l2 = ab.length_squared();
        let t = if l2 > 1e-8 {
            ((p - a).dot(ab) / l2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let d2 = (p - (a + ab * t)).length_squared();
        if d2 < best_d2 {
            best_d2 = d2;
        }
    }
    libm::sqrtf(best_d2)
}

fn point_in_polygon(p: Vec2, pts: &[Vec2]) -> bool {
    let n = pts.len();
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let pi = pts[i];
        let pj = pts[j];
        let crosses_y = (pi.y > p.y) != (pj.y > p.y);
        if crosses_y {
            let x_intersect = (pj.x - pi.x) * (p.y - pi.y) / (pj.y - pi.y) + pi.x;
            if p.x < x_intersect {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_pool::validate_wgsl_naga;

    fn make_eroded_test_terrain(res: u32, world_m: f32) -> (HeightField, HeightField) {
        let cell = HeightField::cell_size_for_world_extent(res, world_m).unwrap();
        let mut base = HeightField::new(res, res, Vec2::ZERO, cell).unwrap();
        let mut eroded = HeightField::new(res, res, Vec2::ZERO, cell).unwrap();
        for z in 0..res {
            for x in 0..res {
                let p = base.cell_world_pos(x, z);
                // Smooth regional slope + high-frequency eroded gullies & ridges
                let macro_h = 20.0 + 0.04 * p.x + 0.02 * p.y;
                let gullies = 3.2 * libm::sinf(p.x * 0.42) * libm::cosf(p.y * 0.37)
                    + 1.4 * libm::sinf((p.x + p.y) * 0.65);
                base.set(x, z, macro_h);
                eroded.set(x, z, macro_h + gullies);
            }
        }
        (base, eroded)
    }

    #[test]
    fn poisson_additive_and_absolute_reshape_preserves_eroded_gullies() {
        let (_base, eroded) = make_eroded_test_terrain(128, 256.0);

        let square = vec![
            Vec2::new(96.0, 96.0),
            Vec2::new(160.0, 96.0),
            Vec2::new(160.0, 160.0),
            Vec2::new(96.0, 160.0),
        ];

        // 1. AdditiveDelta reshape: raises plateau by +25m while preserving gullies & far exterior
        let cfg_add = VectorReshapeConfig {
            polygons: vec![VectorMaskPolygon::closed_delta(square.clone(), 25.0, 32.0)],
        };
        let (out_add, mask_add) = apply_vector_reshape(&eroded, &cfg_add, 32);

        let center = Vec2::new(128.0, 128.0);
        let center_diff = out_add.sample_bilinear(center) - eroded.sample_bilinear(center);
        assert!(
            (center_diff - 25.0).abs() < 0.25,
            "expected +25m lift at polygon center, got {center_diff}"
        );
        assert!((mask_add.get_f32(64, 64) - 1.0).abs() < 1e-4);

        // Far corner outside falloff must remain bit-exact untouched
        assert_eq!(out_add.get(0, 0).unwrap(), eroded.get(0, 0).unwrap());
        assert_eq!(mask_add.get_f32(0, 0), 0.0);

        // High-frequency gully Laplacian inside the polygon must be preserved (> 95%)
        let mut orig_lap_energy = 0.0_f32;
        let mut diff_lap_energy = 0.0_f32;
        for z in 54..74_u32 {
            for x in 54..74_u32 {
                let l_orig = eroded.curvature_at_cell(x, z);
                let l_out = out_add.curvature_at_cell(x, z);
                orig_lap_energy += l_orig * l_orig;
                diff_lap_energy += (l_orig - l_out) * (l_orig - l_out);
            }
        }
        let rel_lap_err = libm::sqrtf(diff_lap_energy / orig_lap_energy.max(1e-6));
        assert!(
            rel_lap_err < 0.05,
            "expected <5% Laplacian detail error for AdditiveDelta, got {rel_lap_err}"
        );

        // 2. AbsoluteTarget reshape: shifts macro height to 80m AND retains eroded gullies
        let cfg_abs = VectorReshapeConfig {
            polygons: vec![VectorMaskPolygon::closed_height(square, 80.0, 36.0)],
        };
        let (out_abs, _) = apply_vector_reshape(&eroded, &cfg_abs, 32);

        // Average height inside polygon core must converge near 80m
        let mut sum_core = 0.0_f32;
        let mut count_core = 0_u32;
        for z in 56..72_u32 {
            for x in 56..72_u32 {
                sum_core += out_abs.get(x, z).unwrap();
                count_core += 1;
            }
        }
        let mean_core = sum_core / count_core as f32;
        assert!(
            (mean_core - 80.0).abs() < 1.5,
            "expected AbsoluteTarget core mean near 80m, got {mean_core}"
        );

        // High-frequency gully relief inside AbsoluteTarget core must still have strong variance
        let mut min_core = f32::INFINITY;
        let mut max_core = f32::NEG_INFINITY;
        for z in 56..72_u32 {
            for x in 56..72_u32 {
                let v = out_abs.get(x, z).unwrap();
                min_core = min_core.min(v);
                max_core = max_core.max(v);
            }
        }
        assert!(
            max_core - min_core > 5.0,
            "expected eroded gullies/ridges (>5m peak-to-trough) preserved under AbsoluteTarget, got {}",
            max_core - min_core
        );
    }

    #[test]
    fn moving_outline_post_erosion_relocates_silhouette_cleanly() {
        let (_base, eroded) = make_eroded_test_terrain(96, 192.0);
        let poly_a = VectorMaskPolygon::closed_delta(
            vec![
                Vec2::new(36.0, 72.0),
                Vec2::new(76.0, 72.0),
                Vec2::new(76.0, 112.0),
                Vec2::new(36.0, 112.0),
            ],
            18.0,
            24.0,
        );
        let poly_b = VectorMaskPolygon::closed_delta(
            vec![
                Vec2::new(116.0, 72.0),
                Vec2::new(156.0, 72.0),
                Vec2::new(156.0, 112.0),
                Vec2::new(116.0, 112.0),
            ],
            18.0,
            24.0,
        );

        let (out_a, _) = apply_vector_reshape(
            &eroded,
            &VectorReshapeConfig {
                polygons: vec![poly_a],
            },
            24,
        );
        let (out_b, _) = apply_vector_reshape(
            &eroded,
            &VectorReshapeConfig {
                polygons: vec![poly_b],
            },
            24,
        );

        let p_a = Vec2::new(56.0, 92.0);
        let p_b = Vec2::new(136.0, 92.0);
        assert!(out_a.sample_bilinear(p_a) - eroded.sample_bilinear(p_a) > 17.0);
        assert!((out_a.sample_bilinear(p_b) - eroded.sample_bilinear(p_b)).abs() < 1e-4);
        assert!(out_b.sample_bilinear(p_b) - eroded.sample_bilinear(p_b) > 17.0);
        assert!((out_b.sample_bilinear(p_a) - eroded.sample_bilinear(p_a)).abs() < 1e-4);
    }

    #[test]
    fn open_polyline_max_raise_min_lower_and_empty_config() {
        let (_base, eroded) = make_eroded_test_terrain(64, 128.0);

        // Empty config is exact identity
        let (id_out, id_mask) = apply_vector_reshape(&eroded, &VectorReshapeConfig::default(), 16);
        assert_eq!(id_out.data, eroded.data);
        assert!((0..64).all(|x| id_mask.get_f32(x, 32) == 0.0));

        // Open ridge stroke with MaxRaise
        let open = VectorMaskPolygon::open_stroke(
            vec![Vec2::new(24.0, 64.0), Vec2::new(104.0, 64.0)],
            45.0,
            20.0,
            VectorBlendMode::MaxRaise,
        );
        let (raised, mask) = apply_vector_reshape(
            &eroded,
            &VectorReshapeConfig {
                polygons: vec![open],
            },
            20,
        );
        assert!(
            raised.sample_bilinear(Vec2::new(64.0, 64.0))
                > eroded.sample_bilinear(Vec2::new(64.0, 64.0)) + 10.0
        );
        assert!(mask.sample_bilinear_uv(0.5, 0.5) > 0.8);

        // MinLower caps tall region down near target while keeping boundary safe
        let lower = VectorMaskPolygon {
            points: vec![
                Vec2::new(32.0, 32.0),
                Vec2::new(96.0, 32.0),
                Vec2::new(96.0, 96.0),
                Vec2::new(32.0, 96.0),
            ],
            closed: true,
            target_value: 5.0,
            falloff_radius: 18.0,
            blend_mode: VectorBlendMode::MinLower,
            detail_preservation: 1.0,
        };
        let (lowered, _) = apply_vector_reshape(
            &eroded,
            &VectorReshapeConfig {
                polygons: vec![lower],
            },
            20,
        );
        assert!(
            lowered.sample_bilinear(Vec2::new(64.0, 64.0))
                < eroded.sample_bilinear(Vec2::new(64.0, 64.0)) - 10.0
        );
    }

    #[test]
    fn concave_polygon_detail_toggle_and_serde_roundtrip() {
        let (_base, eroded) = make_eroded_test_terrain(80, 160.0);
        // L-shaped concave polygon; pocket at (108, 108) is OUTSIDE the concave notch
        let l_poly = vec![
            Vec2::new(40.0, 40.0),
            Vec2::new(120.0, 40.0),
            Vec2::new(120.0, 80.0),
            Vec2::new(80.0, 80.0),
            Vec2::new(80.0, 120.0),
            Vec2::new(40.0, 120.0),
        ];
        let poly = VectorMaskPolygon::closed_height(l_poly, 65.0, 20.0);
        assert!(signed_distance_to_polygon(Vec2::new(60.0, 60.0), &poly, 2.0) < 0.0);
        assert!(signed_distance_to_polygon(Vec2::new(108.0, 108.0), &poly, 2.0) > 0.0);

        let cfg_preserve = VectorReshapeConfig {
            polygons: vec![poly.clone()],
        };
        let mut poly_flat = poly;
        poly_flat.detail_preservation = 0.0;
        let cfg_flat = VectorReshapeConfig {
            polygons: vec![poly_flat],
        };

        let (out_preserve, _) = apply_vector_reshape(&eroded, &cfg_preserve, 24);
        let (out_flat, _) = apply_vector_reshape(&eroded, &cfg_flat, 24);

        // Compute interior relief variance inside arm [25..35, 25..35]
        let relief = |hf: &HeightField| -> f32 {
            let mut mn = f32::INFINITY;
            let mut mx = f32::NEG_INFINITY;
            for z in 24..36_u32 {
                for x in 24..36_u32 {
                    let v = hf.get(x, z).unwrap();
                    mn = mn.min(v);
                    mx = mx.max(v);
                }
            }
            mx - mn
        };
        assert!(relief(&out_preserve) > 5.0);
        assert!(relief(&out_flat) < relief(&out_preserve) * 0.25);

        let rt: VectorReshapeConfig =
            serde_json::from_str(&serde_json::to_string(&cfg_preserve).unwrap()).unwrap();
        assert_eq!(rt, cfg_preserve);
    }

    #[test]
    fn vector_poisson_jacobi_wgsl_validates_with_naga() {
        let summary =
            validate_wgsl_naga("vector_poisson_jacobi", VECTOR_POISSON_JACOBI_WGSL).unwrap();
        assert_eq!(summary.entry_points, vec!["cs_vector_poisson_jacobi"]);
    }
}
