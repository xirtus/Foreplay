// SPDX-License-Identifier: MPL-2.0

//! Strand hair, lock clustering, Kajiya-Kay dual-lobe sheen optics,
//! strand-to-card atlas baking, `any-hair` ABI 101 tied-hair XPBD attributes,
//! `mesh-2-hair` Dirichlet dermal reconstruction & FUE shingling, `iphg`/`GroomLab`
//! non-destructive procedural node graphs with biological `HairAging` melanin
//! shifts, and `com.unity.demoteam.hair` + `vkhr` 3D voxel density/pressure/LOD
//! volumes for `foreplay-persona`.

#![forbid(unsafe_code)]

use std::collections::{BTreeSet, BinaryHeap, HashMap};
use std::f32::consts::{FRAC_PI_2, TAU};

use bevy_math::{Vec2, Vec3};
use serde::{Deserialize, Serialize};

/// A single guide or interpolated hair strand in character-local space.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HairStrand {
    /// Root attachment position on the scalp mesh.
    pub root_pos: Vec3,
    /// Outward scalp normal at the root attachment point.
    pub root_normal: Vec3,
    /// Ordered polyline control points from root toward tip.
    pub control_points: Vec<Vec3>,
    /// Per-control-point strand radius/width in meters.
    pub widths: Vec<f32>,
    /// Per-strand RGB tint multiplier.
    pub tint: Vec3,
}

impl Default for HairStrand {
    fn default() -> Self {
        Self {
            root_pos: Vec3::ZERO,
            root_normal: Vec3::Y,
            control_points: Vec::new(),
            widths: Vec::new(),
            tint: Vec3::ONE,
        }
    }
}

impl HairStrand {
    /// Subdivides the strand polyline using a centripetal Catmull-Rom spline (`alpha = 0.5`)
    /// so rendered `HeroLod0` strands are silky-smooth and free of faceted kinks or cusps.
    ///
    /// `subdivisions_per_segment` is the number of output sub-segments generated per input
    /// segment (`0` or `1` returns an unmodified clone). Original root and control points are
    /// interpolated exactly, and per-vertex `widths` are linearly interpolated across the
    /// full `[root_pos, control_points...]` polyline.
    #[must_use]
    pub fn subdivide_catmull_rom(&self, subdivisions_per_segment: usize) -> HairStrand {
        if self.control_points.is_empty() || subdivisions_per_segment <= 1 {
            return self.clone();
        }

        let mut pts = Vec::with_capacity(self.control_points.len() + 1);
        pts.push(self.root_pos);
        pts.extend_from_slice(&self.control_points);

        let n = pts.len();
        let segs = n - 1;
        let out_segs = segs.saturating_mul(subdivisions_per_segment);
        let mut control_points = Vec::with_capacity(out_segs);
        let mut widths = Vec::with_capacity(out_segs + 1);

        let exact_widths = self.widths.len() == n;
        widths.push(sample_strand_width(&self.widths, 0.0, exact_widths, 0));

        for seg in 0..segs {
            let p1 = pts[seg];
            let p2 = pts[seg + 1];
            let p0 = if seg == 0 {
                p1 * 2.0 - p2
            } else {
                pts[seg - 1]
            };
            let p3 = if seg + 2 < n {
                pts[seg + 2]
            } else {
                p2 * 2.0 - p1
            };

            let w0 = sample_strand_width(&self.widths, seg as f32 / segs as f32, exact_widths, seg);
            let w1 = sample_strand_width(
                &self.widths,
                (seg + 1) as f32 / segs as f32,
                exact_widths,
                seg + 1,
            );

            for step in 1..=subdivisions_per_segment {
                let local_t = step as f32 / subdivisions_per_segment as f32;
                let global_u = (seg as f32 + local_t) / segs as f32;
                let pos = if step == subdivisions_per_segment {
                    p2
                } else {
                    eval_centripetal_catmull_rom_vec3(p0, p1, p2, p3, local_t)
                };
                control_points.push(pos);
                let width = if exact_widths {
                    w0 + (w1 - w0) * local_t
                } else {
                    sample_strand_width(&self.widths, global_u, false, 0)
                };
                widths.push(width);
            }
        }

        HairStrand {
            root_pos: self.root_pos,
            root_normal: self.root_normal,
            control_points,
            widths,
            tint: self.tint,
        }
    }
}

fn eval_centripetal_catmull_rom_vec3(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, u: f32) -> Vec3 {
    let seg_len = (p2 - p1).length();
    if seg_len <= 1e-7 {
        return p1.lerp(p2, u);
    }

    // Centripetal knot parameterization (alpha = 0.5) prevents loops and overshoot.
    let d01 = (p1 - p0).length().sqrt().max(1e-4);
    let d12 = seg_len.sqrt().max(1e-4);
    let d23 = (p3 - p2).length().sqrt().max(1e-4);
    let t0 = 0.0_f32;
    let t1 = t0 + d01;
    let t2 = t1 + d12;
    let t3 = t2 + d23;

    let t = t1 + u.clamp(0.0, 1.0) * (t2 - t1);

    let a1 = p0 * ((t1 - t) / (t1 - t0)) + p1 * ((t - t0) / (t1 - t0));
    let a2 = p1 * ((t2 - t) / (t2 - t1)) + p2 * ((t - t1) / (t2 - t1));
    let a3 = p2 * ((t3 - t) / (t3 - t2)) + p3 * ((t - t2) / (t3 - t2));

    let b1 = a1 * ((t2 - t) / (t2 - t0)) + a2 * ((t - t0) / (t2 - t0));
    let b2 = a2 * ((t3 - t) / (t3 - t1)) + a3 * ((t - t1) / (t3 - t1));

    b1 * ((t2 - t) / (t2 - t1)) + b2 * ((t - t1) / (t2 - t1))
}

fn sample_strand_width(widths: &[f32], global_u: f32, exact: bool, exact_idx: usize) -> f32 {
    const DEFAULT_STRAND_RADIUS_M: f32 = 0.0003;
    if widths.is_empty() {
        return DEFAULT_STRAND_RADIUS_M;
    }
    if exact {
        let w = widths[exact_idx];
        return if w.is_finite() {
            w.max(0.0)
        } else {
            DEFAULT_STRAND_RADIUS_M
        };
    }
    if widths.len() == 1 {
        let w = widths[0];
        return if w.is_finite() {
            w.max(0.0)
        } else {
            DEFAULT_STRAND_RADIUS_M
        };
    }
    let last = widths.len() - 1;
    let scaled = global_u.clamp(0.0, 1.0) * last as f32;
    let i0 = (scaled.floor() as usize).min(last);
    let i1 = (i0 + 1).min(last);
    let frac = scaled - i0 as f32;
    let w0 = if widths[i0].is_finite() {
        widths[i0].max(0.0)
    } else {
        DEFAULT_STRAND_RADIUS_M
    };
    let w1 = if widths[i1].is_finite() {
        widths[i1].max(0.0)
    } else {
        DEFAULT_STRAND_RADIUS_M
    };
    w0 + (w1 - w0) * frac
}

/// A lock/clump of hair strands driven by a single guide strand.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HairLockCluster {
    /// Stable lock identifier.
    pub id: u32,
    /// Index of the guide strand in the strand buffer.
    pub guide_index: usize,
    /// Indices of child strands belonging to this lock.
    pub strand_indices: Vec<usize>,
    /// Clumping strength toward the guide strand in `[0, 1]`.
    pub clump_factor: f32,
    /// Helical curl displacement amplitude in meters.
    pub curl_amplitude: f32,
}

/// Hair optical parameters for Kajiya-Kay / dual-lobe cuticle sheen evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HairOpticsSheen {
    /// Base linear RGB hair color.
    pub base_color: Vec3,
    /// Melanin concentration in `[0, 1]`.
    pub melanin: f32,
    /// Longitudinal roughness along the strand tangent in `(0, 1]`.
    pub roughness_longitudinal: f32,
    /// Azimuthal roughness around the strand cross-section in `(0, 1]`.
    pub roughness_azimuthal: f32,
    /// Cuticle tilt shift angle in radians.
    pub shift_angle_rad: f32,
    /// Gain applied to the primary/secondary specular lobes.
    pub dual_lobe_gain: f32,
}

impl Default for HairOpticsSheen {
    fn default() -> Self {
        Self {
            base_color: Vec3::new(0.18, 0.11, 0.07),
            melanin: 0.65,
            roughness_longitudinal: 0.25,
            roughness_azimuthal: 0.35,
            shift_angle_rad: 0.052,
            dual_lobe_gain: 0.85,
        }
    }
}

impl HairOpticsSheen {
    /// Evaluates a bounded, non-negative Kajiya-Kay dual-lobe hair sheen response.
    pub fn evaluate_kajiya_kay_sheen(
        &self,
        tangent: Vec3,
        view_dir: Vec3,
        light_dir: Vec3,
    ) -> Vec3 {
        let t = tangent.normalize_or_zero();
        let v = view_dir.normalize_or_zero();
        let l = light_dir.normalize_or_zero();
        if t == Vec3::ZERO || v == Vec3::ZERO || l == Vec3::ZERO {
            return Vec3::ZERO;
        }

        let t_dot_l = t.dot(l).clamp(-1.0, 1.0);
        let t_dot_v = t.dot(v).clamp(-1.0, 1.0);
        let sin_tl = (1.0 - t_dot_l * t_dot_l).max(0.0).sqrt();

        let h = (l + v).normalize_or_zero();
        let t_dot_h = t.dot(h).clamp(-1.0, 1.0);
        let theta_h = t_dot_h.asin();

        let r_long = self.roughness_longitudinal.clamp(0.02, 1.0);
        let r_azim = self.roughness_azimuthal.clamp(0.05, 1.0);
        let gain = self.dual_lobe_gain.max(0.0);

        // Primary (R) cuticle lobe shifted toward root, secondary (TRT) shifted toward tip.
        let diff_primary = theta_h - self.shift_angle_rad;
        let diff_secondary = theta_h + 1.5 * self.shift_angle_rad;
        let lobe_primary = (-(diff_primary * diff_primary) / (2.0 * r_long * r_long)).exp();
        let lobe_secondary = (-(diff_secondary * diff_secondary) / (8.0 * r_long * r_long)).exp();

        let l_perp = (l - t * t_dot_l).normalize_or_zero();
        let v_perp = (v - t * t_dot_v).normalize_or_zero();
        let cos_phi = l_perp.dot(v_perp).clamp(-1.0, 1.0);
        let azim_power = (1.0 / r_azim).min(32.0);
        let azim = (0.5 + 0.5 * cos_phi).powf(azim_power);

        let melanin_clamped = self.melanin.clamp(0.0, 1.0);
        let melanin_transmission = (-melanin_clamped * 1.6).exp();
        let albedo =
            self.base_color.clamp(Vec3::ZERO, Vec3::ONE) * (0.25 + 0.75 * melanin_transmission);

        let diffuse = albedo * sin_tl;
        let primary_spec = Vec3::splat(lobe_primary * 0.25 * gain);
        let secondary_spec = albedo * (lobe_secondary * azim * 0.5 * gain);

        let total = diffuse + primary_spec + secondary_spec;
        Vec3::new(
            total.x.clamp(0.0, 4.0),
            total.y.clamp(0.0, 4.0),
            total.z.clamp(0.0, 4.0),
        )
    }

    /// Returns a biologically aged optical profile (`HairAging`) with reduced melanin,
    /// cooler silver-white base pigment shift, and slightly coarser cuticle roughness.
    #[must_use]
    pub fn with_aging(&self, age_factor: f32, gray_ratio: f32) -> Self {
        let age = sanitize_unit_scalar(age_factor);
        let gray = sanitize_unit_scalar(gray_ratio);
        let depigment = (gray * 0.85 + age * 0.35).clamp(0.0, 1.0);
        let silver_target = Vec3::new(0.82, 0.83, 0.86);
        let aged_base = self
            .base_color
            .clamp(Vec3::ZERO, Vec3::ONE)
            .lerp(silver_target, depigment);
        Self {
            base_color: aged_base,
            melanin: (self.melanin * (1.0 - depigment)).clamp(0.0, 1.0),
            roughness_longitudinal: (self.roughness_longitudinal + age * 0.08).clamp(0.02, 1.0),
            roughness_azimuthal: (self.roughness_azimuthal + age * 0.06).clamp(0.02, 1.0),
            shift_angle_rad: self.shift_angle_rad,
            dual_lobe_gain: self.dual_lobe_gain,
        }
    }
}

/// A single baked hair card quad with atlas UVs and strand tangent.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HairCardQuad {
    /// Four corner positions in character-local space.
    pub positions: [Vec3; 4],
    /// Four normalized atlas texture coordinates in `[0, 1]`.
    pub uvs: [Vec2; 4],
    /// Primary hair flow tangent along the card.
    pub tangent: Vec3,
    /// Source lock cluster identifier.
    pub lock_id: u32,
}

/// Baked hair card atlas mesh and grid dimensions.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct HairCardAtlas {
    /// Emitted card quads across all baked lock clusters.
    pub quads: Vec<HairCardQuad>,
    /// Number of columns in the card texture atlas.
    pub atlas_cols: u32,
    /// Number of rows in the card texture atlas.
    pub atlas_rows: u32,
}

impl HairCardAtlas {
    /// Returns the total in-memory byte footprint of the atlas struct and quad buffer.
    pub fn byte_footprint(&self) -> usize {
        std::mem::size_of::<Self>() + self.quads.len() * std::mem::size_of::<HairCardQuad>()
    }
}

/// Baked RGBA8 hair-card strand texture atlas consumed by `PERSONA_HAIR_CARD_WGSL`.
///
/// Channel layout per texel:
/// - `R`: Anti-aliased strand coverage alpha (`0..=255`).
/// - `G`: Deterministic per-strand ID / melanin variation (`0..=255`).
/// - `B`: Exact root-to-tip arc parameter `u` (`0` = root, `255` = tip).
/// - `A`: Encoded local tangent X component (`0..=255` mapping `[-1, 1]`, `128` = vertical).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HairCardTextureAtlas {
    /// Atlas texture width in texels.
    pub width: u32,
    /// Atlas texture height in texels.
    pub height: u32,
    /// Tightly-packed RGBA8 texel buffer (`width * height * 4` bytes).
    pub rgba_data: Vec<u8>,
}

impl HairCardTextureAtlas {
    /// Rasterizes hundreds of smooth, anti-aliased, varied-thickness cubic Bezier hair
    /// strands per atlas cell into an RGBA8 texture buffer (`R` = coverage alpha,
    /// `G` = strand ID variation, `B` = root-to-tip `u`, `A` = local tangent X encoded).
    ///
    /// Cells cycle across four groom styles (`straight`, `wavy`, `curly`, `coiled`),
    /// each built back-to-front from a dense opaque root core, clustered primary locks,
    /// and delicate tapering flyaways.
    #[must_use]
    pub fn bake_procedural_strand_atlas(width: u32, height: u32, cols: u32, rows: u32) -> Self {
        let w = width.max(1) as usize;
        let h = height.max(1) as usize;
        let cols_u = cols.max(1) as usize;
        let rows_u = rows.max(1) as usize;
        let mut rgba_data = vec![0_u8; w * h * 4];

        // Pre-seed every texel with baseline root-to-tip gradient and neutral tangent/ID.
        for row in 0..rows_u {
            let y0 = (row * h) / rows_u;
            let y1 = ((row + 1) * h) / rows_u;
            if y1 <= y0 {
                continue;
            }
            let cell_h = y1 - y0;
            for col in 0..cols_u {
                let x0 = (col * w) / cols_u;
                let x1 = ((col + 1) * w) / cols_u;
                if x1 <= x0 {
                    continue;
                }
                let cell_w = x1 - x0;
                let cell_idx = row * cols_u + col;
                bake_strand_atlas_cell(&mut rgba_data, w, x0, y0, cell_w, cell_h, cell_idx);
            }
        }

        Self {
            width: w as u32,
            height: h as u32,
            rgba_data,
        }
    }
}

fn eval_cubic_bezier(p0: Vec2, p1: Vec2, p2: Vec2, p3: Vec2, t: f32) -> Vec2 {
    let omt = 1.0 - t;
    let omt2 = omt * omt;
    let t2 = t * t;
    p0 * (omt2 * omt) + p1 * (3.0 * omt2 * t) + p2 * (3.0 * omt * t2) + p3 * (t2 * t)
}

fn eval_cubic_bezier_tangent(p0: Vec2, p1: Vec2, p2: Vec2, p3: Vec2, t: f32) -> Vec2 {
    let omt = 1.0 - t;
    (p1 - p0) * (3.0 * omt * omt) + (p2 - p1) * (6.0 * omt * t) + (p3 - p2) * (3.0 * t * t)
}

struct CellRasterBuffers {
    cell_w: usize,
    cell_h: usize,
    alpha: Vec<f32>,
    strand_id: Vec<f32>,
    root_to_tip: Vec<f32>,
    tan_x_enc: Vec<f32>,
}

impl CellRasterBuffers {
    fn new(cell_w: usize, cell_h: usize) -> Self {
        let px_count = cell_w * cell_h;
        let mut root_to_tip = vec![0.0_f32; px_count];
        for ly in 0..cell_h {
            let v = ((ly as f32 + 0.5) / cell_h as f32).clamp(0.0, 1.0);
            let row_start = ly * cell_w;
            root_to_tip[row_start..row_start + cell_w].fill(v);
        }
        Self {
            cell_w,
            cell_h,
            alpha: vec![0.0_f32; px_count],
            strand_id: vec![0.5_f32; px_count],
            root_to_tip,
            tan_x_enc: vec![0.5_f32; px_count],
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn rasterize_segment(
        &mut self,
        a: Vec2,
        b: Vec2,
        ra: f32,
        rb: f32,
        ua: f32,
        ub: f32,
        opacity_scale: f32,
        strand_id_val: f32,
        tan_x_encoded: f32,
    ) {
        let margin = ra.max(rb) + 1.1;
        let min_x = (a.x.min(b.x) - margin).floor().max(0.0) as isize;
        let max_x = (a.x.max(b.x) + margin)
            .ceil()
            .min((self.cell_w as isize - 1) as f32) as isize;
        let min_y = (a.y.min(b.y) - margin).floor().max(0.0) as isize;
        let max_y = (a.y.max(b.y) + margin)
            .ceil()
            .min((self.cell_h as isize - 1) as f32) as isize;
        if min_x > max_x || min_y > max_y {
            return;
        }

        let seg = b - a;
        let seg_len_sq = seg.length_squared();
        let inv_w = 1.0 / self.cell_w as f32;

        for py in min_y..=max_y {
            let cy = py as f32 + 0.5;
            let row_off = (py as usize) * self.cell_w;
            for px in min_x..=max_x {
                let cx = px as f32 + 0.5;
                let p = Vec2::new(cx, cy);
                let t_seg = if seg_len_sq > 1e-6 {
                    ((p - a).dot(seg) / seg_len_sq).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let closest = a + seg * t_seg;
                let dist = (p - closest).length();
                let r = ra + (rb - ra) * t_seg;

                // Energy-conserving coverage AA for both thick core locks and sub-pixel flyaways.
                let base_cov = if r < 0.55 {
                    let strength = (r / 0.55).clamp(0.24, 1.0);
                    (1.0 - smoothstep01(0.0, 1.05, dist)) * strength
                } else {
                    let inner = (r - 0.55).max(0.0);
                    let outer = r + 0.65;
                    1.0 - smoothstep01(inner, outer, dist)
                };

                if base_cov <= 1e-4 {
                    continue;
                }

                // Soft lateral margin feather avoids cross-cell bilinear bleeding.
                let ux = cx * inv_w;
                let side_fade = smoothstep01(0.0, 0.035, ux) * (1.0 - smoothstep01(0.965, 1.0, ux));
                let src_a = (base_cov * opacity_scale * side_fade).clamp(0.0, 1.0);
                if src_a <= 1e-4 {
                    continue;
                }

                let strand_u = (ua + (ub - ua) * t_seg).clamp(0.0, 1.0);
                let idx = row_off + px as usize;
                let dst_a = self.alpha[idx];
                let out_a = src_a + dst_a * (1.0 - src_a);
                if out_a > 1e-5 {
                    let inv_out = 1.0 / out_a;
                    let dst_w = dst_a * (1.0 - src_a);
                    self.strand_id[idx] =
                        (strand_id_val * src_a + self.strand_id[idx] * dst_w) * inv_out;
                    self.root_to_tip[idx] =
                        (strand_u * src_a + self.root_to_tip[idx] * dst_w) * inv_out;
                    self.tan_x_enc[idx] =
                        (tan_x_encoded * src_a + self.tan_x_enc[idx] * dst_w) * inv_out;
                    self.alpha[idx] = out_a.min(1.0);
                }
            }
        }
    }

    fn dilate_attributes_into_empty(&mut self, passes: usize) {
        let mut valid: Vec<bool> = self.alpha.iter().map(|&a| a > 0.02).collect();
        let mut next_id = self.strand_id.clone();
        let mut next_tan = self.tan_x_enc.clone();
        let mut next_valid = valid.clone();
        let cw = self.cell_w as isize;
        let ch = self.cell_h as isize;

        for _ in 0..passes {
            for ly in 0..ch {
                for lx in 0..cw {
                    let idx = (ly as usize) * self.cell_w + lx as usize;
                    if valid[idx] {
                        continue;
                    }
                    let mut sum_id = 0.0_f32;
                    let mut sum_tan = 0.0_f32;
                    let mut count = 0.0_f32;
                    for dy in -1..=1_isize {
                        let ny = ly + dy;
                        if ny < 0 || ny >= ch {
                            continue;
                        }
                        for dx in -1..=1_isize {
                            let nx = lx + dx;
                            if (dx == 0 && dy == 0) || nx < 0 || nx >= cw {
                                continue;
                            }
                            let n_idx = (ny as usize) * self.cell_w + nx as usize;
                            if valid[n_idx] {
                                sum_id += self.strand_id[n_idx];
                                sum_tan += self.tan_x_enc[n_idx];
                                count += 1.0;
                            }
                        }
                    }
                    if count > 0.0 {
                        next_id[idx] = sum_id / count;
                        next_tan[idx] = sum_tan / count;
                        next_valid[idx] = true;
                    }
                }
            }
            self.strand_id.copy_from_slice(&next_id);
            self.tan_x_enc.copy_from_slice(&next_tan);
            valid.copy_from_slice(&next_valid);
        }
    }
}

fn bake_strand_atlas_cell(
    rgba_data: &mut [u8],
    atlas_w: usize,
    x0: usize,
    y0: usize,
    cell_w: usize,
    cell_h: usize,
    cell_idx: usize,
) {
    let mut buf = CellRasterBuffers::new(cell_w, cell_h);
    let style = cell_idx % 4; // 0 = straight, 1 = wavy, 2 = curly, 3 = coiled
    let cell_seed = splitmix64((cell_idx as u64).wrapping_mul(0x9E37_79B9) ^ 0xA17A_5401);
    let cw = cell_w as f32;
    let ch = cell_h as f32;
    let px_scale = (cw / 256.0).max(0.22);
    let x_margin = (cw * 0.035).max(1.0).min(cw * 0.25);

    let (wave_amp_base, wave_cycles_min, wave_cycles_span, coil_y_amp, seg_count, clump_count) =
        match style {
            0 => (0.014, 0.55, 0.65, 0.0, 22_usize, 4_usize), // Straight
            1 => (0.052, 1.55, 0.95, 0.002, 30, 5),           // Wavy
            2 => (0.088, 3.10, 1.55, 0.011, 42, 6),           // Curly
            _ => (0.108, 5.40, 2.80, 0.020, 56, 6),           // Coiled
        };

    // Draw three back-to-front layers totaling 320 smooth cubic Bezier strands per cell:
    // (0) dense opaque root core, (1) primary body lock clumps, (2) delicate tapering flyaways.
    let layers: [(usize, f32, f32, f32, f32); 3] = [
        (140, 0.11, 0.89, 1.0, 0.95),  // Core: dense, broad root coverage
        (110, 0.07, 0.93, 0.72, 0.96), // Primary clumps: crisp varied locks
        (70, 0.04, 0.96, 0.44, 0.88),  // Flyaways: whisper-thin outer wisps
    ];

    let mut global_strand = 0_u64;
    let mut curve_pts = Vec::with_capacity(seg_count + 1);

    for (layer_idx, &(count, u_min, u_max, width_mul, base_opacity)) in layers.iter().enumerate() {
        for s in 0..count {
            let sid = cell_seed
                ^ (layer_idx as u64).wrapping_mul(0xD6E8_FEB8)
                ^ global_strand.wrapping_mul(0x9E37_79B9);
            global_strand += 1;

            let r0 = hash_unit(sid, 0x101);
            let r1 = hash_unit(sid, 0x202);
            let r2 = hash_unit(sid, 0x303);
            let r3 = hash_unit(sid, 0x404);
            let r4 = hash_unit(sid, 0x505);
            let r5 = hash_unit(sid, 0x606);

            let clump_idx = (s % clump_count) as f32;
            let clump_t = (clump_idx + 0.5) / clump_count as f32;
            let clump_u = u_min + (u_max - u_min) * clump_t;
            let clump_phase = hash_unit(cell_seed, clump_idx as u64 ^ 0xCC11) * TAU;
            let clump_tone = hash_unit(cell_seed, clump_idx as u64 ^ 0x77AA);

            // Distribute roots richly across the core while allowing delicate flyaway spread.
            let spread = match layer_idx {
                0 => (r0 + r1 - 1.0) * 0.34,
                1 => (r0 - 0.5) * 0.22,
                _ => (r0 - 0.5) * 0.40,
            };
            let root_u = if layer_idx == 0 {
                (0.5 + spread).clamp(u_min, u_max)
            } else {
                (clump_u + spread).clamp(u_min, u_max)
            };

            let tip_taper = if layer_idx == 2 { 0.88 } else { 0.62 };
            let tip_u = (0.5 + (root_u - 0.5) * tip_taper + (r2 - 0.5) * 0.14).clamp(u_min, u_max);

            let start_y = match layer_idx {
                0 => -0.02 * ch,
                1 => (-0.015 + r3 * 0.035) * ch,
                _ => (r3 * 0.16) * ch,
            };
            let end_v = match layer_idx {
                0 => 0.48 + r4 * 0.42,
                1 => 0.68 + r4 * 0.305,
                _ => 0.42 + r4 * 0.56,
            };
            let end_y = (end_v * ch).min(ch - 1.5);

            let bend1 = (r1 - 0.5) * 0.10 + (clump_t - 0.5) * -0.04;
            let bend2 = (r2 - 0.5) * 0.13 + (root_u - tip_u) * 0.25;
            let p0 = Vec2::new(root_u * cw, start_y);
            let p1 = Vec2::new(
                (root_u + bend1).clamp(0.03, 0.97) * cw,
                start_y + (end_y - start_y) * 0.34,
            );
            let p2 = Vec2::new(
                (tip_u + bend2).clamp(0.03, 0.97) * cw,
                start_y + (end_y - start_y) * 0.68,
            );
            let p3 = Vec2::new(tip_u * cw, end_y);

            let wave_cycles = wave_cycles_min + r5 * wave_cycles_span;
            let phase_jitter = if layer_idx == 2 {
                (r1 - 0.5) * 2.4
            } else {
                (r1 - 0.5) * 0.65
            };
            let wave_phase = clump_phase + phase_jitter;
            let wave_amp =
                wave_amp_base * cw * (0.65 + 0.70 * r2) * if layer_idx == 2 { 1.25 } else { 1.0 };
            let coil_y = coil_y_amp * ch * (0.6 + 0.8 * r3);

            // Distinct per-strand ID / melanin tone combining clump coherence & fiber variation.
            let strand_id_val = (clump_tone * 0.32 + r5 * 0.68).clamp(0.02, 0.98);
            let root_radius = ((0.95 + r2 * 1.45) * width_mul * px_scale).max(0.32);

            curve_pts.clear();
            for step in 0..=seg_count {
                let t = step as f32 / seg_count as f32;
                let base_pt = eval_cubic_bezier(p0, p1, p2, p3, t);
                let tang = eval_cubic_bezier_tangent(p0, p1, p2, p3, t).normalize_or(Vec2::Y);
                let perp = Vec2::new(tang.y, -tang.x);
                let env = smoothstep01(0.0, 0.14, t) * (0.42 + 0.58 * t);
                let theta = t * wave_cycles * TAU + wave_phase;
                let lateral = theta.sin() * wave_amp * env;
                let vertical_coil = theta.cos() * coil_y * env;
                let mut pt = base_pt + perp * lateral + Vec2::Y * vertical_coil;
                pt.x = pt.x.clamp(x_margin, (cw - x_margin).max(x_margin));
                pt.y = pt.y.clamp(0.0, (ch - 1.5).max(0.0));
                curve_pts.push(pt);
            }

            for step in 0..seg_count {
                let t0 = step as f32 / seg_count as f32;
                let t1 = (step + 1) as f32 / seg_count as f32;
                let a = curve_pts[step];
                let b = curve_pts[step + 1];
                let delta = b - a;
                let len = delta.length().max(1e-5);
                let tx = (delta.x / len).clamp(-1.0, 1.0);
                let tan_x_encoded = (tx * 0.5 + 0.5).clamp(0.0, 1.0);

                let taper0 = (1.0 - 0.78 * t0 * t0).max(0.18);
                let taper1 = (1.0 - 0.78 * t1 * t1).max(0.18);
                let tip_alpha = 1.0 - smoothstep01(0.76, 1.0, 0.5 * (t0 + t1));
                let opacity = base_opacity * (0.28 + 0.72 * tip_alpha);

                let ua = (a.y / ch).clamp(0.0, 1.0);
                let ub = (b.y / ch).clamp(0.0, 1.0);
                buf.rasterize_segment(
                    a,
                    b,
                    root_radius * taper0,
                    root_radius * taper1,
                    ua,
                    ub,
                    opacity,
                    strand_id_val,
                    tan_x_encoded,
                );
            }
        }
    }

    // Dilate strand ID & tangent X into transparent border texels to eliminate bilinear halos.
    buf.dilate_attributes_into_empty(2);

    for ly in 0..cell_h {
        let src_row = ly * cell_w;
        let dst_row = ((y0 + ly) * atlas_w + x0) * 4;
        for lx in 0..cell_w {
            let si = src_row + lx;
            let di = dst_row + lx * 4;
            rgba_data[di] = (buf.alpha[si].clamp(0.0, 1.0) * 255.0).round() as u8;
            rgba_data[di + 1] = (buf.strand_id[si].clamp(0.0, 1.0) * 255.0).round() as u8;
            rgba_data[di + 2] = (buf.root_to_tip[si].clamp(0.0, 1.0) * 255.0).round() as u8;
            rgba_data[di + 3] = (buf.tan_x_enc[si].clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
}

/// Tonic-style hierarchical guide tube defining a smooth, volumetric hair-lock silhouette.
///
/// Populates deterministic child [`HairStrand`] curves evenly across the tube cross-section
/// using golden-angle phyllotaxis disk sampling transported along parallel-transported
/// Catmull-Rom centerline frames, keeping every sample strictly bounded inside `radii`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct HairGuideTube {
    /// Centerline control points from root toward tip (at least 2 required).
    pub control_points: Vec<Vec3>,
    /// Per-control-point tube radius in meters (interpolated smoothly along arc length).
    pub radii: Vec<f32>,
    /// Number of child [`HairStrand`] curves generated inside the tube volume.
    pub strand_count: usize,
    /// Number of helical curl revolutions from root to tip.
    pub curl_turns: f32,
    /// Helical curl displacement amplitude in meters (clamped smoothly within the tube radius).
    pub curl_amp: f32,
}

fn eval_catmull_rom_vec3(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t: f32) -> Vec3 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((p1 * 2.0)
        + (p2 - p0) * t
        + (p0 * 2.0 - p1 * 5.0 + p2 * 4.0 - p3) * t2
        + (-p0 + p1 * 3.0 - p2 * 3.0 + p3) * t3)
}

fn sample_catmull_rom_polyline(points: &[Vec3], sample_count: usize) -> Vec<Vec3> {
    let n = points.len();
    if n == 0 || sample_count == 0 {
        return Vec::new();
    }
    if n == 1 || sample_count == 1 {
        return vec![points[0]; sample_count];
    }
    let segs = n - 1;
    let mut out = Vec::with_capacity(sample_count);
    for i in 0..sample_count {
        let u = i as f32 / (sample_count - 1) as f32;
        let scaled = u * segs as f32;
        let seg = (scaled.floor() as usize).min(segs - 1);
        let local_t = (scaled - seg as f32).clamp(0.0, 1.0);
        let p1 = points[seg];
        let p2 = points[seg + 1];
        let p0 = if seg == 0 {
            p1 * 2.0 - p2
        } else {
            points[seg - 1]
        };
        let p3 = if seg + 2 < n {
            points[seg + 2]
        } else {
            p2 * 2.0 - p1
        };
        out.push(eval_catmull_rom_vec3(p0, p1, p2, p3, local_t));
    }
    out
}

fn sample_radius_along(radii: &[f32], u: f32) -> f32 {
    if radii.is_empty() {
        return 0.015;
    }
    if radii.len() == 1 {
        return if radii[0].is_finite() {
            radii[0].max(0.0)
        } else {
            0.015
        };
    }
    let last = radii.len() - 1;
    let scaled = u.clamp(0.0, 1.0) * last as f32;
    let i0 = (scaled.floor() as usize).min(last);
    let i1 = (i0 + 1).min(last);
    let frac = scaled - i0 as f32;
    let r0 = if radii[i0].is_finite() {
        radii[i0].max(0.0)
    } else {
        0.015
    };
    let r1 = if radii[i1].is_finite() {
        radii[i1].max(0.0)
    } else {
        0.015
    };
    r0 + (r1 - r0) * frac
}

impl HairGuideTube {
    /// Populates `self.strand_count` smooth, gap-free [`HairStrand`] curves bounded inside
    /// the local tube radius along the interpolated Catmull-Rom centerline.
    #[must_use]
    pub fn populate_strands(&self, seed: u64) -> Vec<HairStrand> {
        if self.control_points.len() < 2 || self.strand_count == 0 {
            return Vec::new();
        }

        let sample_count = (self.control_points.len() * 3).clamp(6, 24);
        let spine = sample_catmull_rom_polyline(&self.control_points, sample_count);
        let first_dir = (spine[1] - spine[0]).normalize_or(Vec3::NEG_Y);
        let ref_normal = if first_dir.y.abs() < 0.92 {
            Vec3::Y
        } else {
            Vec3::Z
        };
        let frames = parallel_transport_frames(&spine, ref_normal);

        let local_radii: Vec<f32> = (0..sample_count)
            .map(|k| {
                let u = k as f32 / (sample_count - 1) as f32;
                sample_radius_along(&self.radii, u)
            })
            .collect();

        let turns = if self.curl_turns.is_finite() {
            self.curl_turns
        } else {
            0.0
        };
        let curl_amp_abs = if self.curl_amp.is_finite() {
            self.curl_amp.abs()
        } else {
            0.0
        };
        let golden_angle = std::f32::consts::PI * (3.0 - 5.0_f32.sqrt());
        let mut strands = Vec::with_capacity(self.strand_count);

        for i in 0..self.strand_count {
            let si = splitmix64(seed ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let jitter_ang = (hash_unit(si, 0xA1B2) - 0.5) * 0.36;
            let jitter_r = (hash_unit(si, 0xC3D4) - 0.5) * 0.08;
            let base_angle = i as f32 * golden_angle + jitter_ang;
            let disk_r_frac =
                (((i as f32 + 0.5) / self.strand_count as f32).sqrt() + jitter_r).clamp(0.0, 0.92);
            let curl_phase = base_angle * 0.25 + (hash_unit(si, 0xE5F6) - 0.5) * 0.45;
            let tone = 0.84 + 0.16 * hash_unit(si, 0x71A7);
            let root_fiber_width = (local_radii[0] * 0.12).clamp(0.0005, 0.004);

            let mut root_pos = spine[0];
            let mut control_points = Vec::with_capacity(sample_count - 1);
            let mut widths = Vec::with_capacity(sample_count);

            for k in 0..sample_count {
                let u = k as f32 / (sample_count - 1) as f32;
                let max_r = local_radii[k];
                let (_, right, binormal) = frames[k];

                // Reserve smooth radial headroom for helical curls so strands stay bounded
                // cleanly inside the tube silhouette without abrupt clipping kinks.
                let curl_env = smoothstep01(0.0, 0.22, u);
                let eff_curl_amp = curl_amp_abs * curl_env;
                let headroom = if max_r > 1e-6 {
                    (eff_curl_amp / max_r).min(0.65)
                } else {
                    0.0
                };
                let base_r = max_r * disk_r_frac * (1.0 - headroom * 0.75);
                let base_offset = (right * base_angle.cos() + binormal * base_angle.sin()) * base_r;

                let theta = u * turns * TAU + curl_phase;
                let curl_offset = (right * theta.cos() + binormal * theta.sin()) * eff_curl_amp;

                let mut total_offset = base_offset + curl_offset;
                let offset_len = total_offset.length();
                if offset_len > max_r && offset_len > 1e-8 {
                    total_offset *= max_r / offset_len;
                }

                let pt = spine[k] + total_offset;
                if k == 0 {
                    root_pos = pt;
                } else {
                    control_points.push(pt);
                }
                widths.push(root_fiber_width * (1.0 - 0.62 * u));
            }

            strands.push(HairStrand {
                root_pos,
                root_normal: frames[0].0,
                control_points,
                widths,
                tint: Vec3::splat(tone),
            });
        }

        strands
    }
}

/// Bakes guide-strand lock clusters into camera/tangentially aligned hair card quads.
#[derive(Clone, Copy, Debug, Default)]
pub struct StrandToCardBaker;

/// A card budget must leave one segment for each requested lock.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum HairCardBudgetError {
    #[error("card budget of {budget} cannot retain all {locks} locks")]
    TooFewCards { budget: usize, locks: usize },
    #[error("lock {0} references a missing hair guide")]
    MissingGuide(u32),
    #[error("lock {0} has nonfinite guide geometry or card settings")]
    InvalidGuide(u32),
}

impl StrandToCardBaker {
    /// Converts `clusters` referencing `strands` into a [`HairCardAtlas`] with normalized `[0, 1]` UVs.
    pub fn bake_cards(
        strands: &[HairStrand],
        clusters: &[HairLockCluster],
        atlas_cols: u32,
        atlas_rows: u32,
    ) -> HairCardAtlas {
        let guides = clusters.iter().enumerate().filter_map(|(index, cluster)| {
            Some((index, strands.get(cluster.guide_index)?, cluster, None))
        });
        Self::bake_selected(guides, atlas_cols, atlas_rows)
    }

    /// Bake at most `max_cards` quads while preserving each lock, root and tip.
    ///
    /// When reduction is needed, spend the available segments on the largest
    /// guide centerline deviations first. The selected source points retain
    /// the source arc-length coordinates and authored radii supplied to the
    /// card baker. The baker uses a 2 mm minimum width for card geometry.
    /// At equal error, source lock, segment and point order win. The source
    /// guides and the original unbounded bake remain unchanged.
    pub fn bake_cards_with_budget(
        strands: &[HairStrand],
        clusters: &[HairLockCluster],
        atlas_cols: u32,
        atlas_rows: u32,
        max_cards: usize,
    ) -> Result<HairCardAtlas, HairCardBudgetError> {
        if max_cards < clusters.len() {
            return Err(HairCardBudgetError::TooFewCards {
                budget: max_cards,
                locks: clusters.len(),
            });
        }
        let mut guides = Vec::with_capacity(clusters.len());
        let mut full_count = 0_usize;
        for cluster in clusters {
            let guide = strands
                .get(cluster.guide_index)
                .ok_or(HairCardBudgetError::MissingGuide(cluster.id))?;
            if !guide.root_pos.is_finite()
                || !guide.root_normal.is_finite()
                || guide.control_points.iter().any(|point| !point.is_finite())
                || guide.widths.iter().any(|width| !width.is_finite())
                || !cluster.clump_factor.is_finite()
                || !cluster.curl_amplitude.is_finite()
            {
                return Err(HairCardBudgetError::InvalidGuide(cluster.id));
            }
            full_count = full_count.saturating_add(guide.control_points.len().max(1));
            guides.push(guide);
        }
        if full_count <= max_cards {
            let coordinates: Vec<_> = guides
                .iter()
                .map(|guide| guide_arc_coordinates(guide))
                .collect();
            let guides = guides
                .into_iter()
                .zip(clusters)
                .zip(&coordinates)
                .enumerate()
                .map(|(index, ((guide, cluster), coordinates))| {
                    (index, guide, cluster, Some(coordinates.as_slice()))
                });
            return Ok(Self::bake_selected(guides, atlas_cols, atlas_rows));
        }
        let mut kept = Vec::with_capacity(guides.len());
        let mut pending = BinaryHeap::new();
        for (lock, guide) in guides.iter().enumerate() {
            let tip = guide.control_points.len();
            kept.push(BTreeSet::from([0, tip]));
            pending.extend(best_guide_split(guide, lock, 0, tip));
        }
        for _ in clusters.len()..max_cards {
            let Some(segment) = pending.pop() else {
                break;
            };
            let guide = guides[segment.lock];
            kept[segment.lock].insert(segment.split);
            pending.extend(best_guide_split(
                guide,
                segment.lock,
                segment.begin,
                segment.split,
            ));
            pending.extend(best_guide_split(
                guide,
                segment.lock,
                segment.split,
                segment.end,
            ));
        }
        let simplified: Vec<_> = guides
            .into_iter()
            .zip(&kept)
            .map(|(guide, points)| {
                let coordinates = guide_arc_coordinates(guide);
                if points.len() == guide.control_points.len() + 1 {
                    return (guide.clone(), coordinates);
                }
                let fallback_width = base_card_width(guide);
                let simplified = HairStrand {
                    root_pos: guide.root_pos,
                    root_normal: guide.root_normal,
                    control_points: points
                        .iter()
                        .skip(1)
                        .map(|&i| guide_point(guide, i))
                        .collect(),
                    widths: points
                        .iter()
                        .map(|&i| guide.widths.get(i).copied().unwrap_or(fallback_width))
                        .collect(),
                    tint: guide.tint,
                };
                let coordinates = points.iter().map(|&i| coordinates[i]).collect();
                (simplified, coordinates)
            })
            .collect();
        let guides = simplified.iter().zip(clusters).enumerate().map(
            |(index, ((guide, coordinates), cluster))| {
                (index, guide, cluster, Some(coordinates.as_slice()))
            },
        );
        Ok(Self::bake_selected(guides, atlas_cols, atlas_rows))
    }

    fn bake_selected<'a>(
        guides: impl Iterator<
            Item = (
                usize,
                &'a HairStrand,
                &'a HairLockCluster,
                Option<&'a [f32]>,
            ),
        >,
        atlas_cols: u32,
        atlas_rows: u32,
    ) -> HairCardAtlas {
        let cols = atlas_cols.max(1);
        let rows = atlas_rows.max(1);
        let total_cells = (cols as usize).saturating_mul(rows as usize).max(1);

        let mut quads = Vec::with_capacity(guides.size_hint().1.unwrap_or_default());

        for (cluster_idx, guide, cluster, coordinates) in guides {
            let cell = cluster_idx % total_cells;
            let col = (cell % cols as usize) as f32;
            let row = (cell / cols as usize) as f32;
            let u0 = col / cols as f32;
            let u1 = (col + 1.0) / cols as f32;
            let v0_cell = row / rows as f32;
            let v1_cell = (row + 1.0) / rows as f32;

            let mut points = Vec::with_capacity(guide.control_points.len() + 1);
            points.push(guide.root_pos);
            points.extend_from_slice(&guide.control_points);
            if points.len() < 2 {
                let fallback_dir = guide.root_normal.normalize_or(Vec3::Y);
                points.push(guide.root_pos + fallback_dir * 0.1);
            }

            let base_width = base_card_width(guide);
            let cluster_scale = 1.0
                + cluster.clump_factor.clamp(0.0, 2.0) * 0.5
                + cluster.curl_amplitude.abs() * 0.25;
            let seg_count = points.len() - 1;
            let frames = parallel_transport_frames(&points, guide.root_normal);

            for seg in 0..seg_count {
                let p0 = points[seg];
                let p1 = points[seg + 1];
                let delta = p1 - p0;
                let tangent = if delta.length_squared() > 1e-10 {
                    delta.normalize()
                } else {
                    guide.root_normal.normalize_or(Vec3::Y)
                };

                // Use parallel-transported ribbon frames so cards curve smoothly along the
                // strand without abrupt 90-degree flips across inflection points.
                let side_0 = frames[seg].1;
                let side_1 = frames[(seg + 1).min(frames.len() - 1)].1;

                let w0 = guide
                    .widths
                    .get(seg)
                    .copied()
                    .unwrap_or(base_width)
                    .max(0.002)
                    * cluster_scale
                    * 0.5;
                let w1 = guide
                    .widths
                    .get(seg + 1)
                    .copied()
                    .unwrap_or(base_width)
                    .max(0.002)
                    * cluster_scale
                    * 0.5;

                let (t0, t1) = coordinates.map_or_else(
                    || {
                        (
                            seg as f32 / seg_count as f32,
                            (seg + 1) as f32 / seg_count as f32,
                        )
                    },
                    |u| (u[seg], u[seg + 1]),
                );
                let v0 = v0_cell + (v1_cell - v0_cell) * t0;
                let v1 = v0_cell + (v1_cell - v0_cell) * t1;

                quads.push(HairCardQuad {
                    positions: [
                        p0 - side_0 * w0,
                        p0 + side_0 * w0,
                        p1 + side_1 * w1,
                        p1 - side_1 * w1,
                    ],
                    uvs: [
                        Vec2::new(u0, v0),
                        Vec2::new(u1, v0),
                        Vec2::new(u1, v1),
                        Vec2::new(u0, v1),
                    ],
                    tangent,
                    lock_id: cluster.id,
                });
            }
        }

        HairCardAtlas {
            quads,
            atlas_cols: cols,
            atlas_rows: rows,
        }
    }
}

fn base_card_width(guide: &HairStrand) -> f32 {
    if guide.widths.is_empty() {
        0.015
    } else {
        let sum: f32 = guide.widths.iter().copied().sum();
        (sum / guide.widths.len() as f32).max(0.002)
    }
}

fn guide_point(guide: &HairStrand, index: usize) -> Vec3 {
    if index == 0 {
        guide.root_pos
    } else {
        guide.control_points[index - 1]
    }
}

fn guide_arc_coordinates(guide: &HairStrand) -> Vec<f32> {
    if guide.control_points.is_empty() {
        return vec![0.0, 1.0];
    }
    let mut coordinates = Vec::with_capacity(guide.control_points.len() + 1);
    coordinates.push(0.0);
    let mut previous = guide.root_pos;
    let mut distance = 0.0;
    for &point in &guide.control_points {
        distance += previous.distance(point);
        coordinates.push(distance);
        previous = point;
    }
    if distance.is_finite() && distance > 1e-8 {
        for coordinate in &mut coordinates {
            *coordinate /= distance;
        }
    } else {
        for (index, coordinate) in coordinates.iter_mut().enumerate() {
            *coordinate = index as f32 / guide.control_points.len() as f32;
        }
    }
    coordinates
}

#[derive(Clone, Copy)]
struct GuideSplit {
    error_squared: f32,
    lock: usize,
    begin: usize,
    end: usize,
    split: usize,
}

impl Eq for GuideSplit {}

impl PartialEq for GuideSplit {
    fn eq(&self, rhs: &Self) -> bool {
        self.cmp(rhs).is_eq()
    }
}

impl PartialOrd for GuideSplit {
    fn partial_cmp(&self, rhs: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(rhs))
    }
}

impl Ord for GuideSplit {
    fn cmp(&self, rhs: &Self) -> std::cmp::Ordering {
        self.error_squared
            .total_cmp(&rhs.error_squared)
            .then_with(|| {
                (rhs.lock, rhs.begin, rhs.end, rhs.split)
                    .cmp(&(self.lock, self.begin, self.end, self.split))
            })
    }
}

fn best_guide_split(
    guide: &HairStrand,
    lock: usize,
    begin: usize,
    end: usize,
) -> Option<GuideSplit> {
    if end <= begin + 1 {
        return None;
    }
    let a = guide_point(guide, begin);
    let step = guide_point(guide, end) - a;
    let length_squared = step.length_squared().max(1e-10);
    (begin + 1..end)
        .map(|split| {
            let displacement = guide_point(guide, split) - a;
            let nearest = step * (displacement.dot(step) / length_squared).clamp(0.0, 1.0);
            let error_squared = displacement.distance_squared(nearest);
            GuideSplit {
                error_squared,
                lock,
                begin,
                end,
                split,
            }
        })
        .filter(|split| split.error_squared > 0.0)
        .max()
}

// ============================================================================
// AAA Hair Grooming Subsystems (any-hair ABI 101, mesh-2-hair, GroomLab,
// HairAging, com.unity.demoteam.hair & vkhr)
// ============================================================================

/// Wire/GPU ABI revision tag matching `any-hair` ABI 101 tied-hair layout.
pub const ANY_HAIR_ABI_VERSION: u32 = 101;

#[inline]
fn sanitize_unit_scalar(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn hash_unit(index: u64, salt: u64) -> f32 {
    let bits = splitmix64(index ^ salt);
    // 24-bit mantissa uniform in [0.0, 1.0)
    ((bits >> 40) as f32) / ((1u32 << 24) as f32)
}

#[inline]
fn smoothstep01(edge0: f32, edge1: f32, x: f32) -> f32 {
    let span = (edge1 - edge0).max(1e-6);
    let t = ((x - edge0) / span).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn strand_points_with_root(strand: &HairStrand) -> Vec<Vec3> {
    let mut pts = Vec::with_capacity(strand.control_points.len() + 1);
    pts.push(strand.root_pos);
    pts.extend_from_slice(&strand.control_points);
    if pts.len() < 2 {
        let dir = strand.root_normal.normalize_or(Vec3::Y);
        pts.push(strand.root_pos + dir * 0.05);
    }
    pts
}

fn resample_polyline(points: &[Vec3], target_count: usize) -> Vec<Vec3> {
    if points.is_empty() || target_count == 0 {
        return Vec::new();
    }
    if points.len() == 1 || target_count == 1 {
        return vec![points[0]; target_count];
    }
    let last_idx = points.len() - 1;
    let mut out = Vec::with_capacity(target_count);
    for i in 0..target_count {
        let t = i as f32 / (target_count - 1) as f32;
        let scaled = t * last_idx as f32;
        let idx0 = (scaled.floor() as usize).min(last_idx);
        let idx1 = (idx0 + 1).min(last_idx);
        let frac = scaled - idx0 as f32;
        out.push(points[idx0].lerp(points[idx1], frac));
    }
    out
}

fn parallel_transport_frames(points: &[Vec3], fallback_normal: Vec3) -> Vec<(Vec3, Vec3, Vec3)> {
    let n = points.len();
    let mut frames = Vec::with_capacity(n);
    if n == 0 {
        return frames;
    }
    let first_t = if n >= 2 {
        (points[1] - points[0]).normalize_or(fallback_normal.normalize_or(Vec3::Y))
    } else {
        fallback_normal.normalize_or(Vec3::Y)
    };
    let mut right = first_t.cross(fallback_normal);
    if right.length_squared() < 1e-8 {
        right = first_t.any_orthonormal_vector();
    } else {
        right = right.normalize();
    }
    let mut binormal = first_t.cross(right).normalize_or(Vec3::Z);
    frames.push((first_t, right, binormal));

    for i in 1..n {
        let t = if i + 1 < n {
            (points[i + 1] - points[i - 1]).normalize_or(frames[i - 1].0)
        } else {
            (points[i] - points[i - 1]).normalize_or(frames[i - 1].0)
        };
        // Gram-Schmidt transport from previous frame to keep Bishop twist smooth.
        let r_proj = right - t * t.dot(right);
        right = if r_proj.length_squared() > 1e-8 {
            r_proj.normalize()
        } else {
            t.any_orthonormal_vector()
        };
        binormal = t.cross(right).normalize_or(binormal);
        frames.push((t, right, binormal));
    }
    frames
}

/// `any-hair` ABI 101 per-curve XPBD simulation constraint metadata for tied
/// ponytails, braids, and buns.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct HairCurveXpbdAttrs {
    /// Tied-hair cluster identifier (`0` = free strand, `> 0` = shared hair-tie / ponytail / bun band).
    pub tie_group: u16,
    /// Normalized arc-length parameter `u` in `[0.0, 1.0]` where the hair tie/gather binds.
    pub tail_u: f32,
    /// Macro-hair structure identifier (e.g., braid plait index `0..3` or bun coil layer).
    pub structure_id: u16,
    /// Scalp/tie surface hold strength in `[0.0, 1.0]` pinning pre-tie segments against the skull.
    pub surface_hold: f32,
}

impl HairCurveXpbdAttrs {
    /// Unconstrained free hair curve attributes (`tie_group = 0`, `surface_hold = 0`).
    #[must_use]
    pub const fn free() -> Self {
        Self {
            tie_group: 0,
            tail_u: 0.0,
            structure_id: 0,
            surface_hold: 0.0,
        }
    }

    /// Ponytail ABI 101 attributes with shared `tie_group`, gather position `tail_u`, and scalp `surface_hold`.
    #[must_use]
    pub fn ponytail(tie_group: u16, tail_u: f32, surface_hold: f32) -> Self {
        Self {
            tie_group,
            tail_u: sanitize_unit_scalar(tail_u),
            structure_id: 0,
            surface_hold: sanitize_unit_scalar(surface_hold),
        }
    }

    /// Braided hair ABI 101 attributes assigning sub-strand `structure_id` inside `tie_group`.
    #[must_use]
    pub fn braid(tie_group: u16, structure_id: u16, tail_u: f32, surface_hold: f32) -> Self {
        Self {
            tie_group,
            tail_u: sanitize_unit_scalar(tail_u),
            structure_id,
            surface_hold: sanitize_unit_scalar(surface_hold),
        }
    }

    /// Coiled bun ABI 101 attributes holding almost the entire curve length against the scalp/bun core.
    #[must_use]
    pub fn bun(tie_group: u16, structure_id: u16, tail_u: f32, surface_hold: f32) -> Self {
        Self {
            tie_group,
            tail_u: sanitize_unit_scalar(tail_u).max(0.85),
            structure_id,
            surface_hold: sanitize_unit_scalar(surface_hold).max(0.75),
        }
    }

    /// Returns `true` if this curve belongs to a hair-tie / ponytail / braid / bun group.
    #[must_use]
    pub const fn is_tied(&self) -> bool {
        self.tie_group > 0
    }

    /// Effective scalp surface-hold constraint weight at normalized arc-length `strand_u` in `[0, 1]`.
    #[must_use]
    pub fn vertex_hold_weight(&self, strand_u: f32) -> f32 {
        let u = sanitize_unit_scalar(strand_u);
        let hold = sanitize_unit_scalar(self.surface_hold);
        let tail_u = sanitize_unit_scalar(self.tail_u);
        if self.is_tied() {
            if u <= tail_u {
                hold
            } else {
                let release = 1.0 - ((u - tail_u) / 0.08).clamp(0.0, 1.0);
                hold * release
            }
        } else {
            hold * (1.0 - u)
        }
    }

    /// Weight of the hair-tie ring gather constraint centered at `tail_u`.
    #[must_use]
    pub fn tie_band_weight(&self, strand_u: f32, band_half_width: f32) -> f32 {
        if !self.is_tied() {
            return 0.0;
        }
        let u = sanitize_unit_scalar(strand_u);
        let tail_u = sanitize_unit_scalar(self.tail_u);
        let hw = if band_half_width.is_finite() {
            band_half_width.max(0.01)
        } else {
            0.05
        };
        let d = (u - tail_u) / hw;
        (-d * d).exp()
    }

    /// Packs into 4 GPU-ready `u32` words matching `any-hair` ABI 101:
    /// `[tie_group | (structure_id << 16), tail_u_bits, surface_hold_bits, ANY_HAIR_ABI_VERSION]`.
    #[must_use]
    pub fn pack_abi_words(&self) -> [u32; 4] {
        let packed_ids = (self.tie_group as u32) | ((self.structure_id as u32) << 16);
        [
            packed_ids,
            sanitize_unit_scalar(self.tail_u).to_bits(),
            sanitize_unit_scalar(self.surface_hold).to_bits(),
            ANY_HAIR_ABI_VERSION,
        ]
    }

    /// Unpacks 4 ABI 101 words back into [`HairCurveXpbdAttrs`], verifying `ANY_HAIR_ABI_VERSION`.
    #[must_use]
    pub fn unpack_abi_words(words: [u32; 4]) -> Option<Self> {
        if words[3] != ANY_HAIR_ABI_VERSION {
            return None;
        }
        Some(Self {
            tie_group: (words[0] & 0xFFFF) as u16,
            structure_id: ((words[0] >> 16) & 0xFFFF) as u16,
            tail_u: sanitize_unit_scalar(f32::from_bits(words[1])),
            surface_hold: sanitize_unit_scalar(f32::from_bits(words[2])),
        })
    }
}

/// Convergence telemetry and deflated dermal mesh vertices produced by [`DirichletDermalReconstructor`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DirichletDeflationResult {
    /// Deflated mesh vertex positions clamped to the Dirichlet scalp boundary.
    pub deflated_vertices: Vec<Vec3>,
    /// Per-vertex boolean mask (`true` = pinned Dirichlet scalp boundary vertex).
    pub boundary_mask: Vec<bool>,
    /// Discrete Dirichlet energy before deflation.
    pub initial_energy: f32,
    /// Discrete Dirichlet energy after deflation (`<= initial_energy`).
    pub final_energy: f32,
    /// Monotonically non-increasing Dirichlet energy recorded after each iteration.
    pub energy_history: Vec<f32>,
    /// Maximum single-vertex displacement on the final iteration.
    pub max_residual: f32,
    /// Number of Gauss-Seidel relaxation sweeps executed.
    pub iterations_executed: usize,
}

/// `mesh-2-hair` Dirichlet Laplacian dermal reconstructor that deflates sculpted
/// hair or beard surface shells back onto the dermal scalp manifold and extracts
/// root-to-shell hair strands.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DirichletDermalReconstructor {
    /// Maximum Gauss-Seidel Laplacian sweeps.
    pub iterations: usize,
    /// Relaxation factor in `(0.05, 1.4]` (`1.0` = standard harmonic Gauss-Seidel).
    pub relaxation: f32,
    /// Whether to use clamped non-negative cotangent edge weights (`true`) or uniform graph weights (`false`).
    pub use_cotangent_weights: bool,
    /// Number of polyline control points generated per reconstructed hair strand.
    pub control_points_per_strand: usize,
    /// Base root radius in meters for reconstructed strands.
    pub strand_radius: f32,
    /// Early-stop max-vertex displacement tolerance in meters.
    pub convergence_epsilon: f32,
}

impl Default for DirichletDermalReconstructor {
    fn default() -> Self {
        Self {
            iterations: 96,
            relaxation: 1.0,
            use_cotangent_weights: true,
            control_points_per_strand: 6,
            strand_radius: 0.0012,
            convergence_epsilon: 1e-5,
        }
    }
}

impl DirichletDermalReconstructor {
    /// Detects topological open-boundary vertices (vertices touching edges with valence 1).
    #[must_use]
    pub fn detect_boundary_vertices(vertex_count: usize, triangles: &[[u32; 3]]) -> Vec<bool> {
        let mut edge_counts: HashMap<(u32, u32), u32> = HashMap::new();
        for &[a, b, c] in triangles {
            if (a as usize) >= vertex_count
                || (b as usize) >= vertex_count
                || (c as usize) >= vertex_count
            {
                continue;
            }
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let key = if u < v { (u, v) } else { (v, u) };
                *edge_counts.entry(key).or_insert(0) += 1;
            }
        }
        let mut mask = vec![false; vertex_count];
        for ((u, v), count) in edge_counts {
            if count == 1 {
                mask[u as usize] = true;
                mask[v as usize] = true;
            }
        }
        mask
    }

    fn build_laplacian_adjacency(
        &self,
        vertices: &[Vec3],
        triangles: &[[u32; 3]],
    ) -> Vec<Vec<(usize, f32)>> {
        let n = vertices.len();
        let mut edge_weights: HashMap<(usize, usize), f32> = HashMap::new();

        for &[a_u32, b_u32, c_u32] in triangles {
            let (a, b, c) = (a_u32 as usize, b_u32 as usize, c_u32 as usize);
            if a >= n || b >= n || c >= n || a == b || b == c || c == a {
                continue;
            }
            let pairs = [(a, b, c), (b, c, a), (c, a, b)];
            for (i, j, opp) in pairs {
                let w = if self.use_cotangent_weights {
                    let e1 = vertices[i] - vertices[opp];
                    let e2 = vertices[j] - vertices[opp];
                    let cross_len = e1.cross(e2).length();
                    if cross_len > 1e-7 {
                        // Clamped >= 0.05 guarantees an SPD M-matrix with monotonic energy decay.
                        (0.5 * e1.dot(e2) / cross_len).clamp(0.05, 16.0)
                    } else {
                        0.05
                    }
                } else {
                    1.0
                };
                let key = if i < j { (i, j) } else { (j, i) };
                *edge_weights.entry(key).or_insert(0.0) += w;
            }
        }

        let mut adj = vec![Vec::new(); n];
        for ((i, j), w) in edge_weights {
            let weight = w.max(1e-4);
            adj[i].push((j, weight));
            adj[j].push((i, weight));
        }
        adj
    }

    fn compute_dirichlet_energy(positions: &[Vec3], adj: &[Vec<(usize, f32)>]) -> f32 {
        let mut sum = 0.0_f32;
        for (i, neighbors) in adj.iter().enumerate() {
            for &(j, w) in neighbors {
                if i < j {
                    sum += 0.5 * w * (positions[i] - positions[j]).length_squared();
                }
            }
        }
        sum
    }

    /// Deflates a sculpted hair/beard shell back onto its Dirichlet boundary scalp manifold.
    ///
    /// If `pinned_indices` is empty, open topological rim vertices are pinned automatically.
    /// For closed meshes without open boundary edges, inner-most vertices closest to the
    /// centroid are pinned so the harmonic system remains strictly well-posed.
    #[must_use]
    pub fn deflate_shell(
        &self,
        vertices: &[Vec3],
        triangles: &[[u32; 3]],
        pinned_indices: &[usize],
    ) -> DirichletDeflationResult {
        let n = vertices.len();
        if n == 0 {
            return DirichletDeflationResult::default();
        }

        let mut boundary_mask = vec![false; n];
        if !pinned_indices.is_empty() {
            for &idx in pinned_indices {
                if idx < n {
                    boundary_mask[idx] = true;
                }
            }
        } else {
            boundary_mask = Self::detect_boundary_vertices(n, triangles);
        }

        if !boundary_mask.iter().any(|&b| b) {
            // Closed shell fallback: pin vertices nearest the shell centroid.
            let centroid = vertices.iter().copied().sum::<Vec3>() / n as f32;
            let mut min_d2 = f32::MAX;
            let mut max_d2 = 0.0_f32;
            for &v in vertices {
                let d2 = (v - centroid).length_squared();
                min_d2 = min_d2.min(d2);
                max_d2 = max_d2.max(d2);
            }
            let thresh = min_d2 + 0.12 * (max_d2 - min_d2);
            for (i, &v) in vertices.iter().enumerate() {
                if (v - centroid).length_squared() <= thresh + 1e-8 {
                    boundary_mask[i] = true;
                }
            }
        }

        let adj = self.build_laplacian_adjacency(vertices, triangles);
        let mut x = vertices.to_vec();
        let initial_energy = Self::compute_dirichlet_energy(&x, &adj);
        let omega = if self.relaxation.is_finite() {
            self.relaxation.clamp(0.05, 1.4)
        } else {
            1.0
        };
        let eps = if self.convergence_epsilon.is_finite() {
            self.convergence_epsilon.max(1e-8)
        } else {
            1e-5
        };

        let mut energy_history = Vec::with_capacity(self.iterations);
        let mut max_residual = 0.0_f32;
        let mut executed = 0usize;

        for _ in 0..self.iterations {
            let mut step_max = 0.0_f32;
            for i in 0..n {
                if boundary_mask[i] || adj[i].is_empty() {
                    continue;
                }
                let mut weighted_sum = Vec3::ZERO;
                let mut total_w = 0.0_f32;
                for &(j, w) in &adj[i] {
                    weighted_sum += x[j] * w;
                    total_w += w;
                }
                if total_w > 1e-8 {
                    let target = weighted_sum / total_w;
                    let next = x[i].lerp(target, omega);
                    let delta = (next - x[i]).length();
                    step_max = step_max.max(delta);
                    x[i] = next;
                }
            }
            executed += 1;
            max_residual = step_max;
            energy_history.push(Self::compute_dirichlet_energy(&x, &adj));
            if step_max <= eps {
                break;
            }
        }

        let final_energy = energy_history.last().copied().unwrap_or(initial_energy);
        DirichletDeflationResult {
            deflated_vertices: x,
            boundary_mask,
            initial_energy,
            final_energy,
            energy_history,
            max_residual,
            iterations_executed: executed,
        }
    }

    /// Reconstructs rooted [`HairStrand`] curves extending from the deflated dermal scalp
    /// out to the sculpted hair shell vertices.
    #[must_use]
    pub fn reconstruct_strands(
        &self,
        sculpted_vertices: &[Vec3],
        triangles: &[[u32; 3]],
        pinned_indices: &[usize],
        hair_flow_hint: Option<&[Vec3]>,
    ) -> (DirichletDeflationResult, Vec<HairStrand>) {
        let deflation = self.deflate_shell(sculpted_vertices, triangles, pinned_indices);
        let n = sculpted_vertices.len();
        if n == 0 {
            return (deflation, Vec::new());
        }

        // Compute smooth shell normals for outward orientation.
        let mut normals = vec![Vec3::ZERO; n];
        for &[a_u32, b_u32, c_u32] in triangles {
            let (a, b, c) = (a_u32 as usize, b_u32 as usize, c_u32 as usize);
            if a >= n || b >= n || c >= n {
                continue;
            }
            let face_n = (sculpted_vertices[b] - sculpted_vertices[a])
                .cross(sculpted_vertices[c] - sculpted_vertices[a]);
            normals[a] += face_n;
            normals[b] += face_n;
            normals[c] += face_n;
        }

        let cp_count = self.control_points_per_strand.max(2);
        let base_r = self.strand_radius.max(1e-4);
        let mut strands = Vec::new();

        for i in 0..n {
            if deflation.boundary_mask[i] {
                continue;
            }
            let root = deflation.deflated_vertices[i];
            let tip = sculpted_vertices[i];
            let delta = tip - root;
            let len = delta.length();
            if len <= 1e-5 {
                continue;
            }

            let mut root_n = normals[i].normalize_or(delta / len);
            if root_n.dot(delta) < 0.0 {
                root_n = -root_n;
            }

            let flow = hair_flow_hint
                .and_then(|hints| hints.get(i).copied())
                .map(|h| h.normalize_or_zero())
                .unwrap_or(Vec3::ZERO);
            let mid_control = root.lerp(tip, 0.5) + root_n * (len * 0.15) + flow * (len * 0.2);

            let mut control_points = Vec::with_capacity(cp_count);
            let mut widths = Vec::with_capacity(cp_count + 1);
            widths.push(base_r);
            for k in 1..=cp_count {
                let t = k as f32 / cp_count as f32;
                let omt = 1.0 - t;
                // Quadratic Bezier from dermal root through flow-tilted midpoint to outer shell tip.
                let pt = root * (omt * omt) + mid_control * (2.0 * omt * t) + tip * (t * t);
                control_points.push(pt);
                widths.push(base_r * (1.0 - 0.65 * t));
            }

            strands.push(HairStrand {
                root_pos: root,
                root_normal: root_n,
                control_points,
                widths,
                tint: Vec3::ONE,
            });
        }

        (deflation, strands)
    }
}

/// `mesh-2-hair` FUE (Follicular Unit Extraction) acute-angle root shingling planter.
///
/// Plants roots slightly sub-dermally along an acute emergence angle above the scalp
/// tangent plane so adjacent strands shingle cleanly along the local hair-flow field.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FueShinglingPlant {
    /// Acute emergence angle above the scalp tangent plane in `(0, PI/2)` radians (default ~25°).
    pub emergence_angle_rad: f32,
    /// Preferred world/local flow direction projected onto the scalp tangent plane.
    pub shingle_direction: Vec3,
    /// Sub-dermal root embedding depth in meters (`>= 0`).
    pub root_embed_depth_m: f32,
    /// Nominal planted strand length in meters.
    pub strand_length_m: f32,
    /// Downward gravity drape blend factor in `[0.0, 1.0]`.
    pub gravity_droop: f32,
    /// Deterministic angular jitter around the scalp normal in radians.
    pub jitter_radians: f32,
    /// Number of control points per planted strand.
    pub segment_count: usize,
    /// Root fiber width in meters.
    pub base_width: f32,
}

impl Default for FueShinglingPlant {
    fn default() -> Self {
        Self {
            emergence_angle_rad: 25.0_f32.to_radians(),
            shingle_direction: Vec3::new(0.0, -0.35, -1.0),
            root_embed_depth_m: 0.002,
            strand_length_m: 0.14,
            gravity_droop: 0.4,
            jitter_radians: 0.08,
            segment_count: 6,
            base_width: 0.0008,
        }
    }
}

impl FueShinglingPlant {
    /// Computes the acute emergent unit vector from `scalp_normal` and optional `flow_tangent_hint`.
    #[must_use]
    pub fn compute_emergent_direction(
        &self,
        scalp_normal: Vec3,
        flow_tangent_hint: Option<Vec3>,
        seed: u64,
    ) -> Vec3 {
        let n = scalp_normal.normalize_or(Vec3::Y);
        let raw_flow = flow_tangent_hint.unwrap_or(self.shingle_direction);
        let proj = raw_flow - n * raw_flow.dot(n);
        let mut tangent = if proj.length_squared() > 1e-8 {
            proj.normalize()
        } else {
            n.any_orthonormal_vector()
        };

        let jitter_amp = if self.jitter_radians.is_finite() {
            self.jitter_radians.abs()
        } else {
            0.0
        };
        if jitter_amp > 1e-6 {
            let angle = (hash_unit(seed, 0xF0E_5419) * 2.0 - 1.0) * jitter_amp;
            // Rodrigues rotation of tangent around scalp normal `n`.
            let (s, c) = angle.sin_cos();
            tangent = (tangent * c + n.cross(tangent) * s + n * n.dot(tangent) * (1.0 - c))
                .normalize_or(tangent);
        }

        let alpha = if self.emergence_angle_rad.is_finite() {
            self.emergence_angle_rad.clamp(0.05, FRAC_PI_2 - 0.05)
        } else {
            0.436
        };
        (tangent * alpha.cos() + n * alpha.sin()).normalize_or(n)
    }

    /// Plants a single shingled [`HairStrand`] anchored into the scalp at `scalp_pos`.
    #[must_use]
    pub fn plant_follicle(
        &self,
        scalp_pos: Vec3,
        scalp_normal: Vec3,
        flow_tangent_hint: Option<Vec3>,
        seed: u64,
        tint: Vec3,
    ) -> HairStrand {
        let n = scalp_normal.normalize_or(Vec3::Y);
        let embed = self.root_embed_depth_m.max(0.0);
        let root_pos = scalp_pos - n * embed;
        let emergent = self.compute_emergent_direction(n, flow_tangent_hint, seed);

        let segs = self.segment_count.max(2);
        let len = self.strand_length_m.max(0.01);
        let step_len = len / segs as f32;
        let droop = sanitize_unit_scalar(self.gravity_droop);
        let w0 = self.base_width.max(1e-4);

        let mut control_points = Vec::with_capacity(segs);
        let mut widths = Vec::with_capacity(segs + 1);
        widths.push(w0);

        let mut cur = root_pos;
        let mut dir = emergent;
        for s in 1..=segs {
            let u = s as f32 / segs as f32;
            dir = dir
                .lerp(Vec3::NEG_Y, droop * u * 0.45)
                .normalize_or(emergent);
            cur += dir * step_len;
            control_points.push(cur);
            widths.push(w0 * (1.0 - 0.6 * u));
        }

        HairStrand {
            root_pos,
            root_normal: n,
            control_points,
            widths,
            tint,
        }
    }

    /// Plants a batch of shingled strands across `(scalp_pos, scalp_normal)` root pairs.
    #[must_use]
    pub fn plant_on_scalp(
        &self,
        follicle_roots: &[(Vec3, Vec3)],
        flow_tangents: Option<&[Vec3]>,
        base_tint: Vec3,
    ) -> Vec<HairStrand> {
        follicle_roots
            .iter()
            .enumerate()
            .map(|(idx, &(pos, normal))| {
                let hint = flow_tangents.and_then(|t| t.get(idx).copied());
                self.plant_follicle(pos, normal, hint, idx as u64, base_tint)
            })
            .collect()
    }
}

/// Evaluates biological `HairAging` pigment shift and residual melanin for a strand.
///
/// Models gradual melanocyte depletion (`age_factor`) alongside stochastic per-follicle
/// canities graying (`gray_ratio`), transitioning strands toward neutral silver/white
/// while preserving deterministic salt-and-pepper distribution.
#[must_use]
pub fn evaluate_hair_aging_tint(
    base_tint: Vec3,
    strand_idx: usize,
    age_factor: f32,
    gray_ratio: f32,
) -> (Vec3, f32) {
    let age = sanitize_unit_scalar(age_factor);
    let gray = sanitize_unit_scalar(gray_ratio);
    let clamped_base = base_tint.clamp(Vec3::ZERO, Vec3::ONE);
    if age <= 0.0 && gray <= 0.0 {
        return (clamped_base, 1.0);
    }

    let follicle_threshold = hash_unit(strand_idx as u64, 0xA91_4A12);
    let silver_target = Vec3::new(0.84, 0.85, 0.88);
    let luma = clamped_base.dot(Vec3::new(0.2126, 0.7152, 0.0722));
    let ashy_base = clamped_base.lerp(Vec3::splat(luma.max(0.18)), age * 0.45);

    let canities_mix = if gray >= 0.9999 && age >= 0.9999 {
        1.0
    } else if follicle_threshold < gray {
        let margin = ((gray - follicle_threshold) / 0.12).clamp(0.0, 1.0);
        (0.55 + 0.45 * margin).max(age * 0.75)
    } else {
        age * 0.30
    };

    let aged_tint = ashy_base.lerp(silver_target, canities_mix.clamp(0.0, 1.0));
    let residual_melanin = (1.0 - canities_mix).clamp(0.0, 1.0);
    (aged_tint, residual_melanin)
}

/// Non-destructive procedural modifier operations for [`GroomNodeGraph`] (`iphg` / `GroomLab`
/// + `HairAging`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum GroomModifierKind {
    /// Scatters `count` dense child strands around existing guide roots within `radius`.
    Scatter {
        count: usize,
        radius: f32,
        seed: u64,
    },
    /// Interpolates smooth child strands between consecutive guide strand pairs.
    Interpolate {
        subdivisions_per_pair: usize,
        preserve_guides: bool,
    },
    /// Hierarchical coarse-to-fine multi-level strand clumping toward lock guides.
    MultiLevelClump {
        levels: u8,
        clump_strength: f32,
        tip_tightness: f32,
    },
    /// Helical Frenet/Bishop-frame curl deformation preserving scalp root anchoring.
    Curl {
        amplitude: f32,
        frequency: f32,
        phase: f32,
    },
    /// Multi-strand braid weaving (`sub_strands` plait, typically 3) up to `tie_u`.
    Braid {
        sub_strands: usize,
        twist_turns: f32,
        braid_radius: f32,
        tie_u: f32,
    },
    /// Capillary water clumping, gravity sag, and wet absorption darkening.
    WetnessClump { wetness: f32, gravity_sag: f32 },
    /// Biological `HairAging` melanin shift & stochastic silver/gray follicle transition.
    HairAgingMelanin { age_factor: f32, gray_ratio: f32 },
}

/// A single node in a non-destructive [`GroomNodeGraph`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GroomNode {
    /// Stable node identifier within the graph.
    pub id: u32,
    /// Human-readable node label.
    pub name: String,
    /// Whether this node executes during graph evaluation.
    pub enabled: bool,
    /// Blend weight in `[0.0, 1.0]` mixing modified geometry/tints with pre-node strands.
    pub blend: f32,
    /// Procedural modifier payload.
    pub kind: GroomModifierKind,
    /// Optional `any-hair` ABI 101 constraint override attached by this node.
    pub xpbd_override: Option<HairCurveXpbdAttrs>,
}

/// Non-destructive `iphg` / `GroomLab` procedural hair modifier DAG/stack.
///
/// Evaluates stacked modifiers cleanly onto fresh `Vec<HairStrand>` buffers without
/// ever mutating the artist's source guide strands.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GroomNodeGraph {
    /// Ordered modifier nodes executed from index `0` upward.
    pub nodes: Vec<GroomNode>,
    next_id: u32,
}

impl GroomNodeGraph {
    /// Creates an empty [`GroomNodeGraph`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            next_id: 1,
        }
    }

    /// Appends an enabled modifier node with full `1.0` blend and returns its node ID.
    pub fn push_node(&mut self, name: impl Into<String>, kind: GroomModifierKind) -> u32 {
        self.push_node_with_blend(name, 1.0, kind)
    }

    /// Appends an enabled modifier node with explicit `blend` in `[0.0, 1.0]`.
    pub fn push_node_with_blend(
        &mut self,
        name: impl Into<String>,
        blend: f32,
        kind: GroomModifierKind,
    ) -> u32 {
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        self.nodes.push(GroomNode {
            id,
            name: name.into(),
            enabled: true,
            blend: sanitize_unit_scalar(blend),
            kind,
            xpbd_override: None,
        });
        id
    }

    /// Toggles whether `node_id` participates in graph evaluation.
    pub fn set_enabled(&mut self, node_id: u32, enabled: bool) -> bool {
        if let Some(node) = self.nodes.iter_mut().find(|n| n.id == node_id) {
            node.enabled = enabled;
            true
        } else {
            false
        }
    }

    /// Evaluates all enabled modifier nodes non-destructively starting from `base_guides`.
    #[must_use]
    pub fn evaluate(&self, base_guides: &[HairStrand]) -> Vec<HairStrand> {
        let (strands, _) = self.evaluate_with_xpbd_attrs(base_guides, &[]);
        strands
    }

    /// Non-destructively evaluates all enabled modifier nodes and propagates aligned
    /// `any-hair` ABI 101 [`HairCurveXpbdAttrs`] per generated strand.
    #[must_use]
    pub fn evaluate_with_xpbd_attrs(
        &self,
        base_guides: &[HairStrand],
        base_attrs: &[HairCurveXpbdAttrs],
    ) -> (Vec<HairStrand>, Vec<HairCurveXpbdAttrs>) {
        let mut strands: Vec<HairStrand> = base_guides.to_vec();
        let mut attrs: Vec<HairCurveXpbdAttrs> = (0..strands.len())
            .map(|i| base_attrs.get(i).copied().unwrap_or_default())
            .collect();

        for node in &self.nodes {
            if !node.enabled || node.blend <= 0.0 {
                continue;
            }
            let blend = sanitize_unit_scalar(node.blend);
            let prev_strands = strands.clone();
            apply_groom_modifier(&mut strands, &mut attrs, node.kind);

            if blend < 1.0 && prev_strands.len() == strands.len() {
                for (cur, prev) in strands.iter_mut().zip(prev_strands.iter()) {
                    cur.root_pos = prev.root_pos.lerp(cur.root_pos, blend);
                    cur.root_normal = prev
                        .root_normal
                        .lerp(cur.root_normal, blend)
                        .normalize_or(cur.root_normal);
                    for (cp, p_cp) in cur
                        .control_points
                        .iter_mut()
                        .zip(prev.control_points.iter())
                    {
                        *cp = p_cp.lerp(*cp, blend);
                    }
                    cur.tint = prev.tint.lerp(cur.tint, blend);
                }
            }

            if let Some(over) = node.xpbd_override {
                attrs.fill(over);
            }
        }

        (strands, attrs)
    }
}

fn apply_groom_modifier(
    strands: &mut Vec<HairStrand>,
    attrs: &mut Vec<HairCurveXpbdAttrs>,
    kind: GroomModifierKind,
) {
    match kind {
        GroomModifierKind::Scatter {
            count,
            radius,
            seed,
        } => {
            if strands.is_empty() || count == 0 {
                return;
            }
            let parent_len = strands.len();
            let r = radius.max(0.0);
            let mut out_strands = Vec::with_capacity(parent_len + count);
            let mut out_attrs = Vec::with_capacity(parent_len + count);
            out_strands.extend(strands.iter().cloned());
            out_attrs.extend(attrs.iter().copied());

            for i in 0..count {
                let p_idx = i % parent_len;
                let parent = &strands[p_idx];
                let p_attr = attrs.get(p_idx).copied().unwrap_or_default();
                let n = parent.root_normal.normalize_or(Vec3::Y);
                let u_axis = n.any_orthonormal_vector();
                let v_axis = n.cross(u_axis).normalize_or(Vec3::Z);

                let angle = hash_unit(i as u64, seed ^ 0x51A7) * TAU;
                let dist = hash_unit(i as u64, seed ^ 0x9E37).sqrt() * r;
                let offset = (u_axis * angle.cos() + v_axis * angle.sin()) * dist;

                let mut child = parent.clone();
                child.root_pos += offset;
                for cp in &mut child.control_points {
                    *cp += offset;
                }
                out_strands.push(child);
                out_attrs.push(p_attr);
            }
            *strands = out_strands;
            *attrs = out_attrs;
        }
        GroomModifierKind::Interpolate {
            subdivisions_per_pair,
            preserve_guides,
        } => {
            if strands.len() < 2 || subdivisions_per_pair == 0 {
                return;
            }
            let mut out_strands = Vec::new();
            let mut out_attrs = Vec::new();
            for i in 0..(strands.len() - 1) {
                let a = &strands[i];
                let b = &strands[i + 1];
                let attr_a = attrs.get(i).copied().unwrap_or_default();
                let attr_b = attrs.get(i + 1).copied().unwrap_or_default();
                if preserve_guides {
                    out_strands.push(a.clone());
                    out_attrs.push(attr_a);
                }

                let target_cp = a.control_points.len().max(b.control_points.len()).max(1);
                let pts_a = resample_polyline(&a.control_points, target_cp);
                let pts_b = resample_polyline(&b.control_points, target_cp);

                for sub in 1..=subdivisions_per_pair {
                    let t = sub as f32 / (subdivisions_per_pair + 1) as f32;
                    let control_points = pts_a
                        .iter()
                        .zip(pts_b.iter())
                        .map(|(&pa, &pb)| pa.lerp(pb, t))
                        .collect();
                    let w_len = a.widths.len().min(b.widths.len());
                    let widths = (0..w_len)
                        .map(|wi| a.widths[wi] * (1.0 - t) + b.widths[wi] * t)
                        .collect();
                    out_strands.push(HairStrand {
                        root_pos: a.root_pos.lerp(b.root_pos, t),
                        root_normal: a.root_normal.lerp(b.root_normal, t).normalize_or(Vec3::Y),
                        control_points,
                        widths,
                        tint: a.tint.lerp(b.tint, t),
                    });
                    out_attrs.push(if t < 0.5 { attr_a } else { attr_b });
                }
            }
            if preserve_guides && let Some(last) = strands.last() {
                out_strands.push(last.clone());
                out_attrs.push(attrs.last().copied().unwrap_or_default());
            }
            *strands = out_strands;
            *attrs = out_attrs;
        }
        GroomModifierKind::MultiLevelClump {
            levels,
            clump_strength,
            tip_tightness,
        } => {
            if strands.len() < 2 {
                return;
            }
            let lvl_count = levels.max(1);
            let strength = sanitize_unit_scalar(clump_strength);
            let tight = if tip_tightness.is_finite() {
                tip_tightness.clamp(0.1, 4.0)
            } else {
                1.0
            };

            for lvl in 0..lvl_count {
                let cluster_span = (1usize << (lvl_count - lvl) as u32).max(2);
                let lvl_weight = strength / (1.0 + lvl as f32 * 0.35);
                let snapshot = strands.clone();

                for (idx, strand) in strands.iter_mut().enumerate() {
                    let guide_idx = (idx / cluster_span) * cluster_span;
                    if guide_idx == idx || guide_idx >= snapshot.len() {
                        continue;
                    }
                    let guide = &snapshot[guide_idx];
                    let cp_len = strand.control_points.len();
                    if cp_len == 0 || guide.control_points.is_empty() {
                        continue;
                    }
                    let resampled_guide = resample_polyline(&guide.control_points, cp_len);
                    for (k, cp) in strand.control_points.iter_mut().enumerate() {
                        let u = (k + 1) as f32 / cp_len as f32;
                        let w = (lvl_weight * u.powf(1.0 / tight)).clamp(0.0, 1.0);
                        *cp = cp.lerp(resampled_guide[k], w);
                    }
                }
            }
        }
        GroomModifierKind::Curl {
            amplitude,
            frequency,
            phase,
        } => {
            for (s_idx, strand) in strands.iter_mut().enumerate() {
                let cp_len = strand.control_points.len();
                if cp_len == 0 {
                    continue;
                }
                let pts = strand_points_with_root(strand);
                let frames = parallel_transport_frames(&pts, strand.root_normal);
                let strand_phase = hash_unit(s_idx as u64, 0xC021) * 0.5;
                for k in 0..cp_len {
                    let u = (k + 1) as f32 / cp_len as f32;
                    let amp_u = amplitude * smoothstep01(0.0, 0.25, u);
                    let theta = (u * frequency + strand_phase) * TAU + phase;
                    let (_, right, binormal) = frames[(k + 1).min(frames.len() - 1)];
                    strand.control_points[k] +=
                        (right * theta.cos() + binormal * theta.sin()) * amp_u;
                }
            }
        }
        GroomModifierKind::Braid {
            sub_strands,
            twist_turns,
            braid_radius,
            tie_u,
        } => {
            if strands.is_empty() {
                return;
            }
            let plait_count = sub_strands.max(2);
            let max_cp = strands
                .iter()
                .map(|s| s.control_points.len())
                .max()
                .unwrap_or(0);
            if max_cp == 0 {
                return;
            }

            // Compute shared braid centerline across all participating strands.
            let mut centerline = vec![Vec3::ZERO; max_cp];
            let mut counts = vec![0usize; max_cp];
            let mut center_root = Vec3::ZERO;
            for strand in strands.iter() {
                center_root += strand.root_pos;
                let resampled = resample_polyline(&strand.control_points, max_cp);
                for (k, pt) in resampled.into_iter().enumerate() {
                    centerline[k] += pt;
                    counts[k] += 1;
                }
            }
            center_root /= strands.len() as f32;
            for k in 0..max_cp {
                if counts[k] > 0 {
                    centerline[k] /= counts[k] as f32;
                }
            }
            let mut spine = Vec::with_capacity(max_cp + 1);
            spine.push(center_root);
            spine.extend_from_slice(&centerline);
            let frames = parallel_transport_frames(&spine, Vec3::Y);
            let tie_bound = sanitize_unit_scalar(tie_u).max(0.05);

            for (s_idx, strand) in strands.iter_mut().enumerate() {
                let sub = s_idx % plait_count;
                let cp_len = strand.control_points.len();
                if cp_len == 0 {
                    continue;
                }
                for k in 0..cp_len {
                    let u = (k + 1) as f32 / cp_len as f32;
                    let c_idx = ((u * (max_cp - 1) as f32).round() as usize).min(max_cp - 1);
                    let (_, right, binormal) = frames[(c_idx + 1).min(frames.len() - 1)];
                    if u <= tie_bound {
                        let theta = u * twist_turns * TAU + (sub as f32 * TAU) / plait_count as f32;
                        let pinch = 1.0 - 0.7 * smoothstep01(tie_bound * 0.85, tie_bound, u);
                        let envelope = smoothstep01(0.0, 0.15, u) * pinch;
                        // Classic figure-8 three-strand plait cross-section.
                        let offset = (right * theta.cos() + binormal * (0.5 * (2.0 * theta).sin()))
                            * (braid_radius * envelope);
                        strand.control_points[k] = centerline[c_idx] + offset;
                    } else {
                        let tail_offset = strand.control_points[k] - centerline[c_idx];
                        strand.control_points[k] = centerline[c_idx] + tail_offset * 0.35;
                    }
                }
                if let Some(attr) = attrs.get_mut(s_idx) {
                    if attr.tie_group == 0 {
                        attr.tie_group = 1;
                    }
                    attr.structure_id = sub as u16;
                    attr.tail_u = tie_bound;
                    attr.surface_hold = attr.surface_hold.max(0.45);
                }
            }
        }
        GroomModifierKind::WetnessClump {
            wetness,
            gravity_sag,
        } => {
            let w = sanitize_unit_scalar(wetness);
            if w <= 0.0 || strands.is_empty() {
                return;
            }
            let snapshot = strands.clone();
            let group_size = 4usize;
            for (idx, strand) in strands.iter_mut().enumerate() {
                let guide_idx = (idx / group_size) * group_size;
                let guide = &snapshot[guide_idx.min(snapshot.len() - 1)];
                let cp_len = strand.control_points.len();
                if cp_len > 0 && !guide.control_points.is_empty() {
                    let guide_pts = resample_polyline(&guide.control_points, cp_len);
                    for (k, cp) in strand.control_points.iter_mut().enumerate() {
                        let u = (k + 1) as f32 / cp_len as f32;
                        let pulled = cp.lerp(guide_pts[k], (0.65 * w * u).clamp(0.0, 1.0));
                        *cp = pulled + Vec3::NEG_Y * (gravity_sag.max(0.0) * w * u * u);
                    }
                }
                // Wet hair absorbs more light internally, darkening diffuse tint.
                strand.tint = (strand.tint * (1.0 - 0.38 * w)).clamp(Vec3::ZERO, Vec3::ONE);
            }
        }
        GroomModifierKind::HairAgingMelanin {
            age_factor,
            gray_ratio,
        } => {
            for (idx, strand) in strands.iter_mut().enumerate() {
                let (aged_tint, _) =
                    evaluate_hair_aging_tint(strand.tint, idx, age_factor, gray_ratio);
                strand.tint = aged_tint;
            }
        }
    }
}

/// Octahedral unit-vector projection into `[-1, 1]^2` (Cigolle et al., matching `vkhr`).
#[must_use]
pub fn octahedral_encode_dir(dir: Vec3) -> Vec2 {
    let n = dir.normalize_or(Vec3::Y);
    let l1 = (n.x.abs() + n.y.abs() + n.z.abs()).max(1e-8);
    let mut p = Vec2::new(n.x / l1, n.y / l1);
    if n.z < 0.0 {
        let sx = if p.x >= 0.0 { 1.0 } else { -1.0 };
        let sy = if p.y >= 0.0 { 1.0 } else { -1.0 };
        let ox = p.x;
        let oy = p.y;
        p.x = (1.0 - oy.abs()) * sx;
        p.y = (1.0 - ox.abs()) * sy;
    }
    p
}

/// Octahedral `[-1, 1]^2` decoding back into a unit 3D vector.
#[must_use]
pub fn octahedral_decode_dir(p: Vec2) -> Vec3 {
    let mut n = Vec3::new(p.x, p.y, 1.0 - p.x.abs() - p.y.abs());
    if n.z < 0.0 {
        let sx = if n.x >= 0.0 { 1.0 } else { -1.0 };
        let sy = if n.y >= 0.0 { 1.0 } else { -1.0 };
        let ox = n.x;
        let oy = n.y;
        n.x = (1.0 - oy.abs()) * sx;
        n.y = (1.0 - ox.abs()) * sy;
    }
    n.normalize_or(Vec3::Y)
}

/// 3D hair volume voxel grid providing:
/// - `com.unity.demoteam.hair`-style strand density & pressure-gradient volume preservation
/// - `vkhr`-style 4-byte/voxel quantized tangent + density + coherence volume LOD
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HairVolumeVoxelGrid {
    /// Voxel dimensions `[nx, ny, nz]` (each `>= 1`).
    pub dims: [u32; 3],
    /// World/character-local AABB minimum corner.
    pub bounds_min: Vec3,
    /// World/character-local AABB maximum corner.
    pub bounds_max: Vec3,
    /// Physical size of a single voxel along each axis in meters.
    pub voxel_size: Vec3,
    /// Target equilibrium strand density above which repulsive pressure activates.
    pub target_density: f32,
    /// Pressure stiffness multiplier (`pressure = max(0, density - target_density) * pressure_stiffness`).
    pub pressure_stiffness: f32,
    /// Maximum density observed across the grid during the last solve (used for `vkhr` LOD scaling).
    pub max_density: f32,
    /// Accumulated strand density per voxel (`nx * ny * nz`).
    pub density: Vec<f32>,
    /// Computed volume-preservation pressure per voxel.
    pub pressure: Vec<f32>,
    /// Central-difference spatial pressure gradient `grad(P)` per voxel.
    pub pressure_gradient: Vec<Vec3>,
    /// Density-weighted unit strand flow tangent per voxel.
    pub mean_tangent: Vec<Vec3>,
    /// `vkhr` 32-bit quantized `(oct_x: u8, oct_y: u8, density: u8, coherence: u8)` per voxel.
    pub vkhr_quantized: Vec<u32>,
    accum_tangent: Vec<Vec3>,
}

impl HairVolumeVoxelGrid {
    /// Creates an empty [`HairVolumeVoxelGrid`] covering `[bounds_min, bounds_max]`.
    #[must_use]
    pub fn new(
        bounds_min: Vec3,
        bounds_max: Vec3,
        dims: [u32; 3],
        target_density: f32,
        pressure_stiffness: f32,
    ) -> Self {
        let nx = dims[0].max(1);
        let ny = dims[1].max(1);
        let nz = dims[2].max(1);
        let safe_min = bounds_min.min(bounds_max);
        let safe_max = bounds_max.max(safe_min + Vec3::splat(1e-3));
        let voxel_size = (safe_max - safe_min) / Vec3::new(nx as f32, ny as f32, nz as f32);
        let count = (nx as usize) * (ny as usize) * (nz as usize);
        Self {
            dims: [nx, ny, nz],
            bounds_min: safe_min,
            bounds_max: safe_max,
            voxel_size,
            target_density: target_density.max(0.0),
            pressure_stiffness: pressure_stiffness.max(0.0),
            max_density: 0.0,
            density: vec![0.0; count],
            pressure: vec![0.0; count],
            pressure_gradient: vec![Vec3::ZERO; count],
            mean_tangent: vec![Vec3::Y; count],
            vkhr_quantized: vec![0; count],
            accum_tangent: vec![Vec3::ZERO; count],
        }
    }

    /// Builds and solves a [`HairVolumeVoxelGrid`] automatically sized around `strands`.
    #[must_use]
    pub fn from_strands(
        strands: &[HairStrand],
        dims: [u32; 3],
        padding: f32,
        target_density: f32,
        pressure_stiffness: f32,
    ) -> Self {
        let pad = padding.max(0.01);
        let mut bmin = Vec3::splat(f32::MAX);
        let mut bmax = Vec3::splat(f32::NEG_INFINITY);
        let mut any_point = false;

        for strand in strands {
            bmin = bmin.min(strand.root_pos);
            bmax = bmax.max(strand.root_pos);
            any_point = true;
            for &cp in &strand.control_points {
                bmin = bmin.min(cp);
                bmax = bmax.max(cp);
            }
        }

        if !any_point {
            bmin = Vec3::splat(-0.25);
            bmax = Vec3::splat(0.25);
        } else {
            bmin -= Vec3::splat(pad);
            bmax += Vec3::splat(pad);
        }

        let mut grid = Self::new(bmin, bmax, dims, target_density, pressure_stiffness);
        grid.splat_strands(strands);
        grid
    }

    #[inline]
    fn voxel_index(&self, ix: u32, iy: u32, iz: u32) -> usize {
        let nx = self.dims[0] as usize;
        let ny = self.dims[1] as usize;
        ix as usize + (iy as usize) * nx + (iz as usize) * nx * ny
    }

    /// Clears accumulated density, pressure, gradients, and quantized LOD words.
    pub fn clear(&mut self) {
        self.max_density = 0.0;
        self.density.fill(0.0);
        self.pressure.fill(0.0);
        self.pressure_gradient.fill(Vec3::ZERO);
        self.mean_tangent.fill(Vec3::Y);
        self.vkhr_quantized.fill(0);
        self.accum_tangent.fill(Vec3::ZERO);
    }

    /// Trilinearly splats strand mass and directional tangents into the 3D grid and solves
    /// pressure gradients + `vkhr` quantized LOD voxels.
    pub fn splat_strands(&mut self, strands: &[HairStrand]) {
        self.clear();
        for strand in strands {
            let pts = strand_points_with_root(strand);
            for seg in 0..(pts.len() - 1) {
                let p0 = pts[seg];
                let p1 = pts[seg + 1];
                let delta = p1 - p0;
                let seg_len = delta.length();
                if seg_len <= 1e-7 {
                    continue;
                }
                let tangent = delta / seg_len;
                let w = strand.widths.get(seg).copied().unwrap_or(0.002).max(0.001);
                let sample_steps = 3usize;
                let sample_mass = (seg_len * (0.5 + w * 100.0)) / sample_steps as f32;
                for s in 0..sample_steps {
                    let t = (s as f32 + 0.5) / sample_steps as f32;
                    let pos = p0.lerp(p1, t);
                    self.splat_sample(pos, tangent, sample_mass);
                }
            }
        }
        self.solve_pressure_and_quantize();
    }

    fn splat_sample(&mut self, world_pos: Vec3, tangent: Vec3, mass: f32) {
        let rel = (world_pos - self.bounds_min) / self.voxel_size;
        let gx = rel.x - 0.5;
        let gy = rel.y - 0.5;
        let gz = rel.z - 0.5;

        let nx = self.dims[0] as i32;
        let ny = self.dims[1] as i32;
        let nz = self.dims[2] as i32;

        let x0 = gx.floor() as i32;
        let y0 = gy.floor() as i32;
        let z0 = gz.floor() as i32;
        let fx = (gx - x0 as f32).clamp(0.0, 1.0);
        let fy = (gy - y0 as f32).clamp(0.0, 1.0);
        let fz = (gz - z0 as f32).clamp(0.0, 1.0);

        for dz in 0..=1 {
            let cz = (z0 + dz).clamp(0, nz - 1) as u32;
            let wz = if dz == 0 { 1.0 - fz } else { fz };
            for dy in 0..=1 {
                let cy = (y0 + dy).clamp(0, ny - 1) as u32;
                let wy = if dy == 0 { 1.0 - fy } else { fy };
                for dx in 0..=1 {
                    let cx = (x0 + dx).clamp(0, nx - 1) as u32;
                    let wx = if dx == 0 { 1.0 - fx } else { fx };
                    let weight = mass * wx * wy * wz;
                    let idx = self.voxel_index(cx, cy, cz);
                    self.density[idx] += weight;
                    self.accum_tangent[idx] += tangent * weight;
                }
            }
        }
    }

    /// Recomputes pressure, spatial pressure gradients, mean tangents, and `vkhr` packed LOD words.
    pub fn solve_pressure_and_quantize(&mut self) {
        let mut max_d = 0.0_f32;
        for (i, &d) in self.density.iter().enumerate() {
            max_d = max_d.max(d);
            self.pressure[i] = (d - self.target_density).max(0.0) * self.pressure_stiffness;
        }
        self.max_density = max_d;
        let density_norm = max_d.max(self.target_density).max(1e-5);

        let nx = self.dims[0];
        let ny = self.dims[1];
        let nz = self.dims[2];

        for iz in 0..nz {
            let z_lo = iz.saturating_sub(1);
            let z_hi = (iz + 1).min(nz - 1);
            let span_z = ((z_hi - z_lo).max(1) as f32) * self.voxel_size.z;
            for iy in 0..ny {
                let y_lo = iy.saturating_sub(1);
                let y_hi = (iy + 1).min(ny - 1);
                let span_y = ((y_hi - y_lo).max(1) as f32) * self.voxel_size.y;
                for ix in 0..nx {
                    let x_lo = ix.saturating_sub(1);
                    let x_hi = (ix + 1).min(nx - 1);
                    let span_x = ((x_hi - x_lo).max(1) as f32) * self.voxel_size.x;

                    let idx = self.voxel_index(ix, iy, iz);
                    let gx = (self.pressure[self.voxel_index(x_hi, iy, iz)]
                        - self.pressure[self.voxel_index(x_lo, iy, iz)])
                        / span_x;
                    let gy = (self.pressure[self.voxel_index(ix, y_hi, iz)]
                        - self.pressure[self.voxel_index(ix, y_lo, iz)])
                        / span_y;
                    let gz = (self.pressure[self.voxel_index(ix, iy, z_hi)]
                        - self.pressure[self.voxel_index(ix, iy, z_lo)])
                        / span_z;
                    self.pressure_gradient[idx] = Vec3::new(gx, gy, gz);

                    let d = self.density[idx];
                    let sum_t = self.accum_tangent[idx];
                    let sum_t_len = sum_t.length();
                    let mean_t = if sum_t_len > 1e-8 {
                        sum_t / sum_t_len
                    } else {
                        Vec3::Y
                    };
                    let coherence = if d > 1e-6 {
                        (sum_t_len / d).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    self.mean_tangent[idx] = mean_t;
                    self.vkhr_quantized[idx] =
                        Self::pack_vkhr_tangent_density(mean_t, d / density_norm, coherence);
                }
            }
        }
    }

    /// Raymarches through the 3D strand density grid from `world_pos` toward `light_dir`
    /// to accumulate optical depth `tau = integral(density * ds)` for volumetric
    /// Beer-Lambert self-shadowing (`exp(-sigma * tau)`).
    #[must_use]
    pub fn sample_optical_depth(&self, world_pos: Vec3, light_dir: Vec3, steps: u32) -> f32 {
        if steps == 0 || !world_pos.is_finite() || !light_dir.is_finite() {
            return 0.0;
        }
        let dir = light_dir.normalize_or_zero();
        if dir == Vec3::ZERO {
            return 0.0;
        }

        // Ray-AABB slab intersection against [bounds_min, bounds_max] with t >= 0.
        let mut t_enter = 0.0_f32;
        let mut t_exit = f32::INFINITY;
        let ro = world_pos.to_array();
        let rd = dir.to_array();
        let bmin = self.bounds_min.to_array();
        let bmax = self.bounds_max.to_array();

        for axis in 0..3 {
            if rd[axis].abs() < 1e-8 {
                if ro[axis] < bmin[axis] || ro[axis] > bmax[axis] {
                    return 0.0;
                }
            } else {
                let inv_d = 1.0 / rd[axis];
                let mut t0 = (bmin[axis] - ro[axis]) * inv_d;
                let mut t1 = (bmax[axis] - ro[axis]) * inv_d;
                if t0 > t1 {
                    std::mem::swap(&mut t0, &mut t1);
                }
                t_enter = t_enter.max(t0);
                t_exit = t_exit.min(t1);
                if t_exit <= t_enter {
                    return 0.0;
                }
            }
        }

        let span = t_exit - t_enter;
        if !span.is_finite() || span <= 1e-7 {
            return 0.0;
        }

        let dt = span / steps as f32;
        let mut depth = 0.0_f32;
        for s in 0..steps {
            let t = t_enter + (s as f32 + 0.5) * dt;
            let pos = world_pos + dir * t;
            let (density, _) = self.sample_density_and_pressure_grad(pos);
            if density > 0.0 && density.is_finite() {
                depth += density * dt;
            }
        }

        if depth.is_finite() {
            depth.max(0.0)
        } else {
            0.0
        }
    }

    /// Trilinearly samples `(density, pressure_gradient)` at `world_pos`.
    #[must_use]
    pub fn sample_density_and_pressure_grad(&self, world_pos: Vec3) -> (f32, Vec3) {
        if world_pos.cmplt(self.bounds_min).any() || world_pos.cmpgt(self.bounds_max).any() {
            return (0.0, Vec3::ZERO);
        }
        let rel = (world_pos - self.bounds_min) / self.voxel_size;
        let gx = (rel.x - 0.5).clamp(0.0, (self.dims[0] - 1) as f32);
        let gy = (rel.y - 0.5).clamp(0.0, (self.dims[1] - 1) as f32);
        let gz = (rel.z - 0.5).clamp(0.0, (self.dims[2] - 1) as f32);

        let x0 = gx.floor() as u32;
        let y0 = gy.floor() as u32;
        let z0 = gz.floor() as u32;
        let x1 = (x0 + 1).min(self.dims[0] - 1);
        let y1 = (y0 + 1).min(self.dims[1] - 1);
        let z1 = (z0 + 1).min(self.dims[2] - 1);
        let fx = gx - x0 as f32;
        let fy = gy - y0 as f32;
        let fz = gz - z0 as f32;

        let mut d_out = 0.0_f32;
        let mut g_out = Vec3::ZERO;
        for (dz, wz) in [(z0, 1.0 - fz), (z1, fz)] {
            for (dy, wy) in [(y0, 1.0 - fy), (y1, fy)] {
                for (dx, wx) in [(x0, 1.0 - fx), (x1, fx)] {
                    let w = wx * wy * wz;
                    let idx = self.voxel_index(dx, dy, dz);
                    d_out += self.density[idx] * w;
                    g_out += self.pressure_gradient[idx] * w;
                }
            }
        }
        (d_out, g_out)
    }

    /// Samples the `vkhr`-quantized volume LOD returning `(mean_tangent, normalized_density, coherence)`.
    #[must_use]
    pub fn sample_vkhr_lod(&self, world_pos: Vec3) -> (Vec3, f32, f32) {
        if world_pos.cmplt(self.bounds_min).any() || world_pos.cmpgt(self.bounds_max).any() {
            return (Vec3::Y, 0.0, 0.0);
        }
        let rel = (world_pos - self.bounds_min) / self.voxel_size;
        let ix = (rel.x.floor() as u32).min(self.dims[0] - 1);
        let iy = (rel.y.floor() as u32).min(self.dims[1] - 1);
        let iz = (rel.z.floor() as u32).min(self.dims[2] - 1);
        let packed = self.vkhr_quantized[self.voxel_index(ix, iy, iz)];
        Self::unpack_vkhr_tangent_density(packed)
    }

    /// Returns total accumulated strand density across all voxels.
    #[must_use]
    pub fn total_density(&self) -> f32 {
        self.density.iter().copied().sum()
    }

    /// Returns the maximum over-compression pressure across the voxel grid.
    #[must_use]
    pub fn max_pressure(&self) -> f32 {
        self.pressure.iter().copied().fold(0.0_f32, f32::max)
    }

    /// Packs `(tangent, normalized_density, directional_coherence)` into a single `vkhr` 32-bit voxel word.
    #[must_use]
    pub fn pack_vkhr_tangent_density(
        tangent: Vec3,
        normalized_density: f32,
        coherence: f32,
    ) -> u32 {
        let oct = octahedral_encode_dir(tangent);
        let ox = ((oct.x * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u32;
        let oy = ((oct.y * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u32;
        let d = (sanitize_unit_scalar(normalized_density) * 255.0).round() as u32;
        let c = (sanitize_unit_scalar(coherence) * 255.0).round() as u32;
        (ox & 0xFF) | ((oy & 0xFF) << 8) | ((d & 0xFF) << 16) | ((c & 0xFF) << 24)
    }

    /// Unpacks a `vkhr` 32-bit voxel word into `(tangent, normalized_density, directional_coherence)`.
    #[must_use]
    pub fn unpack_vkhr_tangent_density(packed: u32) -> (Vec3, f32, f32) {
        let ox = ((packed & 0xFF) as f32 / 255.0) * 2.0 - 1.0;
        let oy = (((packed >> 8) & 0xFF) as f32 / 255.0) * 2.0 - 1.0;
        let density = ((packed >> 16) & 0xFF) as f32 / 255.0;
        let coherence = ((packed >> 24) & 0xFF) as f32 / 255.0;
        (octahedral_decode_dir(Vec2::new(ox, oy)), density, coherence)
    }
}

/// Densifies hero hair with interpolated micro-strands so the crown and the
/// part line read as a full head of hair instead of showing scalp.
///
/// Each guide keeps its place and gains `factor - 1` children. A child is
/// interpolated between its guide and one of the guide's three nearest
/// neighbours (by root), so it follows the groom, then gets a small sideways
/// offset that is zero at the root and grows to `spread_m` at the tip, so the
/// children fan into the gaps instead of stacking on the guide. Children are
/// slightly finer than guides and vary a little in tint.
///
/// The output is grouped: guide `i` is at index `i * factor`, followed by its
/// children, so per-guide data (side signs, colliders) maps as `out / factor`.
#[must_use]
pub fn densify_hero_strands(
    guides: &[HairStrand],
    factor: usize,
    spread_m: f32,
    seed: u64,
) -> Vec<HairStrand> {
    let factor = factor.max(1);
    if factor == 1 || guides.len() < 2 {
        return guides.to_vec();
    }
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut rnd = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 40) as f32 / (1u64 << 24) as f32
    };
    let mut out = Vec::with_capacity(guides.len() * factor);
    for (i, g) in guides.iter().enumerate() {
        out.push(g.clone());
        // Three nearest neighbours by root distance.
        let mut near: [(usize, f32); 3] = [(i, f32::INFINITY); 3];
        for (j, o) in guides.iter().enumerate() {
            if j == i {
                continue;
            }
            let d = g.root_pos.distance_squared(o.root_pos);
            if d < near[2].1 {
                near[2] = (j, d);
                near.sort_by(|a, b| a.1.total_cmp(&b.1));
            }
        }
        let n_pts = g.control_points.len();
        for _ in 1..factor {
            let pick = near[((rnd() * 3.0) as usize).min(2)].0;
            let o = &guides[pick];
            // Mix mostly toward the guide so children stay inside its lock.
            let t = 0.15 + 0.55 * rnd();
            let root = g.root_pos.lerp(o.root_pos, t);
            let normal = g.root_normal.lerp(o.root_normal, t).normalize_or(g.root_normal);
            let side = {
                let tangent = g
                    .control_points
                    .first()
                    .map(|&p| (p - g.root_pos).normalize_or(Vec3::NEG_Y))
                    .unwrap_or(Vec3::NEG_Y);
                let a = tangent.cross(normal).normalize_or(Vec3::X);
                let ang = (rnd() - 0.5) * std::f32::consts::PI;
                (a * ang.cos() + normal * (0.35 * ang.sin())).normalize_or(a)
            };
            let spread = spread_m * (0.4 + 0.6 * rnd());
            let o_pts = &o.control_points;
            let mut pts = Vec::with_capacity(n_pts);
            for k in 0..n_pts {
                let u = (k + 1) as f32 / n_pts as f32;
                let ok = if o_pts.is_empty() {
                    g.control_points[k]
                } else {
                    // Resample the neighbour at the same arc fraction.
                    let f = u * (o_pts.len() as f32) - 1.0;
                    if f <= 0.0 {
                        o.root_pos.lerp(o_pts[0], (f + 1.0).clamp(0.0, 1.0))
                    } else {
                        let a = (f.floor() as usize).min(o_pts.len() - 1);
                        let b = (a + 1).min(o_pts.len() - 1);
                        o_pts[a].lerp(o_pts[b], f - f.floor())
                    }
                };
                // Express the neighbour relative to its own root so the child
                // keeps the guide's shape, not the neighbour's position.
                let g_rel = g.control_points[k] - g.root_pos;
                let o_rel = ok - o.root_pos;
                let fan = side * (spread * u * u);
                pts.push(root + g_rel.lerp(o_rel, t) + fan);
            }
            let widths = g.widths.iter().map(|w| w * (0.78 + 0.12 * rnd())).collect();
            let tint = g.tint * (0.94 + 0.12 * rnd());
            out.push(HairStrand {
                root_pos: root,
                root_normal: normal,
                control_points: pts,
                widths,
                tint,
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {

    #[test]
    fn densify_hero_strands_fills_gaps_and_keeps_roots_on_the_groom() {
        let guides: Vec<HairStrand> = (0..12)
            .map(|i| {
                let a = i as f32 * 0.5;
                let root = Vec3::new(a.cos() * 0.08, 1.70, a.sin() * 0.08);
                HairStrand {
                    root_pos: root,
                    root_normal: Vec3::Y,
                    control_points: (1..=6)
                        .map(|k| root + Vec3::new(0.0, -0.03 * k as f32, 0.0))
                        .collect(),
                    widths: vec![0.0003; 7],
                    tint: Vec3::new(0.4, 0.2, 0.1),
                }
            })
            .collect();
        let dense = densify_hero_strands(&guides, 5, 0.004, 7);
        assert_eq!(dense.len(), guides.len() * 5);
        for (i, s) in dense.iter().enumerate() {
            let g = &guides[i / 5];
            assert_eq!(s.control_points.len(), g.control_points.len());
            assert!(s.root_pos.is_finite() && s.control_points.iter().all(|p| p.is_finite()));
            // Children root between the guide and a near neighbour (within ~6 cm here).
            assert!(s.root_pos.distance(g.root_pos) < 0.07);
            // Tips fan out at most the spread plus the neighbour blend.
            let tip_off = (*s.control_points.last().unwrap() - s.root_pos)
                - (*g.control_points.last().unwrap() - g.root_pos);
            assert!(tip_off.length() < 0.0045, "tip offset {}", tip_off.length());
            if i % 5 == 0 {
                assert_eq!(s.root_pos, g.root_pos, "guides keep their place");
            }
        }
        // More distinct roots means less scalp between them.
        assert!(densify_hero_strands(&guides, 1, 0.004, 7).len() == guides.len());
    }

    use super::*;

    fn sample_strand() -> HairStrand {
        HairStrand {
            root_pos: Vec3::new(0.0, 1.7, 0.0),
            root_normal: Vec3::Z,
            control_points: vec![Vec3::new(0.0, 1.6, 0.05), Vec3::new(0.0, 1.45, 0.08)],
            widths: vec![0.02, 0.015, 0.01],
            tint: Vec3::new(0.9, 0.85, 0.8),
        }
    }

    #[test]
    fn strand_to_card_bake_emits_quads_and_valid_uvs() {
        let strands = vec![sample_strand(), sample_strand()];
        let clusters = vec![
            HairLockCluster {
                id: 10,
                guide_index: 0,
                strand_indices: vec![0, 1],
                clump_factor: 0.6,
                curl_amplitude: 0.01,
            },
            HairLockCluster {
                id: 20,
                guide_index: 1,
                strand_indices: vec![1],
                clump_factor: 0.3,
                curl_amplitude: 0.0,
            },
        ];

        let atlas = StrandToCardBaker::bake_cards(&strands, &clusters, 4, 2);
        assert_eq!(atlas.atlas_cols, 4);
        assert_eq!(atlas.atlas_rows, 2);
        assert_eq!(atlas.quads.len(), 4);
        assert!(atlas.byte_footprint() >= atlas.quads.len() * std::mem::size_of::<HairCardQuad>());

        for quad in &atlas.quads {
            assert!(quad.tangent.length() > 0.99);
            for uv in quad.uvs {
                assert!((0.0..=1.0).contains(&uv.x), "u out of bounds: {}", uv.x);
                assert!((0.0..=1.0).contains(&uv.y), "v out of bounds: {}", uv.y);
            }
        }
    }

    #[test]
    fn card_budget_preserves_lock_endpoints_and_prefers_the_larger_bend() {
        let curved = HairStrand {
            root_pos: Vec3::ZERO,
            control_points: vec![Vec3::new(0.05, 0.1, 0.0), Vec3::Y * 0.3],
            ..sample_strand()
        };
        let subtle = HairStrand {
            control_points: vec![Vec3::new(0.001, 0.1, 0.0), Vec3::Y * 0.3],
            ..curved.clone()
        };
        let original_bend = curved.control_points[0];
        let strands = vec![subtle, curved];
        let clusters: Vec<_> = [12, 38]
            .into_iter()
            .enumerate()
            .map(|(guide_index, id)| HairLockCluster {
                id,
                guide_index,
                strand_indices: Vec::new(),
                clump_factor: 0.0,
                curl_amplitude: 0.0,
            })
            .collect();
        let bake =
            |budget| StrandToCardBaker::bake_cards_with_budget(&strands, &clusters, 2, 1, budget);
        let limited = bake(3).unwrap();
        assert_eq!(limited, bake(3).unwrap());
        assert_eq!(
            limited
                .quads
                .iter()
                .map(|quad| quad.lock_id)
                .collect::<Vec<_>>(),
            [12, 38, 38]
        );
        let near = (limited.quads[1].positions[2] + limited.quads[1].positions[3]) * 0.5;
        assert!(near.distance(original_bend) < 1e-6);
        for quad in [&limited.quads[0], &limited.quads[2]] {
            let tip = (quad.positions[2] + quad.positions[3]) * 0.5;
            assert!(tip.distance(Vec3::Y * 0.3) < 1e-6);
        }
        let arc = original_bend.length()
            / (original_bend.length() + original_bend.distance(Vec3::Y * 0.3));
        assert!((limited.quads[1].uvs[2].y - arc).abs() < 1e-6);
        assert_eq!(limited.quads[1].uvs[2].y, limited.quads[2].uvs[0].y);
        let complete = bake(4).unwrap();
        let legacy = StrandToCardBaker::bake_cards(&strands, &clusters, 2, 1);
        for (adapted, original) in complete.quads.iter().zip(&legacy.quads) {
            assert_eq!(adapted.positions, original.positions);
            assert_eq!(adapted.tangent, original.tangent);
            assert_eq!(adapted.lock_id, original.lock_id);
        }
        assert!((complete.quads[2].uvs[2].y - arc).abs() < 1e-6);
        assert_eq!(legacy.quads[2].uvs[2].y, 0.5);
        assert_eq!(
            bake(1),
            Err(HairCardBudgetError::TooFewCards {
                budget: 1,
                locks: 2
            })
        );
        assert_eq!(
            StrandToCardBaker::bake_cards_with_budget(&strands[..1], &clusters, 2, 1, 3),
            Err(HairCardBudgetError::MissingGuide(38)),
        );
    }

    #[test]
    fn kajiya_kay_sheen_is_bounded_and_non_negative() {
        let sheen = HairOpticsSheen::default();
        let tangent = Vec3::new(0.0, -1.0, 0.1).normalize();
        let view = Vec3::new(0.2, 0.3, 0.9).normalize();
        let light = Vec3::new(-0.4, 0.8, 0.4).normalize();

        let color = sheen.evaluate_kajiya_kay_sheen(tangent, view, light);
        assert!(color.is_finite());
        assert!(color.x >= 0.0 && color.y >= 0.0 && color.z >= 0.0);
        assert!(color.x <= 4.0 && color.y <= 4.0 && color.z <= 4.0);
        assert!(color.length() > 0.0);

        let zero_case = sheen.evaluate_kajiya_kay_sheen(Vec3::ZERO, view, light);
        assert_eq!(zero_case, Vec3::ZERO);
    }

    #[test]
    fn hair_curve_xpbd_attrs_abi101_ponytail_and_pack_roundtrip() {
        let free = HairCurveXpbdAttrs::free();
        assert!(!free.is_tied());
        assert_eq!(free.tie_band_weight(0.4, 0.05), 0.0);

        let pony = HairCurveXpbdAttrs::ponytail(7, 0.35, 0.9);
        assert!(pony.is_tied());
        assert!((pony.vertex_hold_weight(0.15) - 0.9).abs() < 1e-6);
        assert!(pony.vertex_hold_weight(0.8) < 1e-6);
        assert!(pony.tie_band_weight(0.35, 0.05) > 0.99);
        assert!(pony.tie_band_weight(0.35, 0.05) > pony.tie_band_weight(0.8, 0.05));

        let braid = HairCurveXpbdAttrs::braid(3, 2, 0.75, 0.65);
        let words = braid.pack_abi_words();
        assert_eq!(words[3], ANY_HAIR_ABI_VERSION);
        let decoded =
            HairCurveXpbdAttrs::unpack_abi_words(words).expect("valid ABI 101 words must unpack");
        assert_eq!(decoded, braid);

        let mut bad_words = words;
        bad_words[3] = 99;
        assert!(HairCurveXpbdAttrs::unpack_abi_words(bad_words).is_none());
    }

    #[test]
    fn dirichlet_dermal_reconstructor_deflates_monotonically_and_reconstructs_strands() {
        // 5x5 heightfield sculpted hair cap whose perimeter rim lies on the y=0 scalp plane.
        let grid = 5usize;
        let mut vertices = Vec::with_capacity(grid * grid);
        let mut pinned = Vec::new();
        for gz in 0..grid {
            for gx in 0..grid {
                let x = (gx as f32 - 2.0) * 0.05;
                let z = (gz as f32 - 2.0) * 0.05;
                let is_rim = gx == 0 || gx == grid - 1 || gz == 0 || gz == grid - 1;
                let y = if is_rim {
                    pinned.push(gz * grid + gx);
                    0.0
                } else {
                    let r2 = x * x + z * z;
                    (0.08 - r2 * 2.5).max(0.02)
                };
                vertices.push(Vec3::new(x, y, z));
            }
        }

        let mut triangles = Vec::new();
        for gz in 0..(grid - 1) {
            for gx in 0..(grid - 1) {
                let i00 = (gz * grid + gx) as u32;
                let i10 = i00 + 1;
                let i01 = i00 + grid as u32;
                let i11 = i01 + 1;
                triangles.push([i00, i01, i10]);
                triangles.push([i10, i01, i11]);
            }
        }

        let reconstructor = DirichletDermalReconstructor {
            iterations: 64,
            ..Default::default()
        };
        let (deflation, strands) =
            reconstructor.reconstruct_strands(&vertices, &triangles, &pinned, None);

        assert!(deflation.iterations_executed > 0);
        assert!(
            deflation.final_energy < deflation.initial_energy * 0.75,
            "harmonic deflation must substantially lower shell Dirichlet energy: initial={}, final={}",
            deflation.initial_energy,
            deflation.final_energy
        );
        for w in deflation.energy_history.windows(2) {
            assert!(
                w[1] <= w[0] + 1e-6,
                "Dirichlet energy must decrease monotonically: {} -> {}",
                w[0],
                w[1]
            );
        }
        // Center vertex (2,2) must deflate straight back down to the y=0 dermal plane.
        let center_idx = 2 * grid + 2;
        assert!(
            deflation.deflated_vertices[center_idx].y.abs() < 1e-4,
            "deflated center vertex must converge onto y=0 dermal plane: y={}",
            deflation.deflated_vertices[center_idx].y
        );
        assert_eq!(strands.len(), 9);
        for strand in &strands {
            assert_eq!(
                strand.control_points.len(),
                reconstructor.control_points_per_strand
            );
            assert!(strand.control_points.last().unwrap().y > strand.root_pos.y);
        }
    }

    #[test]
    fn fue_shingling_plants_acute_emergent_roots() {
        let plant = FueShinglingPlant {
            emergence_angle_rad: 25.0_f32.to_radians(),
            jitter_radians: 0.0,
            ..Default::default()
        };
        let normal = Vec3::Y;
        let emergent = plant.compute_emergent_direction(normal, Some(Vec3::NEG_Z), 42);
        let sin_angle = emergent.dot(normal);
        let expected_sin = 25.0_f32.to_radians().sin();
        assert!((sin_angle - expected_sin).abs() < 1e-4);

        let strand = plant.plant_follicle(
            Vec3::new(0.0, 1.7, 0.0),
            normal,
            Some(Vec3::NEG_Z),
            42,
            Vec3::new(0.4, 0.25, 0.15),
        );
        assert!(strand.root_pos.y < 1.7);
        assert_eq!(strand.control_points.len(), plant.segment_count);
    }

    #[test]
    fn groom_node_graph_evaluates_non_destructively_with_aging_melanin_shift() {
        let guides = vec![
            HairStrand {
                root_pos: Vec3::new(-0.04, 1.7, 0.0),
                root_normal: Vec3::Y,
                control_points: vec![
                    Vec3::new(-0.04, 1.62, 0.02),
                    Vec3::new(-0.04, 1.52, 0.04),
                    Vec3::new(-0.04, 1.40, 0.05),
                ],
                widths: vec![0.002, 0.0018, 0.0014, 0.001],
                tint: Vec3::new(0.18, 0.10, 0.06),
            },
            HairStrand {
                root_pos: Vec3::new(0.04, 1.7, 0.0),
                root_normal: Vec3::Y,
                control_points: vec![
                    Vec3::new(0.04, 1.62, 0.02),
                    Vec3::new(0.04, 1.52, 0.04),
                    Vec3::new(0.04, 1.40, 0.05),
                ],
                widths: vec![0.002, 0.0018, 0.0014, 0.001],
                tint: Vec3::new(0.18, 0.10, 0.06),
            },
        ];
        let guides_snapshot = guides.clone();

        let mut young_graph = GroomNodeGraph::new();
        young_graph.push_node(
            "scatter",
            GroomModifierKind::Scatter {
                count: 6,
                radius: 0.02,
                seed: 7,
            },
        );
        young_graph.push_node(
            "interp",
            GroomModifierKind::Interpolate {
                subdivisions_per_pair: 1,
                preserve_guides: true,
            },
        );
        young_graph.push_node(
            "clump",
            GroomModifierKind::MultiLevelClump {
                levels: 2,
                clump_strength: 0.6,
                tip_tightness: 1.5,
            },
        );
        young_graph.push_node(
            "curl",
            GroomModifierKind::Curl {
                amplitude: 0.008,
                frequency: 2.0,
                phase: 0.0,
            },
        );

        let young_strands = young_graph.evaluate(&guides);
        assert_eq!(
            guides, guides_snapshot,
            "GroomNodeGraph must not mutate guides"
        );
        assert!(young_strands.len() > guides.len());

        let mut aged_graph = young_graph.clone();
        aged_graph.push_node(
            "aging",
            GroomModifierKind::HairAgingMelanin {
                age_factor: 0.85,
                gray_ratio: 0.65,
            },
        );
        let aged_strands = aged_graph.evaluate(&guides);
        assert_eq!(aged_strands.len(), young_strands.len());

        let avg_luma = |s: &[HairStrand]| -> f32 {
            let sum: f32 = s
                .iter()
                .map(|st| st.tint.dot(Vec3::new(0.2126, 0.7152, 0.0722)))
                .sum();
            sum / s.len() as f32
        };
        let avg_chroma = |s: &[HairStrand]| -> f32 {
            let sum: f32 = s
                .iter()
                .map(|st| {
                    let max_c = st.tint.x.max(st.tint.y).max(st.tint.z);
                    let min_c = st.tint.x.min(st.tint.y).min(st.tint.z);
                    max_c - min_c
                })
                .sum();
            sum / s.len() as f32
        };

        assert!(
            avg_luma(&aged_strands) > avg_luma(&young_strands) + 0.15,
            "HairAgingMelanin must brighten silver/gray strands"
        );
        assert!(
            avg_chroma(&aged_strands) < avg_chroma(&young_strands),
            "HairAgingMelanin must desaturate base melanin chroma"
        );

        let mut braid_graph = GroomNodeGraph::new();
        braid_graph.push_node(
            "scatter",
            GroomModifierKind::Scatter {
                count: 4,
                radius: 0.015,
                seed: 1,
            },
        );
        braid_graph.push_node(
            "braid",
            GroomModifierKind::Braid {
                sub_strands: 3,
                twist_turns: 2.0,
                braid_radius: 0.01,
                tie_u: 0.8,
            },
        );
        let (braided, braid_attrs) = braid_graph.evaluate_with_xpbd_attrs(&guides, &[]);
        assert_eq!(braided.len(), braid_attrs.len());
        assert!(
            braid_attrs
                .iter()
                .all(|a| a.is_tied() && (a.tail_u - 0.8).abs() < 1e-6)
        );
    }

    #[test]
    fn hair_volume_voxel_grid_computes_pressure_gradient_and_vkhr_lod() {
        let mut compressed_strands = Vec::new();
        for i in 0..8 {
            let x_off = (i as f32 - 3.5) * 0.002;
            compressed_strands.push(HairStrand {
                root_pos: Vec3::new(x_off, 0.10, 0.0),
                root_normal: Vec3::NEG_Y,
                control_points: vec![Vec3::new(x_off, 0.0, 0.0), Vec3::new(x_off, -0.10, 0.0)],
                widths: vec![0.005, 0.005, 0.005],
                tint: Vec3::ONE,
            });
        }

        let grid =
            HairVolumeVoxelGrid::new(Vec3::splat(-0.2), Vec3::splat(0.2), [8, 8, 8], 0.05, 12.0);
        let mut solved_grid = grid;
        solved_grid.splat_strands(&compressed_strands);

        assert!(solved_grid.total_density() > 0.0);
        assert!(solved_grid.max_pressure() > 0.0);

        // Just to the +X side of the compressed vertical column, pressure decreases outward -> dP/dx < 0.
        let (d_right, grad_right) =
            solved_grid.sample_density_and_pressure_grad(Vec3::new(0.05, 0.0, 0.0));
        let (d_center, _) = solved_grid.sample_density_and_pressure_grad(Vec3::new(0.0, 0.0, 0.0));
        assert!(d_center > d_right);
        assert!(
            grad_right.x < 0.0,
            "pressure gradient at +X flank must point back toward dense core so -grad pushes outward: {grad_right:?}"
        );

        let (vkhr_t, vkhr_d, vkhr_c) = solved_grid.sample_vkhr_lod(Vec3::new(0.0, 0.0, 0.0));
        assert!(vkhr_t.length() > 0.99);
        assert!(
            vkhr_t.y < -0.9,
            "expected downward -Y tangent in vkhr LOD, got {vkhr_t:?}"
        );
        assert!(vkhr_d > 0.1);
        assert!(vkhr_c > 0.9);
    }

    #[test]
    fn procedural_strand_atlas_has_coverage_gradient_and_varied_ids() {
        let atlas = HairCardTextureAtlas::bake_procedural_strand_atlas(256, 256, 2, 2);
        assert_eq!(atlas.width, 256);
        assert_eq!(atlas.height, 256);
        assert_eq!(atlas.rgba_data.len(), 256 * 256 * 4);

        let w = atlas.width as usize;
        let cell_h = 128usize;
        let mut covered_count = 0usize;
        let mut opaque_count = 0usize;
        let mut empty_count = 0usize;
        let mut top_b_sum = 0.0_f64;
        let mut top_b_n = 0.0_f64;
        let mut mid_b_sum = 0.0_f64;
        let mut mid_b_n = 0.0_f64;
        let mut bot_b_sum = 0.0_f64;
        let mut bot_b_n = 0.0_f64;
        let mut distinct_g = [false; 256];
        let mut distinct_a = [false; 256];

        for y in 0..cell_h {
            for x in 0..128usize {
                let off = (y * w + x) * 4;
                let r = atlas.rgba_data[off];
                let g = atlas.rgba_data[off + 1];
                let b = atlas.rgba_data[off + 2];
                let a = atlas.rgba_data[off + 3];
                if r == 0 {
                    empty_count += 1;
                } else {
                    covered_count += 1;
                    distinct_g[g as usize] = true;
                    distinct_a[a as usize] = true;
                }
                if r >= 200 {
                    opaque_count += 1;
                }
                if y < 16 {
                    top_b_sum += f64::from(b);
                    top_b_n += 1.0;
                } else if (56..72).contains(&y) {
                    mid_b_sum += f64::from(b);
                    mid_b_n += 1.0;
                } else if y >= cell_h - 16 {
                    bot_b_sum += f64::from(b);
                    bot_b_n += 1.0;
                }
            }
        }

        assert!(
            covered_count > 3000,
            "expected substantial strand coverage, got {covered_count}"
        );
        assert!(
            opaque_count > 1000,
            "expected dense opaque root/lock core pixels, got {opaque_count}"
        );
        assert!(
            empty_count > 500,
            "expected feathered transparent margin/tip gaps, got {empty_count}"
        );

        let top_b = top_b_sum / top_b_n;
        let mid_b = mid_b_sum / mid_b_n;
        let bot_b = bot_b_sum / bot_b_n;
        assert!(
            top_b < 40.0 && mid_b > top_b + 60.0 && bot_b > mid_b + 60.0,
            "expected monotonic root-to-tip B gradient: top={top_b:.1}, mid={mid_b:.1}, bot={bot_b:.1}"
        );

        let unique_g = distinct_g.iter().filter(|&&v| v).count();
        assert!(
            unique_g >= 60,
            "expected varied strand IDs in G channel, got {unique_g}"
        );

        // Curly cell (row=1, col=0) must carry varied horizontal tangents in A.
        let mut curly_a = [false; 256];
        for y in cell_h..256usize {
            for x in 0..128usize {
                let off = (y * w + x) * 4;
                if atlas.rgba_data[off] > 40 {
                    curly_a[atlas.rgba_data[off + 3] as usize] = true;
                }
            }
        }
        let unique_curly_a = curly_a.iter().filter(|&&v| v).count();
        assert!(
            unique_curly_a >= 30,
            "expected varied encoded tangent X values in curly cell A channel, got {unique_curly_a}"
        );
    }

    #[test]
    fn hair_guide_tube_populates_smooth_bounded_strands() {
        let tube = HairGuideTube {
            control_points: vec![
                Vec3::new(0.0, 1.72, 0.08),
                Vec3::new(0.04, 1.64, 0.11),
                Vec3::new(0.07, 1.52, 0.10),
                Vec3::new(0.06, 1.38, 0.07),
            ],
            radii: vec![0.020, 0.028, 0.022, 0.012],
            strand_count: 160,
            curl_turns: 2.5,
            curl_amp: 0.010,
        };

        let strands = tube.populate_strands(0xCAFE_BABE);
        assert_eq!(strands.len(), 160);

        let sample_count = (tube.control_points.len() * 3).clamp(6, 24);
        let spine = sample_catmull_rom_polyline(&tube.control_points, sample_count);
        assert_eq!(spine.len(), sample_count);

        for strand in &strands {
            assert_eq!(strand.control_points.len(), sample_count - 1);
            assert_eq!(strand.widths.len(), sample_count);
            assert!(strand.root_normal.length() > 0.99);

            let d0 = (strand.root_pos - spine[0]).length();
            let r0 = sample_radius_along(&tube.radii, 0.0);
            assert!(
                d0 <= r0 + 1e-4,
                "root point escaped guide tube radius: dist={d0}, radius={r0}"
            );

            let mut prev = strand.root_pos;
            for (k, &pt) in strand.control_points.iter().enumerate() {
                let idx = k + 1;
                let u = idx as f32 / (sample_count - 1) as f32;
                let r = sample_radius_along(&tube.radii, u);
                let dist = (pt - spine[idx]).length();
                assert!(
                    dist <= r + 1e-4,
                    "strand point {idx} escaped tube radius: dist={dist}, radius={r}"
                );
                let step_len = (pt - prev).length();
                assert!(
                    step_len > 1e-4 && step_len < 0.08,
                    "strand segment {idx} discontinuous: step_len={step_len}"
                );
                prev = pt;
            }
        }

        // Degenerate inputs yield empty strand lists cleanly.
        assert!(HairGuideTube::default().populate_strands(1).is_empty());
    }

    #[test]
    fn hair_strand_subdivide_catmull_rom_is_smooth_and_interpolates_controls() {
        let coarse = HairStrand {
            root_pos: Vec3::new(0.0, 1.72, 0.0),
            root_normal: Vec3::Y,
            control_points: vec![
                Vec3::new(0.03, 1.66, 0.04),
                Vec3::new(-0.02, 1.56, 0.08),
                Vec3::new(0.04, 1.44, 0.05),
                Vec3::new(0.01, 1.32, 0.02),
            ],
            widths: vec![0.0004, 0.00035, 0.0003, 0.00025, 0.0002],
            tint: Vec3::new(0.65, 0.42, 0.22),
        };

        // Degenerate / identity subdivision counts return exact clone.
        assert_eq!(coarse.subdivide_catmull_rom(0), coarse);
        assert_eq!(coarse.subdivide_catmull_rom(1), coarse);

        let empty = HairStrand {
            root_pos: Vec3::ZERO,
            root_normal: Vec3::Y,
            control_points: Vec::new(),
            widths: vec![0.0003],
            tint: Vec3::ONE,
        };
        assert_eq!(empty.subdivide_catmull_rom(4), empty);

        let sub = 4usize;
        let smooth = coarse.subdivide_catmull_rom(sub);
        assert_eq!(smooth.root_pos, coarse.root_pos);
        assert_eq!(smooth.root_normal, coarse.root_normal);
        assert_eq!(smooth.tint, coarse.tint);
        assert_eq!(
            smooth.control_points.len(),
            coarse.control_points.len() * sub
        );
        assert_eq!(smooth.widths.len(), smooth.control_points.len() + 1);

        // Every original control point & width must be interpolated exactly at multiples of `sub`.
        for (i, &orig_pt) in coarse.control_points.iter().enumerate() {
            let idx = (i + 1) * sub - 1;
            assert!(
                (smooth.control_points[idx] - orig_pt).length() < 1e-5,
                "control point {i} drifted: {:?}",
                smooth.control_points[idx] - orig_pt
            );
            assert!((smooth.widths[idx + 1] - coarse.widths[i + 1]).abs() < 1e-6);
        }

        // Subdivided curve must deviate smoothly away from straight chord midpoints.
        let mid_chord = coarse.root_pos.lerp(coarse.control_points[0], 0.5);
        let mid_spline = smooth.control_points[sub / 2 - 1];
        assert!(
            (mid_spline - mid_chord).length() > 1e-3,
            "Catmull-Rom midpoint should bow smoothly rather than stay linear"
        );

        // Maximum discrete turning angle between consecutive segments must drop sharply.
        let max_turn_angle = |s: &HairStrand| -> f32 {
            let pts = strand_points_with_root(s);
            let mut max_ang = 0.0_f32;
            for w in pts.windows(3) {
                let d0 = (w[1] - w[0]).normalize_or_zero();
                let d1 = (w[2] - w[1]).normalize_or_zero();
                if d0 != Vec3::ZERO && d1 != Vec3::ZERO {
                    let ang = d0.dot(d1).clamp(-1.0, 1.0).acos();
                    max_ang = max_ang.max(ang);
                }
            }
            max_ang
        };
        let coarse_max = max_turn_angle(&coarse);
        let smooth_max = max_turn_angle(&smooth);
        let smooth8_max = max_turn_angle(&coarse.subdivide_catmull_rom(8));
        assert!(
            smooth_max < coarse_max * 0.65,
            "expected Catmull-Rom 4x subdivision to cut max turning angle: coarse={coarse_max:.4}, smooth={smooth_max:.4}"
        );
        assert!(
            smooth8_max < smooth_max * 0.65 && smooth8_max < coarse_max * 0.38,
            "expected Catmull-Rom 8x subdivision to refine turning angle further: coarse={coarse_max:.4}, 4x={smooth_max:.4}, 8x={smooth8_max:.4}"
        );
        assert!(smooth.widths.windows(2).all(|w| w[1] <= w[0] + 1e-7));
        assert!(smooth.control_points.iter().all(|p| p.is_finite()));

        // Short/missing widths fallback cleanly without panicking.
        let mut sparse_widths = coarse.clone();
        sparse_widths.widths.clear();
        let sub_sparse = sparse_widths.subdivide_catmull_rom(3);
        assert_eq!(sub_sparse.widths.len(), sub_sparse.control_points.len() + 1);
        assert!(sub_sparse.widths.iter().all(|&w| w > 0.0 && w.is_finite()));

        // Duplicate consecutive points do not generate NaN/Inf.
        let mut dup = coarse;
        dup.control_points[1] = dup.control_points[0];
        let sub_dup = dup.subdivide_catmull_rom(3);
        assert!(sub_dup.control_points.iter().all(|p| p.is_finite()));
    }

    #[test]
    fn hair_volume_voxel_grid_sample_optical_depth_is_monotonic() {
        let mut strands = Vec::new();
        for iz in -4..=4 {
            for ix in -4..=4 {
                let x = ix as f32 * 0.012;
                let z = iz as f32 * 0.012;
                strands.push(HairStrand {
                    root_pos: Vec3::new(x, 0.12, z),
                    root_normal: Vec3::Y,
                    control_points: vec![
                        Vec3::new(x, 0.04, z),
                        Vec3::new(x, -0.04, z),
                        Vec3::new(x, -0.12, z),
                    ],
                    widths: vec![0.002; 4],
                    tint: Vec3::ONE,
                });
            }
        }

        let grid = HairVolumeVoxelGrid::from_strands(&strands, [12, 12, 12], 0.08, 0.05, 8.0);
        let light_dir = Vec3::new(0.0, 0.0, 1.0); // Light shines from +Z.
        let sigma = 80.0_f32;

        // Moving deeper along -Z (away from the +Z light) must yield monotonically
        // non-decreasing optical depth and monotonically non-increasing transmittance.
        let z_samples = [0.10_f32, 0.05, 0.02, 0.0, -0.02, -0.05, -0.10];
        let mut prev_depth = -1.0_f32;
        let mut prev_trans = 2.0_f32;
        let mut depths = Vec::new();
        for &z in &z_samples {
            let depth = grid.sample_optical_depth(Vec3::new(0.0, 0.0, z), light_dir, 24);
            assert!(depth.is_finite() && depth >= 0.0);
            assert!(
                depth + 1e-6 >= prev_depth,
                "optical depth must be monotonic away from light: z={z}, prev={prev_depth}, curr={depth}"
            );
            let trans = (-sigma * depth).exp();
            assert!(trans <= prev_trans + 1e-6 && (0.0..=1.0).contains(&trans));
            prev_depth = depth;
            prev_trans = trans;
            depths.push(depth);
        }

        let front_depth = depths[0];
        let back_depth = *depths.last().unwrap();
        assert!(
            back_depth > front_depth + 0.005,
            "deep shadow side must accumulate significantly more optical depth: front={front_depth}, back={back_depth}"
        );
        assert!(
            (-sigma * back_depth).exp() < (-sigma * front_depth).exp() * 0.65,
            "Beer-Lambert transmittance must drop deeply across hair volume"
        );

        // Doubling strand count must roughly double accumulated optical depth.
        let mut doubled_strands = strands.clone();
        doubled_strands.extend(strands.iter().cloned());
        let doubled_grid =
            HairVolumeVoxelGrid::from_strands(&doubled_strands, [12, 12, 12], 0.08, 0.05, 8.0);
        let doubled_depth =
            doubled_grid.sample_optical_depth(Vec3::new(0.0, 0.0, -0.10), light_dir, 24);
        assert!(
            doubled_depth > back_depth * 1.9,
            "doubled hair density must increase optical depth proportionally: base={back_depth}, doubled={doubled_depth}"
        );

        // Ray starting outside bounds pointing away from volume hits zero density.
        assert_eq!(
            grid.sample_optical_depth(Vec3::new(0.0, 0.0, 1.0), light_dir, 16),
            0.0
        );
        // Ray starting outside on shadow side pointing through volume accumulates full depth.
        let full_shadow_depth = grid.sample_optical_depth(Vec3::new(0.0, 0.0, -0.5), light_dir, 32);
        assert!(full_shadow_depth >= back_depth - 1e-4);

        // Degenerate arguments return 0.0 safely.
        assert_eq!(grid.sample_optical_depth(Vec3::ZERO, light_dir, 0), 0.0);
        assert_eq!(grid.sample_optical_depth(Vec3::ZERO, Vec3::ZERO, 16), 0.0);
        assert_eq!(
            grid.sample_optical_depth(Vec3::splat(f32::NAN), light_dir, 16),
            0.0
        );
    }
}
