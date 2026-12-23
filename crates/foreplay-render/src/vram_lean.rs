//! Lean VRAM Residency: Render-Graph Transient Resource Aliasing & 12-Byte Quantized Meshlet Vertices.
//!
//! Licensed under `MPL-2.0` (runtime crate `foreplay-render`).
//!
//! This module cuts Foreplay's per-frame GPU memory footprint and vertex fetch bandwidth:
//!
//! 1. **[`TransientVramAliaser`]**: Static lifetime-interval packer that aliases non-overlapping
//!    render-graph transient targets (`HiZ`, `VisBuffer`, `ShadowMap`, `WavefrontHits`,
//!    `RestirReservoirs`, `SvgfScratchA/B`, etc.) onto a single power-of-two aligned VRAM heap
//!    (e.g., 64 KiB alignment for SexOS BAR1 / DX12 / Vulkan placed resources).
//! 2. **[`QuantizedMeshletVertex`]**: Exact 12-byte (`4x` smaller than standard 48-byte
//!    position + normal + tangent + UV vertices) meshlet-local quantized vertex packing:
//!    - `pos_q16: [u16; 3]` (6 B) — sub-millimeter position quantized within the meshlet [`Aabb3`]
//!    - `oct_normal: [i8; 2]` (2 B) — Cigolle et al. octahedral unit normal
//!    - `uv_q16: [u16; 2]` (4 B) — 16-bit normalized texture coordinates in `[0.0, 1.0]`

use bevy_math::Vec3;
use bytemuck::{Pod, Zeroable};

use crate::sexos_gpu::Aabb3;

/// Default placed-resource VRAM alignment (64 KiB for SexOS BAR1 / DX12 / Vulkan).
pub const DEFAULT_VRAM_ALIGNMENT: u64 = 64 * 1024;

/// Size in bytes of a standard uncompressed 3D vertex (`pos3 + normal3 + tangent4 + uv2`).
pub const STANDARD_VERTEX_BYTES: usize = 48;

/// Exact size in bytes of [`QuantizedMeshletVertex`].
pub const QUANTIZED_VERTEX_BYTES: usize = std::mem::size_of::<QuantizedMeshletVertex>();

// ============================================================================
// 1. Render-Graph Transient VRAM Aliasing
// ============================================================================

/// Descriptor for a transient render-graph resource whose lifetime spans `[first_pass, last_pass]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransientResourceDesc {
    /// Caller-assigned stable resource identifier.
    pub id: u32,
    /// Human-readable resource name (e.g. `"VisBuffer"`, `"WavefrontHits"`).
    pub name: String,
    /// Required allocation size in bytes.
    pub byte_size: u64,
    /// Required power-of-two base alignment in bytes (e.g. `65536` for 64 KiB).
    pub alignment: u64,
    /// Inclusive first render-graph pass index where this resource is live.
    pub first_pass: u16,
    /// Inclusive last render-graph pass index where this resource is live.
    pub last_pass: u16,
}

/// Concrete placement of a [`TransientResourceDesc`] inside a single aliased VRAM heap.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AliasedPlacement {
    /// Stable resource identifier from [`TransientResourceDesc::id`].
    pub id: u32,
    /// Human-readable resource name.
    pub name: String,
    /// Byte offset from the start of the shared VRAM heap.
    pub heap_offset: u64,
    /// Allocation size in bytes.
    pub byte_size: u64,
    /// Effective power-of-two alignment applied to [`Self::heap_offset`].
    pub alignment: u64,
    /// Normalized inclusive first live pass index.
    pub first_pass: u16,
    /// Normalized inclusive last live pass index.
    pub last_pass: u16,
}

/// Solved static VRAM aliasing plan for a frame graph's transient resources.
#[derive(Clone, Debug, PartialEq)]
pub struct AliasingPlan {
    /// One placement per input resource, in the same order as the input slice.
    pub placements: Vec<AliasedPlacement>,
    /// Total bytes required without aliasing (sum of all resource sizes).
    pub unaliased_total_bytes: u64,
    /// Total bytes required for the single aliased VRAM heap.
    pub aliased_heap_bytes: u64,
    /// Bytes saved via lifetime aliasing (`unaliased_total_bytes - aliased_heap_bytes`).
    pub vram_saved_bytes: u64,
    /// Percentage of transient VRAM saved (`0.0..=100.0`).
    pub savings_percent: f32,
}

impl AliasingPlan {
    /// Verifies that no two placements with overlapping pass lifetimes occupy overlapping byte
    /// ranges, and that every placement satisfies its alignment and heap bounds.
    #[must_use]
    pub fn verify_no_lifetime_overlaps(&self) -> bool {
        for (i, a) in self.placements.iter().enumerate() {
            let align = normalize_alignment(a.alignment);
            if a.heap_offset % align != 0 {
                return false;
            }
            let a_end = a.heap_offset.saturating_add(a.byte_size);
            if a_end > self.aliased_heap_bytes {
                return false;
            }
            if a.byte_size == 0 {
                continue;
            }

            for b in &self.placements[(i + 1)..] {
                if b.byte_size == 0 {
                    continue;
                }
                if lifetimes_overlap(a.first_pass, a.last_pass, b.first_pass, b.last_pass) {
                    let b_end = b.heap_offset.saturating_add(b.byte_size);
                    let memory_overlaps = a_end > b.heap_offset && b_end > a.heap_offset;
                    if memory_overlaps {
                        return false;
                    }
                }
            }
        }
        true
    }
}

/// Static render-graph transient VRAM heap packer.
///
/// Sorts transient resources by descending byte size and places each resource at the lowest
/// power-of-two aligned offset in a single VRAM heap that does not overlap any concurrently live
/// resource.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TransientVramAliaser;

impl TransientVramAliaser {
    /// Solves a static single-heap aliasing plan for `resources`.
    #[must_use]
    pub fn solve_aliasing(resources: &[TransientResourceDesc]) -> AliasingPlan {
        if resources.is_empty() {
            return AliasingPlan {
                placements: Vec::new(),
                unaliased_total_bytes: 0,
                aliased_heap_bytes: 0,
                vram_saved_bytes: 0,
                savings_percent: 0.0,
            };
        }

        // Order resources by size descending (tie-break: longer lifetime, earlier start, lower id)
        // to minimize heap fragmentation.
        let mut order: Vec<usize> = (0..resources.len()).collect();
        order.sort_by(|&ia, &ib| {
            let a = &resources[ia];
            let b = &resources[ib];
            let a_span = a.last_pass.abs_diff(a.first_pass);
            let b_span = b.last_pass.abs_diff(b.first_pass);
            b.byte_size
                .cmp(&a.byte_size)
                .then_with(|| b_span.cmp(&a_span))
                .then_with(|| {
                    a.first_pass
                        .min(a.last_pass)
                        .cmp(&b.first_pass.min(b.last_pass))
                })
                .then_with(|| a.id.cmp(&b.id))
        });

        let mut placed: Vec<Option<AliasedPlacement>> = vec![None; resources.len()];
        let mut active_placements: Vec<AliasedPlacement> = Vec::with_capacity(resources.len());
        let mut conflicts: Vec<(u64, u64)> = Vec::with_capacity(resources.len());
        let mut unaliased_total_bytes = 0u64;
        let mut aliased_heap_bytes = 0u64;

        for idx in order {
            let res = &resources[idx];
            unaliased_total_bytes = unaliased_total_bytes.saturating_add(res.byte_size);

            let first_pass = res.first_pass.min(res.last_pass);
            let last_pass = res.first_pass.max(res.last_pass);
            let alignment = normalize_alignment(res.alignment);

            conflicts.clear();
            for existing in &active_placements {
                if existing.byte_size == 0 {
                    continue;
                }
                if lifetimes_overlap(
                    first_pass,
                    last_pass,
                    existing.first_pass,
                    existing.last_pass,
                ) {
                    conflicts.push((
                        existing.heap_offset,
                        existing.heap_offset.saturating_add(existing.byte_size),
                    ));
                }
            }
            conflicts.sort_unstable_by_key(|&(start, _)| start);

            let mut candidate = 0u64;
            for &(conflict_start, conflict_end) in &conflicts {
                if candidate.saturating_add(res.byte_size) <= conflict_start {
                    break;
                }
                if candidate < conflict_end {
                    candidate = align_up(conflict_end, alignment);
                }
            }

            let placement = AliasedPlacement {
                id: res.id,
                name: res.name.clone(),
                heap_offset: candidate,
                byte_size: res.byte_size,
                alignment,
                first_pass,
                last_pass,
            };

            aliased_heap_bytes =
                aliased_heap_bytes.max(placement.heap_offset.saturating_add(placement.byte_size));
            active_placements.push(placement.clone());
            placed[idx] = Some(placement);
        }

        let placements: Vec<AliasedPlacement> = placed.into_iter().flatten().collect();
        let vram_saved_bytes = unaliased_total_bytes.saturating_sub(aliased_heap_bytes);
        let savings_percent = if unaliased_total_bytes == 0 {
            0.0
        } else {
            ((vram_saved_bytes as f64 / unaliased_total_bytes as f64) * 100.0) as f32
        };

        AliasingPlan {
            placements,
            unaliased_total_bytes,
            aliased_heap_bytes,
            vram_saved_bytes,
            savings_percent,
        }
    }
}

#[inline]
const fn lifetimes_overlap(a_first: u16, a_last: u16, b_first: u16, b_last: u16) -> bool {
    a_first <= b_last && b_first <= a_last
}

#[inline]
const fn normalize_alignment(alignment: u64) -> u64 {
    if alignment <= 1 {
        1
    } else if alignment.is_power_of_two() {
        alignment
    } else {
        match alignment.checked_next_power_of_two() {
            Some(pow2) => pow2,
            None => 1u64 << 63,
        }
    }
}

#[inline]
const fn align_up(value: u64, alignment: u64) -> u64 {
    let align = normalize_alignment(alignment);
    let mask = align - 1;
    match value.checked_add(mask) {
        Some(v) => v & !mask,
        None => !mask,
    }
}

// ============================================================================
// 2. 12-Byte Quantized Meshlet Vertex
// ============================================================================

/// Exact 12-byte quantized meshlet vertex (`4x` bandwidth reduction vs. standard 48-byte vertices).
///
/// Layout (`#[repr(C)]`, zero padding):
/// - `pos_q16: [u16; 3]` (bytes `0..6`): meshlet-local quantized position within `[bounds.min..bounds.max]`
/// - `oct_normal: [i8; 2]` (bytes `6..8`): octahedral-encoded unit surface normal
/// - `uv_q16: [u16; 2]` (bytes `8..12`): normalized UV coordinates in `[0.0..1.0]`
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Pod, Zeroable)]
pub struct QuantizedMeshletVertex {
    /// 16-bit normalized position within the enclosing meshlet [`Aabb3`].
    pub pos_q16: [u16; 3],
    /// Signed 8-bit octahedral-encoded unit normal (`[-127, 127]` per axis).
    pub oct_normal: [i8; 2],
    /// 16-bit normalized texture coordinates in `[0.0, 1.0]`.
    pub uv_q16: [u16; 2],
}

const _: () = assert!(std::mem::size_of::<QuantizedMeshletVertex>() == 12);

impl QuantizedMeshletVertex {
    /// Quantizes a single vertex against a known meshlet `bounds`.
    #[inline]
    #[must_use]
    pub fn encode(position: [f32; 3], normal: [f32; 3], uv: [f32; 2], bounds: Aabb3) -> Self {
        let extent = bounds.extent();
        let pos_q16 = [
            quantize_axis_u16(position[0], bounds.min.x, extent.x),
            quantize_axis_u16(position[1], bounds.min.y, extent.y),
            quantize_axis_u16(position[2], bounds.min.z, extent.z),
        ];
        let oct_normal = encode_oct_normal(Vec3::from_array(normal));
        let uv_q16 = [quantize_unit_u16(uv[0]), quantize_unit_u16(uv[1])];
        Self {
            pos_q16,
            oct_normal,
            uv_q16,
        }
    }

    /// Reconstructs the 3D position in meshlet/model space using the meshlet `bounds`.
    #[inline]
    #[must_use]
    pub fn dequantize_position(&self, bounds: Aabb3) -> Vec3 {
        let extent = bounds.extent();
        let inv = 1.0 / 65535.0;
        Vec3::new(
            bounds.min.x + f32::from(self.pos_q16[0]) * inv * extent.x,
            bounds.min.y + f32::from(self.pos_q16[1]) * inv * extent.y,
            bounds.min.z + f32::from(self.pos_q16[2]) * inv * extent.z,
        )
    }

    /// Reconstructs the unit surface normal from [`Self::oct_normal`].
    #[inline]
    #[must_use]
    pub fn dequantize_normal(&self) -> Vec3 {
        decode_oct_normal(self.oct_normal)
    }

    /// Reconstructs normalized texture coordinates in `[0.0, 1.0]`.
    #[inline]
    #[must_use]
    pub fn dequantize_uv(&self) -> [f32; 2] {
        let inv = 1.0 / 65535.0;
        [
            f32::from(self.uv_q16[0]) * inv,
            f32::from(self.uv_q16[1]) * inv,
        ]
    }

    /// Returns the memory bandwidth reduction factor compared to standard 48-byte vertices (`4.0`).
    #[inline]
    #[must_use]
    pub fn bandwidth_savings_vs_standard_48b(vertex_count: usize) -> f32 {
        bandwidth_savings_vs_standard_48b(vertex_count)
    }
}

/// Computes the tight meshlet [`Aabb3`] and quantizes all vertices into 12-byte
/// [`QuantizedMeshletVertex`] records.
#[must_use]
pub fn quantize_meshlet_vertices(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    uvs: &[[f32; 2]],
) -> (Aabb3, Vec<QuantizedMeshletVertex>) {
    let count = positions.len().min(normals.len()).min(uvs.len());
    if count == 0 {
        return (Aabb3::default(), Vec::new());
    }

    let mut bounds = Aabb3::EMPTY;
    for pos in &positions[..count] {
        bounds = bounds.grow_point(Vec3::from_array(*pos));
    }

    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        out.push(QuantizedMeshletVertex::encode(
            positions[i],
            normals[i],
            uvs[i],
            bounds,
        ));
    }

    (bounds, out)
}

/// Returns the vertex bandwidth savings ratio vs. standard 48-byte vertices (`4.0`).
#[inline]
#[must_use]
pub fn bandwidth_savings_vs_standard_48b(vertex_count: usize) -> f32 {
    if vertex_count == 0 {
        return (STANDARD_VERTEX_BYTES as f32) / (QUANTIZED_VERTEX_BYTES as f32);
    }
    let standard_bytes = (vertex_count as f64) * (STANDARD_VERTEX_BYTES as f64);
    let quantized_bytes = (vertex_count as f64) * (QUANTIZED_VERTEX_BYTES as f64);
    (standard_bytes / quantized_bytes) as f32
}

#[inline]
fn quantize_axis_u16(value: f32, min: f32, extent: f32) -> u16 {
    if extent <= 1e-12 {
        return 0;
    }
    let t = ((value - min) / extent).clamp(0.0, 1.0);
    (t * 65535.0).round() as u16
}

#[inline]
fn quantize_unit_u16(value: f32) -> u16 {
    (value.clamp(0.0, 1.0) * 65535.0).round() as u16
}

#[inline]
fn sign_not_zero(v: f32) -> f32 {
    if v >= 0.0 { 1.0 } else { -1.0 }
}

#[inline]
fn encode_oct_normal(normal: Vec3) -> [i8; 2] {
    let n = normal.normalize_or_zero();
    let n = if n.length_squared() < 1e-12 {
        Vec3::Y
    } else {
        n
    };
    let l1 = n.x.abs() + n.y.abs() + n.z.abs();
    let mut ox = n.x / l1;
    let mut oy = n.y / l1;
    if n.z < 0.0 {
        let old_x = ox;
        let old_y = oy;
        ox = (1.0 - old_y.abs()) * sign_not_zero(old_x);
        oy = (1.0 - old_x.abs()) * sign_not_zero(old_y);
    }
    [
        (ox.clamp(-1.0, 1.0) * 127.0).round() as i8,
        (oy.clamp(-1.0, 1.0) * 127.0).round() as i8,
    ]
}

#[inline]
fn decode_oct_normal(oct: [i8; 2]) -> Vec3 {
    let ox = (f32::from(oct[0]) / 127.0).clamp(-1.0, 1.0);
    let oy = (f32::from(oct[1]) / 127.0).clamp(-1.0, 1.0);
    let oz = 1.0 - ox.abs() - oy.abs();
    let (nx, ny) = if oz < 0.0 {
        (
            (1.0 - oy.abs()) * sign_not_zero(ox),
            (1.0 - ox.abs()) * sign_not_zero(oy),
        )
    } else {
        (ox, oy)
    };
    Vec3::new(nx, ny, oz).normalize_or_zero()
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1024 * 1024;

    #[test]
    fn transient_vram_aliaser_achieves_over_45_percent_savings_with_zero_overlaps() {
        // Realistic 8-pass Foreplay visibility-buffer + wavefront ReSTIR + SVGF frame graph.
        let resources = vec![
            TransientResourceDesc {
                id: 1,
                name: "ShadowMap".to_string(),
                byte_size: 32 * MIB,
                alignment: DEFAULT_VRAM_ALIGNMENT,
                first_pass: 0,
                last_pass: 3,
            },
            TransientResourceDesc {
                id: 2,
                name: "VisBuffer".to_string(),
                byte_size: 32 * MIB,
                alignment: DEFAULT_VRAM_ALIGNMENT,
                first_pass: 1,
                last_pass: 3,
            },
            TransientResourceDesc {
                id: 3,
                name: "HiZ".to_string(),
                byte_size: 16 * MIB,
                alignment: DEFAULT_VRAM_ALIGNMENT,
                first_pass: 1,
                last_pass: 2,
            },
            TransientResourceDesc {
                id: 4,
                name: "MotionVectors".to_string(),
                byte_size: 16 * MIB,
                alignment: DEFAULT_VRAM_ALIGNMENT,
                first_pass: 2,
                last_pass: 6,
            },
            TransientResourceDesc {
                id: 5,
                name: "WavefrontHits".to_string(),
                byte_size: 48 * MIB,
                alignment: DEFAULT_VRAM_ALIGNMENT,
                first_pass: 4,
                last_pass: 5,
            },
            TransientResourceDesc {
                id: 6,
                name: "RestirReservoirs".to_string(),
                byte_size: 32 * MIB,
                alignment: DEFAULT_VRAM_ALIGNMENT,
                first_pass: 4,
                last_pass: 6,
            },
            TransientResourceDesc {
                id: 7,
                name: "SvgfScratchA".to_string(),
                byte_size: 32 * MIB,
                alignment: DEFAULT_VRAM_ALIGNMENT,
                first_pass: 6,
                last_pass: 7,
            },
            TransientResourceDesc {
                id: 8,
                name: "SvgfScratchB".to_string(),
                byte_size: 32 * MIB,
                alignment: DEFAULT_VRAM_ALIGNMENT,
                first_pass: 6,
                last_pass: 7,
            },
        ];

        let plan = TransientVramAliaser::solve_aliasing(&resources);

        assert_eq!(plan.placements.len(), resources.len());
        assert_eq!(plan.unaliased_total_bytes, 240 * MIB);
        assert!(
            plan.verify_no_lifetime_overlaps(),
            "aliased heap must have zero lifetime/memory overlaps"
        );
        assert!(
            plan.savings_percent >= 45.0,
            "expected >= 45% VRAM savings, got {:.2}% (unaliased={} MiB, aliased={} MiB)",
            plan.savings_percent,
            plan.unaliased_total_bytes / MIB,
            plan.aliased_heap_bytes / MIB
        );
        assert_eq!(
            plan.vram_saved_bytes,
            plan.unaliased_total_bytes - plan.aliased_heap_bytes
        );

        // Verify 64 KiB alignment on every placement.
        for placement in &plan.placements {
            assert_eq!(placement.heap_offset % DEFAULT_VRAM_ALIGNMENT, 0);
        }
    }

    #[test]
    fn quantized_meshlet_vertex_is_12_bytes_sub_mm_pos_and_octahedral_normal_accuracy() {
        assert_eq!(std::mem::size_of::<QuantizedMeshletVertex>(), 12);
        assert_eq!(
            QuantizedMeshletVertex::bandwidth_savings_vs_standard_48b(64),
            4.0
        );
        assert_eq!(bandwidth_savings_vs_standard_48b(0), 4.0);

        // Build a 64-vertex meshlet spanning ~4 meters with Fibonacci-sphere normals across all octants.
        let count = 64usize;
        let golden_angle = std::f32::consts::PI * (3.0 - 5.0_f32.sqrt());
        let mut positions = Vec::with_capacity(count);
        let mut normals = Vec::with_capacity(count);
        let mut uvs = Vec::with_capacity(count);

        for i in 0..count {
            let t = (i as f32 + 0.5) / (count as f32);
            let y = 1.0 - 2.0 * t;
            let r = (1.0 - y * y).max(0.0).sqrt();
            let theta = golden_angle * (i as f32);
            let nx = theta.cos() * r;
            let nz = theta.sin() * r;
            let n = Vec3::new(nx, y, nz).normalize();

            // 4 m diameter meshlet offset from origin.
            let p = Vec3::new(12.5, -3.25, 7.75) + n * 2.0;
            positions.push(p.to_array());
            normals.push(n.to_array());
            uvs.push([t, (i as f32 * 0.618_034) % 1.0]);
        }

        let (bounds, quantized) = quantize_meshlet_vertices(&positions, &normals, &uvs);
        assert_eq!(quantized.len(), count);

        let mut max_pos_err_m = 0.0_f32;
        let mut max_normal_err_deg = 0.0_f32;
        let mut sum_normal_err_deg = 0.0_f32;
        let mut max_uv_err = 0.0_f32;

        for (i, qv) in quantized.iter().enumerate() {
            let orig_p = Vec3::from_array(positions[i]);
            let dec_p = qv.dequantize_position(bounds);
            let pos_err = (orig_p - dec_p).length();
            max_pos_err_m = max_pos_err_m.max(pos_err);

            let orig_n = Vec3::from_array(normals[i]);
            let dec_n = qv.dequantize_normal();
            let dot = orig_n.dot(dec_n).clamp(-1.0, 1.0);
            let err_deg = dot.acos().to_degrees();
            max_normal_err_deg = max_normal_err_deg.max(err_deg);
            sum_normal_err_deg += err_deg;

            let orig_uv = uvs[i];
            let dec_uv = qv.dequantize_uv();
            max_uv_err = max_uv_err
                .max((orig_uv[0] - dec_uv[0]).abs())
                .max((orig_uv[1] - dec_uv[1]).abs());
        }

        let mean_normal_err_deg = sum_normal_err_deg / (count as f32);

        // Sub-millimeter position accuracy (< 0.001 m = 1 mm).
        assert!(
            max_pos_err_m < 0.0005,
            "expected sub-mm position error, got {:.6} m",
            max_pos_err_m
        );
        // Octahedral [i8; 2] normal accuracy: mean < 0.5 deg, worst-case < 1.0 deg.
        assert!(
            mean_normal_err_deg < 0.5,
            "expected mean normal error < 0.5 deg, got {:.4} deg",
            mean_normal_err_deg
        );
        assert!(
            max_normal_err_deg < 1.0,
            "expected max normal error < 1.0 deg, got {:.4} deg",
            max_normal_err_deg
        );
        // 16-bit UV quantization accuracy (< 1 / 65535).
        assert!(
            max_uv_err < 1.0e-4,
            "expected UV error < 1e-4, got {:.6}",
            max_uv_err
        );
    }
}
