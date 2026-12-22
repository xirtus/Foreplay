// SPDX-License-Identifier: MPL-2.0
//! Brick-local SDF kernels for the display-rate preview tier (`foreplay-polyamour::sdf_brick_kernels`).
//!
//! Licensed under `MPL-2.0`. Original kernels.
//!
//! [`crate::sdf_morph`] is the authority: it re-derives distances from the zero set and is exact
//! beyond the stored band. Interactive brush feedback does not need that on every stroke sample,
//! so this module provides the **band-local** form of offset / dilate / erode / smooth that only
//! reads the stored band of a brick and its six face neighbours:
//!
//! * `offset_band`: `old − shift` where the shifted value stays inside the band (the same branch
//!   the exact op takes there, so in-band voxels match the authority bit for bit), saturated to
//!   `±hw` elsewhere; voxels that the exact op would re-distance are counted
//!   ([`BandOpStats::needs_exact`]) so the editor can schedule the exact recook.
//! * `box_axis`: one separable box-filter pass of half-width `k` along an axis.
//! * `encode`: re-quantisation into the `i8` brick payload and occupancy mask.
//!
//! Each op exists twice with the same arithmetic: a CPU reference ([`BrickAtlas`]) and the WGSL
//! compute kernels in [`SDF_BRICK_OPS_WGSL`]. The CPU form is the authority for tests; the GPU
//! form is compared against it within a recorded tolerance (`sdf_brick_kernels_gpu_matches_cpu`).
//! The atlas holds any subset of bricks (dirty bricks + halo for a masked edit).

use crate::sparse_sdf::{BRICK_DIM, BRICK_VOXEL_COUNT, GpuSdfLeafBrick8, GpuSparseSdfTree};
use bevy_math::Vec3;
use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;

/// No neighbour brick in the atlas.
pub const NO_BRICK: u32 = u32::MAX;

/// Uniform block of [`SDF_BRICK_OPS_WGSL`] (64 bytes, std140-compatible).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct BrickOpParams {
    pub half_width: f32,
    pub voxel_size: f32,
    pub shift: f32,
    pub mask_falloff: f32,
    /// `xyz` = mask AABB min.
    pub mask_min: [f32; 4],
    /// `xyz` = mask AABB max.
    pub mask_max: [f32; 4],
    pub k: u32,
    pub axis: u32,
    pub brick_count: u32,
    /// `0` = no mask (weight 1 everywhere).
    pub has_mask: u32,
}

/// Counters of a band op.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BandOpStats {
    /// Voxels (with mask weight > 0) whose exact value needs the zero-set re-distance.
    pub needs_exact: u32,
}

/// Dense float field over a set of bricks with face-neighbour links.
#[derive(Clone, Debug, PartialEq)]
pub struct BrickAtlas {
    pub voxel_size: f32,
    pub half_width: f32,
    pub coords: Vec<[i32; 3]>,
    /// `[−x, +x, −y, +y, −z, +z]` atlas index per brick, [`NO_BRICK`] if absent.
    pub neighbors: Vec<[u32; 6]>,
    /// Source payload (`128` packed `i8` words per brick).
    pub source: Vec<u32>,
    /// `512` values per brick, `x + 8y + 64z`.
    pub field: Vec<f32>,
}

/// Mask weight; same formula as the exact op.
#[inline]
pub fn band_mask_weight(p: &BrickOpParams, x: Vec3) -> f32 {
    if p.has_mask == 0 {
        return 1.0;
    }
    let mn = Vec3::new(p.mask_min[0], p.mask_min[1], p.mask_min[2]);
    let mx = Vec3::new(p.mask_max[0], p.mask_max[1], p.mask_max[2]);
    let d = (mn - x).max(x - mx).max(Vec3::ZERO).length();
    if d <= 0.0 {
        1.0
    } else if p.mask_falloff <= 0.0 {
        0.0
    } else {
        (1.0 - d / p.mask_falloff).clamp(0.0, 1.0)
    }
}

impl BrickAtlas {
    /// Atlas of `bricks` (all allocated bricks of `tree` when `None`), in the given order.
    pub fn from_tree(tree: &GpuSparseSdfTree, bricks: Option<&[[i32; 3]]>) -> Self {
        let coords: Vec<[i32; 3]> = match bricks {
            Some(b) => b
                .iter()
                .copied()
                .filter(|c| tree.brick_lookup.contains_key(c))
                .collect(),
            None => tree.brick_coords.clone(),
        };
        let slot: std::collections::BTreeMap<[i32; 3], u32> = coords
            .iter()
            .enumerate()
            .map(|(i, c)| (*c, i as u32))
            .collect();
        let neighbors = coords
            .iter()
            .map(|c| {
                let mut n = [NO_BRICK; 6];
                for (k, slot_k) in n.iter_mut().enumerate() {
                    let mut q = *c;
                    q[k / 2] += if k % 2 == 0 { -1 } else { 1 };
                    *slot_k = slot.get(&q).copied().unwrap_or(NO_BRICK);
                }
                n
            })
            .collect();
        let mut source = Vec::with_capacity(coords.len() * 128);
        for c in &coords {
            let leaf: &GpuSdfLeafBrick8 = &tree.leaf_bricks[tree.brick_lookup[c] as usize];
            source.extend_from_slice(&leaf.quantized_sdf);
        }
        let mut atlas = Self {
            voxel_size: tree.voxel_size,
            half_width: tree.narrow_band_half_width,
            coords,
            neighbors,
            source,
            field: Vec::new(),
        };
        atlas.decode();
        atlas
    }

    pub fn params(&self) -> BrickOpParams {
        BrickOpParams {
            half_width: self.half_width,
            voxel_size: self.voxel_size,
            brick_count: self.coords.len() as u32,
            ..Default::default()
        }
    }

    /// Voxel centre in world space.
    #[inline]
    fn world(&self, b: usize, li: usize) -> Vec3 {
        let c = self.coords[b];
        let n = BRICK_DIM as i32;
        let v = [
            c[0] * n + (li % BRICK_DIM) as i32,
            c[1] * n + ((li / BRICK_DIM) % BRICK_DIM) as i32,
            c[2] * n + (li / (BRICK_DIM * BRICK_DIM)) as i32,
        ];
        Vec3::new(
            (v[0] as f32 + 0.5) * self.voxel_size,
            (v[1] as f32 + 0.5) * self.voxel_size,
            (v[2] as f32 + 0.5) * self.voxel_size,
        )
    }

    /// `field ← dequantise(source)` (`cs_decode`).
    pub fn decode(&mut self) {
        let hw = self.half_width;
        self.field = (0..self.source.len() * 4)
            .map(|i| {
                let q = ((self.source[i >> 2] >> ((i & 3) * 8)) & 0xFF) as u8 as i8;
                (q as f32 / 127.0) * hw
            })
            .collect();
    }

    /// Band-local offset by `p.shift` with mask blending (`cs_offset_band`).
    pub fn offset_band(&mut self, p: &BrickOpParams) -> BandOpStats {
        let hw = self.half_width;
        let shift = p.shift;
        let (field, needs): (Vec<f32>, Vec<u32>) = self
            .field
            .par_chunks(BRICK_VOXEL_COUNT)
            .enumerate()
            .flat_map_iter(|(b, vals)| vals.iter().enumerate().map(move |(li, &old)| (b, li, old)))
            .map(|(b, li, old)| {
                let w = band_mask_weight(p, self.world(b, li));
                let in_band = old.abs() < hw * 0.98 && (old - shift).abs() < hw;
                let new = if in_band {
                    old - shift
                } else if old - shift < 0.0 {
                    -hw
                } else {
                    hw
                };
                let val = if w >= 1.0 { new } else { old + (new - old) * w };
                (val, u32::from(!in_band && w > 0.0))
            })
            .unzip();
        self.field = field;
        BandOpStats {
            needs_exact: needs.iter().sum(),
        }
    }

    /// One box-filter pass of half-width `p.k` along `p.axis` (`cs_box_axis`). A voxel whose
    /// footprint leaves the atlas reads its own value there (as the exact op's fallback).
    pub fn box_axis(&mut self, p: &BrickOpParams) {
        let k = p.k as i32;
        let axis = p.axis as usize;
        let n = BRICK_DIM as i32;
        let stride = [1i32, n, n * n][axis];
        let prev = &self.field;
        let next: Vec<f32> = (0..prev.len())
            .into_par_iter()
            .with_min_len(BRICK_VOXEL_COUNT)
            .map(|i| {
                let b = i / BRICK_VOXEL_COUNT;
                let li = (i % BRICK_VOXEL_COUNT) as i32;
                let c = [li % n, (li / n) % n, li / (n * n)][axis];
                let own = prev[i];
                let base = b * BRICK_VOXEL_COUNT;
                let mut s = 0.0f32;
                for o in -k..=k {
                    let q = c + o;
                    let val = if q < 0 {
                        let nb = self.neighbors[b][axis * 2];
                        if nb == NO_BRICK {
                            own
                        } else {
                            prev[nb as usize * BRICK_VOXEL_COUNT
                                + (li + (q + n - c) * stride) as usize]
                        }
                    } else if q >= n {
                        let nb = self.neighbors[b][axis * 2 + 1];
                        if nb == NO_BRICK {
                            own
                        } else {
                            prev[nb as usize * BRICK_VOXEL_COUNT
                                + (li + (q - n - c) * stride) as usize]
                        }
                    } else {
                        prev[base + (li + o * stride) as usize]
                    };
                    s += val;
                }
                s / (2 * k + 1) as f32
            })
            .collect();
        self.field = next;
    }

    /// Mask-blends the current field against the source (`cs_blend_source`): used after the
    /// smoothing passes so the filter itself stays mask-free, like the exact op.
    pub fn blend_with_source(&mut self, p: &BrickOpParams) {
        let hw = self.half_width;
        let src = &self.source;
        let world: Vec<f32> = (0..self.field.len())
            .into_par_iter()
            .with_min_len(BRICK_VOXEL_COUNT)
            .map(|i| {
                let b = i / BRICK_VOXEL_COUNT;
                let li = i % BRICK_VOXEL_COUNT;
                let q = ((src[i >> 2] >> ((i & 3) * 8)) & 0xFF) as u8 as i8;
                let old = (q as f32 / 127.0) * hw;
                let w = band_mask_weight(p, self.world(b, li));
                old + (self.field[i] - old) * w
            })
            .collect();
        self.field = world;
    }

    /// Re-quantised bricks (`cs_encode_q` + `cs_encode_occ`), in atlas order.
    pub fn encode(&self) -> Vec<GpuSdfLeafBrick8> {
        let hw = self.half_width;
        self.field
            .par_chunks(BRICK_VOXEL_COUNT)
            .map(|vals| {
                let mut leaf = GpuSdfLeafBrick8::default();
                for (li, &val) in vals.iter().enumerate() {
                    let (x, y, z) = (
                        li % BRICK_DIM,
                        (li / BRICK_DIM) % BRICK_DIM,
                        li / (BRICK_DIM * BRICK_DIM),
                    );
                    let norm = (val / hw).clamp(-1.0, 1.0);
                    leaf.set_quantized(x, y, z, (norm * 127.0).round() as i8);
                    leaf.set_occupied(x, y, z, val.abs() <= hw || val < 0.0);
                }
                leaf
            })
            .collect()
    }
}

/// WGSL compute kernels mirroring [`BrickAtlas`] (one thread per voxel / output word).
///
/// Bindings (group 0): `0` params (uniform), `1` brick coords (`vec4<i32>`), `2` face
/// neighbours (6 × `u32` per brick), `3` source payload (128 `u32` per brick), `4` field in,
/// `5` field out, `6` quantised out (128 `u32` per brick), `7` occupancy out (16 `u32` per
/// brick), `8` counters (`atomic<u32>`). Ping-pong passes swap bindings 4 and 5 on the host.
pub const SDF_BRICK_OPS_WGSL: &str = r#"
struct Params {
    half_width: f32,
    voxel_size: f32,
    shift: f32,
    mask_falloff: f32,
    mask_min: vec4<f32>,
    mask_max: vec4<f32>,
    k: u32,
    axis: u32,
    brick_count: u32,
    has_mask: u32,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> coords: array<vec4<i32>>;
@group(0) @binding(2) var<storage, read> nbr: array<u32>;
@group(0) @binding(3) var<storage, read> src_q: array<u32>;
@group(0) @binding(4) var<storage, read> field_in: array<f32>;
@group(0) @binding(5) var<storage, read_write> field_out: array<f32>;
@group(0) @binding(6) var<storage, read_write> out_q: array<u32>;
@group(0) @binding(7) var<storage, read_write> out_occ: array<u32>;
@group(0) @binding(8) var<storage, read_write> counters: array<atomic<u32>>;

const N: u32 = 8u;
const NV: u32 = 512u;
const NO_BRICK: u32 = 0xffffffffu;

fn voxel_count() -> u32 { return P.brick_count * NV; }

fn dequant(i: u32) -> f32 {
    let word = src_q[i >> 2u];
    let byte = (word >> ((i & 3u) * 8u)) & 0xffu;
    let q = select(i32(byte), i32(byte) - 256, byte > 127u);
    return (f32(q) / 127.0) * P.half_width;
}

fn world(b: u32, li: u32) -> vec3<f32> {
    let c = coords[b].xyz;
    let l = vec3<i32>(i32(li % N), i32((li / N) % N), i32(li / (N * N)));
    let v = c * 8 + l;
    return (vec3<f32>(v) + vec3<f32>(0.5)) * P.voxel_size;
}

fn mask_weight(x: vec3<f32>) -> f32 {
    if (P.has_mask == 0u) { return 1.0; }
    let d = length(max(max(P.mask_min.xyz - x, x - P.mask_max.xyz), vec3<f32>(0.0)));
    if (d <= 0.0) { return 1.0; }
    if (P.mask_falloff <= 0.0) { return 0.0; }
    return clamp(1.0 - d / P.mask_falloff, 0.0, 1.0);
}

@compute @workgroup_size(64)
fn cs_decode(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= voxel_count()) { return; }
    field_out[i] = dequant(i);
}

@compute @workgroup_size(64)
fn cs_offset_band(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= voxel_count()) { return; }
    let hw = P.half_width;
    let old = field_in[i];
    let w = mask_weight(world(i / NV, i % NV));
    let in_band = abs(old) < hw * 0.98 && abs(old - P.shift) < hw;
    var nv = old - P.shift;
    if (!in_band) { nv = select(hw, -hw, old - P.shift < 0.0); }
    var val = nv;
    if (w < 1.0) { val = old + (nv - old) * w; }
    field_out[i] = val;
    if (!in_band && w > 0.0) { atomicAdd(&counters[0], 1u); }
}

@compute @workgroup_size(64)
fn cs_box_axis(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= voxel_count()) { return; }
    let b = i / NV;
    let li = i32(i % NV);
    let n = i32(N);
    var strides = array<i32, 3>(1, 8, 64);
    let stride = strides[P.axis];
    var cs = array<i32, 3>(li % n, (li / n) % n, li / (n * n));
    let c = cs[P.axis];
    let own = field_in[i];
    let k = i32(P.k);
    var s = 0.0;
    for (var o = -k; o <= k; o = o + 1) {
        let q = c + o;
        var val = own;
        if (q < 0) {
            let nb = nbr[b * 6u + P.axis * 2u];
            if (nb != NO_BRICK) { val = field_in[nb * NV + u32(li + (q + n - c) * stride)]; }
        } else if (q >= n) {
            let nb = nbr[b * 6u + P.axis * 2u + 1u];
            if (nb != NO_BRICK) { val = field_in[nb * NV + u32(li + (q - n - c) * stride)]; }
        } else {
            val = field_in[b * NV + u32(li + o * stride)];
        }
        s = s + val;
    }
    field_out[i] = s / f32(2 * k + 1);
}

@compute @workgroup_size(64)
fn cs_blend_source(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= voxel_count()) { return; }
    let old = dequant(i);
    let w = mask_weight(world(i / NV, i % NV));
    field_out[i] = old + (field_in[i] - old) * w;
}

fn quant(v: f32) -> u32 {
    let x = clamp(v / P.half_width, -1.0, 1.0) * 127.0;
    let r = sign(x) * floor(abs(x) + 0.5);
    return u32(i32(r)) & 0xffu;
}

@compute @workgroup_size(64)
fn cs_encode_q(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = gid.x;
    if (w >= P.brick_count * 128u) { return; }
    var word = 0u;
    for (var j = 0u; j < 4u; j = j + 1u) {
        word = word | (quant(field_in[w * 4u + j]) << (j * 8u));
    }
    out_q[w] = word;
}

@compute @workgroup_size(64)
fn cs_encode_occ(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = gid.x;
    if (w >= P.brick_count * 16u) { return; }
    var bits = 0u;
    for (var j = 0u; j < 32u; j = j + 1u) {
        let v = field_in[w * 32u + j];
        if (abs(v) <= P.half_width || v < 0.0) { bits = bits | (1u << j); }
    }
    out_occ[w] = bits;
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sdf_morph::{SdfMorphSpec, SdfOp, apply_sdf_op};

    fn sphere_tree(r: f32, vs: f32, ext: f32) -> GpuSparseSdfTree {
        let mut t = GpuSparseSdfTree::new(vs, 3.0);
        let n = (ext / vs).ceil() as i32;
        for z in -n..n {
            for y in -n..n {
                for x in -n..n {
                    let p = t.voxel_to_world([x, y, z]);
                    t.set_voxel([x, y, z], p.length() - r);
                }
            }
        }
        t
    }

    #[test]
    fn sdf_brick_kernels_wgsl_validates_with_naga() {
        use wgpu::naga::{
            front::wgsl as naga_wgsl,
            valid::{Capabilities, ValidationFlags, Validator},
        };
        let module = naga_wgsl::parse_str(SDF_BRICK_OPS_WGSL)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(SDF_BRICK_OPS_WGSL)));
        Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(SDF_BRICK_OPS_WGSL)));
        for ep in [
            "cs_decode",
            "cs_offset_band",
            "cs_box_axis",
            "cs_blend_source",
            "cs_encode_q",
            "cs_encode_occ",
        ] {
            assert!(module.entry_points.iter().any(|e| e.name == ep), "{ep}");
        }
    }

    /// In the band, the preview kernels agree bit for bit with the exact operators.
    #[test]
    fn sdf_brick_kernels_match_exact_op_in_band() {
        let src = sphere_tree(0.6, 0.05, 0.9);
        let vs = src.voxel_size;
        let hw = src.narrow_band_half_width;
        // dilate by one voxel
        let (exact, _) = apply_sdf_op(&src, &SdfMorphSpec::new(SdfOp::Dilate { voxels: 1.0 }));
        let mut atlas = BrickAtlas::from_tree(&src, None);
        let p = BrickOpParams {
            shift: vs,
            ..atlas.params()
        };
        let stats = atlas.offset_band(&p);
        assert!(stats.needs_exact > 0);
        let leaves = atlas.encode();
        let mut checked = 0;
        for (b, bc) in atlas.coords.iter().enumerate() {
            let e = &exact.leaf_bricks[exact.brick_lookup[bc] as usize];
            for li in 0..BRICK_VOXEL_COUNT {
                let (x, y, z) = (li % 8, (li / 8) % 8, li / 64);
                let old = src.dequantize(
                    src.leaf_bricks[src.brick_lookup[bc] as usize].get_quantized(x, y, z),
                );
                if old.abs() < hw * 0.98 && (old - vs).abs() < hw {
                    assert_eq!(
                        leaves[b].get_quantized(x, y, z),
                        e.get_quantized(x, y, z),
                        "{bc:?} {li}"
                    );
                    checked += 1;
                }
            }
        }
        assert!(checked > 5_000, "{checked}");
        // smooth: voxels whose whole footprint is inside the band
        let spec = SdfMorphSpec::new(SdfOp::Smooth {
            radius_voxels: 1,
            iterations: 1,
        });
        let (exact, _) = apply_sdf_op(&src, &spec);
        let mut atlas = BrickAtlas::from_tree(&src, None);
        for axis in 0..3 {
            atlas.box_axis(&BrickOpParams {
                k: 1,
                axis,
                ..atlas.params()
            });
        }
        let leaves = atlas.encode();
        let mut checked = 0;
        for (b, bc) in atlas.coords.iter().enumerate() {
            let e = &exact.leaf_bricks[exact.brick_lookup[bc] as usize];
            for li in 0..BRICK_VOXEL_COUNT {
                let v = [
                    bc[0] * 8 + (li % 8) as i32,
                    bc[1] * 8 + ((li / 8) % 8) as i32,
                    bc[2] * 8 + (li / 64) as i32,
                ];
                let mut ok = true;
                for dz in -1..=1 {
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            ok &= src.sample_voxel([v[0] + dx, v[1] + dy, v[2] + dz]).abs()
                                < hw * 0.98;
                        }
                    }
                }
                if ok {
                    let (x, y, z) = (li % 8, (li / 8) % 8, li / 64);
                    assert_eq!(leaves[b].get_quantized(x, y, z), e.get_quantized(x, y, z));
                    checked += 1;
                }
            }
        }
        assert!(checked > 5_000, "{checked}");
    }

    /// Runs the WGSL kernels on a real adapter (lavapipe works) and compares them with the CPU
    /// reference: fields within 1e-5·hw, quantised values within ±1 step, occupancy equal away
    /// from the `|v| = hw` boundary. Skips (passes) when no adapter is available.
    #[test]
    fn sdf_brick_kernels_gpu_matches_cpu() {
        let Some(gpu) = gpu::Gpu::new() else {
            eprintln!("sdf_brick_kernels_gpu_matches_cpu: no wgpu adapter; naga validation only");
            return;
        };
        eprintln!("sdf_brick_kernels: adapter {}", gpu.adapter_name);
        let src = sphere_tree(0.6, 0.05, 0.9);
        let atlas = BrickAtlas::from_tree(&src, None);
        let base = atlas.params();
        let masked = BrickOpParams {
            shift: 0.04,
            has_mask: 1,
            mask_min: [0.1, -1.0, -1.0, 0.0],
            mask_max: [1.0, 1.0, 1.0, 0.0],
            mask_falloff: 0.2,
            ..base
        };
        // offset
        let mut cpu = atlas.clone();
        let stats = cpu.offset_band(&masked);
        let run = gpu.run(&atlas, &[gpu::Pass::Offset(masked)]);
        compare(&cpu, &run.field, &run.leaves, atlas.half_width);
        assert_eq!(stats.needs_exact, run.needs_exact);
        // smooth k = 2, then mask blend
        let mut cpu = atlas.clone();
        let mut passes = Vec::new();
        for axis in 0..3 {
            let p = BrickOpParams { k: 2, axis, ..base };
            cpu.box_axis(&p);
            passes.push(gpu::Pass::Box(p));
        }
        cpu.blend_with_source(&masked);
        passes.push(gpu::Pass::Blend(masked));
        let run = gpu.run(&atlas, &passes);
        compare(&cpu, &run.field, &run.leaves, atlas.half_width);
    }

    fn compare(cpu: &BrickAtlas, field: &[f32], leaves: &[GpuSdfLeafBrick8], hw: f32) {
        let mut max_err: f32 = 0.0;
        for (a, b) in cpu.field.iter().zip(field) {
            max_err = max_err.max((a - b).abs());
        }
        eprintln!("gpu vs cpu: max |Δfield| = {max_err:e} (hw {hw})");
        assert!(max_err <= 1e-5 * hw, "field error {max_err}");
        let cl = cpu.encode();
        for (b, (c, g)) in cl.iter().zip(leaves).enumerate() {
            for li in 0..BRICK_VOXEL_COUNT {
                let (x, y, z) = (li % 8, (li / 8) % 8, li / 64);
                let d = c.get_quantized(x, y, z) as i32 - g.get_quantized(x, y, z) as i32;
                assert!(d.abs() <= 1, "brick {b} voxel {li}: {d}");
                let v = cpu.field[b * BRICK_VOXEL_COUNT + li];
                if (v.abs() - hw).abs() > 1e-4 * hw {
                    assert_eq!(c.is_occupied(x, y, z), g.is_occupied(x, y, z));
                }
            }
        }
    }

    mod gpu {
        use super::super::*;
        use std::task::{Context, Poll, Waker};

        fn block_on<F: std::future::Future>(fut: F) -> F::Output {
            let mut fut = std::pin::pin!(fut);
            let mut cx = Context::from_waker(Waker::noop());
            loop {
                if let Poll::Ready(v) = fut.as_mut().poll(&mut cx) {
                    return v;
                }
                std::thread::yield_now();
            }
        }

        pub enum Pass {
            Offset(BrickOpParams),
            Box(BrickOpParams),
            Blend(BrickOpParams),
        }

        pub struct Run {
            pub field: Vec<f32>,
            pub leaves: Vec<GpuSdfLeafBrick8>,
            pub needs_exact: u32,
        }

        pub struct Gpu {
            device: wgpu::Device,
            queue: wgpu::Queue,
            pub adapter_name: String,
        }

        impl Gpu {
            pub fn new() -> Option<Self> {
                let instance = wgpu::Instance::default();
                let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                    apply_limit_buckets: false,
                }))
                .ok()?;
                let adapter_name = adapter.get_info().name;
                let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                    label: Some("sdf_brick_kernels_test"),
                    required_features: wgpu::Features::empty(),
                    required_limits: adapter.limits(),
                    memory_hints: wgpu::MemoryHints::Performance,
                    trace: wgpu::Trace::Off,
                    experimental_features: wgpu::ExperimentalFeatures::default(),
                }))
                .ok()?;
                Some(Self {
                    device,
                    queue,
                    adapter_name,
                })
            }

            fn storage(&self, bytes: &[u8], extra: wgpu::BufferUsages) -> wgpu::Buffer {
                use wgpu::util::DeviceExt;
                self.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: None,
                        contents: bytes,
                        usage: wgpu::BufferUsages::STORAGE
                            | wgpu::BufferUsages::COPY_SRC
                            | wgpu::BufferUsages::COPY_DST
                            | extra,
                    })
            }

            fn read<T: Pod>(&self, buf: &wgpu::Buffer, n: usize) -> Vec<T> {
                let size = (n * std::mem::size_of::<T>()) as u64;
                let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let mut enc = self.device.create_command_encoder(&Default::default());
                enc.copy_buffer_to_buffer(buf, 0, &staging, 0, size);
                self.queue.submit([enc.finish()]);
                let (tx, rx) = std::sync::mpsc::channel();
                staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                    let _ = tx.send(r);
                });
                let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
                rx.recv().expect("map").expect("map");
                let view = staging.slice(..).get_mapped_range().expect("mapped range");
                let out = bytemuck::cast_slice::<u8, T>(&view).to_vec();
                drop(view);
                staging.unmap();
                out
            }

            pub fn run(&self, atlas: &BrickAtlas, passes: &[Pass]) -> Run {
                let nb = atlas.coords.len();
                let nv = nb * BRICK_VOXEL_COUNT;
                let coords: Vec<[i32; 4]> =
                    atlas.coords.iter().map(|c| [c[0], c[1], c[2], 0]).collect();
                let nbr: Vec<u32> = atlas.neighbors.iter().flatten().copied().collect();
                let none = wgpu::BufferUsages::empty();
                let b_coords = self.storage(bytemuck::cast_slice(&coords), none);
                let b_nbr = self.storage(bytemuck::cast_slice(&nbr), none);
                let b_src = self.storage(bytemuck::cast_slice(&atlas.source), none);
                let zeros = vec![0u32; nv];
                let b_f = [
                    self.storage(bytemuck::cast_slice(&zeros), none),
                    self.storage(bytemuck::cast_slice(&zeros), none),
                ];
                let b_q = self.storage(bytemuck::cast_slice(&vec![0u32; nb * 128]), none);
                let b_occ = self.storage(bytemuck::cast_slice(&vec![0u32; nb * 16]), none);
                let b_cnt = self.storage(bytemuck::cast_slice(&[0u32; 4]), none);
                let shader = self
                    .device
                    .create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("sdf_brick_ops"),
                        source: wgpu::ShaderSource::Wgsl(SDF_BRICK_OPS_WGSL.into()),
                    });
                let pipe = |ep: &str| {
                    self.device
                        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                            label: Some(ep),
                            layout: None,
                            module: &shader,
                            entry_point: Some(ep),
                            compilation_options: Default::default(),
                            cache: None,
                        })
                };
                // `cur` = index of the field buffer holding the current values
                let cur = std::cell::Cell::new(0usize);
                let dispatch = |ep: &str, p: &BrickOpParams, threads: usize, swap: bool| {
                    use wgpu::util::DeviceExt;
                    let pl = pipe(ep);
                    let ub = self
                        .device
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: None,
                            contents: bytemuck::bytes_of(p),
                            usage: wgpu::BufferUsages::UNIFORM,
                        });
                    let (fin, fout) = (&b_f[cur.get()], &b_f[1 - cur.get()]);
                    let layout = pl.get_bind_group_layout(0);
                    let all: [&wgpu::Buffer; 9] = [
                        &ub, &b_coords, &b_nbr, &b_src, fin, fout, &b_q, &b_occ, &b_cnt,
                    ];
                    // auto layouts only contain the bindings an entry point uses
                    let used: &[u32] = match ep {
                        "cs_decode" => &[0, 3, 5],
                        "cs_offset_band" => &[0, 1, 4, 5, 8],
                        "cs_box_axis" => &[0, 2, 4, 5],
                        "cs_blend_source" => &[0, 1, 3, 4, 5],
                        "cs_encode_q" => &[0, 4, 6],
                        _ => &[0, 4, 7],
                    };
                    let entries: Vec<wgpu::BindGroupEntry> = used
                        .iter()
                        .map(|&b| wgpu::BindGroupEntry {
                            binding: b,
                            resource: all[b as usize].as_entire_binding(),
                        })
                        .collect();
                    let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &layout,
                        entries: &entries,
                    });
                    let mut enc = self.device.create_command_encoder(&Default::default());
                    {
                        let mut pass = enc.begin_compute_pass(&Default::default());
                        pass.set_pipeline(&pl);
                        pass.set_bind_group(0, &bg, &[]);
                        pass.dispatch_workgroups(threads.div_ceil(64) as u32, 1, 1);
                    }
                    self.queue.submit([enc.finish()]);
                    if swap {
                        cur.set(1 - cur.get());
                    }
                };
                let base = atlas.params();
                // decode writes the *out* field: start from buffer 1 so it lands in buffer 0
                cur.set(1);
                dispatch("cs_decode", &base, nv, true);
                for pass in passes {
                    match pass {
                        Pass::Offset(p) => dispatch("cs_offset_band", p, nv, true),
                        Pass::Box(p) => dispatch("cs_box_axis", p, nv, true),
                        Pass::Blend(p) => dispatch("cs_blend_source", p, nv, true),
                    }
                }
                dispatch("cs_encode_q", &base, nb * 128, false);
                dispatch("cs_encode_occ", &base, nb * 16, false);
                let field: Vec<f32> = self.read(&b_f[cur.get()], nv);
                let q: Vec<u32> = self.read(&b_q, nb * 128);
                let occ: Vec<u32> = self.read(&b_occ, nb * 16);
                let cnt: Vec<u32> = self.read(&b_cnt, 4);
                let leaves = (0..nb)
                    .map(|b| {
                        let mut leaf = GpuSdfLeafBrick8::default();
                        leaf.quantized_sdf
                            .copy_from_slice(&q[b * 128..b * 128 + 128]);
                        for z in 0..8 {
                            leaf.occupancy[z] = occ[b * 16 + 2 * z] as u64
                                | ((occ[b * 16 + 2 * z + 1] as u64) << 32);
                        }
                        leaf
                    })
                    .collect();
                Run {
                    field,
                    leaves,
                    needs_exact: cnt[0],
                }
            }
        }
    }
}
