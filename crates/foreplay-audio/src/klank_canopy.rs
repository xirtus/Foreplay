// SPDX-License-Identifier: MPL-2.0
//! Moonshot #6: Procedural `Cwbvh8` Acoustic Canopy & Zero-WAV Forest Wind Synthesizer (`MPL-2.0`).
//!
//! Replaces static looping `.wav` wind ambience with real-time ray-traced canopy acoustics and
//! physically grounded procedural synthesis:
//! - [`CanopyCwbvh8`]: 80-byte Ylitie-Karras-Laine 8-wide compressed BVH over simplified
//!   canopy foliage, bark trunk/bough, and wet-cliff occlusion proxies.
//! - [`trace_canopy_rays`]: Traces `64..=128` acoustic rays/frame carrying frequency-dependent
//!   3-band leaf-porosity absorption (`Low`/`Mid`/`High`) and wet-cliff early reflections.
//! - [`KlankCanopySynth`]: Zero-allocation 48 kHz stereo synthesizer combining:
//!   1. Procedural leaf-rustle filtered through traced canopy porosity,
//!   2. Pine-needle Karman vortex Strouhal whistle ($f = \text{St} \cdot |\mathbf{u}| / d$),
//!   3. Pipe-model bough-creak modal resonators ($\omega_n \propto r / L^2$) driven by LBM
//!      vorticity $|\nabla \times \mathbf{u}|^2$, and
//!   4. Wet-cliff early-reflection delay line.

use std::f32::consts::TAU;

use bevy_math::Vec3;
use foreplay_core::causal_field::{WorldField, WorldFieldCell32};
use serde::{Deserialize, Serialize};

mod serde_vec3 {
    use bevy_math::Vec3;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(v: &Vec3, s: S) -> Result<S::Ok, S::Error> {
        v.to_array().serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec3, D::Error> {
        <[f32; 3]>::deserialize(d).map(Vec3::from_array)
    }
}

/// Default studio audio sample rate in Hz (`48 kHz`).
pub const KLANK_SAMPLE_RATE_HZ: f32 = 48_000.0;

/// Minimum acoustic rays traced per frame.
pub const MIN_CANOPY_RAYS_PER_FRAME: usize = 64;

/// Maximum acoustic rays traced per frame.
pub const MAX_CANOPY_RAYS_PER_FRAME: usize = 128;

/// Karman vortex street Strouhal number for cylindrical pine needles/twigs at moderate Re.
pub const STROUHAL_PINE_NEEDLE: f32 = 0.20;

/// Speed of sound in air at 20 °C (m/s).
const SPEED_OF_SOUND_MPS: f32 = 343.0;

/// Maximum wet-cliff early reflection delay line length (samples @ 48 kHz ≈ 340 ms).
const CLIFF_DELAY_CAPACITY: usize = 16_384;

/// Number of parallel pine-needle Karman whistle oscillators.
const NEEDLE_WHISTLE_VOICES: usize = 4;

/// Maximum pipe-model bough-creak modal resonators.
const MAX_CREAK_RESONATORS: usize = 8;

// ============================================================================
// 1. 80-Byte Cwbvh8 Acoustic Canopy Proxy BVH
// ============================================================================

/// Acoustic proxy material category inside [`CanopyCwbvh8`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum AcousticCanopyProxyKind {
    /// Porous foliage crown transmitting low frequencies and absorbing/scattering highs.
    LeafCanopy {
        /// Foliage porosity in `[0.05, 1.0]` (`1.0` = sparse needles, `0.15` = dense wet broadleaves).
        porosity: f32,
        /// Moisture fraction in `[0.0, 1.0]` (wet leaves increase high-frequency damping).
        wetness: f32,
    },
    /// Solid bark cylinder/box proxy (high absorption/blockage, low specular reflection).
    BarkProxy { radius_m: f32, length_m: f32 },
    /// Wet cliff or rock wall reflector producing crisp early specular reflections.
    WetCliff { wetness: f32, reflectivity: f32 },
}

/// Axis-aligned acoustic proxy primitive stored inside [`CanopyCwbvh8`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AcousticCanopyProxy {
    pub id: u32,
    #[serde(with = "serde_vec3")]
    pub min: Vec3,
    #[serde(with = "serde_vec3")]
    pub max: Vec3,
    pub kind: AcousticCanopyProxyKind,
}

impl AcousticCanopyProxy {
    /// Construct a spherical/ellipsoidal foliage crown proxy from center and half-extents.
    #[must_use]
    pub fn leaf_canopy(
        id: u32,
        center: Vec3,
        half_extents: Vec3,
        porosity: f32,
        wetness: f32,
    ) -> Self {
        let he = half_extents.abs().max(Vec3::splat(0.1));
        Self {
            id,
            min: center - he,
            max: center + he,
            kind: AcousticCanopyProxyKind::LeafCanopy {
                porosity: porosity.clamp(0.05, 1.0),
                wetness: wetness.clamp(0.0, 1.0),
            },
        }
    }

    /// Construct a bark trunk/bough proxy along segment `(a, b)` with pipe radius `radius_m`.
    #[must_use]
    pub fn bark_segment(id: u32, a: Vec3, b: Vec3, radius_m: f32) -> Self {
        let r = radius_m.max(0.04);
        let min = a.min(b) - Vec3::splat(r);
        let max = a.max(b) + Vec3::splat(r);
        Self {
            id,
            min,
            max,
            kind: AcousticCanopyProxyKind::BarkProxy {
                radius_m: r,
                length_m: a.distance(b).max(0.2),
            },
        }
    }

    /// Construct a wet-cliff reflector proxy.
    #[must_use]
    pub fn wet_cliff(id: u32, min: Vec3, max: Vec3, wetness: f32, reflectivity: f32) -> Self {
        Self {
            id,
            min: min.min(max),
            max: min.max(max),
            kind: AcousticCanopyProxyKind::WetCliff {
                wetness: wetness.clamp(0.0, 1.0),
                reflectivity: reflectivity.clamp(0.05, 0.98),
            },
        }
    }

    #[inline]
    fn center(self) -> Vec3 {
        0.5 * (self.min + self.max)
    }
}

/// Exact 80-byte compressed 8-wide BVH node (Ylitie, Karras, Laine 2017) for acoustic canopy rays.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CanopyCwbvh8Node {
    pub p: [f32; 3],
    pub e: [u8; 3],
    pub imask: u8,
    pub child_base_idx: u32,
    pub prim_base_idx: u32,
    pub meta: [u8; 8],
    pub qlo_x: [u8; 8],
    pub qlo_y: [u8; 8],
    pub qlo_z: [u8; 8],
    pub qhi_x: [u8; 8],
    pub qhi_y: [u8; 8],
    pub qhi_z: [u8; 8],
}

// Note: p is [f32; 3] (12 B), e (3 B), imask (1 B) = 16 B; child_base_idx (4) + prim_base_idx (4) = 24 B;
// meta (8) + 6 * [u8; 8] (48) = 56 B => total 80 B.
const _: () = assert!(std::mem::size_of::<CanopyCwbvh8Node>() == 80);

/// Compressed 8-wide acoustic BVH over canopy, bark, and wet-cliff proxies.
#[derive(Clone, Debug, Default)]
pub struct CanopyCwbvh8 {
    pub nodes: Vec<CanopyCwbvh8Node>,
    pub proxies: Vec<AcousticCanopyProxy>,
    pub root_min: Vec3,
    pub root_max: Vec3,
}

#[derive(Clone, Debug)]
struct Bvh2Node {
    min: Vec3,
    max: Vec3,
    children: Option<(usize, usize)>,
    first_prim: usize,
    prim_count: usize,
}

impl CanopyCwbvh8 {
    /// Build an 8-wide compressed acoustic BVH from `proxies`.
    #[must_use]
    pub fn build(proxies: &[AcousticCanopyProxy]) -> Self {
        if proxies.is_empty() {
            return Self::default();
        }
        let mut ordered = proxies.to_vec();
        let mut bvh2 = Vec::with_capacity(ordered.len() * 2);
        let root_idx = build_bvh2_recursive(&mut ordered, 0, proxies.len(), &mut bvh2);
        let root_min = bvh2[root_idx].min;
        let root_max = bvh2[root_idx].max;

        let mut nodes = Vec::new();
        let mut reordered_prims = Vec::with_capacity(ordered.len());
        let root_node_idx = alloc_cwbvh_node(&mut nodes);
        collapse_bvh2_to_cwbvh8(
            &bvh2,
            &ordered,
            root_idx,
            root_node_idx,
            &mut nodes,
            &mut reordered_prims,
        );

        Self {
            nodes,
            proxies: reordered_prims,
            root_min,
            root_max,
        }
    }

    /// Trace an acoustic ray against the `Cwbvh8` tree, collecting all intersected proxies
    /// sorted front-to-back along `(origin + t * dir)` up to `max_dist`.
    pub fn trace_ray_hits(
        &self,
        origin: Vec3,
        dir: Vec3,
        max_dist: f32,
        out_hits: &mut Vec<(f32, usize, Vec3)>,
    ) {
        out_hits.clear();
        if self.nodes.is_empty() || max_dist.is_nan() || max_dist <= 0.0 || !origin.is_finite() || !dir.is_finite() {
            return;
        }
        let inv_dir = Vec3::new(1.0 / dir.x, 1.0 / dir.y, 1.0 / dir.z);
        let use_factored = inv_dir.is_finite() && inv_dir.abs().max_element() <= 1e4;
        let t_max = max_dist.min(f32::MAX);
        let neg_x = inv_dir.x.is_sign_negative();
        let neg_y = inv_dir.y.is_sign_negative();
        let neg_z = inv_dir.z.is_sign_negative();

        if !ray_aabb_intersects(
            origin,
            inv_dir,
            neg_x,
            neg_y,
            neg_z,
            self.root_min,
            self.root_max,
            t_max,
        ) {
            return;
        }

        let nodes = &self.nodes;
        let proxies = &self.proxies;
        let mut stack = [0usize; 64];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let node = &nodes[stack[sp]];
            let mut t_enter = [0.0_f32; 8];
            let hit_mask = cwbvh8_node_slab_mask(
                node,
                origin,
                inv_dir,
                use_factored,
                neg_x,
                neg_y,
                neg_z,
                t_max,
                &mut t_enter,
            );
            if hit_mask == 0 {
                continue;
            }

            let mut inner = hit_mask & node.imask;
            while inner != 0 {
                let slot = inner.trailing_zeros() as usize;
                inner &= inner - 1;
                let child_idx = node.child_base_idx as usize + usize::from(node.meta[slot] & 0x1F);
                if sp < stack.len() {
                    stack[sp] = child_idx;
                    sp += 1;
                }
            }

            let mut leaves = hit_mask & !node.imask;
            while leaves != 0 {
                let slot = leaves.trailing_zeros() as usize;
                leaves &= leaves - 1;
                let m = node.meta[slot];
                let tri_count = usize::from(m >> 5);
                let tri_off = usize::from(m & 0x1F);
                let start = node.prim_base_idx as usize + tri_off;
                let end = (start + tri_count).min(proxies.len());
                for (offset, proxy) in proxies[start..end].iter().enumerate() {
                    if let Some((t_hit, normal)) = ray_aabb_hit_octant(
                        origin, inv_dir, neg_x, neg_y, neg_z, proxy.min, proxy.max, t_max,
                    ) {
                        out_hits.push((t_hit, start + offset, normal));
                    }
                }
            }
        }

        if out_hits.len() > 1 {
            if out_hits.len() <= 16 {
                for i in 1..out_hits.len() {
                    let key = out_hits[i];
                    let mut j = i;
                    while j > 0 && out_hits[j - 1].0 > key.0 {
                        out_hits[j] = out_hits[j - 1];
                        j -= 1;
                    }
                    out_hits[j] = key;
                }
            } else {
                out_hits.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            }
        }
    }

    /// Trace an acoustic ray against the `Cwbvh8` tree and return the closest intersected
    /// proxy `(t_hit, proxy_idx, face_normal)` within `[0, max_dist]`, using leaves-first
    /// tightening and front-to-back child ordering when more than one child is hit.
    #[must_use]
    pub fn trace_ray_closest(
        &self,
        origin: Vec3,
        dir: Vec3,
        max_dist: f32,
    ) -> Option<(f32, usize, Vec3)> {
        if self.nodes.is_empty() || max_dist.is_nan() || max_dist <= 0.0 || !origin.is_finite() || !dir.is_finite() {
            return None;
        }
        let inv_dir = Vec3::new(1.0 / dir.x, 1.0 / dir.y, 1.0 / dir.z);
        let use_factored = inv_dir.is_finite() && inv_dir.abs().max_element() <= 1e4;
        let mut t_best = max_dist.min(f32::MAX);
        let neg_x = inv_dir.x.is_sign_negative();
        let neg_y = inv_dir.y.is_sign_negative();
        let neg_z = inv_dir.z.is_sign_negative();

        if !ray_aabb_intersects(
            origin,
            inv_dir,
            neg_x,
            neg_y,
            neg_z,
            self.root_min,
            self.root_max,
            t_best,
        ) {
            return None;
        }

        let nodes = &self.nodes;
        let proxies = &self.proxies;
        let mut best: Option<(f32, usize, Vec3)> = None;
        let mut stack = [(0usize, 0.0_f32); 64];
        let mut sp = 1usize;
        stack[0] = (0, 0.0);

        while sp > 0 {
            sp -= 1;
            let (node_idx, node_t) = stack[sp];
            if node_t > t_best {
                continue;
            }
            let node = &nodes[node_idx];
            let mut t_enter = [0.0_f32; 8];
            let hit_mask = cwbvh8_node_slab_mask(
                node,
                origin,
                inv_dir,
                use_factored,
                neg_x,
                neg_y,
                neg_z,
                t_best,
                &mut t_enter,
            );
            if hit_mask == 0 {
                continue;
            }

            // Intersect hit leaf proxies first to shrink `t_best` before pushing inner children.
            let mut leaves = hit_mask & !node.imask;
            while leaves != 0 {
                let slot = leaves.trailing_zeros() as usize;
                leaves &= leaves - 1;
                if t_enter[slot] > t_best {
                    continue;
                }
                let m = node.meta[slot];
                let tri_count = usize::from(m >> 5);
                let tri_off = usize::from(m & 0x1F);
                let start = node.prim_base_idx as usize + tri_off;
                let end = (start + tri_count).min(proxies.len());
                for (offset, proxy) in proxies[start..end].iter().enumerate() {
                    let prim_idx = start + offset;
                    if let Some((t_hit, normal)) = ray_aabb_hit_octant(
                        origin, inv_dir, neg_x, neg_y, neg_z, proxy.min, proxy.max, t_best,
                    ) && best.is_none_or(|(bt, bp, _)| {
                        t_hit < bt || (t_hit == bt && prim_idx < bp)
                    }) {
                        t_best = t_hit;
                        best = Some((t_hit, prim_idx, normal));
                    }
                }
            }

            // Push inner children far-to-near so top-of-stack is nearest (sort only when > 1 hit).
            let mut inner = hit_mask & node.imask;
            let count = inner.count_ones();
            if count == 1 {
                let slot = inner.trailing_zeros() as usize;
                let te = t_enter[slot];
                if te <= t_best && sp < stack.len() {
                    let child_idx =
                        node.child_base_idx as usize + usize::from(node.meta[slot] & 0x1F);
                    stack[sp] = (child_idx, te);
                    sp += 1;
                }
            } else if count > 1 {
                let mut tmp = [(0usize, 0.0_f32); 8];
                let mut n = 0usize;
                while inner != 0 {
                    let slot = inner.trailing_zeros() as usize;
                    inner &= inner - 1;
                    let te = t_enter[slot];
                    if te <= t_best {
                        let child_idx =
                            node.child_base_idx as usize + usize::from(node.meta[slot] & 0x1F);
                        tmp[n] = (child_idx, te);
                        n += 1;
                    }
                }
                for i in 1..n {
                    let key = tmp[i];
                    let mut j = i;
                    while j > 0 && tmp[j - 1].1 < key.1 {
                        tmp[j] = tmp[j - 1];
                        j -= 1;
                    }
                    tmp[j] = key;
                }
                for &item in &tmp[..n] {
                    if sp < stack.len() {
                        stack[sp] = item;
                        sp += 1;
                    }
                }
            }
        }

        best
    }

    /// Return `true` if any proxy in the `Cwbvh8` tree intersects `(origin + t * dir)`
    /// within `[0, max_dist]`, exiting immediately on the first hit.
    #[must_use]
    pub fn is_occluded(&self, origin: Vec3, dir: Vec3, max_dist: f32) -> bool {
        if self.nodes.is_empty() || max_dist.is_nan() || max_dist <= 0.0 || !origin.is_finite() || !dir.is_finite() {
            return false;
        }
        let inv_dir = Vec3::new(1.0 / dir.x, 1.0 / dir.y, 1.0 / dir.z);
        let use_factored = inv_dir.is_finite() && inv_dir.abs().max_element() <= 1e4;
        let t_max = max_dist.min(f32::MAX);
        let neg_x = inv_dir.x.is_sign_negative();
        let neg_y = inv_dir.y.is_sign_negative();
        let neg_z = inv_dir.z.is_sign_negative();

        if !ray_aabb_intersects(
            origin,
            inv_dir,
            neg_x,
            neg_y,
            neg_z,
            self.root_min,
            self.root_max,
            t_max,
        ) {
            return false;
        }

        let nodes = &self.nodes;
        let proxies = &self.proxies;
        let mut stack = [0usize; 64];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let node = &nodes[stack[sp]];
            let mut t_enter = [0.0_f32; 8];
            let hit_mask = cwbvh8_node_slab_mask(
                node,
                origin,
                inv_dir,
                use_factored,
                neg_x,
                neg_y,
                neg_z,
                t_max,
                &mut t_enter,
            );
            if hit_mask == 0 {
                continue;
            }

            let mut leaves = hit_mask & !node.imask;
            while leaves != 0 {
                let slot = leaves.trailing_zeros() as usize;
                leaves &= leaves - 1;
                let m = node.meta[slot];
                let tri_count = usize::from(m >> 5);
                let tri_off = usize::from(m & 0x1F);
                let start = node.prim_base_idx as usize + tri_off;
                let end = (start + tri_count).min(proxies.len());
                for proxy in &proxies[start..end] {
                    if ray_aabb_intersects(
                        origin, inv_dir, neg_x, neg_y, neg_z, proxy.min, proxy.max, t_max,
                    ) {
                        return true;
                    }
                }
            }

            let mut inner = hit_mask & node.imask;
            while inner != 0 {
                let slot = inner.trailing_zeros() as usize;
                inner &= inner - 1;
                let child_idx = node.child_base_idx as usize + usize::from(node.meta[slot] & 0x1F);
                if sp < stack.len() {
                    stack[sp] = child_idx;
                    sp += 1;
                }
            }
        }

        false
    }
}

fn alloc_cwbvh_node(nodes: &mut Vec<CanopyCwbvh8Node>) -> usize {
    let idx = nodes.len();
    nodes.push(CanopyCwbvh8Node::default());
    idx
}

fn build_bvh2_recursive(
    prims: &mut [AcousticCanopyProxy],
    first: usize,
    count: usize,
    out: &mut Vec<Bvh2Node>,
) -> usize {
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    let mut cmin = Vec3::splat(f32::INFINITY);
    let mut cmax = Vec3::splat(f32::NEG_INFINITY);
    for p in &prims[first..first + count] {
        bmin = bmin.min(p.min);
        bmax = bmax.max(p.max);
        let c = p.center();
        cmin = cmin.min(c);
        cmax = cmax.max(c);
    }

    let node_idx = out.len();
    out.push(Bvh2Node {
        min: bmin,
        max: bmax,
        children: None,
        first_prim: first,
        prim_count: count,
    });

    if count <= 4 {
        return node_idx;
    }

    let extent = cmax - cmin;
    let axis = if extent.x >= extent.y && extent.x >= extent.z {
        0
    } else if extent.y >= extent.z {
        1
    } else {
        2
    };
    let mid_val = 0.5 * (cmin[axis] + cmax[axis]);
    let slice = &mut prims[first..first + count];
    let mut i = 0usize;
    let mut j = slice.len();
    while i < j {
        if slice[i].center()[axis] < mid_val {
            i += 1;
        } else {
            j -= 1;
            slice.swap(i, j);
        }
    }
    let split = if i == 0 || i == count { count / 2 } else { i };
    let left = build_bvh2_recursive(prims, first, split, out);
    let right = build_bvh2_recursive(prims, first + split, count - split, out);
    out[node_idx].children = Some((left, right));
    node_idx
}

fn collapse_bvh2_to_cwbvh8(
    bvh2: &[Bvh2Node],
    ordered: &[AcousticCanopyProxy],
    bvh2_idx: usize,
    cwbvh_idx: usize,
    nodes: &mut Vec<CanopyCwbvh8Node>,
    reordered_prims: &mut Vec<AcousticCanopyProxy>,
) {
    let parent_min = bvh2[bvh2_idx].min;
    let parent_max = bvh2[bvh2_idx].max;
    let extent = (parent_max - parent_min).max(Vec3::splat(1e-4));

    let mut exps = [0u8; 3];
    let mut steps = Vec3::ZERO;
    for a in 0..3 {
        let needed = extent[a] / 255.0;
        let bits = needed.to_bits();
        let exp = (((bits >> 23) & 0xFF) as i32 + 1).clamp(1, 254) as u8;
        exps[a] = exp;
        steps[a] = f32::from_bits(u32::from(exp) << 23);
    }

    // Collect up to 8 children by greedily expanding the largest inner Bvh2 child.
    let mut slots: Vec<usize> = match bvh2[bvh2_idx].children {
        Some((l, r)) => vec![l, r],
        None => vec![bvh2_idx],
    };

    while slots.len() < 8 {
        let mut expand_pos: Option<usize> = None;
        let mut best_area = -1.0_f32;
        for (pos, &idx) in slots.iter().enumerate() {
            if bvh2[idx].children.is_some() {
                let d = (bvh2[idx].max - bvh2[idx].min).max(Vec3::ZERO);
                let area = d.x * d.y + d.y * d.z + d.z * d.x;
                if area > best_area {
                    best_area = area;
                    expand_pos = Some(pos);
                }
            }
        }
        let Some(pos) = expand_pos else {
            break;
        };
        let (l, r) = bvh2[slots[pos]].children.expect("inner");
        slots[pos] = l;
        slots.push(r);
    }

    let mut inner_slots = Vec::new();
    let mut leaf_slots = Vec::new();
    for &idx in &slots {
        if bvh2[idx].children.is_some() {
            inner_slots.push(idx);
        } else {
            leaf_slots.push(idx);
        }
    }

    let child_base_idx = nodes.len() as u32;
    let mut child_node_indices = Vec::with_capacity(inner_slots.len());
    for _ in 0..inner_slots.len() {
        child_node_indices.push(alloc_cwbvh_node(nodes));
    }

    let prim_base_idx = reordered_prims.len() as u32;
    let mut node = CanopyCwbvh8Node {
        p: parent_min.to_array(),
        e: exps,
        imask: 0,
        child_base_idx,
        prim_base_idx,
        ..CanopyCwbvh8Node::default()
    };

    let mut slot_idx = 0usize;
    for (i, &b_idx) in inner_slots.iter().enumerate() {
        let cb = &bvh2[b_idx];
        quantize_child_bounds(&mut node, slot_idx, parent_min, steps, cb.min, cb.max);
        node.imask |= 1u8 << slot_idx;
        node.meta[slot_idx] = 0x20 | (i as u8);
        slot_idx += 1;
    }

    for &b_idx in &leaf_slots {
        let cb = &bvh2[b_idx];
        let mut prim_start_in_slot = reordered_prims.len() - prim_base_idx as usize;
        // Pack up to 7 primitives per leaf slot (meta stores 3-bit count in top bits).
        let count = cb.prim_count;
        if prim_start_in_slot < 32 && count <= 7 {
            quantize_child_bounds(&mut node, slot_idx, parent_min, steps, cb.min, cb.max);
            for k in 0..count {
                reordered_prims.push(ordered[cb.first_prim + k]);
            }
            node.meta[slot_idx] = ((count as u8) << 5) | (prim_start_in_slot as u8);
            slot_idx += 1;
        } else {
            // Fallback: allocate extra inner child if leaf exceeds 7 primitives.
            let extra_child = alloc_cwbvh_node(nodes);
            quantize_child_bounds(&mut node, slot_idx, parent_min, steps, cb.min, cb.max);
            node.imask |= 1u8 << slot_idx;
            node.meta[slot_idx] = 0x20 | ((extra_child as u32 - child_base_idx) as u8).min(31);
            let _ = &mut prim_start_in_slot;
            collapse_bvh2_to_cwbvh8(bvh2, ordered, b_idx, extra_child, nodes, reordered_prims);
            slot_idx += 1;
        }
    }

    nodes[cwbvh_idx] = node;

    for (i, &b_idx) in inner_slots.iter().enumerate() {
        collapse_bvh2_to_cwbvh8(
            bvh2,
            ordered,
            b_idx,
            child_node_indices[i],
            nodes,
            reordered_prims,
        );
    }
}

fn quantize_child_bounds(
    node: &mut CanopyCwbvh8Node,
    slot: usize,
    parent_min: Vec3,
    steps: Vec3,
    cmin: Vec3,
    cmax: Vec3,
) {
    let qlo = ((cmin - parent_min) / steps)
        .floor()
        .clamp(Vec3::ZERO, Vec3::splat(255.0));
    let qhi = ((cmax - parent_min) / steps)
        .ceil()
        .clamp(Vec3::ZERO, Vec3::splat(255.0));
    node.qlo_x[slot] = qlo.x as u8;
    node.qlo_y[slot] = qlo.y as u8;
    node.qlo_z[slot] = qlo.z as u8;
    node.qhi_x[slot] = qhi.x as u8;
    node.qhi_y[slot] = qhi.y as u8;
    node.qhi_z[slot] = qhi.z as u8;
}

/// Evaluate all 8 child slabs of a `CanopyCwbvh8Node` in an 8-wide auto-vectorized pass,
/// factoring `origin_scaled = (p - origin) * inv_dir` and `step_scaled = exp2(e) * inv_dir`
/// once per node and pre-selecting ray-octant `(lo, hi)` arrays so each child slab reduces
/// to 6 FMAs with zero `min(t0, t1)`/`max(t0, t1)` swaps.
#[inline]
#[allow(clippy::too_many_arguments)]
fn cwbvh8_node_slab_mask(
    node: &CanopyCwbvh8Node,
    origin: Vec3,
    inv_dir: Vec3,
    use_factored: bool,
    neg_x: bool,
    neg_y: bool,
    neg_z: bool,
    t_max: f32,
    out_t_enter: &mut [f32; 8],
) -> u8 {
    let (lo_x, hi_x) = if neg_x {
        (&node.qhi_x, &node.qlo_x)
    } else {
        (&node.qlo_x, &node.qhi_x)
    };
    let (lo_y, hi_y) = if neg_y {
        (&node.qhi_y, &node.qlo_y)
    } else {
        (&node.qlo_y, &node.qhi_y)
    };
    let (lo_z, hi_z) = if neg_z {
        (&node.qhi_z, &node.qlo_z)
    } else {
        (&node.qlo_z, &node.qhi_z)
    };

    let ex = f32::from_bits(u32::from(node.e[0]) << 23);
    let ey = f32::from_bits(u32::from(node.e[1]) << 23);
    let ez = f32::from_bits(u32::from(node.e[2]) << 23);

    let mut t_exit = [0.0_f32; 8];
    let sx = ex * inv_dir.x;
    let sy = ey * inv_dir.y;
    let sz = ez * inv_dir.z;
    let ox = (node.p[0] - origin.x) * inv_dir.x;
    let oy = (node.p[1] - origin.y) * inv_dir.y;
    let oz = (node.p[2] - origin.z) * inv_dir.z;
    let factored_ok = use_factored
        && sx.is_finite()
        && sy.is_finite()
        && sz.is_finite()
        && ox.is_finite()
        && oy.is_finite()
        && oz.is_finite();

    if factored_ok {
        // Conservative per-node rounding bound covering factored FMA cancellation so internal
        // CWBVH8 slabs never falsely miss or overestimate `t_enter` in `trace_ray_closest`.
        let err = (ox.abs() + 255.0 * sx.abs())
            .max(oy.abs() + 255.0 * sy.abs())
            .max(oz.abs() + 255.0 * sz.abs())
            * (4.0 * f32::EPSILON);

        for i in 0..8 {
            let tmin_x = f32::from(lo_x[i]).mul_add(sx, ox);
            let tmax_x = f32::from(hi_x[i]).mul_add(sx, ox);
            let tmin_y = f32::from(lo_y[i]).mul_add(sy, oy);
            let tmax_y = f32::from(hi_y[i]).mul_add(sy, oy);
            let tmin_z = f32::from(lo_z[i]).mul_add(sz, oz);
            let tmax_z = f32::from(hi_z[i]).mul_add(sz, oz);
            let te = 0.0_f32.max(tmin_x).max(tmin_y).max(tmin_z);
            let tx = t_max.min(tmax_x).min(tmax_y).min(tmax_z);
            out_t_enter[i] = 0.0_f32.max(te - err);
            t_exit[i] = tx + err;
        }
    } else {
        // Exact dequantized path for axis-aligned (`inv_dir = ±Inf`) and near-axis-aligned
        // (`|inv_dir| > 1e4`) rays: avoids cancellation and `(+Inf) + (-Inf) = NaN`.
        let p = node.p;
        for i in 0..8 {
            let tmin_x = (p[0] + f32::from(lo_x[i]) * ex - origin.x) * inv_dir.x;
            let tmax_x = (p[0] + f32::from(hi_x[i]) * ex - origin.x) * inv_dir.x;
            let tmin_y = (p[1] + f32::from(lo_y[i]) * ey - origin.y) * inv_dir.y;
            let tmax_y = (p[1] + f32::from(hi_y[i]) * ey - origin.y) * inv_dir.y;
            let tmin_z = (p[2] + f32::from(lo_z[i]) * ez - origin.z) * inv_dir.z;
            let tmax_z = (p[2] + f32::from(hi_z[i]) * ez - origin.z) * inv_dir.z;
            out_t_enter[i] = 0.0_f32.max(tmin_x).max(tmin_y).max(tmin_z);
            t_exit[i] = t_max.min(tmax_x).min(tmax_y).min(tmax_z);
        }
    }

    let mut hit_mask = 0u8;
    for i in 0..8 {
        hit_mask |= u8::from(out_t_enter[i] <= t_exit[i] && node.meta[i] != 0) << i;
    }
    hit_mask
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn ray_aabb_intersects(
    origin: Vec3,
    inv_dir: Vec3,
    neg_x: bool,
    neg_y: bool,
    neg_z: bool,
    bmin: Vec3,
    bmax: Vec3,
    t_max: f32,
) -> bool {
    let t0 = (bmin - origin) * inv_dir;
    let t1 = (bmax - origin) * inv_dir;
    let (tmin_x, tmax_x) = if neg_x { (t1.x, t0.x) } else { (t0.x, t1.x) };
    let (tmin_y, tmax_y) = if neg_y { (t1.y, t0.y) } else { (t0.y, t1.y) };
    let (tmin_z, tmax_z) = if neg_z { (t1.z, t0.z) } else { (t0.z, t1.z) };
    let t_enter = 0.0_f32.max(tmin_x).max(tmin_y).max(tmin_z);
    let t_exit = t_max.min(tmax_x).min(tmax_y).min(tmax_z);
    t_enter <= t_exit
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn ray_aabb_hit_octant(
    origin: Vec3,
    inv_dir: Vec3,
    neg_x: bool,
    neg_y: bool,
    neg_z: bool,
    bmin: Vec3,
    bmax: Vec3,
    t_max: f32,
) -> Option<(f32, Vec3)> {
    let t0 = (bmin - origin) * inv_dir;
    let t1 = (bmax - origin) * inv_dir;
    let (tmin_x, tmax_x) = if neg_x { (t1.x, t0.x) } else { (t0.x, t1.x) };
    let (tmin_y, tmax_y) = if neg_y { (t1.y, t0.y) } else { (t0.y, t1.y) };
    let (tmin_z, tmax_z) = if neg_z { (t1.z, t0.z) } else { (t0.z, t1.z) };
    let t_enter = 0.0_f32.max(tmin_x).max(tmin_y).max(tmin_z);
    let t_exit = t_max.min(tmax_x).min(tmax_y).min(tmax_z);
    if t_enter > t_exit {
        return None;
    }
    // Demote NaN grazing lanes (0.0 * ±Inf) to -Inf so the true entry axis wins normal selection.
    let tx = f32::NEG_INFINITY.max(tmin_x);
    let ty = f32::NEG_INFINITY.max(tmin_y);
    let tz = f32::NEG_INFINITY.max(tmin_z);
    let normal = if tx >= ty && tx >= tz {
        Vec3::new(if neg_x { 1.0 } else { -1.0 }, 0.0, 0.0)
    } else if ty >= tz {
        Vec3::new(0.0, if neg_y { 1.0 } else { -1.0 }, 0.0)
    } else {
        Vec3::new(0.0, 0.0, if neg_z { 1.0 } else { -1.0 })
    };
    Some((t_enter, normal))
}

#[cfg(test)]
fn ray_aabb_hit_scalar_ref(
    origin: Vec3,
    inv_dir: Vec3,
    bmin: Vec3,
    bmax: Vec3,
    max_dist: f32,
) -> Option<(f32, Vec3)> {
    let t0 = (bmin - origin) * inv_dir;
    let t1 = (bmax - origin) * inv_dir;
    let tmin_v = t0.min(t1);
    let tmax_v = t0.max(t1);
    let t_enter = tmin_v.x.max(tmin_v.y).max(tmin_v.z);
    let t_exit = tmax_v.x.min(tmax_v.y).min(tmax_v.z);
    if t_exit < 0.0 || t_enter > t_exit || t_enter > max_dist {
        return None;
    }
    let t = t_enter.max(0.0);
    let normal = if tmin_v.x >= tmin_v.y && tmin_v.x >= tmin_v.z {
        Vec3::new(-inv_dir.x.signum(), 0.0, 0.0)
    } else if tmin_v.y >= tmin_v.z {
        Vec3::new(0.0, -inv_dir.y.signum(), 0.0)
    } else {
        Vec3::new(0.0, 0.0, -inv_dir.z.signum())
    };
    Some((t, normal))
}

// ============================================================================
// 2. 64-128 Ray Acoustic Canopy Tracer (Porosity + Wet-Cliff Reflections)
// ============================================================================

/// Traced 3-band canopy acoustic measurement returned by [`trace_canopy_rays`]
/// and [`trace_canopy_rays_causal`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CanopyAcousticFieldReport {
    pub rays_traced: usize,
    /// Transmission `[0, 1]` through foliage/bark in low (`~250 Hz`), mid (`~1.5 kHz`), high (`~6 kHz`) bands.
    pub band_transmission: [f32; 3],
    /// Open-sky fraction `[0, 1]` (`1` = clear meadow, `0` = enclosed canopy/cliff).
    pub open_sky_ratio: f32,
    /// Wet-cliff early reflection energy `[0, 1]`.
    pub wet_cliff_reflection_gain: f32,
    /// Mean round-trip early reflection delay (ms) off nearby wet cliffs.
    pub wet_cliff_delay_ms: f32,
    /// Stereo pan bias `[-1.0, +1.0]` toward dominant wet-cliff reflection surface.
    pub wet_cliff_pan: f32,
    /// Canopy wetness factor averaged across hit leaves/cliffs (`[0, 1]`).
    pub mean_wetness: f32,
    /// Mean sampled air/canopy temperature in °C.
    pub mean_temperature_c: f32,
    /// Mean fire carbonization fraction `[0, 1]` across sampled canopy/trunk proxies.
    pub mean_carbonization: f32,
    /// Air/fog high-frequency transmission factor `[0.05, 1.0]` (`1.0` = dry clear air).
    pub air_hf_attenuation: f32,
    /// Mean acoustic free path in meters across traced rays.
    pub mean_free_path_m: f32,
    /// Estimated canopy/canyon reverberation time (`RT60`, seconds).
    pub estimated_rt60_secs: f32,
}

impl Default for CanopyAcousticFieldReport {
    fn default() -> Self {
        Self {
            rays_traced: 96,
            band_transmission: [0.95, 0.90, 0.85],
            open_sky_ratio: 1.0,
            wet_cliff_reflection_gain: 0.0,
            wet_cliff_delay_ms: 22.0,
            wet_cliff_pan: 0.0,
            mean_wetness: 0.0,
            mean_temperature_c: 18.0,
            mean_carbonization: 0.0,
            air_hf_attenuation: 1.0,
            mean_free_path_m: 32.0,
            estimated_rt60_secs: 0.12,
        }
    }
}

#[inline]
fn speed_of_sound_mps(temp_c: f32) -> f32 {
    (331.3 + 0.606 * temp_c.clamp(-40.0, 80.0)).clamp(300.0, 390.0)
}

#[inline]
fn sample_causal_cell_at_proxy(
    field: &WorldField,
    hit_pos: Vec3,
    dir: Vec3,
    proxy: AcousticCanopyProxy,
) -> Option<WorldFieldCell32> {
    let inset_pos = hit_pos + dir * (0.25 * field.cell_size_m);
    field
        .get_cell(field.world_to_cell(inset_pos))
        .or_else(|| field.get_cell(field.world_to_cell(hit_pos)))
        .or_else(|| field.get_cell(field.world_to_cell(proxy.center())))
        .copied()
}

/// Trace `ray_count` (clamped to `64..=128`) acoustic rays from `listener_pos` through
/// `bvh` (`CanopyCwbvh8`), evaluating frequency-dependent leaf-porosity absorption and
/// wet-cliff early reflections.
#[must_use]
pub fn trace_canopy_rays(
    bvh: &CanopyCwbvh8,
    listener_pos: Vec3,
    listener_right: Vec3,
    ray_count: usize,
    max_range_m: f32,
) -> CanopyAcousticFieldReport {
    trace_canopy_rays_impl(
        bvh,
        None,
        listener_pos,
        listener_right,
        ray_count,
        max_range_m,
    )
}

/// Trace `ray_count` (clamped to `64..=128`) acoustic rays from `listener_pos` through
/// `bvh` (`CanopyCwbvh8`) coupled to live [`WorldField`] cells (`moisture`, `temperature`,
/// `carbonization`), updating HF leaf absorption, fire-cleared canopy porosity,
/// wet-cliff reflectivity, air/fog attenuation, and canopy `RT60` in real time.
#[must_use]
pub fn trace_canopy_rays_causal(
    bvh: &CanopyCwbvh8,
    field: &WorldField,
    listener_pos: Vec3,
    listener_right: Vec3,
    ray_count: usize,
    max_range_m: f32,
) -> CanopyAcousticFieldReport {
    trace_canopy_rays_impl(
        bvh,
        Some(field),
        listener_pos,
        listener_right,
        ray_count,
        max_range_m,
    )
}

fn trace_canopy_rays_impl(
    bvh: &CanopyCwbvh8,
    field: Option<&WorldField>,
    listener_pos: Vec3,
    listener_right: Vec3,
    ray_count: usize,
    max_range_m: f32,
) -> CanopyAcousticFieldReport {
    let n_rays = ray_count.clamp(MIN_CANOPY_RAYS_PER_FRAME, MAX_CANOPY_RAYS_PER_FRAME);
    let range = max_range_m.max(4.0);
    let right = listener_right.normalize_or(Vec3::X);

    let listener_cell = field.and_then(|f| f.get_cell(f.world_to_cell(listener_pos)).copied());
    let air_base_temp = listener_cell.map_or(18.0, |c| c.temperature_c());
    let air_base_moist = listener_cell.map_or(0.25, |c| c.moisture());

    if bvh.nodes.is_empty() {
        let fog_factor = (air_base_moist
            * (1.0 + ((-air_base_temp + 15.0) / 35.0).clamp(0.0, 0.8)))
        .clamp(0.0, 1.5);
        let air_hf = if field.is_some() {
            (-0.012 * fog_factor * range.min(25.0))
                .exp()
                .clamp(0.25, 1.0)
        } else {
            1.0
        };
        return CanopyAcousticFieldReport {
            rays_traced: n_rays,
            mean_temperature_c: air_base_temp,
            air_hf_attenuation: air_hf,
            mean_free_path_m: range,
            ..CanopyAcousticFieldReport::default()
        };
    }

    const GOLDEN_ANGLE: f32 = 2.399_963_2;
    let mut hits = Vec::with_capacity(16);

    let mut sum_trans = [0.0_f32; 3];
    let mut sky_accum = 0.0_f32;
    let mut cliff_gain_sum = 0.0_f32;
    let mut cliff_delay_sum = 0.0_f32;
    let mut cliff_pan_sum = 0.0_f32;
    let mut cliff_hit_count = 0usize;
    let mut wetness_sum = 0.0_f32;
    let mut wetness_samples = 0usize;
    let mut temp_sum = 0.0_f32;
    let mut temp_samples = 0usize;
    let mut char_sum = 0.0_f32;
    let mut char_samples = 0usize;
    let mut air_hf_sum = 0.0_f32;
    let mut mfp_sum = 0.0_f32;
    let mut surface_abs_sum = 0.0_f32;
    let mut surface_abs_samples = 0usize;

    for i in 0..n_rays {
        // Upper + horizontal Fibonacci hemisphere biased toward canopy/cliff elevations.
        let t = (i as f32 + 0.5) / (n_rays as f32);
        let y = (1.0 - 1.15 * t).clamp(-0.25, 0.99);
        let r_xz = (1.0 - y * y).max(0.0).sqrt();
        let theta = (i as f32) * GOLDEN_ANGLE;
        let dir = Vec3::new(r_xz * theta.cos(), y, r_xz * theta.sin()).normalize();

        bvh.trace_ray_hits(listener_pos, dir, range, &mut hits);
        if hits.is_empty() {
            sky_accum += 1.0;
            let fog_factor = (air_base_moist
                * (1.0 + ((-air_base_temp + 15.0) / 35.0).clamp(0.0, 0.8)))
            .clamp(0.0, 1.5);
            let air_hf = if field.is_some() {
                (-0.015 * fog_factor * range.min(25.0))
                    .exp()
                    .clamp(0.20, 1.0)
            } else {
                1.0
            };
            sum_trans[0] += 1.0;
            sum_trans[1] += 1.0;
            sum_trans[2] += air_hf;
            air_hf_sum += air_hf;
            mfp_sum += range;
            continue;
        }

        let mut ray_trans = [1.0_f32; 3];
        let mut blocked_solid = false;
        let mut ray_free_path = range;
        let mut ray_air_hf = 1.0_f32;

        for &(dist, prim_idx, _normal) in &hits {
            let proxy = bvh.proxies[prim_idx];
            let hit_pos = listener_pos + dir * dist;
            let causal_cell =
                field.and_then(|wf| sample_causal_cell_at_proxy(wf, hit_pos, dir, proxy));

            if let Some(cell) = causal_cell {
                let c_temp = cell.temperature_c();
                let c_moist = cell.moisture().clamp(0.0, 1.0);
                let c_char = cell.carbonization().clamp(0.0, 1.0);
                temp_sum += c_temp;
                temp_samples += 1;
                char_sum += c_char;
                char_samples += 1;

                let local_moist = 0.35 * air_base_moist + 0.65 * c_moist;
                let local_temp = 0.35 * air_base_temp + 0.65 * c_temp;
                let fog = (local_moist * (1.0 + ((-local_temp + 15.0) / 35.0).clamp(0.0, 0.8)))
                    .clamp(0.0, 1.5);
                let smoke_atten = 1.0 + 0.25 * c_char * ((c_temp - 80.0).max(0.0) / 300.0).min(1.0);
                let seg_hf = (-0.022 * fog * smoke_atten * dist.min(range))
                    .exp()
                    .clamp(0.15, 1.0);
                ray_air_hf = ray_air_hf.min(seg_hf);
            } else if field.is_some() {
                let fog = (air_base_moist
                    * (1.0 + ((-air_base_temp + 15.0) / 35.0).clamp(0.0, 0.8)))
                .clamp(0.0, 1.5);
                let seg_hf = (-0.015 * fog * dist.min(range)).exp().clamp(0.20, 1.0);
                ray_air_hf = ray_air_hf.min(seg_hf);
            }

            match proxy.kind {
                AcousticCanopyProxyKind::LeafCanopy { porosity, wetness } => {
                    let (eff_porosity, eff_wetness, char_clear) = if let Some(cell) = causal_cell {
                        let m = cell.moisture().clamp(0.0, 1.0);
                        let ch = cell.carbonization().clamp(0.0, 1.0);
                        // Fire-cleared foliage opens canopy gaps; rain-soaked leaves clump & load water.
                        let p = ((porosity + (1.0 - porosity) * 0.88 * ch)
                            * (1.0 - 0.28 * m * (1.0 - ch)))
                            .clamp(0.05, 1.0);
                        (p, m, ch)
                    } else {
                        (porosity.clamp(0.05, 1.0), wetness.clamp(0.0, 1.0), 0.0)
                    };

                    // Frequency-dependent leaf porosity absorption:
                    // Low frequencies diffract freely around leaves; high frequencies scatter/absorb.
                    let density = 1.0 - eff_porosity;
                    let wet_boost = 1.0 + 0.65 * eff_wetness;
                    ray_trans[0] *= (1.0 - 0.14 * density * wet_boost).clamp(0.12, 0.99);
                    ray_trans[1] *= (1.0 - 0.42 * density * wet_boost).clamp(0.06, 0.98);
                    ray_trans[2] *= (1.0 - 0.72 * density * wet_boost).clamp(0.02, 0.97);
                    wetness_sum += eff_wetness;
                    wetness_samples += 1;

                    let leaf_abs =
                        (density * (0.38 + 0.46 * eff_wetness) * (1.0 - 0.65 * char_clear))
                            .clamp(0.04, 0.94);
                    surface_abs_sum += leaf_abs;
                    surface_abs_samples += 1;
                }
                AcousticCanopyProxyKind::BarkProxy { .. } => {
                    let (char_clear, eff_wetness) = if let Some(cell) = causal_cell {
                        (
                            cell.carbonization().clamp(0.0, 1.0),
                            cell.moisture().clamp(0.0, 1.0),
                        )
                    } else {
                        (0.0, 0.15)
                    };
                    // Charred trunks become slightly more acoustically porous/fractured than solid greenwood.
                    ray_trans[0] *= (0.45 + 0.15 * char_clear).clamp(0.25, 0.85);
                    ray_trans[1] *= (0.18 + 0.12 * char_clear).clamp(0.10, 0.65);
                    ray_trans[2] *= (0.06 + 0.08 * char_clear).clamp(0.03, 0.40);
                    surface_abs_sum +=
                        (0.78 - 0.12 * char_clear + 0.08 * eff_wetness).clamp(0.3, 0.95);
                    surface_abs_samples += 1;
                    ray_free_path = ray_free_path.min(dist);
                    blocked_solid = true;
                    break;
                }
                AcousticCanopyProxyKind::WetCliff {
                    wetness,
                    reflectivity,
                } => {
                    let (eff_wetness, eff_reflectivity, local_temp) =
                        if let Some(cell) = causal_cell {
                            let m = cell.moisture().clamp(0.0, 1.0);
                            let ch = cell.carbonization().clamp(0.0, 1.0);
                            let w = (0.15 * wetness + 0.85 * m).clamp(0.0, 1.0);
                            let refl = (reflectivity * (0.76 + 0.26 * w) * (1.0 - 0.14 * ch))
                                .clamp(0.05, 0.98);
                            (w, refl, cell.temperature_c())
                        } else {
                            (
                                wetness.clamp(0.0, 1.0),
                                reflectivity.clamp(0.05, 0.98),
                                air_base_temp,
                            )
                        };

                    // Wet rock cliff blocks direct path but generates crisp specular reflection!
                    let dist_atten = 1.0 / (1.0 + 0.06 * dist);
                    let wet_sheen = 1.0 + 0.25 * eff_wetness;
                    let refl_energy =
                        (eff_reflectivity * dist_atten * wet_sheen * (0.5 + 0.5 * ray_air_hf))
                            .clamp(0.0, 1.0);
                    let c_sound = if field.is_some() {
                        speed_of_sound_mps(local_temp)
                    } else {
                        SPEED_OF_SOUND_MPS
                    };
                    let round_trip_ms = ((2.0 * dist) / c_sound) * 1000.0;
                    cliff_gain_sum += refl_energy;
                    cliff_delay_sum += round_trip_ms * refl_energy;
                    cliff_pan_sum += dir.dot(right) * refl_energy;
                    cliff_hit_count += 1;

                    wetness_sum += eff_wetness;
                    wetness_samples += 1;
                    surface_abs_sum += (1.0 - eff_reflectivity).clamp(0.02, 0.95);
                    surface_abs_samples += 1;
                    ray_free_path = ray_free_path.min(dist);
                    ray_trans = [0.22, 0.08, 0.02];
                    blocked_solid = true;
                    break;
                }
            }
        }

        if !blocked_solid {
            ray_free_path = ray_free_path.min(range * (0.35 + 0.65 * ray_trans[1]));
            sky_accum += ray_trans[1].clamp(0.0, 1.0);
        }
        sum_trans[0] += ray_trans[0];
        sum_trans[1] += ray_trans[1];
        sum_trans[2] += (ray_trans[2] * ray_air_hf).clamp(0.005, 1.0);
        air_hf_sum += ray_air_hf;
        mfp_sum += ray_free_path;
    }

    let inv_n = 1.0 / (n_rays as f32);
    let wet_cliff_reflection_gain = (cliff_gain_sum * inv_n * 3.5).clamp(0.0, 0.95);
    let wet_cliff_delay_ms = if cliff_gain_sum > 1e-5 && cliff_hit_count > 0 {
        (cliff_delay_sum / cliff_gain_sum).clamp(4.0, 320.0)
    } else {
        22.0
    };
    let wet_cliff_pan = if cliff_gain_sum > 1e-5 {
        (cliff_pan_sum / cliff_gain_sum).clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let open_sky_ratio = (sky_accum * inv_n).clamp(0.0, 1.0);
    let air_hf_attenuation = (air_hf_sum * inv_n).clamp(0.05, 1.0);
    let mean_free_path_m = (mfp_sum * inv_n).clamp(1.0, range);
    let mean_surface_abs = if surface_abs_samples > 0 {
        (surface_abs_sum / (surface_abs_samples as f32)).clamp(0.04, 0.96)
    } else {
        0.50
    };
    let enclosure = (1.0 - open_sky_ratio).clamp(0.05, 1.0);
    let air_fog_atten = 1.0 - air_hf_attenuation;
    let eff_abs = (mean_surface_abs * enclosure + open_sky_ratio * 0.78 + air_fog_atten * 0.35)
        .clamp(0.08, 0.985);
    let eyring_denom = (-(1.0 - eff_abs).ln()).max(0.05);
    let eyring_rt60 = (0.040_25 * mean_free_path_m) / eyring_denom;
    let cliff_tail_boost = 1.0 + 0.35 * wet_cliff_reflection_gain * (1.0 - 0.5 * air_fog_atten);
    let estimated_rt60_secs = (eyring_rt60 * cliff_tail_boost).clamp(0.05, 4.5);

    CanopyAcousticFieldReport {
        rays_traced: n_rays,
        band_transmission: [
            (sum_trans[0] * inv_n).clamp(0.02, 1.0),
            (sum_trans[1] * inv_n).clamp(0.02, 1.0),
            (sum_trans[2] * inv_n).clamp(0.01, 1.0),
        ],
        open_sky_ratio,
        wet_cliff_reflection_gain,
        wet_cliff_delay_ms,
        wet_cliff_pan,
        mean_wetness: if wetness_samples > 0 {
            (wetness_sum / (wetness_samples as f32)).clamp(0.0, 1.0)
        } else {
            0.0
        },
        mean_temperature_c: if temp_samples > 0 {
            temp_sum / (temp_samples as f32)
        } else {
            air_base_temp
        },
        mean_carbonization: if char_samples > 0 {
            (char_sum / (char_samples as f32)).clamp(0.0, 1.0)
        } else {
            0.0
        },
        air_hf_attenuation,
        mean_free_path_m,
        estimated_rt60_secs,
    }
}

// ============================================================================
// 3. Procedural Canopy Synthesizer (Leaf-Rustle + Pine Strouhal + Bough Creak)
// ============================================================================

/// LBM wind + vorticity + pipe-model bough state feeding [`KlankCanopySynth`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CanopyWindDrive {
    /// Local wind speed $|\mathbf{u}|$ (m/s).
    pub wind_speed_mps: f32,
    /// LBM vorticity squared $|\nabla \times \mathbf{u}|^2$ (1/s^2) driving turbulence & creaks.
    pub lbm_vorticity_sq: f32,
    /// Canopy foliage density / Leaf Area factor in `[0.0, 2.0]`.
    pub leaf_area_density: f32,
    /// Conifer needle density in `[0.0, 1.0]` scaling Karman vortex whistle level.
    pub pine_needle_density: f32,
    /// Characteristic pine-needle / twig diameter `d` (m) for Strouhal $f = \text{St} \cdot |\mathbf{u}| / d$.
    pub pine_needle_diameter_m: f32,
}

impl Default for CanopyWindDrive {
    fn default() -> Self {
        Self {
            wind_speed_mps: 6.5,
            lbm_vorticity_sq: 4.0,
            leaf_area_density: 1.0,
            pine_needle_density: 0.7,
            pine_needle_diameter_m: 0.0018,
        }
    }
}

/// Pipe-model bough-creak modal resonator ($\omega_n \propto r / L^2$).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BoughCreakResonator {
    pub radius_m: f32,
    pub length_m: f32,
    /// Modal creak frequency in Hz, strictly proportional to $r / L^2$.
    pub freq_hz: f32,
    pub q_factor: f32,
    y1: f32,
    y2: f32,
    stick_slip_phase: f32,
}

#[derive(Clone, Copy, Debug)]
struct CreakCoeff {
    gain: f32,
    a1: f32,
    a2: f32,
    slip_inc: f32,
}

impl BoughCreakResonator {
    /// Construct a bough creak resonator with frequency scaling strictly as $r / L^2$.
    ///
    /// Calibrated so a typical `r = 0.10 m, L = 2.0 m` bough sits near `~140 Hz` woody creak.
    #[must_use]
    pub fn from_pipe_model(radius_m: f32, length_m: f32, q_factor: f32) -> Self {
        let r = radius_m.max(0.015);
        let l = length_m.max(0.35);
        // omega_n ~ r / L^2 -> freq_hz = k * r / L^2
        let freq_hz = (5600.0 * (r / (l * l))).clamp(20.0, 2400.0);
        Self {
            radius_m: r,
            length_m: l,
            freq_hz,
            q_factor: q_factor.clamp(4.0, 80.0),
            y1: 0.0,
            y2: 0.0,
            stick_slip_phase: 0.0,
        }
    }

    #[inline]
    fn coeff(&self, sample_rate: f32, creak_drive: f32) -> CreakCoeff {
        let w0 = TAU * self.freq_hz / sample_rate;
        let r = (1.0 - w0 / (2.0 * self.q_factor)).clamp(0.85, 0.9995);
        let slip_rate_hz = (1.5 + 6.0 * creak_drive) / (1.0 + self.length_m * 0.3);
        CreakCoeff {
            gain: 1.0 - r,
            a1: 2.0 * r * w0.cos(),
            a2: -(r * r),
            slip_inc: slip_rate_hz / sample_rate,
        }
    }

    #[cfg(test)]
    #[inline]
    fn step_sample(&mut self, sample_rate: f32, excitation: f32) -> f32 {
        let c = self.coeff(sample_rate, 0.0);
        let y = c.gain * excitation + c.a1 * self.y1 + c.a2 * self.y2;
        self.y2 = self.y1;
        self.y1 = if y.is_finite() { y } else { 0.0 };
        self.y1
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct OnePoleFilter {
    state: f32,
}

impl OnePoleFilter {
    #[inline]
    fn alpha(cutoff_hz: f32, sample_rate: f32) -> f32 {
        let rc = 1.0 / (TAU * cutoff_hz.clamp(20.0, sample_rate * 0.45));
        let dt = 1.0 / sample_rate;
        (dt / (rc + dt)).clamp(0.0, 1.0)
    }

    #[cfg(test)]
    #[inline]
    fn lowpass(&mut self, x: f32, cutoff_hz: f32, sample_rate: f32) -> f32 {
        let alpha = Self::alpha(cutoff_hz, sample_rate);
        self.state += alpha * (x - self.state);
        self.state
    }
}

#[derive(Clone, Copy, Debug)]
struct BiquadCoeff {
    b0: f32,
    b2: f32,
    a1: f32,
    a2: f32,
}

impl BiquadCoeff {
    #[inline]
    fn bandpass(freq_hz: f32, q: f32, sample_rate: f32) -> Self {
        let f = freq_hz.clamp(40.0, sample_rate * 0.45);
        let w0 = TAU * f / sample_rate;
        let (sin_w, cos_w) = w0.sin_cos();
        let alpha = sin_w / (2.0 * q.max(0.5));
        let inv_a0 = 1.0 / (1.0 + alpha);
        Self {
            b0: alpha * inv_a0,
            b2: -alpha * inv_a0,
            a1: (-2.0 * cos_w) * inv_a0,
            a2: (1.0 - alpha) * inv_a0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct BiquadBandpass {
    x1: f32,
    x2: f32,
    y1: f32,
    y2: f32,
}

#[cfg(test)]
impl BiquadBandpass {
    #[inline]
    fn process(&mut self, x: f32, freq_hz: f32, q: f32, sample_rate: f32) -> f32 {
        let c = BiquadCoeff::bandpass(freq_hz, q, sample_rate);
        let y = c.b0 * x + c.b2 * self.x2 - c.a1 * self.y1 - c.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = if y.is_finite() { y } else { 0.0 };
        self.y1
    }
}
#[derive(Clone, Copy, Debug)]
struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    const fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
        }
    }

    #[inline]
    fn next_unit(&mut self) -> f32 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        ((x >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }

    #[inline]
    fn next_bipolar(&mut self) -> f32 {
        self.next_unit() * 2.0 - 1.0
    }
}

/// Zero-WAV, zero-allocation procedural forest canopy synthesizer driven by LBM vorticity
/// and [`CanopyAcousticFieldReport`] raytracing.
#[derive(Clone, Debug)]
pub struct KlankCanopySynth {
    sample_rate: f32,
    rng: XorShift64,
    // 3-band leaf rustle filters (L/R)
    lp_low_l: OnePoleFilter,
    lp_low_r: OnePoleFilter,
    lp_mid_l: OnePoleFilter,
    lp_mid_r: OnePoleFilter,
    bp_rustle_l: BiquadBandpass,
    bp_rustle_r: BiquadBandpass,
    // Pine needle Karman vortex resonators
    needle_bp: [BiquadBandpass; NEEDLE_WHISTLE_VOICES],
    needle_phase: [f32; NEEDLE_WHISTLE_VOICES],
    // Pipe-model bough creak resonators
    creak_resonators: [BoughCreakResonator; MAX_CREAK_RESONATORS],
    creak_count: usize,
    // Pre-allocated wet-cliff early reflection delay buffer
    cliff_delay_l: Vec<f32>,
    cliff_delay_r: Vec<f32>,
    cliff_write_idx: usize,
    // Air / fog high-frequency attenuation filters
    air_lp_l: OnePoleFilter,
    air_lp_r: OnePoleFilter,
    gust_lfo_phase: f32,
}

impl Default for KlankCanopySynth {
    fn default() -> Self {
        Self::new(KLANK_SAMPLE_RATE_HZ, 0xCA40_9E11_5EED_0001)
    }
}

impl KlankCanopySynth {
    /// Construct a pre-allocated zero-WAV procedural canopy synthesizer.
    #[must_use]
    pub fn new(sample_rate_hz: f32, seed: u64) -> Self {
        let sr = sample_rate_hz.clamp(8_000.0, 192_000.0);
        let default_boughs = [
            BoughCreakResonator::from_pipe_model(0.18, 3.2, 22.0),
            BoughCreakResonator::from_pipe_model(0.12, 2.4, 26.0),
            BoughCreakResonator::from_pipe_model(0.08, 1.8, 30.0),
            BoughCreakResonator::from_pipe_model(0.05, 1.4, 32.0),
            BoughCreakResonator::from_pipe_model(0.14, 2.8, 24.0),
            BoughCreakResonator::from_pipe_model(0.10, 2.1, 28.0),
            BoughCreakResonator::from_pipe_model(0.07, 1.6, 30.0),
            BoughCreakResonator::from_pipe_model(0.04, 1.2, 34.0),
        ];
        Self {
            sample_rate: sr,
            rng: XorShift64::new(seed),
            lp_low_l: OnePoleFilter::default(),
            lp_low_r: OnePoleFilter::default(),
            lp_mid_l: OnePoleFilter::default(),
            lp_mid_r: OnePoleFilter::default(),
            bp_rustle_l: BiquadBandpass::default(),
            bp_rustle_r: BiquadBandpass::default(),
            needle_bp: [BiquadBandpass::default(); NEEDLE_WHISTLE_VOICES],
            needle_phase: [0.0; NEEDLE_WHISTLE_VOICES],
            creak_resonators: default_boughs,
            creak_count: 4,
            cliff_delay_l: vec![0.0; CLIFF_DELAY_CAPACITY],
            cliff_delay_r: vec![0.0; CLIFF_DELAY_CAPACITY],
            cliff_write_idx: 0,
            air_lp_l: OnePoleFilter::default(),
            air_lp_r: OnePoleFilter::default(),
            gust_lfo_phase: 0.0,
        }
    }

    /// Configure pipe-model bough creak resonators from observed branch `(radius_m, length_m)` pairs.
    pub fn configure_boughs(&mut self, boughs: &[(f32, f32)]) {
        let n = boughs.len().min(MAX_CREAK_RESONATORS);
        self.creak_count = n;
        for (i, &(r, l)) in boughs.iter().take(n).enumerate() {
            self.creak_resonators[i] = BoughCreakResonator::from_pipe_model(r, l, 26.0);
        }
    }

    /// Active bough-creak resonator slice.
    #[must_use]
    pub fn creak_resonators(&self) -> &[BoughCreakResonator] {
        &self.creak_resonators[..self.creak_count]
    }

    /// Compute the dominant Karman vortex Strouhal pine-needle whistle frequency:
    /// $f = \text{St} \cdot \frac{|\mathbf{u}|}{d}$.
    #[must_use]
    pub fn strouhal_whistle_hz(wind_speed_mps: f32, needle_diameter_m: f32) -> f32 {
        let u = wind_speed_mps.max(0.0);
        let d = needle_diameter_m.max(0.0005);
        (STROUHAL_PINE_NEEDLE * u / d).clamp(80.0, 14_000.0)
    }

    /// Render a stereo PCM block (`out_stereo`) with **zero heap allocations**.
    pub fn render_stereo_block(
        &mut self,
        drive: &CanopyWindDrive,
        acoustics: &CanopyAcousticFieldReport,
        out_stereo: &mut [[f32; 2]],
    ) {
        if out_stereo.is_empty() {
            return;
        }
        let sr = self.sample_rate;
        let wind = if drive.wind_speed_mps.is_finite() {
            drive.wind_speed_mps.clamp(0.0, 50.0)
        } else {
            0.0
        };
        let vort_sq = if drive.lbm_vorticity_sq.is_finite() {
            drive.lbm_vorticity_sq.clamp(0.0, 200.0)
        } else {
            0.0
        };
        let char_clear = acoustics.mean_carbonization.clamp(0.0, 1.0);
        let wetness = acoustics.mean_wetness.clamp(0.0, 1.0);
        // Fire-cleared trunks lose leaf area; wet leaves cling and damp high-band chatter.
        let lad = (drive.leaf_area_density.clamp(0.0, 2.0) * (1.0 - 0.65 * char_clear)).max(0.05);
        let pine = (drive.pine_needle_density.clamp(0.0, 1.0) * (1.0 - 0.70 * char_clear)).max(0.0);
        let base_strouhal_hz = Self::strouhal_whistle_hz(wind, drive.pine_needle_diameter_m);

        let trans_l = acoustics.band_transmission[0].clamp(0.02, 1.0);
        let trans_m = acoustics.band_transmission[1].clamp(0.02, 1.0);
        let trans_h = acoustics.band_transmission[2].clamp(0.01, 1.0);
        let air_hf = acoustics.air_hf_attenuation.clamp(0.05, 1.0);
        let air_cutoff_hz =
            (2_200.0 + 16_800.0 * air_hf * (1.0 - 0.30 * wetness)).clamp(1_100.0, sr * 0.45);
        let wet_leaf_hf_damp = (1.0 - 0.42 * wetness).clamp(0.35, 1.0);

        let cliff_gain = acoustics.wet_cliff_reflection_gain.clamp(0.0, 0.95);
        let cliff_delay_samples = ((acoustics.wet_cliff_delay_ms * 0.001 * sr).round() as usize)
            .clamp(1, CLIFF_DELAY_CAPACITY - 1);
        let pan = acoustics.wet_cliff_pan.clamp(-1.0, 1.0);
        let cliff_pan_l = ((1.0 - pan) * 0.5).sqrt();
        let cliff_pan_r = ((1.0 + pan) * 0.5).sqrt();
        let rt60_fb =
            (0.12 + 0.24 * (acoustics.estimated_rt60_secs / 2.5).clamp(0.0, 1.0)).clamp(0.08, 0.36);

        // Vorticity turbulence boost drives both leaf chatter and stick-slip bough creaking.
        let turb_energy = (vort_sq * 0.08 + wind * wind * 0.006).clamp(0.0, 2.5);
        let rustle_gain = (0.04 + 0.16 * turb_energy.sqrt()) * lad;
        let whistle_gain = if wind > 1.5 {
            ((wind - 1.5) / 14.0).clamp(0.0, 1.0)
                * (0.35 + 0.65 * (vort_sq * 0.05).min(1.0))
                * pine
                * 0.14
        } else {
            0.0
        };
        let creak_drive = if vort_sq > 1.5 || wind > 4.0 {
            ((vort_sq * 0.04 + (wind - 3.0).max(0.0) * 0.08) * (1.0 + 0.25 * char_clear))
                .clamp(0.0, 1.0)
        } else {
            0.0
        };

        let delay_cap = CLIFF_DELAY_CAPACITY;
        let lp_low_alpha = OnePoleFilter::alpha(320.0, sr);
        let lp_mid_alpha = OnePoleFilter::alpha(2200.0, sr);
        let air_alpha = OnePoleFilter::alpha(air_cutoff_hz, sr);
        let bp_rustle_coeff = BiquadCoeff::bandpass(5200.0, 1.1, sr);

        let (gust_d_sin, gust_d_cos) = (TAU * 0.23 / sr).sin_cos();
        let (mut gust_im, mut gust_re) = self.gust_lfo_phase.sin_cos();

        let imp_prob = ((0.002 + 0.015 * turb_energy)
            * (1.0 - 0.35 * wetness + 0.45 * char_clear))
            .clamp(0.0, 0.10);
        let imp_amp = 1.4 - 0.35 * wetness + 0.35 * char_clear;
        let leaf_low_w = trans_l * 0.35;
        let leaf_mid_w = trans_m * 0.65;
        let leaf_high_w = trans_h * 0.85 * wet_leaf_hf_damp;

        let whistle_active = whistle_gain > 1e-5;
        let detune = [0.88_f32, 1.0, 1.14, 1.31];
        let mut needle_coeff = [bp_rustle_coeff; NEEDLE_WHISTLE_VOICES];
        let mut needle_d = [(0.0_f32, 1.0_f32); NEEDLE_WHISTLE_VOICES];
        let mut needle_z = [(0.0_f32, 1.0_f32); NEEDLE_WHISTLE_VOICES];
        let mut needle_pan_l = [0.0_f32; NEEDLE_WHISTLE_VOICES];
        let mut needle_pan_r = [0.0_f32; NEEDLE_WHISTLE_VOICES];
        if whistle_active {
            for v in 0..NEEDLE_WHISTLE_VOICES {
                let f_hz = (base_strouhal_hz * detune[v]).clamp(80.0, sr * 0.42);
                needle_coeff[v] = BiquadCoeff::bandpass(f_hz, 18.0, sr);
                needle_d[v] = (TAU * f_hz / sr).sin_cos();
                needle_z[v] = self.needle_phase[v].sin_cos();
                let pan_v = (v as f32) / ((NEEDLE_WHISTLE_VOICES - 1) as f32);
                needle_pan_l[v] = 1.0 - 0.5 * pan_v;
                needle_pan_r[v] = 0.5 + 0.5 * pan_v;
            }
        }

        let creak_active = creak_drive > 1e-4 && self.creak_count > 0;
        let creak_count = self.creak_count;
        let mut creak_coeffs = [CreakCoeff {
            gain: 0.01,
            a1: 0.0,
            a2: 0.0,
            slip_inc: 0.0,
        }; MAX_CREAK_RESONATORS];
        if creak_active {
            for (slot, res) in creak_coeffs[..creak_count]
                .iter_mut()
                .zip(&self.creak_resonators[..creak_count])
            {
                *slot = res.coeff(sr, creak_drive);
            }
        }

        let cliff_l_gain = cliff_gain * cliff_pan_l;
        let cliff_r_gain = cliff_gain * cliff_pan_r;
        let mut write_idx = self.cliff_write_idx;
        let mut read_idx = if write_idx >= cliff_delay_samples {
            write_idx - cliff_delay_samples
        } else {
            write_idx + delay_cap - cliff_delay_samples
        };

        let mut rng = self.rng;
        let mut lp_low_l = self.lp_low_l.state;
        let mut lp_low_r = self.lp_low_r.state;
        let mut lp_mid_l = self.lp_mid_l.state;
        let mut lp_mid_r = self.lp_mid_r.state;
        let mut bp_l = self.bp_rustle_l;
        let mut bp_r = self.bp_rustle_r;
        let mut air_lp_l = self.air_lp_l.state;
        let mut air_lp_r = self.air_lp_r.state;

        for frame in out_stereo.iter_mut() {
            let next_im = gust_im * gust_d_cos + gust_re * gust_d_sin;
            let next_re = gust_re * gust_d_cos - gust_im * gust_d_sin;
            gust_im = next_im;
            gust_re = next_re;
            let gust_mod = 0.78 + 0.22 * gust_im;

            // 1. Procedural 3-band leaf rustle + Poisson leaf micro-impulses.
            let w_l = rng.next_bipolar();
            let w_r = rng.next_bipolar();
            let imp_l = if rng.next_unit() < imp_prob {
                rng.next_bipolar() * imp_amp
            } else {
                0.0
            };
            let imp_r = if rng.next_unit() < imp_prob {
                rng.next_bipolar() * imp_amp
            } else {
                0.0
            };

            let x_l = w_l + imp_l;
            let x_r = w_r + imp_r;
            lp_low_l += lp_low_alpha * (w_l - lp_low_l);
            lp_low_r += lp_low_alpha * (w_r - lp_low_r);
            lp_mid_l += lp_mid_alpha * (x_l - lp_mid_l);
            lp_mid_r += lp_mid_alpha * (x_r - lp_mid_r);
            let low_l = lp_low_l;
            let low_r = lp_low_r;
            let mid_l = lp_mid_l - low_l;
            let mid_r = lp_mid_r - low_r;
            let high_l = bp_rustle_coeff.b0 * x_l + bp_rustle_coeff.b2 * bp_l.x2
                - bp_rustle_coeff.a1 * bp_l.y1
                - bp_rustle_coeff.a2 * bp_l.y2;
            bp_l.x2 = bp_l.x1;
            bp_l.x1 = x_l;
            bp_l.y2 = bp_l.y1;
            bp_l.y1 = high_l;
            let high_r = bp_rustle_coeff.b0 * x_r + bp_rustle_coeff.b2 * bp_r.x2
                - bp_rustle_coeff.a1 * bp_r.y1
                - bp_rustle_coeff.a2 * bp_r.y2;
            bp_r.x2 = bp_r.x1;
            bp_r.x1 = x_r;
            bp_r.y2 = bp_r.y1;
            bp_r.y1 = high_r;

            let leaf_scale = rustle_gain * gust_mod;
            let leaf_l = (low_l * leaf_low_w + mid_l * leaf_mid_w + high_l * leaf_high_w) * leaf_scale;
            let leaf_r = (low_r * leaf_low_w + mid_r * leaf_mid_w + high_r * leaf_high_w) * leaf_scale;

            // 2. Pine-needle Karman vortex Strouhal whistle (4 detuned needle diameters).
            let mut whistle_l = 0.0_f32;
            let mut whistle_r = 0.0_f32;
            if whistle_active {
                for v in 0..NEEDLE_WHISTLE_VOICES {
                    let (ds, dc) = needle_d[v];
                    let (im, re) = needle_z[v];
                    let nim = im * dc + re * ds;
                    let nre = re * dc - im * ds;
                    needle_z[v] = (nim, nre);
                    let noise_in = rng.next_bipolar();
                    let c = needle_coeff[v];
                    let nb = &mut self.needle_bp[v];
                    let narrow = c.b0 * noise_in + c.b2 * nb.x2 - c.a1 * nb.y1 - c.a2 * nb.y2;
                    nb.x2 = nb.x1;
                    nb.x1 = noise_in;
                    nb.y2 = nb.y1;
                    nb.y1 = narrow;
                    let vortex_tone = nim * 0.25 + narrow * 0.75;
                    whistle_l += vortex_tone * needle_pan_l[v];
                    whistle_r += vortex_tone * needle_pan_r[v];
                }
                let w_scale = whistle_gain * gust_mod * trans_h;
                whistle_l *= w_scale;
                whistle_r *= w_scale;
            }

            // 3. Pipe-model bough-creak modal resonators driven by LBM vorticity.
            let mut creak_l = 0.0_f32;
            let mut creak_r = 0.0_f32;
            if creak_active {
                for (idx, (&c, res)) in creak_coeffs[..creak_count]
                    .iter()
                    .zip(&mut self.creak_resonators[..creak_count])
                    .enumerate()
                {
                    let mut p = res.stick_slip_phase + c.slip_inc;
                    if p >= 1.0 {
                        p -= 1.0;
                    }
                    res.stick_slip_phase = p;
                    let stick_burst = if p < 0.08 {
                        rng.next_bipolar() * creak_drive * 0.55
                    } else {
                        0.0
                    };
                    let modal_out = c.gain * stick_burst + c.a1 * res.y1 + c.a2 * res.y2;
                    res.y2 = res.y1;
                    res.y1 = modal_out;
                    if idx & 1 == 0 {
                        creak_l += modal_out * 0.75;
                        creak_r += modal_out * 0.35;
                    } else {
                        creak_l += modal_out * 0.35;
                        creak_r += modal_out * 0.75;
                    }
                }
                creak_l *= trans_m;
                creak_r *= trans_m;
            }

            let dry_l = leaf_l + whistle_l + creak_l;
            let dry_r = leaf_r + whistle_r + creak_r;

            // 4. Wet-cliff early-reflection delay line with causal RT60 feedback.
            let refl_l = self.cliff_delay_l[read_idx] * cliff_l_gain;
            let refl_r = self.cliff_delay_r[read_idx] * cliff_r_gain;
            read_idx += 1;
            if read_idx == delay_cap {
                read_idx = 0;
            }

            let mono_feed = 0.5 * (dry_l + dry_r);
            self.cliff_delay_l[write_idx] = mono_feed + refl_r * rt60_fb;
            self.cliff_delay_r[write_idx] = mono_feed + refl_l * rt60_fb;
            write_idx += 1;
            if write_idx == delay_cap {
                write_idx = 0;
            }

            // 5. Real-time atmospheric / fog HF absorption filter.
            air_lp_l += air_alpha * ((dry_l + refl_l) - air_lp_l);
            air_lp_r += air_alpha * ((dry_r + refl_r) - air_lp_r);

            let out_l = crate::fast_tanh_f32(air_lp_l);
            let out_r = crate::fast_tanh_f32(air_lp_r);
            frame[0] = if out_l.is_finite() { out_l } else { 0.0 };
            frame[1] = if out_r.is_finite() { out_r } else { 0.0 };
        }

        self.rng = rng;
        self.lp_low_l.state = if lp_low_l.is_finite() { lp_low_l } else { 0.0 };
        self.lp_low_r.state = if lp_low_r.is_finite() { lp_low_r } else { 0.0 };
        self.lp_mid_l.state = if lp_mid_l.is_finite() { lp_mid_l } else { 0.0 };
        self.lp_mid_r.state = if lp_mid_r.is_finite() { lp_mid_r } else { 0.0 };
        self.bp_rustle_l = if bp_l.y1.is_finite() { bp_l } else { BiquadBandpass::default() };
        self.bp_rustle_r = if bp_r.y1.is_finite() { bp_r } else { BiquadBandpass::default() };
        self.air_lp_l.state = if air_lp_l.is_finite() { air_lp_l } else { 0.0 };
        self.air_lp_r.state = if air_lp_r.is_finite() { air_lp_r } else { 0.0 };
        for v in 0..NEEDLE_WHISTLE_VOICES {
            if !self.needle_bp[v].y1.is_finite() {
                self.needle_bp[v] = BiquadBandpass::default();
            }
        }
        for idx in 0..creak_count {
            if !self.creak_resonators[idx].y1.is_finite() {
                self.creak_resonators[idx].y1 = 0.0;
                self.creak_resonators[idx].y2 = 0.0;
            }
        }

        self.cliff_write_idx = write_idx;
        self.gust_lfo_phase = gust_im.atan2(gust_re).rem_euclid(TAU);
        if whistle_active {
            for (phase, &(im, re)) in self.needle_phase.iter_mut().zip(&needle_z) {
                *phase = im.atan2(re).rem_euclid(TAU);
            }
        }
    }
}

// ============================================================================
// 4. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn spectral_energy_near(samples: &[f32], target_hz: f32, sample_rate: f32) -> f32 {
        // Single-bin Goertzel/DFT magnitude squared.
        let mut re = 0.0_f32;
        let mut im = 0.0_f32;
        let w = TAU * target_hz / sample_rate;
        for (i, &s) in samples.iter().enumerate() {
            let phase = w * (i as f32);
            re += s * phase.cos();
            im -= s * phase.sin();
        }
        (re * re + im * im) / (samples.len().max(1) as f32)
    }

    #[test]
    fn canopy_cwbvh8_traces_64_to_128_rays_with_band_porosity_and_wet_cliff_reflections() {
        assert_eq!(std::mem::size_of::<CanopyCwbvh8Node>(), 80);

        let proxies = vec![
            // Dense overhead broadleaf canopy
            AcousticCanopyProxy::leaf_canopy(
                1,
                Vec3::new(0.0, 6.0, 0.0),
                Vec3::new(8.0, 2.5, 8.0),
                0.20,
                0.65,
            ),
            // Bark trunk beside listener
            AcousticCanopyProxy::bark_segment(
                2,
                Vec3::new(-3.0, 0.0, 0.0),
                Vec3::new(-3.0, 7.0, 0.0),
                0.45,
            ),
            // Wet cliff reflector to the right (+X)
            AcousticCanopyProxy::wet_cliff(
                3,
                Vec3::new(6.0, 0.0, -8.0),
                Vec3::new(8.0, 12.0, 8.0),
                0.90,
                0.85,
            ),
        ];

        let bvh = CanopyCwbvh8::build(&proxies);
        assert!(!bvh.nodes.is_empty());

        let report = trace_canopy_rays(&bvh, Vec3::new(0.0, 1.7, 0.0), Vec3::X, 96, 40.0);
        assert_eq!(report.rays_traced, 96);
        assert!(
            report.band_transmission[0] > report.band_transmission[2],
            "porous foliage must transmit low frequencies better than high frequencies: {:?}",
            report.band_transmission
        );
        assert!(
            report.wet_cliff_reflection_gain > 0.05,
            "wet cliff proxy must generate measurable early reflection gain"
        );
        assert!(
            report.wet_cliff_pan > 0.1,
            "wet cliff on +X must pan reflections right: {}",
            report.wet_cliff_pan
        );
        assert!(report.wet_cliff_delay_ms >= 20.0);
    }

    #[test]
    fn klank_strouhal_whistle_pipe_creak_and_zero_alloc_pcm_synthesis() {
        // 1. Strouhal whistle scales linearly with wind speed / needle diameter.
        let f_slow = KlankCanopySynth::strouhal_whistle_hz(5.0, 0.002);
        let f_fast = KlankCanopySynth::strouhal_whistle_hz(10.0, 0.002);
        assert!((f_fast / f_slow - 2.0).abs() < 1e-4);

        // 2. Pipe-model bough creak scales as r / L^2.
        let c1 = BoughCreakResonator::from_pipe_model(0.10, 2.0, 20.0);
        let c2 = BoughCreakResonator::from_pipe_model(0.20, 2.0, 20.0);
        let c3 = BoughCreakResonator::from_pipe_model(0.10, 4.0, 20.0);
        assert!((c2.freq_hz / c1.freq_hz - 2.0).abs() < 1e-3);
        assert!((c1.freq_hz / c3.freq_hz - 4.0).abs() < 1e-3);

        // 3. Render stereo canopy PCM with zero allocations and verify Strouhal spectral peak.
        let mut synth = KlankCanopySynth::new(48_000.0, 99);
        synth.configure_boughs(&[(0.12, 2.2), (0.08, 1.7)]);
        assert_eq!(synth.creak_resonators().len(), 2);

        let drive = CanopyWindDrive {
            wind_speed_mps: 11.0,
            lbm_vorticity_sq: 18.0,
            leaf_area_density: 1.1,
            pine_needle_density: 1.0,
            pine_needle_diameter_m: 0.002, // f = 0.2 * 11 / 0.002 = 1100 Hz
        };
        let acoustics = CanopyAcousticFieldReport::default();

        let mut buf = vec![[0.0_f32; 2]; 2048];
        synth.render_stereo_block(&drive, &acoustics, &mut buf);

        let mono: Vec<f32> = buf.iter().map(|f| 0.5 * (f[0] + f[1])).collect();
        let rms = (mono.iter().map(|s| s * s).sum::<f32>() / mono.len() as f32).sqrt();
        assert!(mono.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
        assert!(
            rms > 1e-4,
            "procedural canopy must synthesize nonzero audio: rms={rms}"
        );

        let target_hz = KlankCanopySynth::strouhal_whistle_hz(11.0, 0.002);
        let e_target = spectral_energy_near(&mono, target_hz, 48_000.0);
        let e_off = spectral_energy_near(&mono, 260.0, 48_000.0);
        assert!(
            e_target > e_off,
            "Karman Strouhal peak at {target_hz} Hz ({e_target}) must exceed off-band ({e_off})"
        );
    }

    #[test]
    fn causal_canopy_wetness_and_burn_rt60_shift_via_phystalk_commands() {
        use foreplay_core::causal_field::{
            ActiveTier, PhysTalkCommand, ResponseCardId, ResponseEnv, ResponsePalette,
        };

        let palette = ResponsePalette::curated_default();
        let proxies = vec![
            AcousticCanopyProxy::leaf_canopy(
                1,
                Vec3::new(0.0, 5.0, 0.0),
                Vec3::new(9.0, 2.5, 9.0),
                0.22,
                0.15,
            ),
            AcousticCanopyProxy::bark_segment(
                2,
                Vec3::new(-3.0, 0.0, 0.0),
                Vec3::new(-3.0, 7.0, 0.0),
                0.45,
            ),
            AcousticCanopyProxy::wet_cliff(
                3,
                Vec3::new(6.0, 0.0, -8.0),
                Vec3::new(8.0, 12.0, 8.0),
                0.25,
                0.78,
            ),
        ];
        let bvh = CanopyCwbvh8::build(&proxies);
        let listener_pos = Vec3::new(0.0, 1.7, 0.0);

        // Populate dry forest WorldField across listener + canopy + cliff cells.
        let mut dry_field = WorldField::new(2.0);
        for ix in -5..=5 {
            for iy in 0..=6 {
                for iz in -5..=5 {
                    let coord = foreplay_core::causal_field::FieldCellCoord {
                        x: ix,
                        y: iy,
                        z: iz,
                    };
                    let mut cell = if ix >= 3 {
                        WorldFieldCell32::with_card(ResponseCardId::Granite, 22.0)
                    } else if iy >= 1 {
                        WorldFieldCell32::with_card(ResponseCardId::DryPineNeedles, 24.0)
                    } else {
                        WorldFieldCell32::with_card(ResponseCardId::DryTimber, 22.0)
                    };
                    cell.set_moisture(0.10);
                    cell.set_active_tier(ActiveTier::Hz30);
                    dry_field.set_cell(coord, cell);
                }
            }
        }

        let report_dry =
            trace_canopy_rays_causal(&bvh, &dry_field, listener_pos, Vec3::X, 96, 40.0);

        // 1. Rain-soaked canopy & humid fog via PhysTalkCommand::InjectMoisture
        let mut wet_field = dry_field.clone();
        wet_field.apply_command(&PhysTalkCommand::InjectMoisture {
            center: Vec3::new(1.0, 4.0, 0.0),
            radius_m: 18.0,
            delta_moisture: 0.88,
            delta_water_depth_m: 0.05,
        });
        let report_wet =
            trace_canopy_rays_causal(&bvh, &wet_field, listener_pos, Vec3::X, 96, 40.0);

        assert!(
            report_wet.mean_wetness > report_dry.mean_wetness + 0.4,
            "InjectMoisture must wet sampled canopy/cliff proxies: dry={}, wet={}",
            report_dry.mean_wetness,
            report_wet.mean_wetness
        );
        assert!(
            report_wet.band_transmission[2] < report_dry.band_transmission[2],
            "rain-soaked leaves + fog must increase HF absorption: dry={}, wet={}",
            report_dry.band_transmission[2],
            report_wet.band_transmission[2]
        );
        assert!(
            report_wet.air_hf_attenuation < report_dry.air_hf_attenuation,
            "humid/foggy air must attenuate HF propagation: dry={}, wet={}",
            report_dry.air_hf_attenuation,
            report_wet.air_hf_attenuation
        );
        assert!(
            report_wet.estimated_rt60_secs < report_dry.estimated_rt60_secs,
            "rain-soaked canopy absorption + fog must shorten canopy RT60: dry={}, wet={}",
            report_dry.estimated_rt60_secs,
            report_wet.estimated_rt60_secs
        );

        // 2. Fire-cleared charred canopy via PhysTalkCommand::IgniteStimulus + WorldField::step
        let mut burn_field = dry_field.clone();
        burn_field.apply_command(&PhysTalkCommand::IgniteStimulus {
            center: Vec3::new(0.0, 5.0, 0.0),
            radius_m: 16.0,
            temperature_c: 520.0,
            fuel_boost: 0.2,
        });
        let fire_env = ResponseEnv {
            ambient_temp_c: 32.0,
            humidity: 0.15,
            wind_speed_mps: 8.0,
            precip_rate: 0.0,
        };
        for _ in 0..90 {
            burn_field.step(1.0 / 30.0, &palette, &fire_env);
        }
        let report_burn =
            trace_canopy_rays_causal(&bvh, &burn_field, listener_pos, Vec3::X, 96, 40.0);

        assert!(
            report_burn.mean_carbonization > 0.35,
            "IgniteStimulus + step must carbonize canopy: {}",
            report_burn.mean_carbonization
        );
        assert!(
            report_burn.band_transmission[2] > report_dry.band_transmission[2]
                && report_burn.open_sky_ratio > report_dry.open_sky_ratio,
            "fire-cleared canopy must open sky & HF transmission: dry=(hf:{}, sky:{}), burn=(hf:{}, sky:{})",
            report_dry.band_transmission[2],
            report_dry.open_sky_ratio,
            report_burn.band_transmission[2],
            report_burn.open_sky_ratio
        );
        assert!(
            (report_burn.estimated_rt60_secs - report_dry.estimated_rt60_secs).abs() > 0.02
                && (report_burn.estimated_rt60_secs - report_wet.estimated_rt60_secs).abs() > 0.02,
            "fire-cleared canopy must shift RT60 distinctly: dry={}, wet={}, burn={}",
            report_dry.estimated_rt60_secs,
            report_wet.estimated_rt60_secs,
            report_burn.estimated_rt60_secs
        );

        // 3. Render zero-WAV 48 kHz stereo PCM across all 3 canopy states (zero NaNs, non-silent)
        let drive = CanopyWindDrive {
            wind_speed_mps: 9.5,
            lbm_vorticity_sq: 14.0,
            leaf_area_density: 1.2,
            pine_needle_density: 0.9,
            pine_needle_diameter_m: 0.0018,
        };
        for (label, report) in [
            ("dry", &report_dry),
            ("wet", &report_wet),
            ("burn", &report_burn),
        ] {
            let mut synth = KlankCanopySynth::new(KLANK_SAMPLE_RATE_HZ, 777);
            let mut buf = vec![[0.0_f32; 2]; 2048];
            synth.render_stereo_block(&drive, report, &mut buf);
            let mut max_abs = 0.0_f32;
            for f in &buf {
                assert!(
                    f[0].is_finite() && f[1].is_finite() && f[0].abs() <= 1.0 && f[1].abs() <= 1.0,
                    "{label}: invalid PCM frame {:?}",
                    f
                );
                max_abs = max_abs.max(f[0].abs()).max(f[1].abs());
            }
            assert!(max_abs > 1e-4, "{label}: synth output unexpectedly silent");
        }
    }

    fn render_stereo_block_unhoisted_ref(
        synth: &mut KlankCanopySynth,
        drive: &CanopyWindDrive,
        acoustics: &CanopyAcousticFieldReport,
        out_stereo: &mut [[f32; 2]],
    ) {
        if out_stereo.is_empty() {
            return;
        }
        let sr = synth.sample_rate;
        let wind = if drive.wind_speed_mps.is_finite() {
            drive.wind_speed_mps.clamp(0.0, 50.0)
        } else {
            0.0
        };
        let vort_sq = if drive.lbm_vorticity_sq.is_finite() {
            drive.lbm_vorticity_sq.clamp(0.0, 200.0)
        } else {
            0.0
        };
        let char_clear = acoustics.mean_carbonization.clamp(0.0, 1.0);
        let wetness = acoustics.mean_wetness.clamp(0.0, 1.0);
        let lad = (drive.leaf_area_density.clamp(0.0, 2.0) * (1.0 - 0.65 * char_clear)).max(0.05);
        let pine =
            (drive.pine_needle_density.clamp(0.0, 1.0) * (1.0 - 0.70 * char_clear)).max(0.0);
        let base_strouhal_hz =
            KlankCanopySynth::strouhal_whistle_hz(wind, drive.pine_needle_diameter_m);

        let trans_l = acoustics.band_transmission[0].clamp(0.02, 1.0);
        let trans_m = acoustics.band_transmission[1].clamp(0.02, 1.0);
        let trans_h = acoustics.band_transmission[2].clamp(0.01, 1.0);
        let air_hf = acoustics.air_hf_attenuation.clamp(0.05, 1.0);
        let air_cutoff_hz =
            (2_200.0 + 16_800.0 * air_hf * (1.0 - 0.30 * wetness)).clamp(1_100.0, sr * 0.45);
        let wet_leaf_hf_damp = (1.0 - 0.42 * wetness).clamp(0.35, 1.0);

        let cliff_gain = acoustics.wet_cliff_reflection_gain.clamp(0.0, 0.95);
        let cliff_delay_samples = ((acoustics.wet_cliff_delay_ms * 0.001 * sr).round() as usize)
            .clamp(1, CLIFF_DELAY_CAPACITY - 1);
        let pan = acoustics.wet_cliff_pan.clamp(-1.0, 1.0);
        let cliff_pan_l = ((1.0 - pan) * 0.5).sqrt();
        let cliff_pan_r = ((1.0 + pan) * 0.5).sqrt();
        let rt60_fb =
            (0.12 + 0.24 * (acoustics.estimated_rt60_secs / 2.5).clamp(0.0, 1.0)).clamp(0.08, 0.36);

        let turb_energy = (vort_sq * 0.08 + wind * wind * 0.006).clamp(0.0, 2.5);
        let rustle_gain = (0.04 + 0.16 * turb_energy.sqrt()) * lad;
        let whistle_gain = if wind > 1.5 {
            ((wind - 1.5) / 14.0).clamp(0.0, 1.0)
                * (0.35 + 0.65 * (vort_sq * 0.05).min(1.0))
                * pine
                * 0.14
        } else {
            0.0
        };
        let creak_drive = if vort_sq > 1.5 || wind > 4.0 {
            ((vort_sq * 0.04 + (wind - 3.0).max(0.0) * 0.08) * (1.0 + 0.25 * char_clear))
                .clamp(0.0, 1.0)
        } else {
            0.0
        };

        let delay_cap = CLIFF_DELAY_CAPACITY;
        for frame in out_stereo.iter_mut() {
            synth.gust_lfo_phase = (synth.gust_lfo_phase + TAU * 0.23 / sr) % TAU;
            let gust_mod = 0.78 + 0.22 * synth.gust_lfo_phase.sin();

            let w_l = synth.rng.next_bipolar();
            let w_r = synth.rng.next_bipolar();
            let imp_prob = ((0.002 + 0.015 * turb_energy)
                * (1.0 - 0.35 * wetness + 0.45 * char_clear))
                .clamp(0.0, 0.10);
            let imp_l = if synth.rng.next_unit() < imp_prob {
                synth.rng.next_bipolar() * (1.4 - 0.35 * wetness + 0.35 * char_clear)
            } else {
                0.0
            };
            let imp_r = if synth.rng.next_unit() < imp_prob {
                synth.rng.next_bipolar() * (1.4 - 0.35 * wetness + 0.35 * char_clear)
            } else {
                0.0
            };

            let low_l = synth.lp_low_l.lowpass(w_l, 320.0, sr);
            let low_r = synth.lp_low_r.lowpass(w_r, 320.0, sr);
            let mid_l = synth.lp_mid_l.lowpass(w_l + imp_l, 2200.0, sr) - low_l;
            let mid_r = synth.lp_mid_r.lowpass(w_r + imp_r, 2200.0, sr) - low_r;
            let high_l = synth.bp_rustle_l.process(w_l + imp_l, 5200.0, 1.1, sr);
            let high_r = synth.bp_rustle_r.process(w_r + imp_r, 5200.0, 1.1, sr);

            let leaf_l = (low_l * trans_l * 0.35
                + mid_l * trans_m * 0.65
                + high_l * trans_h * 0.85 * wet_leaf_hf_damp)
                * rustle_gain
                * gust_mod;
            let leaf_r = (low_r * trans_l * 0.35
                + mid_r * trans_m * 0.65
                + high_r * trans_h * 0.85 * wet_leaf_hf_damp)
                * rustle_gain
                * gust_mod;

            let mut whistle_l = 0.0_f32;
            let mut whistle_r = 0.0_f32;
            if whistle_gain > 1e-5 {
                let detune = [0.88_f32, 1.0, 1.14, 1.31];
                for (v, &det) in detune.iter().enumerate() {
                    let f_hz = (base_strouhal_hz * det).clamp(80.0, sr * 0.42);
                    synth.needle_phase[v] = (synth.needle_phase[v] + TAU * f_hz / sr) % TAU;
                    let noise_in = synth.rng.next_bipolar();
                    let narrow = synth.needle_bp[v].process(noise_in, f_hz, 18.0, sr);
                    let vortex_tone = synth.needle_phase[v].sin() * 0.25 + narrow * 0.75;
                    let pan_v = (v as f32) / ((NEEDLE_WHISTLE_VOICES - 1) as f32);
                    whistle_l += vortex_tone * (1.0 - 0.5 * pan_v);
                    whistle_r += vortex_tone * (0.5 + 0.5 * pan_v);
                }
                whistle_l *= whistle_gain * gust_mod * trans_h;
                whistle_r *= whistle_gain * gust_mod * trans_h;
            }

            let mut creak_l = 0.0_f32;
            let mut creak_r = 0.0_f32;
            if creak_drive > 1e-4 && synth.creak_count > 0 {
                for idx in 0..synth.creak_count {
                    let res = &mut synth.creak_resonators[idx];
                    let slip_rate_hz = (1.5 + 6.0 * creak_drive) / (1.0 + res.length_m * 0.3);
                    res.stick_slip_phase = (res.stick_slip_phase + slip_rate_hz / sr) % 1.0;
                    let stick_burst = if res.stick_slip_phase < 0.08 {
                        synth.rng.next_bipolar() * creak_drive * 0.55
                    } else {
                        0.0
                    };
                    let modal_out = res.step_sample(sr, stick_burst);
                    if idx % 2 == 0 {
                        creak_l += modal_out * 0.75;
                        creak_r += modal_out * 0.35;
                    } else {
                        creak_l += modal_out * 0.35;
                        creak_r += modal_out * 0.75;
                    }
                }
                creak_l *= trans_m;
                creak_r *= trans_m;
            }

            let dry_l = leaf_l + whistle_l + creak_l;
            let dry_r = leaf_r + whistle_r + creak_r;

            let read_idx = (synth.cliff_write_idx + delay_cap - cliff_delay_samples) % delay_cap;
            let refl_l = synth.cliff_delay_l[read_idx] * cliff_gain * cliff_pan_l;
            let refl_r = synth.cliff_delay_r[read_idx] * cliff_gain * cliff_pan_r;

            let mono_feed = 0.5 * (dry_l + dry_r);
            synth.cliff_delay_l[synth.cliff_write_idx] = mono_feed + refl_r * rt60_fb;
            synth.cliff_delay_r[synth.cliff_write_idx] = mono_feed + refl_l * rt60_fb;
            synth.cliff_write_idx = (synth.cliff_write_idx + 1) % delay_cap;

            let air_l = synth.air_lp_l.lowpass(dry_l + refl_l, air_cutoff_hz, sr);
            let air_r = synth.air_lp_r.lowpass(dry_r + refl_r, air_cutoff_hz, sr);

            let out_l = air_l.tanh();
            let out_r = air_r.tanh();
            frame[0] = if out_l.is_finite() { out_l } else { 0.0 };
            frame[1] = if out_r.is_finite() { out_r } else { 0.0 };
        }
    }

    #[test]
    fn klank_hoisted_coeffs_parity_and_bench() {
        use std::time::Instant;

        let drive = CanopyWindDrive {
            wind_speed_mps: 11.5,
            lbm_vorticity_sq: 18.0,
            leaf_area_density: 1.2,
            pine_needle_density: 0.95,
            pine_needle_diameter_m: 0.0019,
        };
        let acoustics = CanopyAcousticFieldReport {
            mean_wetness: 0.35,
            mean_carbonization: 0.15,
            wet_cliff_reflection_gain: 0.45,
            wet_cliff_delay_ms: 42.0,
            wet_cliff_pan: 0.3,
            estimated_rt60_secs: 1.35,
            ..CanopyAcousticFieldReport::default()
        };

        let mut synth_ref = KlankCanopySynth::new(KLANK_SAMPLE_RATE_HZ, 0xCAFE_BABE_1234);
        let mut synth_opt = synth_ref.clone();
        synth_ref.configure_boughs(&[(0.16, 2.9), (0.11, 2.1), (0.07, 1.5), (0.04, 1.1)]);
        synth_opt.configure_boughs(&[(0.16, 2.9), (0.11, 2.1), (0.07, 1.5), (0.04, 1.1)]);

        let block_len = 2048;
        let blocks = 8;
        let mut ref_buf = vec![[0.0_f32; 2]; block_len];
        let mut opt_buf = vec![[0.0_f32; 2]; block_len];
        let mut sq_err_sum = 0.0_f64;
        let mut max_ulp: u32 = 0;
        let mut max_abs_diff = 0.0_f32;
        let mut total_samples: usize = 0;

        for _ in 0..blocks {
            render_stereo_block_unhoisted_ref(&mut synth_ref, &drive, &acoustics, &mut ref_buf);
            synth_opt.render_stereo_block(&drive, &acoustics, &mut opt_buf);
            for (r, o) in ref_buf.iter().zip(opt_buf.iter()) {
                for ch in 0..2 {
                    let diff = (r[ch] - o[ch]).abs();
                    max_abs_diff = max_abs_diff.max(diff);
                    sq_err_sum += (diff as f64) * (diff as f64);
                    let ulp = (r[ch].to_bits() as i32).abs_diff(o[ch].to_bits() as i32);
                    max_ulp = max_ulp.max(ulp);
                    total_samples += 1;
                }
            }
        }
        let rms_diff = (sq_err_sum / total_samples as f64).sqrt();
        // Rotating phasors + fast_tanh_f32 introduce bounded approximation error vs std sin/tanh.
        assert!(
            max_abs_diff <= 1e-4 && rms_diff <= 2e-5,
            "hoisted coeff parity failed: rms_diff={rms_diff:e}, max_abs_diff={max_abs_diff:e}, max_ulp={max_ulp}"
        );

        // Interleaved before/after throughput benchmark (best of 3 rounds, black_box'd).
        let bench_blocks = 200;
        let bench_frames = bench_blocks * block_len;
        let mut best_ref_ns = f64::MAX;
        let mut best_opt_ns = f64::MAX;
        for _ in 0..3 {
            let mut s_ref = KlankCanopySynth::new(KLANK_SAMPLE_RATE_HZ, 0xBEEF_0001);
            let mut buf = vec![[0.0_f32; 2]; block_len];
            let t0 = Instant::now();
            for _ in 0..bench_blocks {
                render_stereo_block_unhoisted_ref(
                    &mut s_ref,
                    std::hint::black_box(&drive),
                    std::hint::black_box(&acoustics),
                    std::hint::black_box(&mut buf),
                );
            }
            best_ref_ns = best_ref_ns.min(t0.elapsed().as_secs_f64() * 1e9);

            let mut s_opt = KlankCanopySynth::new(KLANK_SAMPLE_RATE_HZ, 0xBEEF_0001);
            let t1 = Instant::now();
            for _ in 0..bench_blocks {
                s_opt.render_stereo_block(
                    std::hint::black_box(&drive),
                    std::hint::black_box(&acoustics),
                    std::hint::black_box(&mut buf),
                );
            }
            best_opt_ns = best_opt_ns.min(t1.elapsed().as_secs_f64() * 1e9);
        }
        let ref_ms = best_ref_ns / 1e6;
        let opt_ms = best_opt_ns / 1e6;
        let speedup = best_ref_ns / best_opt_ns.max(1.0);
        println!(
            "[klank_canopy] parity rms_diff={rms_diff:.3e} max_abs={max_abs_diff:.3e} max_ulp={max_ulp} | bench {bench_frames} frames: unhoisted={ref_ms:.3} ms ({:.2} ns/f), hoisted={opt_ms:.3} ms ({:.2} ns/f), speedup={speedup:.2}x",
            best_ref_ns / bench_frames as f64,
            best_opt_ns / bench_frames as f64,
        );
    }

    /// Verbatim pre-optimization scalar CWBVH8 reference used for exact hit parity & benchmarking.
    fn trace_ray_hits_scalar_ref(
        bvh: &CanopyCwbvh8,
        origin: Vec3,
        dir: Vec3,
        max_dist: f32,
        out_hits: &mut Vec<(f32, usize, Vec3)>,
    ) {
        out_hits.clear();
        if bvh.nodes.is_empty() || max_dist <= 0.0 {
            return;
        }
        let inv_dir = Vec3::new(
            if dir.x.abs() > 1e-8 {
                1.0 / dir.x
            } else {
                1e8_f32.copysign(dir.x)
            },
            if dir.y.abs() > 1e-8 {
                1.0 / dir.y
            } else {
                1e8_f32.copysign(dir.y)
            },
            if dir.z.abs() > 1e-8 {
                1.0 / dir.z
            } else {
                1e8_f32.copysign(dir.z)
            },
        );

        let mut stack = [0usize; 64];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let node = &bvh.nodes[stack[sp]];
            let p = Vec3::from_array(node.p);
            let step = Vec3::new(
                f32::from_bits(u32::from(node.e[0]) << 23),
                f32::from_bits(u32::from(node.e[1]) << 23),
                f32::from_bits(u32::from(node.e[2]) << 23),
            );

            for slot in 0..8 {
                let m = node.meta[slot];
                if m == 0 {
                    continue;
                }
                let child_min = Vec3::new(
                    p.x + f32::from(node.qlo_x[slot]) * step.x,
                    p.y + f32::from(node.qlo_y[slot]) * step.y,
                    p.z + f32::from(node.qlo_z[slot]) * step.z,
                );
                let child_max = Vec3::new(
                    p.x + f32::from(node.qhi_x[slot]) * step.x,
                    p.y + f32::from(node.qhi_y[slot]) * step.y,
                    p.z + f32::from(node.qhi_z[slot]) * step.z,
                );

                if ray_aabb_hit_scalar_ref(origin, inv_dir, child_min, child_max, max_dist)
                    .is_none()
                {
                    continue;
                }

                let is_inner = (node.imask & (1u8 << slot)) != 0;
                if is_inner {
                    let child_idx = node.child_base_idx as usize + usize::from(m & 0x1F);
                    if sp < stack.len() {
                        stack[sp] = child_idx;
                        sp += 1;
                    }
                } else {
                    let tri_count = usize::from(m >> 5);
                    let tri_off = usize::from(m & 0x1F);
                    let start = node.prim_base_idx as usize + tri_off;
                    let end = (start + tri_count).min(bvh.proxies.len());
                    for prim_idx in start..end {
                        let proxy = bvh.proxies[prim_idx];
                        if let Some((t_hit, normal)) =
                            ray_aabb_hit_scalar_ref(origin, inv_dir, proxy.min, proxy.max, max_dist)
                        {
                            out_hits.push((t_hit, prim_idx, normal));
                        }
                    }
                }
            }
        }

        out_hits.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    }

    #[test]
    fn cwbvh8_soa8_slab_exact_parity_edge_cases_and_bench() {
        use std::time::Instant;

        // 1. Edge-case deterministic scene for axis-aligned, inside-box, grazing, and NaN rays.
        let edge_proxies = vec![
            AcousticCanopyProxy::leaf_canopy(
                10,
                Vec3::new(0.0, 2.0, 0.0),
                Vec3::new(2.0, 2.0, 2.0), // [-2..2, 0..4, -2..2]
                0.3,
                0.4,
            ),
            AcousticCanopyProxy::wet_cliff(
                11,
                Vec3::new(5.0, 0.0, -3.0),
                Vec3::new(8.0, 6.0, 3.0),
                0.8,
                0.9,
            ),
            AcousticCanopyProxy::bark_segment(
                12,
                Vec3::new(-6.0, 0.0, 0.0),
                Vec3::new(-6.0, 8.0, 0.0),
                0.5,
            ),
        ];
        let edge_bvh = CanopyCwbvh8::build(&edge_proxies);
        let mut h_opt = Vec::new();

        // Axis-aligned rays (exact inv_dir = ±Inf, incl. -0.0 components):
        let axis_cases = [
            // Direct hits along ±X, ±Y, ±Z
            (Vec3::new(-10.0, 2.0, 0.0), Vec3::new(1.0, 0.0, 0.0), 30.0, true, 3),
            (Vec3::new(10.0, 2.0, 0.0), Vec3::new(-1.0, -0.0, -0.0), 30.0, true, 3),
            (Vec3::new(0.0, 10.0, 0.0), Vec3::new(0.0, -1.0, 0.0), 20.0, true, 1),
            (Vec3::new(0.0, -5.0, 0.0), Vec3::new(-0.0, 1.0, 0.0), 20.0, true, 1),
            (Vec3::new(6.5, 3.0, -10.0), Vec3::new(0.0, 0.0, 1.0), 25.0, true, 1),
            // Narrow miss outside Y=4.0 by 1e-4 with dir.y = 0 (must NOT hit box 10!)
            (Vec3::new(-10.0, 4.0001, 0.0), Vec3::new(1.0, 0.0, 0.0), 30.0, false, 2),
            // Exact face grazing along Y=4.0 with dir.y = 0 (0.0 * Inf = NaN slab boundary)
            (Vec3::new(-10.0, 4.0, 0.0), Vec3::new(1.0, 0.0, 0.0), 30.0, true, 3),
            // Exact edge grazing along (Y=4.0, Z=2.0) with dir = (+1, 0, -0)
            (Vec3::new(-10.0, 4.0, 2.0), Vec3::new(1.0, 0.0, -0.0), 30.0, true, 2),
            // Unbounded max_dist = INFINITY on axis-aligned ray missing everything
            (Vec3::new(-10.0, 50.0, 0.0), Vec3::new(1.0, 0.0, 0.0), f32::INFINITY, false, 0),
            // Unbounded max_dist = INFINITY hitting cliff
            (Vec3::new(6.5, 3.0, -10.0), Vec3::new(0.0, 0.0, 1.0), f32::INFINITY, true, 1),
        ];
        for (o, d, md, expect_any, expect_count) in axis_cases {
            edge_bvh.trace_ray_hits(o, d, md, &mut h_opt);
            assert_eq!(
                h_opt.len(),
                expect_count,
                "axis-aligned ray ({o:?}, {d:?}, {md}) hit count mismatch: {h_opt:?}"
            );
            assert_eq!(edge_bvh.is_occluded(o, d, md), expect_count > 0);
            let closest = edge_bvh.trace_ray_closest(o, d, md);
            assert_eq!(closest.is_some(), expect_count > 0);
            if let Some(c) = closest {
                assert_eq!(c.0, h_opt[0].0);
            }
            if expect_any {
                assert!(!h_opt.is_empty());
            }
        }

        // Origin strictly inside box [-2..2, 0..4, -2..2] => t = 0.0, occluded = true
        for dir in [
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(-0.5, 0.7, 0.5).normalize(),
            Vec3::new(0.0, -1.0, 0.0),
        ] {
            edge_bvh.trace_ray_hits(Vec3::new(0.2, 2.0, -0.3), dir, 20.0, &mut h_opt);
            assert!(!h_opt.is_empty());
            assert_eq!(h_opt[0].0, 0.0, "origin-inside-box must return t=0.0");
            assert!(edge_bvh.is_occluded(Vec3::new(0.2, 2.0, -0.3), dir, 20.0));
            let c = edge_bvh.trace_ray_closest(Vec3::new(0.2, 2.0, -0.3), dir, 20.0);
            assert_eq!(c.unwrap().0, 0.0);
        }

        // Diagonal grazing ray touching corner (2.0, 4.0, 0.0) of box 10
        edge_bvh.trace_ray_hits(
            Vec3::new(1.0, 5.0, 0.0),
            Vec3::new(1.0, -1.0, 0.0).normalize(),
            10.0,
            &mut h_opt,
        );
        assert!(!h_opt.is_empty(), "diagonal corner grazing ray must hit");

        // Regression P1-1: Axis-aligned grazing on min faces (y = 0.0, z = -2.0) produces
        // `0.0 * +Inf = NaN` on the grazing axis; face normal must still be the true entry axis!
        edge_bvh.trace_ray_hits(
            Vec3::new(-10.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            30.0,
            &mut h_opt,
        );
        assert_eq!(h_opt.len(), 3);
        for &(_, _, n) in &h_opt {
            assert_eq!(
                n,
                Vec3::new(-1.0, 0.0, 0.0),
                "y=0.0 axis-aligned grazing must preserve -X entry normal, got {n:?}"
            );
        }
        edge_bvh.trace_ray_hits(
            Vec3::new(-10.0, 2.0, -2.0),
            Vec3::new(1.0, 0.0, 0.0),
            30.0,
            &mut h_opt,
        );
        assert_eq!(h_opt.len(), 2);
        for &(_, _, n) in &h_opt {
            assert_eq!(
                n,
                Vec3::new(-1.0, 0.0, 0.0),
                "z=-2.0 axis-aligned grazing must preserve -X entry normal, got {n:?}"
            );
        }
        edge_bvh.trace_ray_hits(
            Vec3::new(0.0, 2.0, -10.0),
            Vec3::new(0.0, 0.0, 1.0),
            30.0,
            &mut h_opt,
        );
        assert_eq!(h_opt[0].2, Vec3::new(0.0, 0.0, -1.0));

        // Regression P1-2: Near-axis-aligned tiny non-zero components (1e-6, 1e-12, 1e-38)
        // against non-zero-origin multi-level CWBVH8 nodes (no cancellation/overflow false misses
        // or closest-hit false prunes).
        let mut offset_proxies = Vec::new();
        for ix in 0..4u32 {
            for iz in 0..4u32 {
                let c = Vec3::new(100.0 + (ix as f32) * 8.0, 50.0, 200.0 + (iz as f32) * 8.0);
                offset_proxies.push(AcousticCanopyProxy::leaf_canopy(
                    100 + ix * 4 + iz,
                    c,
                    Vec3::new(2.0, 2.0, 2.0),
                    0.3,
                    0.2,
                ));
            }
        }
        let offset_bvh = CanopyCwbvh8::build(&offset_proxies);
        for &eps in &[1e-6_f32, -1e-6, 1e-12, -1e-12, 1e-38, -1e-38] {
            for &y_off in &[48.0_f32, 50.0, 52.0] {
                let origin = Vec3::new(90.0, y_off, 200.0);
                let dir = Vec3::new(1.0, eps, 0.0);
                let max_d = 60.0;
                // Compute brute-force ground truth directly over proxies with exact IEEE inv_dir.
                let inv_d = Vec3::new(1.0 / dir.x, 1.0 / dir.y, 1.0 / dir.z);
                let mut expected = Vec::new();
                for (pidx, p) in offset_bvh.proxies.iter().enumerate() {
                    if let Some((t_hit, n)) = ray_aabb_hit_octant(
                        origin,
                        inv_d,
                        inv_d.x.is_sign_negative(),
                        inv_d.y.is_sign_negative(),
                        inv_d.z.is_sign_negative(),
                        p.min,
                        p.max,
                        max_d,
                    ) {
                        expected.push((t_hit, pidx, n));
                    }
                }
                expected.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

                offset_bvh.trace_ray_hits(origin, dir, max_d, &mut h_opt);
                assert_eq!(
                    h_opt.len(),
                    expected.len(),
                    "near-axis-aligned ray eps={eps:e} y={y_off} hit count mismatch: got={h_opt:?} expected={expected:?}"
                );
                for (a, b) in h_opt.iter().zip(expected.iter()) {
                    assert_eq!(a.1, b.1);
                    assert_eq!(a.0, b.0);
                    assert_eq!(a.2, b.2);
                }
                assert_eq!(
                    offset_bvh.is_occluded(origin, dir, max_d),
                    !expected.is_empty(),
                    "near-axis-aligned occlusion mismatch eps={eps:e} y={y_off}"
                );
                let closest = offset_bvh.trace_ray_closest(origin, dir, max_d);
                assert_eq!(closest.is_some(), !expected.is_empty());
                if let Some(c) = closest {
                    assert_eq!(c.0, expected[0].0);
                    assert_eq!(c.2, expected[0].2);
                }
            }
        }

        // NaN / Inf / non-positive max_dist rays must return 0 hits, None, false without panicking
        let bad_rays = [
            (Vec3::NAN, Vec3::X, 20.0),
            (Vec3::ZERO, Vec3::NAN, 20.0),
            (Vec3::new(f32::INFINITY, 1.0, 0.0), Vec3::X, 20.0),
            (Vec3::ZERO, Vec3::new(0.0, f32::NEG_INFINITY, 0.0), 20.0),
            (Vec3::ZERO, Vec3::X, f32::NAN),
            (Vec3::ZERO, Vec3::X, 0.0),
            (Vec3::ZERO, Vec3::X, -10.0),
        ];
        for (o, d, md) in bad_rays {
            edge_bvh.trace_ray_hits(o, d, md, &mut h_opt);
            assert!(h_opt.is_empty(), "bad ray ({o:?}, {d:?}, {md}) must miss");
            assert!(edge_bvh.trace_ray_closest(o, d, md).is_none());
            assert!(!edge_bvh.is_occluded(o, d, md));
        }

        // 2. Realistic 256-proxy forest grove + 16,384 canopy rays: exact parity + benchmark.
        let mut rng = XorShift64::new(0xC0B0_8888_1234_5678);
        let mut proxies = Vec::with_capacity(256);
        for i in 0..180u32 {
            let x = rng.next_bipolar() * 48.0;
            let z = rng.next_bipolar() * 48.0;
            let y = 4.0 + rng.next_unit() * 14.0;
            let rx = 1.8 + rng.next_unit() * 3.5;
            let ry = 1.2 + rng.next_unit() * 2.4;
            let rz = 1.8 + rng.next_unit() * 3.5;
            proxies.push(AcousticCanopyProxy::leaf_canopy(
                i,
                Vec3::new(x, y, z),
                Vec3::new(rx, ry, rz),
                0.2 + 0.6 * rng.next_unit(),
                0.1 + 0.7 * rng.next_unit(),
            ));
        }
        for i in 180..236u32 {
            let x = rng.next_bipolar() * 46.0;
            let z = rng.next_bipolar() * 46.0;
            let h = 5.0 + rng.next_unit() * 12.0;
            proxies.push(AcousticCanopyProxy::bark_segment(
                i,
                Vec3::new(x, 0.0, z),
                Vec3::new(
                    x + rng.next_bipolar() * 0.4,
                    h,
                    z + rng.next_bipolar() * 0.4,
                ),
                0.2 + rng.next_unit() * 0.4,
            ));
        }
        for i in 236..256u32 {
            let angle = (i as f32) * 0.31415;
            let dist = 28.0 + rng.next_unit() * 18.0;
            let c = Vec3::new(angle.cos() * dist, 6.0, angle.sin() * dist);
            let he = Vec3::new(
                2.5 + rng.next_unit() * 3.0,
                6.0,
                2.5 + rng.next_unit() * 3.0,
            );
            proxies.push(AcousticCanopyProxy::wet_cliff(i, c - he, c + he, 0.7, 0.85));
        }
        let bvh = CanopyCwbvh8::build(&proxies);

        const GOLDEN_ANGLE: f32 = 2.399_963_2;
        let mut rays = Vec::with_capacity(16_384);
        for lp in 0..128 {
            let ox = rng.next_bipolar() * 32.0;
            let oz = rng.next_bipolar() * 32.0;
            let oy = 1.5 + rng.next_unit() * 6.0;
            let origin = Vec3::new(ox, oy, oz);
            for r in 0..128 {
                let t = (r as f32 + 0.5) / 128.0;
                let y = (1.0 - 1.15 * t).clamp(-0.25, 0.99);
                let r_xz = (1.0 - y * y).max(0.0).sqrt();
                let theta = ((r + lp * 7) as f32) * GOLDEN_ANGLE;
                let dir = Vec3::new(r_xz * theta.cos(), y, r_xz * theta.sin()).normalize();
                rays.push((origin, dir, 45.0_f32));
            }
        }

        let mut h_ref = Vec::with_capacity(32);
        let mut max_t_diff = 0.0_f32;
        let mut total_hits = 0usize;
        for &(o, d, md) in &rays {
            trace_ray_hits_scalar_ref(&bvh, o, d, md, &mut h_ref);
            bvh.trace_ray_hits(o, d, md, &mut h_opt);
            assert_eq!(h_ref.len(), h_opt.len(), "hit count mismatch on ({o:?}, {d:?})");
            total_hits += h_opt.len();
            for (a, b) in h_ref.iter().zip(h_opt.iter()) {
                assert_eq!(a.1, b.1, "proxy index mismatch");
                assert_eq!(a.2, b.2, "normal mismatch");
                max_t_diff = max_t_diff.max((a.0 - b.0).abs());
            }
            let closest = bvh.trace_ray_closest(o, d, md);
            assert_eq!(closest.is_some(), !h_ref.is_empty());
            if let Some(c) = closest {
                assert_eq!(c.0, h_ref[0].0);
            }
            assert_eq!(bvh.is_occluded(o, d, md), !h_ref.is_empty());
        }
        assert_eq!(max_t_diff, 0.0, "expected bit-exact t parity");
        assert!(total_hits > 10_000);

        let rounds = if cfg!(debug_assertions) { 1 } else { 5 };
        let mut best_ref = f64::MAX;
        let mut best_hits = f64::MAX;
        let mut best_closest = f64::MAX;
        let mut best_occ = f64::MAX;
        for _ in 0..rounds {
            let mut acc = 0usize;
            let t0 = Instant::now();
            for &(o, d, md) in &rays {
                trace_ray_hits_scalar_ref(
                    &bvh,
                    std::hint::black_box(o),
                    std::hint::black_box(d),
                    md,
                    &mut h_ref,
                );
                acc += h_ref.len();
            }
            std::hint::black_box(acc);
            best_ref = best_ref.min(t0.elapsed().as_secs_f64() * 1e6);

            let mut acc = 0usize;
            let t1 = Instant::now();
            for &(o, d, md) in &rays {
                bvh.trace_ray_hits(
                    std::hint::black_box(o),
                    std::hint::black_box(d),
                    md,
                    &mut h_opt,
                );
                acc += h_opt.len();
            }
            std::hint::black_box(acc);
            best_hits = best_hits.min(t1.elapsed().as_secs_f64() * 1e6);

            let mut acc = 0usize;
            let t2 = Instant::now();
            for &(o, d, md) in &rays {
                if bvh
                    .trace_ray_closest(std::hint::black_box(o), std::hint::black_box(d), md)
                    .is_some()
                {
                    acc += 1;
                }
            }
            std::hint::black_box(acc);
            best_closest = best_closest.min(t2.elapsed().as_secs_f64() * 1e6);

            let mut acc = 0usize;
            let t3 = Instant::now();
            for &(o, d, md) in &rays {
                if bvh.is_occluded(std::hint::black_box(o), std::hint::black_box(d), md) {
                    acc += 1;
                }
            }
            std::hint::black_box(acc);
            best_occ = best_occ.min(t3.elapsed().as_secs_f64() * 1e6);
        }

        println!(
            "[cwbvh8_bench 16384 rays x 256 proxies] hits={total_hits} max_t_diff={max_t_diff:.3e} | \
             B0_scalar={best_ref:.1} us | all_hits={best_hits:.1} us ({:.2}x) | \
             closest={best_closest:.1} us ({:.2}x) | occluded={best_occ:.1} us ({:.2}x)",
            best_ref / best_hits,
            best_ref / best_closest,
            best_ref / best_occ,
        );
    }
}
