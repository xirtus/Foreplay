// SPDX-License-Identifier: MPL-2.0
//! GPU H-PLOC / PLOC++ BVH2 Builder (`foreplay-render::rays_house::gpu_hploc`).
//!
//! Provides:
//! 1. **Uniform & Morton Record Schemas:** [`HplocBuildParams`] (48 B) and
//!    [`HplocMortonEntry`] (8 B), both `#[repr(C)] + Pod + Zeroable` with compile-time
//!    size assertions.
//! 2. **Deterministic CPU Reference:** [`encode_morton3d_10bit`], [`compute_scene_bounds`],
//!    [`build_ploc_bvh2_cpu`] (outputting [`TurboBvhNode`] directly), and
//!    [`compute_bvh2_sah_cost`].
//! 3. **Hardware-Resident `wgpu 30` WGSL Compute Kernels:**
//!    - [`WGSL_HPLOC_MORTON_INIT`]: `@workgroup_size(128)` parallel 30-bit Morton code
//!      generation directly from 32-byte AABB records.
//!    - [`WGSL_HPLOC_CLUSTER_STEP`]: `@workgroup_size(128)` workgroup-cooperative PLOC++
//!      nearest-neighbor search and mutual-merge pass with bounded `var<workgroup>`
//!      (`5,120 B <= 16,384 B`) and strict uniform control flow barriers.
//! 4. **Pipeline Wrapper:** [`GpuHplocPipeline`] with `new`, `encode_build_morton_pass`,
//!    and `encode_cluster_step_pass`.

#![forbid(unsafe_code)]

use bytemuck::{Pod, Zeroable};

use super::pathtracing_turbo::TurboBvhNode;

/// Workgroup size shared by both H-PLOC compute shaders.
pub const HPLOC_WORKGROUP_SIZE: u32 = 128;

/// Default PLOC++ neighbor search radius (in sorted Morton order).
pub const HPLOC_DEFAULT_SEARCH_RADIUS: u32 = 16;

/// Maximum number of triangles allowed in a collapsed PLOC++ BVH2 leaf (matching Turbo).
pub(crate) const PLOC_MAX_LEAF_TRIS: usize = 4;
/// Default SAH internal node traversal cost used during PLOC++ leaf collapsing.
const PLOC_SAH_CT: f32 = 1.0;
/// Default SAH per-primitive intersection cost used during PLOC++ leaf collapsing.
const PLOC_SAH_CI: f32 = 1.2;

/// Uniform parameter block for [`WGSL_HPLOC_MORTON_INIT`] and [`WGSL_HPLOC_CLUSTER_STEP`].
///
/// Exact 48-byte layout matching WGSL `struct HplocBuildParams`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct HplocBuildParams {
    /// Minimum corner of the scene centroid bounding box.
    pub scene_min: [f32; 3],
    /// Inverse maximum extent of the scene centroid bounding box (`0.0` if degenerate).
    pub inv_diag: f32,
    /// Number of input primitive AABBs for Morton initialization.
    pub prim_count: u32,
    /// Number of currently active clusters for a cluster step pass.
    pub active_count: u32,
    /// Half-width search window in sorted Morton order for PLOC++ neighbor search.
    pub search_radius: u32,
    /// Base write offset inside the destination BVH node buffer.
    pub node_write_offset: u32,
    /// Current agglomerative iteration index.
    pub pass_index: u32,
    /// Maximum capacity (in [`TurboBvhNode`] elements) of the destination BVH buffer.
    pub total_node_cap: u32,
    /// Explicit 16-byte struct alignment padding.
    pub _pad: [u32; 2],
}

const _: () = assert!(std::mem::size_of::<HplocBuildParams>() == 48);

/// Compact 8-byte Morton code entry emitted by [`WGSL_HPLOC_MORTON_INIT`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct HplocMortonEntry {
    /// 30-bit interleaved Morton code (`x << 2 | y << 1 | z`, 10 bits per axis).
    pub morton_code: u32,
    /// Original primitive index into the source AABB array.
    pub prim_index: u32,
}

const _: () = assert!(std::mem::size_of::<HplocMortonEntry>() == 8);

/// Expand a 10-bit integer into 30 bits by inserting two zero bits between each bit.
#[inline]
#[must_use]
const fn expand_bits_10(mut v: u32) -> u32 {
    v &= 0x0000_03ff;
    v = (v | (v << 16)) & 0x0300_00ff;
    v = (v | (v << 8)) & 0x0300_f00f;
    v = (v | (v << 4)) & 0x030c_30c3;
    v = (v | (v << 2)) & 0x0924_9249;
    v
}

/// Deterministic 30-bit 3D Morton encoder (10 bits per axis, bit-exact with
/// [`WGSL_HPLOC_MORTON_INIT`]).
///
/// Non-finite inputs or non-positive `inv_diag` safely collapse to `0`.
#[inline]
#[must_use]
pub fn encode_morton3d_10bit(p: [f32; 3], scene_min: [f32; 3], inv_diag: f32) -> u32 {
    if !inv_diag.is_finite() || inv_diag <= 0.0 {
        return 0;
    }
    let q = |axis: usize| -> u32 {
        let pv = p[axis];
        let mv = scene_min[axis];
        if !pv.is_finite() || !mv.is_finite() {
            return 0;
        }
        let norm = ((pv - mv) * inv_diag).clamp(0.0, 1.0);
        (norm * 1023.0).floor().clamp(0.0, 1023.0) as u32
    };
    let xx = expand_bits_10(q(0));
    let yy = expand_bits_10(q(1));
    let zz = expand_bits_10(q(2));
    (xx << 2) | (yy << 1) | zz
}

/// Compute centroid bounding box minimum corner and inverse max-axis extent for a slice of AABBs.
#[must_use]
pub fn compute_scene_bounds(aabbs: &[([f32; 3], [f32; 3])]) -> ([f32; 3], f32) {
    if aabbs.is_empty() {
        return ([0.0; 3], 0.0);
    }
    let mut cmin = [f32::INFINITY; 3];
    let mut cmax = [f32::NEG_INFINITY; 3];
    for &(bmin, bmax) in aabbs {
        for axis in 0..3 {
            let c = 0.5 * (bmin[axis] + bmax[axis]);
            if c.is_finite() {
                cmin[axis] = cmin[axis].min(c);
                cmax[axis] = cmax[axis].max(c);
            }
        }
    }
    if !cmin[0].is_finite() || !cmax[0].is_finite() {
        return ([0.0; 3], 0.0);
    }
    let ext = (cmax[0] - cmin[0])
        .max(cmax[1] - cmin[1])
        .max(cmax[2] - cmin[2]);
    let inv_diag = if ext > 1e-6 && ext.is_finite() {
        1.0 / ext
    } else {
        0.0
    };
    (cmin, inv_diag)
}

#[inline]
fn union_min_max(
    a_min: [f32; 3],
    a_max: [f32; 3],
    b_min: [f32; 3],
    b_max: [f32; 3],
) -> ([f32; 3], [f32; 3]) {
    (
        [
            a_min[0].min(b_min[0]),
            a_min[1].min(b_min[1]),
            a_min[2].min(b_min[2]),
        ],
        [
            a_max[0].max(b_max[0]),
            a_max[1].max(b_max[1]),
            a_max[2].max(b_max[2]),
        ],
    )
}

#[inline]
fn surface_area(bmin: [f32; 3], bmax: [f32; 3]) -> f32 {
    let dx = (bmax[0] - bmin[0]).max(0.0);
    let dy = (bmax[1] - bmin[1]).max(0.0);
    let dz = (bmax[2] - bmin[2]).max(0.0);
    2.0 * (dx * dy + dy * dz + dz * dx)
}

#[inline]
fn node_bounds(node: &TurboBvhNode) -> ([f32; 3], [f32; 3]) {
    (
        [node.min_left[0], node.min_left[1], node.min_left[2]],
        [node.max_count[0], node.max_count[1], node.max_count[2]],
    )
}

/// In-place bottom-up BVH2 treelet rotation pass (Kensler 2008 / Bittner et al. 2013).
///
/// For every internal node `P` with children `(L, R)` and optional grandchildren
/// `(LL, LR)` / `(RL, RR)`, evaluates the 6 exact SAH-delta rotations (`R1..R6`):
/// - `R1` (`R ↔ LL`): only `L` changes to `(R, LR)`, `ΔSA = SA(R ∪ LR) - SA(L)`
/// - `R2` (`R ↔ LR`): only `L` changes to `(LL, R)`, `ΔSA = SA(LL ∪ R) - SA(L)`
/// - `R3` (`L ↔ RL`): only `R` changes to `(L, RR)`, `ΔSA = SA(L ∪ RR) - SA(R)`
/// - `R4` (`L ↔ RR`): only `R` changes to `(RL, L)`, `ΔSA = SA(RL ∪ L) - SA(R)`
/// - `R5` (`LL ↔ RL`): `ΔSA = SA(RL ∪ LR) + SA(LL ∪ RR) - (SA(L) + SA(R))`
/// - `R6` (`LL ↔ RR`): `ΔSA = SA(RR ∪ LR) + SA(RL ∪ LL) - (SA(L) + SA(R))`
///
/// Leaves keep `tri_count() == 1` and `left_or_first() == original_aabb_index`.
/// Total node count (`2 * N - 1`), root index (`0`), and contiguous `(left, left + 1)`
/// child layout are preserved verbatim with zero heap allocations.
fn optimize_bvh2_rotations(nodes: &mut [TurboBvhNode], max_passes: usize) {
    let len = nodes.len();
    if len < 5 {
        return;
    }

    for _ in 0..max_passes {
        let mut changed = false;
        // PLOC++ appends child pairs bottom-up before parents and places the root at 0.
        // Visiting 1..len then 0 sweeps children before parents in a single linear pass.
        for k in 0..len {
            let p_idx = if k + 1 == len { 0 } else { k + 1 };
            let parent = nodes[p_idx];
            if parent.is_leaf() {
                continue;
            }
            let left_idx = parent.left_or_first() as usize;
            let right_idx = left_idx + 1;
            if right_idx >= len {
                continue;
            }

            let l_node = nodes[left_idx];
            let r_node = nodes[right_idx];
            let (lmin, lmax) = node_bounds(&l_node);
            let (rmin, rmax) = node_bounds(&r_node);
            let sa_l = surface_area(lmin, lmax);
            let sa_r = surface_area(rmin, rmax);
            let eps = 1e-6 * (sa_l + sa_r).max(1.0);
            let mut best_delta = -eps;
            let mut best_rot = 0u8;

            let l_int = !l_node.is_leaf();
            let r_int = !r_node.is_leaf();
            let l_ch = l_node.left_or_first() as usize;
            let r_ch = r_node.left_or_first() as usize;

            if l_int && l_ch + 1 < len {
                let (ll_min, ll_max) = node_bounds(&nodes[l_ch]);
                let (lr_min, lr_max) = node_bounds(&nodes[l_ch + 1]);

                let (u1_min, u1_max) = union_min_max(rmin, rmax, lr_min, lr_max);
                let d1 = surface_area(u1_min, u1_max) - sa_l;
                if d1 < best_delta {
                    best_delta = d1;
                    best_rot = 1;
                }

                let (u2_min, u2_max) = union_min_max(ll_min, ll_max, rmin, rmax);
                let d2 = surface_area(u2_min, u2_max) - sa_l;
                if d2 < best_delta {
                    best_delta = d2;
                    best_rot = 2;
                }
            }

            if r_int && r_ch + 1 < len {
                let (rl_min, rl_max) = node_bounds(&nodes[r_ch]);
                let (rr_min, rr_max) = node_bounds(&nodes[r_ch + 1]);

                let (u3_min, u3_max) = union_min_max(lmin, lmax, rr_min, rr_max);
                let d3 = surface_area(u3_min, u3_max) - sa_r;
                if d3 < best_delta {
                    best_delta = d3;
                    best_rot = 3;
                }

                let (u4_min, u4_max) = union_min_max(rl_min, rl_max, lmin, lmax);
                let d4 = surface_area(u4_min, u4_max) - sa_r;
                if d4 < best_delta {
                    best_delta = d4;
                    best_rot = 4;
                }
            }

            if l_int && r_int && l_ch + 1 < len && r_ch + 1 < len {
                let (ll_min, ll_max) = node_bounds(&nodes[l_ch]);
                let (lr_min, lr_max) = node_bounds(&nodes[l_ch + 1]);
                let (rl_min, rl_max) = node_bounds(&nodes[r_ch]);
                let (rr_min, rr_max) = node_bounds(&nodes[r_ch + 1]);

                let (l5_min, l5_max) = union_min_max(rl_min, rl_max, lr_min, lr_max);
                let (r5_min, r5_max) = union_min_max(ll_min, ll_max, rr_min, rr_max);
                let d5 = (surface_area(l5_min, l5_max) + surface_area(r5_min, r5_max))
                    - (sa_l + sa_r);
                if d5 < best_delta {
                    best_delta = d5;
                    best_rot = 5;
                }

                let (l6_min, l6_max) = union_min_max(rr_min, rr_max, lr_min, lr_max);
                let (r6_min, r6_max) = union_min_max(rl_min, rl_max, ll_min, ll_max);
                let d6 = (surface_area(l6_min, l6_max) + surface_area(r6_min, r6_max))
                    - (sa_l + sa_r);
                if d6 < best_delta {
                    best_rot = 6;
                }
            }

            if best_rot == 0 {
                continue;
            }
            changed = true;
            match best_rot {
                1 => {
                    let ll = nodes[l_ch];
                    let (lr_min, lr_max) = node_bounds(&nodes[l_ch + 1]);
                    let (umin, umax) = union_min_max(rmin, rmax, lr_min, lr_max);
                    nodes[l_ch] = r_node;
                    nodes[right_idx] = ll;
                    nodes[left_idx] = TurboBvhNode {
                        min_left: [umin[0], umin[1], umin[2], f32::from_bits(l_ch as u32)],
                        max_count: [umax[0], umax[1], umax[2], f32::from_bits(0u32)],
                    };
                }
                2 => {
                    let lr = nodes[l_ch + 1];
                    let (ll_min, ll_max) = node_bounds(&nodes[l_ch]);
                    let (umin, umax) = union_min_max(ll_min, ll_max, rmin, rmax);
                    nodes[l_ch + 1] = r_node;
                    nodes[right_idx] = lr;
                    nodes[left_idx] = TurboBvhNode {
                        min_left: [umin[0], umin[1], umin[2], f32::from_bits(l_ch as u32)],
                        max_count: [umax[0], umax[1], umax[2], f32::from_bits(0u32)],
                    };
                }
                3 => {
                    let rl = nodes[r_ch];
                    let (rr_min, rr_max) = node_bounds(&nodes[r_ch + 1]);
                    let (umin, umax) = union_min_max(lmin, lmax, rr_min, rr_max);
                    nodes[r_ch] = l_node;
                    nodes[left_idx] = rl;
                    nodes[right_idx] = TurboBvhNode {
                        min_left: [umin[0], umin[1], umin[2], f32::from_bits(r_ch as u32)],
                        max_count: [umax[0], umax[1], umax[2], f32::from_bits(0u32)],
                    };
                }
                4 => {
                    let rr = nodes[r_ch + 1];
                    let (rl_min, rl_max) = node_bounds(&nodes[r_ch]);
                    let (umin, umax) = union_min_max(rl_min, rl_max, lmin, lmax);
                    nodes[r_ch + 1] = l_node;
                    nodes[left_idx] = rr;
                    nodes[right_idx] = TurboBvhNode {
                        min_left: [umin[0], umin[1], umin[2], f32::from_bits(r_ch as u32)],
                        max_count: [umax[0], umax[1], umax[2], f32::from_bits(0u32)],
                    };
                }
                5 => {
                    let ll = nodes[l_ch];
                    let rl = nodes[r_ch];
                    let (lr_min, lr_max) = node_bounds(&nodes[l_ch + 1]);
                    let (rr_min, rr_max) = node_bounds(&nodes[r_ch + 1]);
                    let (rl_min, rl_max) = node_bounds(&rl);
                    let (ll_min, ll_max) = node_bounds(&ll);
                    let (lmin2, lmax2) = union_min_max(rl_min, rl_max, lr_min, lr_max);
                    let (rmin2, rmax2) = union_min_max(ll_min, ll_max, rr_min, rr_max);
                    nodes[l_ch] = rl;
                    nodes[r_ch] = ll;
                    nodes[left_idx] = TurboBvhNode {
                        min_left: [lmin2[0], lmin2[1], lmin2[2], f32::from_bits(l_ch as u32)],
                        max_count: [lmax2[0], lmax2[1], lmax2[2], f32::from_bits(0u32)],
                    };
                    nodes[right_idx] = TurboBvhNode {
                        min_left: [rmin2[0], rmin2[1], rmin2[2], f32::from_bits(r_ch as u32)],
                        max_count: [rmax2[0], rmax2[1], rmax2[2], f32::from_bits(0u32)],
                    };
                }
                6 => {
                    let ll = nodes[l_ch];
                    let rr = nodes[r_ch + 1];
                    let (lr_min, lr_max) = node_bounds(&nodes[l_ch + 1]);
                    let (rl_min, rl_max) = node_bounds(&nodes[r_ch]);
                    let (rr_min, rr_max) = node_bounds(&rr);
                    let (ll_min, ll_max) = node_bounds(&ll);
                    let (lmin2, lmax2) = union_min_max(rr_min, rr_max, lr_min, lr_max);
                    let (rmin2, rmax2) = union_min_max(rl_min, rl_max, ll_min, ll_max);
                    nodes[l_ch] = rr;
                    nodes[r_ch + 1] = ll;
                    nodes[left_idx] = TurboBvhNode {
                        min_left: [lmin2[0], lmin2[1], lmin2[2], f32::from_bits(l_ch as u32)],
                        max_count: [lmax2[0], lmax2[1], lmax2[2], f32::from_bits(0u32)],
                    };
                    nodes[right_idx] = TurboBvhNode {
                        min_left: [rmin2[0], rmin2[1], rmin2[2], f32::from_bits(r_ch as u32)],
                        max_count: [rmax2[0], rmax2[1], rmax2[2], f32::from_bits(0u32)],
                    };
                }
                _ => {}
            }
        }
        if !changed {
            break;
        }
    }
}

/// Exact bottom-up SAH leaf-collapse pass for a compacted BVH2 rooted at index `0`.
///
/// Evaluates every internal node in iterative post-order and collapses its subtree into a
/// single leaf (up to `max_leaf_tris`) strictly whenever:
/// `SA(node) * ci * total_tris <= SA(node) * ct + cost(left) + cost(right)`.
///
/// Re-packs `nodes` compactly (preserving root index `0` and contiguous `(left, left + 1)`
/// internal child pairs) and writes leaf triangle slices into `reordered_tris` as an exact
/// permutation of the input primitives.
fn collapse_bvh2_leaves(
    nodes: &mut Vec<TurboBvhNode>,
    reordered_tris: &mut Vec<u32>,
    max_leaf_tris: usize,
    ct: f32,
    ci: f32,
) {
    let len = nodes.len();
    if len <= 1 || max_leaf_tris <= 1 {
        return;
    }

    // Build iterative post-order traversal (children before parents, root 0 last).
    let mut post_order = Vec::with_capacity(len);
    let mut visit = vec![(0usize, false)];
    while let Some((idx, expanded)) = visit.pop() {
        let node = nodes[idx];
        if expanded || node.is_leaf() {
            post_order.push(idx);
        } else {
            let left = node.left_or_first() as usize;
            let right = left + 1;
            visit.push((idx, true));
            if right < len {
                visit.push((right, false));
            }
            if left < len {
                visit.push((left, false));
            }
        }
    }

    let mut tri_counts = vec![0usize; len];
    let mut subtree_cost = vec![0.0f32; len];
    let mut collapse = vec![false; len];

    for idx in post_order {
        let node = nodes[idx];
        let (nmin, nmax) = node_bounds(&node);
        let sa = surface_area(nmin, nmax);
        if node.is_leaf() {
            let cnt = node.tri_count() as usize;
            tri_counts[idx] = cnt;
            subtree_cost[idx] = sa * ci * (cnt as f32);
        } else {
            let left = node.left_or_first() as usize;
            let right = left + 1;
            let cnt = tri_counts[left] + tri_counts[right];
            let keep_cost = sa * ct + subtree_cost[left] + subtree_cost[right];
            let leaf_cost = sa * ci * (cnt as f32);
            if cnt <= max_leaf_tris && leaf_cost <= keep_cost {
                collapse[idx] = true;
                subtree_cost[idx] = leaf_cost;
            } else {
                subtree_cost[idx] = keep_cost;
            }
            tri_counts[idx] = cnt;
        }
    }

    // Skip reallocation if no internal node benefits from collapsing.
    if !collapse.iter().any(|&c| c) {
        return;
    }

    let mut new_nodes: Vec<TurboBvhNode> = Vec::with_capacity(len);
    let mut new_tris: Vec<u32> = Vec::with_capacity(reordered_tris.len());
    new_nodes.push(TurboBvhNode::default());

    let mut work: Vec<(usize, usize)> = vec![(0, 0)];
    let mut gather: Vec<usize> = Vec::with_capacity(max_leaf_tris * 2);

    while let Some((old_idx, new_idx)) = work.pop() {
        let node = nodes[old_idx];
        let (bmin, bmax) = node_bounds(&node);
        if node.is_leaf() || collapse[old_idx] {
            let first_out = new_tris.len() as u32;
            gather.clear();
            gather.push(old_idx);
            while let Some(g_idx) = gather.pop() {
                let g_node = nodes[g_idx];
                if g_node.is_leaf() {
                    let g_first = g_node.left_or_first() as usize;
                    let g_count = g_node.tri_count() as usize;
                    new_tris.extend_from_slice(&reordered_tris[g_first..g_first + g_count]);
                } else {
                    let g_left = g_node.left_or_first() as usize;
                    gather.push(g_left + 1);
                    gather.push(g_left);
                }
            }
            let cnt_out = (new_tris.len() as u32) - first_out;
            new_nodes[new_idx] = TurboBvhNode {
                min_left: [bmin[0], bmin[1], bmin[2], f32::from_bits(first_out)],
                max_count: [bmax[0], bmax[1], bmax[2], f32::from_bits(cnt_out)],
            };
        } else {
            let old_left = node.left_or_first() as usize;
            let old_right = old_left + 1;
            let new_left = new_nodes.len();
            new_nodes.push(TurboBvhNode::default());
            new_nodes.push(TurboBvhNode::default());
            new_nodes[new_idx] = TurboBvhNode {
                min_left: [bmin[0], bmin[1], bmin[2], f32::from_bits(new_left as u32)],
                max_count: [bmax[0], bmax[1], bmax[2], f32::from_bits(0u32)],
            };
            work.push((old_right, new_left + 1));
            work.push((old_left, new_left));
        }
    }

    *nodes = new_nodes;
    *reordered_tris = new_tris;
}

fn build_ploc_bvh2_cpu_with_collapse(
    aabbs: &[([f32; 3], [f32; 3])],
    search_radius: u32,
    max_leaf_tris: usize,
    ct: f32,
    ci: f32,
) -> (Vec<TurboBvhNode>, Vec<u32>) {
    let n = aabbs.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    if n == 1 {
        let (bmin, bmax) = aabbs[0];
        return (
            vec![TurboBvhNode {
                min_left: [bmin[0], bmin[1], bmin[2], f32::from_bits(0u32)],
                max_count: [bmax[0], bmax[1], bmax[2], f32::from_bits(1u32)],
            }],
            vec![0u32],
        );
    }

    let (scene_min, inv_diag) = compute_scene_bounds(aabbs);
    let mut entries: Vec<HplocMortonEntry> = aabbs
        .iter()
        .enumerate()
        .map(|(idx, &(bmin, bmax))| {
            let centroid = [
                0.5 * (bmin[0] + bmax[0]),
                0.5 * (bmin[1] + bmax[1]),
                0.5 * (bmin[2] + bmax[2]),
            ];
            HplocMortonEntry {
                morton_code: encode_morton3d_10bit(centroid, scene_min, inv_diag),
                prim_index: idx as u32,
            }
        })
        .collect();

    // Tie-break colliding 10-bit Morton buckets by AABB surface area so large terrain/water
    // triangles do not interleave randomly inside dense foliage/rock clusters.
    entries.sort_unstable_by(|a, b| {
        a.morton_code
            .cmp(&b.morton_code)
            .then_with(|| {
                let (amin, amax) = aabbs[a.prim_index as usize];
                let (bmin, bmax) = aabbs[b.prim_index as usize];
                surface_area(amin, amax).total_cmp(&surface_area(bmin, bmax))
            })
            .then_with(|| a.prim_index.cmp(&b.prim_index))
    });

    let mut active: Vec<TurboBvhNode> = entries
        .iter()
        .map(|e| {
            let (bmin, bmax) = aabbs[e.prim_index as usize];
            TurboBvhNode {
                min_left: [bmin[0], bmin[1], bmin[2], f32::from_bits(e.prim_index)],
                max_count: [bmax[0], bmax[1], bmax[2], f32::from_bits(1u32)],
            }
        })
        .collect();

    // Index 0 is reserved permanently for the root; internal child pairs start at index 1.
    let mut nodes: Vec<TurboBvhNode> = Vec::with_capacity(2 * n - 1);
    nodes.push(TurboBvhNode::default());

    let radius = (search_radius.max(1)) as usize;
    let mut nearest: Vec<usize> = Vec::with_capacity(n);
    let mut next_active: Vec<TurboBvhNode> = Vec::with_capacity(n);

    while active.len() > 1 {
        let count = active.len();
        nearest.clear();
        nearest.resize(count, 0);

        for i in 0..count {
            let (ai_min, ai_max) = node_bounds(&active[i]);
            let lo = i.saturating_sub(radius);
            let hi = (i + radius + 1).min(count);
            let mut best_j = if i > 0 { i - 1 } else { 1 };
            let mut best_area = f32::INFINITY;

            for j in lo..hi {
                if j == i {
                    continue;
                }
                let (aj_min, aj_max) = node_bounds(&active[j]);
                let (umin, umax) = union_min_max(ai_min, ai_max, aj_min, aj_max);
                let area = surface_area(umin, umax);
                if area < best_area || (area == best_area && j < best_j) {
                    best_area = area;
                    best_j = j;
                }
            }
            nearest[i] = best_j;
        }

        next_active.clear();
        let mut merged_any = false;

        for i in 0..count {
            let nn = nearest[i];
            if nearest[nn] == i {
                if i < nn {
                    let left_node = active[i];
                    let right_node = active[nn];
                    let (lmin, lmax) = node_bounds(&left_node);
                    let (rmin, rmax) = node_bounds(&right_node);
                    let (umin, umax) = union_min_max(lmin, lmax, rmin, rmax);

                    let left_idx = nodes.len() as u32;
                    nodes.push(left_node);
                    nodes.push(right_node);

                    next_active.push(TurboBvhNode {
                        min_left: [umin[0], umin[1], umin[2], f32::from_bits(left_idx)],
                        max_count: [umax[0], umax[1], umax[2], f32::from_bits(0u32)],
                    });
                    merged_any = true;
                }
            } else {
                next_active.push(active[i]);
            }
        }

        // Guaranteed termination even on adversarial ties.
        if !merged_any {
            let mut i = 0;
            while i + 1 < count {
                let left_node = active[i];
                let right_node = active[i + 1];
                let (lmin, lmax) = node_bounds(&left_node);
                let (rmin, rmax) = node_bounds(&right_node);
                let (umin, umax) = union_min_max(lmin, lmax, rmin, rmax);

                let left_idx = nodes.len() as u32;
                nodes.push(left_node);
                nodes.push(right_node);

                next_active.push(TurboBvhNode {
                    min_left: [umin[0], umin[1], umin[2], f32::from_bits(left_idx)],
                    max_count: [umax[0], umax[1], umax[2], f32::from_bits(0u32)],
                });
                i += 2;
            }
            if i < count {
                next_active.push(active[i]);
            }
        }

        std::mem::swap(&mut active, &mut next_active);
    }

    nodes[0] = active[0];
    optimize_bvh2_rotations(&mut nodes, 4);

    let mut reordered_tris: Vec<u32> = (0..n as u32).collect();
    if max_leaf_tris > 1 {
        collapse_bvh2_leaves(&mut nodes, &mut reordered_tris, max_leaf_tris, ct, ci);
    }
    (nodes, reordered_tris)
}

/// Deterministic CPU PLOC / PLOC++ agglomerative BVH2 builder with bottom-up SAH
/// leaf collapsing (up to `4` primitives per leaf, matching Turbo).
///
/// Emits GPU-ready [`TurboBvhNode`] storage where:
/// - Root is always stored at index `0` (when `aabbs` is non-empty).
/// - Internal nodes have `tri_count() == 0`, left child at `left_or_first()`,
///   and right child contiguously at `left_or_first() + 1`.
/// - Leaf nodes have `1 <= tri_count() <= 4`.
#[must_use]
pub fn build_ploc_bvh2_cpu(
    aabbs: &[([f32; 3], [f32; 3])],
    search_radius: u32,
) -> Vec<TurboBvhNode> {
    build_ploc_bvh2_cpu_with_collapse(
        aabbs,
        search_radius,
        PLOC_MAX_LEAF_TRIS,
        PLOC_SAH_CT,
        PLOC_SAH_CI,
    )
    .0
}

/// Evaluate expected SAH traversal cost of a BVH2 rooted at index `0`.
///
/// `ct` is the node traversal cost (e.g. `1.0`) and `ci` is the per-primitive
/// intersection cost (e.g. `1.2`).
#[must_use]
pub fn compute_bvh2_sah_cost(nodes: &[TurboBvhNode], ct: f32, ci: f32) -> f32 {
    if nodes.is_empty() {
        return 0.0;
    }
    let (rmin, rmax) = node_bounds(&nodes[0]);
    let root_area = surface_area(rmin, rmax);
    if !root_area.is_finite() || root_area <= 1e-12 {
        return 0.0;
    }
    let mut cost = 0.0f32;
    for node in nodes {
        let (nmin, nmax) = node_bounds(node);
        let sa_ratio = surface_area(nmin, nmax) / root_area;
        if node.is_leaf() {
            cost += sa_ratio * ci * (node.tri_count() as f32);
        } else {
            cost += sa_ratio * ct;
        }
    }
    cost
}

/// `wgpu 30` WGSL compute shader generating 30-bit Morton codes from 32-byte AABBs.
///
/// - Workgroup size: `(128, 1, 1)`
/// - Storage buffers: `2` (`<= 8`)
/// - Workgroup memory: `0 B`
pub const WGSL_HPLOC_MORTON_INIT: &str = r#"
struct HplocBuildParams {
    scene_min: vec3<f32>,
    inv_diag: f32,
    prim_count: u32,
    active_count: u32,
    search_radius: u32,
    node_write_offset: u32,
    pass_index: u32,
    total_node_cap: u32,
    pad0: u32,
    pad1: u32,
};

struct TurboBvhNode {
    min_left: vec4<f32>,
    max_count: vec4<f32>,
};

struct HplocMortonEntry {
    morton_code: u32,
    prim_index: u32,
};

@group(0) @binding(0) var<uniform> params: HplocBuildParams;
@group(0) @binding(1) var<storage, read> prim_aabbs: array<TurboBvhNode>;
@group(0) @binding(2) var<storage, read_write> morton_out: array<HplocMortonEntry>;

fn expand_bits_10(value_in: u32) -> u32 {
    var v: u32 = value_in & 0x000003ffu;
    v = (v | (v << 16u)) & 0x030000ffu;
    v = (v | (v << 8u)) & 0x0300f00fu;
    v = (v | (v << 4u)) & 0x030c30c3u;
    v = (v | (v << 2u)) & 0x09249249u;
    return v;
}

fn quantize_10bit(coord: f32, min_val: f32, inv_diag: f32) -> u32 {
    let norm = clamp((coord - min_val) * inv_diag, 0.0, 1.0);
    let scaled = clamp(floor(norm * 1023.0), 0.0, 1023.0);
    return u32(scaled);
}

fn encode_morton3d_10bit(p: vec3<f32>, scene_min: vec3<f32>, inv_diag: f32) -> u32 {
    if (inv_diag <= 0.0) {
        return 0u;
    }
    let xx = expand_bits_10(quantize_10bit(p.x, scene_min.x, inv_diag));
    let yy = expand_bits_10(quantize_10bit(p.y, scene_min.y, inv_diag));
    let zz = expand_bits_10(quantize_10bit(p.z, scene_min.z, inv_diag));
    return (xx << 2u) | (yy << 1u) | zz;
}

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.prim_count) {
        return;
    }
    let aabb = prim_aabbs[idx];
    let centroid = 0.5 * (aabb.min_left.xyz + aabb.max_count.xyz);
    let code = encode_morton3d_10bit(centroid, params.scene_min, params.inv_diag);
    morton_out[idx] = HplocMortonEntry(code, idx);
}
"#;

/// `wgpu 30` WGSL compute shader performing one workgroup-cooperative PLOC++ nearest-neighbor
/// search and mutual-merge step.
///
/// - Workgroup size: `(128, 1, 1)`
/// - Storage buffers: `4` (`<= 8`)
/// - Workgroup memory: `5,120 B` (`<= 16,384 B`)
/// - Strict uniform control flow around every `workgroupBarrier()`.
pub const WGSL_HPLOC_CLUSTER_STEP: &str = r#"
struct HplocBuildParams {
    scene_min: vec3<f32>,
    inv_diag: f32,
    prim_count: u32,
    active_count: u32,
    search_radius: u32,
    node_write_offset: u32,
    pass_index: u32,
    total_node_cap: u32,
    pad0: u32,
    pad1: u32,
};

struct TurboBvhNode {
    min_left: vec4<f32>,
    max_count: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: HplocBuildParams;
@group(0) @binding(1) var<storage, read> clusters_in: array<TurboBvhNode>;
@group(0) @binding(2) var<storage, read_write> clusters_out: array<TurboBvhNode>;
@group(0) @binding(3) var<storage, read_write> bvh_nodes: array<TurboBvhNode>;
@group(0) @binding(4) var<storage, read_write> out_counters: array<atomic<u32>, 2>;

var<workgroup> wg_min: array<vec4<f32>, 128>;
var<workgroup> wg_max: array<vec4<f32>, 128>;
var<workgroup> wg_nn: array<u32, 128>;
var<workgroup> wg_active: array<u32, 128>;

const INVALID_NN: u32 = 0xffffffffu;

fn aabb_surface_area(bmin: vec3<f32>, bmax: vec3<f32>) -> f32 {
    let e = max(bmax - bmin, vec3<f32>(0.0));
    return 2.0 * (e.x * e.y + e.y * e.z + e.z * e.x);
}

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(local_invocation_id) lid_vec: vec3<u32>,
    @builtin(global_invocation_id) gid_vec: vec3<u32>,
) {
    let lid = lid_vec.x;
    let gid = gid_vec.x;
    let is_active = gid < params.active_count;

    if (is_active) {
        let node = clusters_in[gid];
        wg_min[lid] = node.min_left;
        wg_max[lid] = node.max_count;
        wg_active[lid] = 1u;
    } else {
        wg_min[lid] = vec4<f32>(0.0);
        wg_max[lid] = vec4<f32>(0.0);
        wg_active[lid] = 0u;
    }
    wg_nn[lid] = INVALID_NN;

    workgroupBarrier();

    let radius = max(params.search_radius, 1u);
    let my_min = wg_min[lid].xyz;
    let my_max = wg_max[lid].xyz;
    let lo = select(0u, lid - radius, lid > radius);
    let hi = min(lid + radius, 127u);

    var best_j: u32 = INVALID_NN;
    var best_area: f32 = 3.402823466e+38;

    if (is_active) {
        for (var j: u32 = lo; j <= hi; j = j + 1u) {
            if (j == lid || wg_active[j] == 0u) {
                continue;
            }
            let umin = min(my_min, wg_min[j].xyz);
            let umax = max(my_max, wg_max[j].xyz);
            let area = aabb_surface_area(umin, umax);
            if (area < best_area || (area == best_area && j < best_j)) {
                best_area = area;
                best_j = j;
            }
        }
        wg_nn[lid] = best_j;
    }

    workgroupBarrier();

    if (is_active) {
        let nn = wg_nn[lid];
        let is_mutual = (nn < 128u) && (wg_nn[nn] == lid);
        if (is_mutual) {
            if (lid < nn) {
                let left_node = TurboBvhNode(wg_min[lid], wg_max[lid]);
                let right_node = TurboBvhNode(wg_min[nn], wg_max[nn]);
                let umin = min(left_node.min_left.xyz, right_node.min_left.xyz);
                let umax = max(left_node.max_count.xyz, right_node.max_count.xyz);

                let local_pair_idx = atomicAdd(&out_counters[0], 2u);
                let left_idx = params.node_write_offset + local_pair_idx;
                if (left_idx + 1u < params.total_node_cap) {
                    bvh_nodes[left_idx] = left_node;
                    bvh_nodes[left_idx + 1u] = right_node;
                }

                let out_slot = atomicAdd(&out_counters[1], 1u);
                if (out_slot < params.active_count) {
                    clusters_out[out_slot] = TurboBvhNode(
                        vec4<f32>(umin, bitcast<f32>(left_idx)),
                        vec4<f32>(umax, bitcast<f32>(0u)),
                    );
                }
            }
        } else {
            let out_slot = atomicAdd(&out_counters[1], 1u);
            if (out_slot < params.active_count) {
                clusters_out[out_slot] = TurboBvhNode(wg_min[lid], wg_max[lid]);
            }
        }
    }
}
"#;

/// Validate both H-PLOC WGSL compute shaders with `wgpu::naga::valid::Validator::all()`.
pub fn validate_wgsl_hploc() -> Result<(), String> {
    use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

    for (name, src) in [
        ("WGSL_HPLOC_MORTON_INIT", WGSL_HPLOC_MORTON_INIT),
        ("WGSL_HPLOC_CLUSTER_STEP", WGSL_HPLOC_CLUSTER_STEP),
    ] {
        let module = wgpu::naga::front::wgsl::parse_str(src)
            .map_err(|e| format!("{name} parse failed: {e}"))?;
        let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
        validator
            .validate(&module)
            .map_err(|e| format!("{name} validation failed: {e}"))?;
    }
    Ok(())
}

/// GPU-resident `wgpu 30` pipeline bundle for H-PLOC Morton initialization and clustering steps.
#[derive(Debug)]
pub struct GpuHplocPipeline {
    morton_pipeline: wgpu::ComputePipeline,
    morton_bgl: wgpu::BindGroupLayout,
    cluster_pipeline: wgpu::ComputePipeline,
    cluster_bgl: wgpu::BindGroupLayout,
}

impl GpuHplocPipeline {
    /// Compile both H-PLOC compute pipelines on `device`.
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Self {
        let morton_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hploc_morton_bgl"),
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
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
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
        let morton_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hploc_morton_wgsl"),
            source: wgpu::ShaderSource::Wgsl(WGSL_HPLOC_MORTON_INIT.into()),
        });
        let morton_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hploc_morton_pl"),
            bind_group_layouts: &[Some(&morton_bgl)],
            immediate_size: 0,
        });
        let morton_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("hploc_morton_pipe"),
            layout: Some(&morton_layout),
            module: &morton_module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let cluster_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hploc_cluster_bgl"),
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
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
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
        let cluster_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hploc_cluster_wgsl"),
            source: wgpu::ShaderSource::Wgsl(WGSL_HPLOC_CLUSTER_STEP.into()),
        });
        let cluster_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hploc_cluster_pl"),
            bind_group_layouts: &[Some(&cluster_bgl)],
            immediate_size: 0,
        });
        let cluster_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("hploc_cluster_pipe"),
            layout: Some(&cluster_layout),
            module: &cluster_module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        Self {
            morton_pipeline,
            morton_bgl,
            cluster_pipeline,
            cluster_bgl,
        }
    }

    /// Create a reusable `BindGroup` for [`Self::encode_build_morton_pass`].
    #[must_use]
    pub fn create_morton_bind_group(
        &self,
        device: &wgpu::Device,
        params_buf: &wgpu::Buffer,
        aabb_buf: &wgpu::Buffer,
        morton_out_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hploc_morton_bg"),
            layout: &self.morton_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: aabb_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: morton_out_buf.as_entire_binding(),
                },
            ],
        })
    }

    /// Encode the GPU Morton-code initialization compute pass into `encoder`
    /// using a caller-cached `BindGroup` (zero per-call `create_bind_group()`).
    pub fn encode_build_morton_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        bind_group: &wgpu::BindGroup,
        prim_count: u32,
    ) {
        if prim_count == 0 {
            return;
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("hploc_morton_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.morton_pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.dispatch_workgroups(prim_count.div_ceil(HPLOC_WORKGROUP_SIZE).min(65_535), 1, 1);
    }

    /// Create a reusable `BindGroup` for [`Self::encode_cluster_step_pass`].
    #[must_use]
    pub fn create_cluster_bind_group(
        &self,
        device: &wgpu::Device,
        params_buf: &wgpu::Buffer,
        clusters_in_buf: &wgpu::Buffer,
        clusters_out_buf: &wgpu::Buffer,
        bvh_nodes_buf: &wgpu::Buffer,
        counters_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hploc_cluster_bg"),
            layout: &self.cluster_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: clusters_in_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: clusters_out_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: bvh_nodes_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: counters_buf.as_entire_binding(),
                },
            ],
        })
    }

    /// Encode one GPU PLOC++ cooperative clustering pass into `encoder`
    /// using a caller-cached `BindGroup` (zero per-call `create_bind_group()`).
    pub fn encode_cluster_step_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        bind_group: &wgpu::BindGroup,
        active_count: u32,
    ) {
        if active_count == 0 {
            return;
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("hploc_cluster_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.cluster_pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.dispatch_workgroups(
            active_count.div_ceil(HPLOC_WORKGROUP_SIZE).min(65_535),
            1,
            1,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::WgpuRenderDevice;
    use crate::gpu_pathtracer::GpuPathTriangle;
    use crate::rays_house::pathtracing_turbo::build_turbo_bvh2;
    use wgpu::util::DeviceExt;

    fn make_deterministic_aabbs(count: usize) -> Vec<([f32; 3], [f32; 3])> {
        let mut out = Vec::with_capacity(count);
        let mut state: u32 = 0x9e37_79b9;
        let mut next_f = || -> f32 {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state as f32) / (u32::MAX as f32)
        };
        for _ in 0..count {
            let cx = (next_f() - 0.5) * 40.0;
            let cy = (next_f() - 0.5) * 20.0;
            let cz = (next_f() - 0.5) * 40.0;
            let hx = 0.15 + next_f() * 0.85;
            let hy = 0.15 + next_f() * 0.85;
            let hz = 0.15 + next_f() * 0.85;
            out.push(([cx - hx, cy - hy, cz - hz], [cx + hx, cy + hy, cz + hz]));
        }
        out
    }

    fn aabb_to_triangle(bmin: [f32; 3], bmax: [f32; 3]) -> GpuPathTriangle {
        GpuPathTriangle {
            p0: [bmin[0], bmin[1], bmin[2], 1.0],
            p1: [bmax[0], bmin[1], bmax[2], 1.0],
            p2: [bmin[0], bmax[1], bmax[2], 1.0],
            ..GpuPathTriangle::default()
        }
    }

    #[test]
    fn wgsl_hploc_shaders_validate_and_morton_runs_on_metal() {
        validate_wgsl_hploc().expect("H-PLOC WGSL shaders must pass Naga ValidationFlags::all()");

        let aabbs = make_deterministic_aabbs(320);
        let (scene_min, inv_diag) = compute_scene_bounds(&aabbs);

        let aabb_nodes: Vec<TurboBvhNode> = aabbs
            .iter()
            .enumerate()
            .map(|(i, &(bmin, bmax))| TurboBvhNode {
                min_left: [bmin[0], bmin[1], bmin[2], f32::from_bits(i as u32)],
                max_count: [bmax[0], bmax[1], bmax[2], f32::from_bits(1u32)],
            })
            .collect();

        let params = HplocBuildParams {
            scene_min,
            inv_diag,
            prim_count: aabbs.len() as u32,
            active_count: aabbs.len() as u32,
            search_radius: HPLOC_DEFAULT_SEARCH_RADIUS,
            node_write_offset: 1,
            pass_index: 0,
            total_node_cap: (aabbs.len() * 2) as u32,
            _pad: [0; 2],
        };

        let gpu = WgpuRenderDevice::new_or_fallback();
        let device = gpu
            .device()
            .expect("WgpuRenderDevice must have an active wgpu::Device");
        let queue = gpu
            .queue()
            .expect("WgpuRenderDevice must have an active wgpu::Queue");
        let pipeline = GpuHplocPipeline::new(device);

        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("hploc_test_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let aabb_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("hploc_test_aabbs"),
            contents: bytemuck::cast_slice(&aabb_nodes),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let out_bytes = (aabbs.len() * std::mem::size_of::<HplocMortonEntry>()) as u64;
        let morton_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hploc_test_morton_out"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hploc_test_readback"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let morton_bg = pipeline.create_morton_bind_group(device, &params_buf, &aabb_buf, &morton_buf);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("hploc_test_enc"),
        });
        pipeline.encode_build_morton_pass(&mut encoder, &morton_bg, aabbs.len() as u32);
        encoder.copy_buffer_to_buffer(&morton_buf, 0, &readback_buf, 0, out_bytes);
        queue.submit(Some(encoder.finish()));

        let slice = readback_buf.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());

        let gpu_entries: Vec<HplocMortonEntry> =
            bytemuck::cast_slice(&slice.get_mapped_range().expect("map hploc morton readback"))
                .to_vec();
        readback_buf.unmap();

        assert_eq!(gpu_entries.len(), aabbs.len());
        let mut exact_matches = 0usize;
        for (i, &(bmin, bmax)) in aabbs.iter().enumerate() {
            let centroid = [
                0.5 * (bmin[0] + bmax[0]),
                0.5 * (bmin[1] + bmax[1]),
                0.5 * (bmin[2] + bmax[2]),
            ];
            let cpu_code = encode_morton3d_10bit(centroid, scene_min, inv_diag);
            assert_eq!(gpu_entries[i].prim_index, i as u32);
            if gpu_entries[i].morton_code == cpu_code {
                exact_matches += 1;
            }
            assert_eq!(
                gpu_entries[i].morton_code, cpu_code,
                "morton mismatch at prim {i}: gpu={} cpu={cpu_code}",
                gpu_entries[i].morton_code
            );
        }
        assert_eq!(exact_matches, aabbs.len());
    }

    fn make_mixed_scale_fernbank_aabbs(count: usize) -> Vec<([f32; 3], [f32; 3])> {
        let mut out = Vec::with_capacity(count);
        let mut state: u32 = 0x7f4a_7c15;
        let mut next_f = || -> f32 {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state as f32) / (u32::MAX as f32)
        };
        // Large flat terrain/water grid spanning 300x10x300.
        for gz in 0..40 {
            for gx in 0..40 {
                if out.len() >= count {
                    return out;
                }
                let x0 = -150.0 + gx as f32 * 7.5;
                let z0 = -150.0 + gz as f32 * 7.5;
                let y0 = (gx as f32 * 0.15).sin() * 4.0 + (gz as f32 * 0.12).cos() * 3.0;
                out.push(([x0, y0, z0], [x0 + 7.5, y0 + 0.8, z0 + 7.5]));
            }
        }
        // Overlapping wide water/cliff slivers.
        for _ in 0..48 {
            if out.len() >= count {
                return out;
            }
            let cx = (next_f() - 0.5) * 280.0;
            let cz = (next_f() - 0.5) * 280.0;
            let hx = 15.0 + next_f() * 45.0;
            let hz = 15.0 + next_f() * 45.0;
            out.push(([cx - hx, -0.2, cz - hz], [cx + hx, 0.2, cz + hz]));
        }
        // Tight rock/foliage triangles clustered on top of the terrain.
        while out.len() < count {
            let cx = (next_f() - 0.5) * 240.0;
            let cz = (next_f() - 0.5) * 240.0;
            let cy = (next_f() - 0.5) * 6.0;
            let h = 0.05 + next_f() * 0.35;
            out.push(([cx - h, cy - h, cz - h], [cx + h, cy + h, cz + h]));
        }
        out
    }

    fn verify_bvh2_invariants(
        nodes: &[TurboBvhNode],
        reordered_tris: &[u32],
        aabbs: &[([f32; 3], [f32; 3])],
        max_leaf_tris: usize,
    ) {
        assert!(!nodes.is_empty());
        assert!(nodes.len() <= 2 * aabbs.len() - 1);
        assert_eq!(reordered_tris.len(), aabbs.len());

        let mut visited_leaves = vec![false; aabbs.len()];
        let mut stack = vec![0usize];
        while let Some(idx) = stack.pop() {
            let node = nodes[idx];
            let (pmin, pmax) = node_bounds(&node);
            if node.is_leaf() {
                let count = node.tri_count() as usize;
                let first = node.left_or_first() as usize;
                assert!(
                    (1..=max_leaf_tris).contains(&count),
                    "leaf tri_count {count} out of range 1..={max_leaf_tris}"
                );
                assert!(
                    first + count <= reordered_tris.len(),
                    "leaf range {first}..{} exceeds reordered_tris len {}",
                    first + count,
                    reordered_tris.len()
                );
                for &prim_u32 in &reordered_tris[first..first + count] {
                    let prim = prim_u32 as usize;
                    assert!(prim < aabbs.len());
                    assert!(!visited_leaves[prim], "duplicate leaf visit for {prim}");
                    visited_leaves[prim] = true;
                    let (bmin, bmax) = aabbs[prim];
                    for axis in 0..3 {
                        assert!(pmin[axis] <= bmin[axis] + 1e-5);
                        assert!(pmax[axis] >= bmax[axis] - 1e-5);
                    }
                }
            } else {
                let left = node.left_or_first() as usize;
                let right = left + 1;
                assert!(right < nodes.len());
                for child_idx in [left, right] {
                    let (cmin, cmax) = node_bounds(&nodes[child_idx]);
                    for axis in 0..3 {
                        assert!(
                            pmin[axis] <= cmin[axis] + 1e-5,
                            "parent min[{axis}] does not enclose child"
                        );
                        assert!(
                            pmax[axis] >= cmax[axis] - 1e-5,
                            "parent max[{axis}] does not enclose child"
                        );
                    }
                    stack.push(child_idx);
                }
            }
        }
        assert!(
            visited_leaves.iter().all(|&v| v),
            "every leaf must be reachable"
        );
    }

    fn make_overlapping_shell_fernbank_aabbs(count: usize) -> Vec<([f32; 3], [f32; 3])> {
        let mut out = Vec::with_capacity(count);
        let mut state: u32 = 0xa53a_9e37;
        let mut next_f = || -> f32 {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state as f32) / (u32::MAX as f32)
        };
        // Simulate 16 tight overlapping rock/foliage shells (256 triangles each),
        // matching Fernbank's plunge-pool boulders and canopy clusters where 1-tri
        // leaves pay redundant internal-node traversal cost.
        let shells = 16usize;
        for s in 0..shells {
            let sx = ((s % 4) as f32 - 1.5) * 18.0;
            let sz = ((s / 4) as f32 - 1.5) * 18.0;
            let sy = (s as f32 * 0.7).sin() * 2.5;
            let radius = 3.0 + (s % 3) as f32 * 1.1;
            let tris_in_shell = count / shells;
            for i in 0..tris_in_shell {
                let u = next_f();
                let v = next_f();
                let theta = u * std::f32::consts::TAU;
                let phi = (1.0 - 2.0 * v).clamp(-1.0, 1.0).acos();
                let layer = 1.0 + (i % 4) as f32 * 0.03;
                let r = radius * layer;
                let cx = sx + r * phi.sin() * theta.cos();
                let cy = sy + r * phi.cos();
                let cz = sz + r * phi.sin() * theta.sin();
                let hx = 0.45 + next_f() * 0.65;
                let hy = 0.45 + next_f() * 0.65;
                let hz = 0.45 + next_f() * 0.65;
                out.push(([cx - hx, cy - hy, cz - hz], [cx + hx, cy + hy, cz + hz]));
            }
        }
        while out.len() < count {
            let cx = (next_f() - 0.5) * 4.0;
            let cy = (next_f() - 0.5) * 4.0;
            let cz = (next_f() - 0.5) * 4.0;
            out.push(([cx - 0.5, cy - 0.5, cz - 0.5], [cx + 0.5, cy + 0.5, cz + 0.5]));
        }
        out
    }

    #[test]
    fn ploc_bvh2_cpu_matches_bounds_and_computes_sah_cost() {
        let aabbs = make_deterministic_aabbs(256);
        let (uncollapsed, uncollapsed_tris) = build_ploc_bvh2_cpu_with_collapse(
            &aabbs,
            HPLOC_DEFAULT_SEARCH_RADIUS,
            1,
            PLOC_SAH_CT,
            PLOC_SAH_CI,
        );
        verify_bvh2_invariants(&uncollapsed, &uncollapsed_tris, &aabbs, 1);
        let before_sah = compute_bvh2_sah_cost(&uncollapsed, PLOC_SAH_CT, PLOC_SAH_CI);

        let (nodes, reordered_tris) = build_ploc_bvh2_cpu_with_collapse(
            &aabbs,
            HPLOC_DEFAULT_SEARCH_RADIUS,
            PLOC_MAX_LEAF_TRIS,
            PLOC_SAH_CT,
            PLOC_SAH_CI,
        );
        verify_bvh2_invariants(&nodes, &reordered_tris, &aabbs, PLOC_MAX_LEAF_TRIS);

        let ploc_sah = compute_bvh2_sah_cost(&nodes, PLOC_SAH_CT, PLOC_SAH_CI);
        let tris: Vec<GpuPathTriangle> = aabbs
            .iter()
            .map(|&(bmin, bmax)| aabb_to_triangle(bmin, bmax))
            .collect();
        let (turbo_nodes, _) = build_turbo_bvh2(&tris);
        let turbo_sah = compute_bvh2_sah_cost(&turbo_nodes, PLOC_SAH_CT, PLOC_SAH_CI);
        let before_ratio = before_sah / turbo_sah;
        let ratio = ploc_sah / turbo_sah;
        assert!(ploc_sah.is_finite() && ploc_sah > 0.0);
        assert!(turbo_sah.is_finite() && turbo_sah > 0.0);
        assert!(ploc_sah <= before_sah);
        assert_eq!(nodes.len(), build_ploc_bvh2_cpu(&aabbs, HPLOC_DEFAULT_SEARCH_RADIUS).len());
        println!(
            "Uniform-256 BEFORE PLOC++={before_sah:.4} (ratio={before_ratio:.4}, nodes={}) -> AFTER PLOC++={ploc_sah:.4} (ratio={ratio:.4}, nodes={}) vs Turbo={turbo_sah:.4}",
            uncollapsed.len(),
            nodes.len()
        );
    }

    #[test]
    fn ploc_bvh2_cpu_beats_turbo_on_mixed_scale_4096_fixture() {
        let aabbs = make_mixed_scale_fernbank_aabbs(4096);
        let (uncollapsed, uncollapsed_tris) = build_ploc_bvh2_cpu_with_collapse(
            &aabbs,
            HPLOC_DEFAULT_SEARCH_RADIUS,
            1,
            PLOC_SAH_CT,
            PLOC_SAH_CI,
        );
        verify_bvh2_invariants(&uncollapsed, &uncollapsed_tris, &aabbs, 1);
        let before_sah = compute_bvh2_sah_cost(&uncollapsed, PLOC_SAH_CT, PLOC_SAH_CI);

        let (nodes, reordered_tris) = build_ploc_bvh2_cpu_with_collapse(
            &aabbs,
            HPLOC_DEFAULT_SEARCH_RADIUS,
            PLOC_MAX_LEAF_TRIS,
            PLOC_SAH_CT,
            PLOC_SAH_CI,
        );
        verify_bvh2_invariants(&nodes, &reordered_tris, &aabbs, PLOC_MAX_LEAF_TRIS);

        let ploc_sah = compute_bvh2_sah_cost(&nodes, PLOC_SAH_CT, PLOC_SAH_CI);
        let tris: Vec<GpuPathTriangle> = aabbs
            .iter()
            .map(|&(bmin, bmax)| aabb_to_triangle(bmin, bmax))
            .collect();
        let (turbo_nodes, _) = build_turbo_bvh2(&tris);
        let turbo_sah = compute_bvh2_sah_cost(&turbo_nodes, PLOC_SAH_CT, PLOC_SAH_CI);
        let before_ratio = before_sah / turbo_sah;
        let ratio = ploc_sah / turbo_sah;
        println!(
            "Mixed-4096 BEFORE PLOC++={before_sah:.4} (ratio={before_ratio:.4}, nodes={}) -> AFTER PLOC++={ploc_sah:.4} (ratio={ratio:.4}, nodes={}) vs Turbo={turbo_sah:.4}",
            uncollapsed.len(),
            nodes.len()
        );
        assert!(ploc_sah <= before_sah);
        assert!(
            ploc_sah <= turbo_sah,
            "PLOC++ SAH ({ploc_sah:.4}) must be <= Turbo SAH ({turbo_sah:.4}) on mixed-scale 4096 fixture (ratio={ratio:.4})"
        );
    }

    #[test]
    fn ploc_bvh2_cpu_beats_turbo_on_overlapping_shell_4096_fixture() {
        let aabbs = make_overlapping_shell_fernbank_aabbs(4096);
        let (uncollapsed, uncollapsed_tris) = build_ploc_bvh2_cpu_with_collapse(
            &aabbs,
            HPLOC_DEFAULT_SEARCH_RADIUS,
            1,
            PLOC_SAH_CT,
            PLOC_SAH_CI,
        );
        verify_bvh2_invariants(&uncollapsed, &uncollapsed_tris, &aabbs, 1);
        let before_sah = compute_bvh2_sah_cost(&uncollapsed, PLOC_SAH_CT, PLOC_SAH_CI);

        let (nodes, reordered_tris) = build_ploc_bvh2_cpu_with_collapse(
            &aabbs,
            HPLOC_DEFAULT_SEARCH_RADIUS,
            PLOC_MAX_LEAF_TRIS,
            PLOC_SAH_CT,
            PLOC_SAH_CI,
        );
        verify_bvh2_invariants(&nodes, &reordered_tris, &aabbs, PLOC_MAX_LEAF_TRIS);

        let ploc_sah = compute_bvh2_sah_cost(&nodes, PLOC_SAH_CT, PLOC_SAH_CI);
        let tris: Vec<GpuPathTriangle> = aabbs
            .iter()
            .map(|&(bmin, bmax)| aabb_to_triangle(bmin, bmax))
            .collect();
        let (turbo_nodes, _) = build_turbo_bvh2(&tris);
        let turbo_sah = compute_bvh2_sah_cost(&turbo_nodes, PLOC_SAH_CT, PLOC_SAH_CI);
        let before_ratio = before_sah / turbo_sah;
        let ratio = ploc_sah / turbo_sah;
        println!(
            "Shell-4096 BEFORE PLOC++={before_sah:.4} (ratio={before_ratio:.4}, nodes={}) -> AFTER PLOC++={ploc_sah:.4} (ratio={ratio:.4}, nodes={}) vs Turbo={turbo_sah:.4}",
            uncollapsed.len(),
            nodes.len()
        );
        assert!(ploc_sah <= before_sah);
        assert!(
            ratio < 0.98,
            "PLOC++ SAH ({ploc_sah:.4}) must beat Turbo SAH ({turbo_sah:.4}) by >2% on overlapping-shell 4096 fixture (ratio={ratio:.4})"
        );
    }
}
