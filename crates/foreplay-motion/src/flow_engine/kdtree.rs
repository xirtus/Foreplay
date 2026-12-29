// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Quantized SoA KD/AABB-tree `FeatureIndex` for sub-5 µs 27D motion-matching search.
//!
//! Organizes valid database frames in depth-first spatial cluster order into decoupled
//! 16-lane Struct-of-Arrays leaf slabs backed by a flat DFS-ordered KD/AABB hierarchy:
//! - Hot `Q16Block` slab (960 B, aligned to 64 B) storing descending-variance-ordered Int16
//!   feature columns + pre-scaled integer reluctance + block masks. `search_fast` streams
//!   ONLY 128 B `KdNodeQ16` nodes and 960 B `Q16Block` leaves (early-exiting at 512 B = 4
//!   Apple Silicon cache lines), touching the exact `F32Block` slab once for the winning lane.
//! - Exact `F32Block` slab (2,048 B, aligned to 64 B) storing canonical `0..DIMS` `f32`
//!   columns for 0-ULP exact parity with `Database::search`, used by `FeatureIndex::search`
//!   and final winning-lane verification in `search_fast`.
//! - Single-cycle bitmask clip-group and sideways subtree pruning (`union_mask`).

use crate::database::{DIMS, Database, MIN_RUNWAY};
use crate::flow_engine::index::{FeatureIndex, SearchHit, SearchQuery};

/// Number of frames packed into each Struct-of-Arrays SIMD block.
pub const BLOCK: usize = 16;

/// Maximum explicit traversal stack depth (tree build caps depth well below this).
const MAX_STACK: usize = 64;

/// Number of histogram bins evaluated along the max-variance axis during BVH splits.
const SPLIT_BINS: usize = 8;

/// Depth threshold beyond which construction falls back to balanced block-aligned splits.
const MAX_BINNED_DEPTH: usize = 32;

/// Uniform i16 quantization half-range (`[-3500, 3500]`).
/// Leaves ample headroom for `27 * (3500 + 4500)^2 + reluctance_q < i32::MAX`.
const UNIFORM_Q_RANGE: f32 = 3500.0;

/// Maximum absolute quantized query coordinate accepted by the pure-i32 fast loop.
const UNIFORM_Q_QUERY_LIMIT: f32 = 4500.0;

/// Maximum scaled reluctance allowed in the pure-i32 fast loop.
const UNIFORM_Q_MAX_RELUCTANCE: f64 = 200_000_000.0;

/// Padding lane sentinel in `Q16Block::q_reluctance` (`1e9 + 27 * 4500^2 < i32::MAX`).
const Q_RELUCTANCE_PAD: i32 = 1_000_000_000;

/// Per-dim i16 quantization half-range used when feature scales span >64x across dims.
const PER_DIM_Q_RANGE: f32 = 32000.0;

/// Sentinel `split_dim` marking a leaf node.
const LEAF_SPLIT_DIM: u8 = u8::MAX;

/// Early-exit checkpoint dimension in `Q16Block` (96 B header+reluctance + 9 * 32 B = 384 B =
/// exactly 3 Apple Silicon 128 B cache lines of the highest-variance dimensions).
const Q16_EARLY_EXIT_DIM: usize = 9;

/// Compact 960-byte (7.5 Apple Silicon cache lines) hot quantized Int16 leaf block.
///
/// Decoupled from `F32Block` so `search_fast` never pulls dead `f32` columns into L1/L2 cache.
/// Dimensions are stored in descending global-variance order so the first 13 columns sit
/// contiguously in offsets `0..512` (4 cache lines) for fast early rejection.
#[repr(C, align(64))]
#[derive(Clone, Debug)]
pub struct Q16Block {
    /// Pre-scaled integer reluctance used in the uniform-i16 fast loop (`Q_RELUCTANCE_PAD` for inactive lanes).
    pub q_reluctance: [i32; BLOCK],
    /// Bitwise OR of `group_bits` across all valid lanes in this block.
    pub union_mask: u64,
    /// Bitwise OR of `group_bits` across valid non-sideways lanes in this block.
    non_sideways_union_mask: u64,
    /// Bit `k` is 1 iff lane `k` belongs to a sideways/strafe clip.
    pub sideways: u16,
    /// Bit `k` is 1 iff lane `k` holds a valid searchable frame with non-zero group bits.
    pub valid_mask: u16,
    /// True if all valid lanes share identical `group_bits` (skips per-lane mask checks).
    uniform_group: bool,
    _pad: [u8; 11],
    /// Quantized Int16 feature coordinates transposed as `[ordered_dim][lane]`.
    pub q16: [[i16; BLOCK]; DIMS],
}

const _: () = assert!(core::mem::size_of::<Q16Block>() == 960);

/// Exact 2,048-byte (16 Apple Silicon cache lines) full-precision f32 leaf block.
///
/// Touched only on the single winning lane in `search_fast` (or on mixed-group subset queries),
/// and streamed contiguously during exact `FeatureIndex::search` without dead `q16` lines.
#[repr(C, align(64))]
#[derive(Clone, Debug)]
pub struct F32Block {
    /// Per-lane additive reluctance cost (`f32::INFINITY` for inactive padding lanes).
    pub reluctance: [f32; BLOCK],
    /// Bitwise OR of `group_bits` across all valid lanes in this block.
    pub union_mask: u64,
    /// Bitwise OR of `group_bits` across valid non-sideways lanes in this block.
    non_sideways_union_mask: u64,
    /// Bit `k` is 1 iff lane `k` belongs to a sideways/strafe clip.
    pub sideways: u16,
    /// Bit `k` is 1 iff lane `k` holds a valid searchable frame with non-zero group bits.
    pub valid_mask: u16,
    /// True if all valid lanes share identical `group_bits` (skips per-lane mask checks).
    uniform_group: bool,
    _pad: [u8; 43],
    /// Exact normalized feature coordinates transposed as `[dim][lane]` in canonical `0..DIMS` order.
    pub dims: [[f32; BLOCK]; DIMS],
    /// Original database frame index for each lane.
    pub frame_idx: [u32; BLOCK],
    /// Per-lane clip-group bitmask (cold unless `!uniform_group` and subset query).
    pub group_bits: [u64; BLOCK],
}

const _: () = assert!(core::mem::size_of::<F32Block>() == 2048);

/// Backwards-compatible alias for the exact `f32` leaf slab block.
pub type SoaBlock = F32Block;

/// Full-precision f32 KD/AABB node used for non-uniform scale fallback and out-of-range queries.
#[repr(align(64))]
#[derive(Clone, Copy, Debug)]
struct KdNode {
    min: [f32; DIMS],
    max: [f32; DIMS],
    union_mask: u64,
    non_sideways_union_mask: u64,
    min_reluctance: f32,
    split_val: f32,
    right_or_block: u32,
    split_dim: u8,
}

impl KdNode {
    #[inline(always)]
    fn is_leaf(&self) -> bool {
        self.split_dim == LEAF_SPLIT_DIM
    }

    #[inline(always)]
    fn mask(&self, allow_sideways: bool) -> u64 {
        if allow_sideways {
            self.union_mask
        } else {
            self.non_sideways_union_mask
        }
    }
}

/// Compact 128-byte (single Apple Silicon cache line) quantized KD/AABB node.
///
/// Used by both `search_fast` (exact quantized bound) and `search` (mathematically sound
/// conservative lower bound with 1-tick rounding slack), cutting node memory bandwidth in half.
/// Coordinates are stored in `QuantizedSoaIndex::dim_order` order.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
struct KdNodeQ16 {
    union_mask: u64,
    right_or_block: u32,
    min_q_reluctance: i32,
    min_q: [i16; DIMS],
    max_q: [i16; DIMS],
    split_val_q: i16,
    split_dim: u8,
    has_non_sideways: u8,
}

impl KdNodeQ16 {
    #[inline(always)]
    fn is_leaf(&self) -> bool {
        self.split_dim == LEAF_SPLIT_DIM
    }

    #[inline(always)]
    fn eligible(&self, allowed_groups: u64, allow_sideways: bool) -> bool {
        (self.union_mask & allowed_groups) != 0 && (allow_sideways || self.has_non_sideways != 0)
    }
}

const _: () = assert!(core::mem::size_of::<KdNodeQ16>() == 128);

/// Quantized SoA KD/AABB-tree index implementing [`FeatureIndex`].
#[derive(Clone, Debug)]
pub struct QuantizedSoaIndex {
    nodes: Vec<KdNode>,
    nodes_q16: Vec<KdNodeQ16>,
    q16_blocks: Vec<Q16Block>,
    f32_blocks: Vec<F32Block>,
    valid_count: usize,
    /// Permutation mapping quantized slot `k` -> canonical feature dim `dim_order[k]`
    /// (sorted by descending global variance for fastest early exit in `Q16Block`).
    dim_order: [u8; DIMS],
    q_scale: [f32; DIMS],
    q_inv_scale: [f32; DIMS],
    q_offset: [f32; DIMS],
    uniform_i32_fast: bool,
    uniform_inv_scale: f32,
    uniform_scale_sq: f32,
}

impl QuantizedSoaIndex {
    /// Builds an index from a [`Database`], mapping each clip index to its 64-bit group mask.
    ///
    /// Frames with `runway < MIN_RUNWAY` are excluded, matching [`Database::search`].
    pub fn from_database(db: &Database, group_fn: impl Fn(usize) -> u64) -> Self {
        let n = db.frames.len();
        let mut reluctance = Vec::with_capacity(n);
        let mut sideways = Vec::with_capacity(n);
        let mut valid = Vec::with_capacity(n);
        let mut groups = Vec::with_capacity(n);

        for frame in &db.frames {
            let clip = frame.clip;
            reluctance.push(db.reluctance.get(clip).copied().unwrap_or(0.0));
            sideways.push(db.is_sideways(clip));
            valid.push(frame.runway >= MIN_RUNWAY);
            groups.push(group_fn(clip));
        }

        Self::from_features(&db.features, &reluctance, &sideways, &valid, &groups)
    }

    /// Builds an index directly from raw feature slices (ideal for benchmarks & custom corpora).
    ///
    /// Auxiliary slices shorter than `features.len()` default to `reluctance = 0.0`,
    /// `sideways = false`, `valid = true`, and `groups = u64::MAX`.
    pub fn from_features(
        features: &[[f32; DIMS]],
        reluctance: &[f32],
        sideways: &[bool],
        valid: &[bool],
        groups: &[u64],
    ) -> Self {
        let n = features.len();
        let mut indices = Vec::with_capacity(n);
        let mut global_min = [f32::INFINITY; DIMS];
        let mut global_max = [f32::NEG_INFINITY; DIMS];
        let mut global_sum = [0.0f64; DIMS];
        let mut global_sum_sq = [0.0f64; DIMS];
        let mut max_abs_reluctance = 0.0f32;

        for i in 0..n {
            if !valid.get(i).copied().unwrap_or(true) {
                continue;
            }
            let f = &features[i];
            for d in 0..DIMS {
                let v = f[d];
                if v < global_min[d] {
                    global_min[d] = v;
                }
                if v > global_max[d] {
                    global_max[d] = v;
                }
                let vd = v as f64;
                global_sum[d] += vd;
                global_sum_sq[d] += vd * vd;
            }
            let rel = reluctance.get(i).copied().unwrap_or(0.0);
            if rel.abs() > max_abs_reluctance {
                max_abs_reluctance = rel.abs();
            }
            indices.push(i);
        }

        let valid_count = indices.len();
        let identity_order: [u8; DIMS] = core::array::from_fn(|d| d as u8);
        if valid_count == 0 {
            return Self {
                nodes: Vec::new(),
                nodes_q16: Vec::new(),
                q16_blocks: Vec::new(),
                f32_blocks: Vec::new(),
                valid_count: 0,
                dim_order: identity_order,
                q_scale: [1.0; DIMS],
                q_inv_scale: [1.0; DIMS],
                q_offset: [0.0; DIMS],
                uniform_i32_fast: false,
                uniform_inv_scale: 1.0,
                uniform_scale_sq: 1.0,
            };
        }

        let inv_valid = 1.0 / (valid_count as f64);
        let mut span = [0.0f32; DIMS];
        let mut variance = [0.0f64; DIMS];
        let mut max_span = 0.0f32;
        let mut q_offset = [0.0f32; DIMS];
        for d in 0..DIMS {
            let s = (global_max[d] - global_min[d]).max(0.0);
            span[d] = s;
            if s > max_span {
                max_span = s;
            }
            q_offset[d] = 0.5 * (global_min[d] + global_max[d]);
            let mean = global_sum[d] * inv_valid;
            variance[d] = (global_sum_sq[d] * inv_valid - mean * mean).max(0.0);
        }

        // Order quantized dims by descending global variance (tie-break by span, then higher dim
        // index so trajectory dims 15..27 naturally precede foot dims 0..14 on equal variance).
        let mut dim_order = identity_order;
        dim_order.sort_by(|&a, &b| {
            let da = a as usize;
            let db = b as usize;
            variance[db]
                .total_cmp(&variance[da])
                .then_with(|| span[db].total_cmp(&span[da]))
                .then_with(|| db.cmp(&da))
        });
        let mut inv_dim_order = [0u8; DIMS];
        for (slot, &orig_d) in dim_order.iter().enumerate() {
            inv_dim_order[orig_d as usize] = slot as u8;
        }

        let mut sorted_spans = span;
        sorted_spans.sort_by(f32::total_cmp);
        let median_span = sorted_spans[DIMS / 2];

        let uniform_candidate =
            max_span > 1e-9 && (median_span <= 1e-6 || max_span / median_span <= 64.0);
        let candidate_scale = if uniform_candidate {
            (0.5 * max_span) / UNIFORM_Q_RANGE
        } else {
            1.0
        };
        let uniform_i32_fast = uniform_candidate
            && candidate_scale > 1e-9
            && ((max_abs_reluctance as f64)
                / ((candidate_scale as f64) * (candidate_scale as f64)))
                < UNIFORM_Q_MAX_RELUCTANCE;

        let mut q_scale = [1.0f32; DIMS];
        let mut q_inv_scale = [0.0f32; DIMS];
        let (uniform_inv_scale, uniform_scale_sq) = if uniform_i32_fast {
            let inv = 1.0 / candidate_scale;
            let sq = candidate_scale * candidate_scale;
            q_scale = [candidate_scale; DIMS];
            q_inv_scale = [inv; DIMS];
            (inv, sq)
        } else {
            for d in 0..DIMS {
                if span[d] > 1e-9 {
                    let s = (0.5 * span[d]) / PER_DIM_Q_RANGE;
                    q_scale[d] = s;
                    q_inv_scale[d] = 1.0 / s;
                } else {
                    q_scale[d] = 0.0;
                    q_inv_scale[d] = 0.0;
                }
            }
            (1.0, 1.0)
        };

        let est_blocks = valid_count.div_ceil(BLOCK) + 8;
        let mut nodes = Vec::with_capacity(est_blocks * 2);
        let mut nodes_q16 = if uniform_i32_fast {
            Vec::with_capacity(est_blocks * 2)
        } else {
            Vec::new()
        };
        let mut q16_blocks = Vec::with_capacity(est_blocks);
        let mut f32_blocks = Vec::with_capacity(est_blocks);

        let ctx = BuildContext {
            features,
            reluctance,
            sideways,
            groups,
            dim_order,
            inv_dim_order,
            q_inv_scale,
            q_offset,
            uniform_i32_fast,
            uniform_inv_scale,
            uniform_inv_scale_sq: if uniform_i32_fast {
                1.0 / uniform_scale_sq
            } else {
                1.0
            },
        };

        build_node(
            &ctx,
            &mut indices,
            0,
            &mut nodes,
            &mut nodes_q16,
            &mut q16_blocks,
            &mut f32_blocks,
        );

        Self {
            nodes,
            nodes_q16,
            q16_blocks,
            f32_blocks,
            valid_count,
            dim_order,
            q_scale,
            q_inv_scale,
            q_offset,
            uniform_i32_fast,
            uniform_inv_scale,
            uniform_scale_sq,
        }
    }

    /// Number of 16-lane SoA leaf blocks in the index.
    #[inline]
    pub fn block_count(&self) -> usize {
        self.f32_blocks.len()
    }

    /// Total number of KD/AABB nodes (internal + leaf).
    #[inline]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Per-dimension Int16 dequantization scale factors (in canonical `0..DIMS` order).
    #[inline]
    pub fn q_scale(&self) -> &[f32; DIMS] {
        &self.q_scale
    }

    /// Per-dimension Int16 dequantization offsets (in canonical `0..DIMS` order).
    #[inline]
    pub fn q_offset(&self) -> &[f32; DIMS] {
        &self.q_offset
    }

    /// Variance-sorted dimension permutation used inside `Q16Block` and `KdNodeQ16`.
    #[inline]
    pub fn dim_order(&self) -> &[u8; DIMS] {
        &self.dim_order
    }

    /// Byte size of the hot `Q16Block` leaf slab (`block_count * 960`).
    #[inline]
    pub fn q16_slab_bytes(&self) -> usize {
        self.q16_blocks.len() * core::mem::size_of::<Q16Block>()
    }

    /// Byte size of the exact `F32Block` leaf slab (`block_count * 2048`).
    #[inline]
    pub fn f32_slab_bytes(&self) -> usize {
        self.f32_blocks.len() * core::mem::size_of::<F32Block>()
    }

    /// Hot working-set bytes touched during `search_fast` (`nodes_q16 + q16_blocks`).
    #[inline]
    pub fn fast_working_set_bytes(&self) -> usize {
        self.nodes_q16.len() * core::mem::size_of::<KdNodeQ16>() + self.q16_slab_bytes()
    }

    /// Hot working-set bytes touched during exact `search` (`nodes_q16 + f32_blocks`).
    #[inline]
    pub fn exact_working_set_bytes(&self) -> usize {
        let node_bytes = if !self.nodes_q16.is_empty() {
            self.nodes_q16.len() * core::mem::size_of::<KdNodeQ16>()
        } else {
            self.nodes.len() * core::mem::size_of::<KdNode>()
        };
        node_bytes + self.f32_slab_bytes()
    }

    /// Total heap + inline memory footprint of the entire index (bytes).
    #[inline]
    pub fn total_bytes(&self) -> usize {
        core::mem::size_of::<Self>()
            + self.nodes.len() * core::mem::size_of::<KdNode>()
            + self.nodes_q16.len() * core::mem::size_of::<KdNodeQ16>()
            + self.q16_slab_bytes()
            + self.f32_slab_bytes()
    }

    /// Quantizes `query.features` into `i16` in `dim_order` if the index supports the uniform
    /// 128 B integer tree and every query coordinate lies safely within `[-UNIFORM_Q_QUERY_LIMIT, UNIFORM_Q_QUERY_LIMIT]`.
    #[inline(always)]
    fn try_quantize_query(&self, q: &[f32; DIMS]) -> Option<[i16; DIMS]> {
        if !self.uniform_i32_fast || self.nodes_q16.is_empty() {
            return None;
        }
        let mut q_i16 = [0i16; DIMS];
        for k in 0..DIMS {
            let d = self.dim_order[k] as usize;
            let s = (q[d] - self.q_offset[d]) * self.uniform_inv_scale;
            if !s.is_finite() || s.abs() > UNIFORM_Q_QUERY_LIMIT {
                return None;
            }
            q_i16[k] = s.round() as i16;
        }
        Some(q_i16)
    }

    /// Fast Int16 coarse-to-exact branch-and-bound search with zero heap allocations.
    ///
    /// Traverses 128-byte single-cache-line quantized nodes (`KdNodeQ16`) and 960-byte
    /// decoupled `Q16Block` leaf slabs entirely in widening integer SIMD, computing exact
    /// `f32` cost once from `F32Block` for the winning candidate. Falls back seamlessly to
    /// per-dim weighted Int16 mode when feature scales span >64x or the query lies far
    /// outside the corpus range.
    pub fn search_fast(&self, query: &SearchQuery) -> SearchHit {
        if self.nodes.is_empty() || query.allowed_groups == 0 {
            return SearchHit {
                frame: 0,
                cost: f32::INFINITY,
                visited_blocks: 0,
            };
        }

        if let Some(q_i16) = self.try_quantize_query(&query.features) {
            return self.search_fast_i32(query, &q_i16);
        }

        self.search_fast_weighted(query)
    }

    /// Exact f32 search accelerated by the compact 128-byte `KdNodeQ16` hierarchy using
    /// mathematically sound conservative lower bounds (`max(|q_i16 - clamp| - 1, 0)`).
    #[inline(never)]
    fn search_exact_q16_accel(&self, query: &SearchQuery, q_i16: &[i16; DIMS]) -> SearchHit {
        let root = &self.nodes_q16[0];
        if !root.eligible(query.allowed_groups, query.allow_sideways) {
            return SearchHit {
                frame: 0,
                cost: f32::INFINITY,
                visited_blocks: 0,
            };
        }

        let inv_scale_sq = 1.0 / (self.uniform_scale_sq as f64);
        let to_q_upper = |cost: f32| -> i32 {
            if !cost.is_finite() {
                return i32::MAX;
            }
            let scaled = (cost as f64) * inv_scale_sq;
            if scaled >= ((i32::MAX - 2) as f64) {
                i32::MAX
            } else if scaled <= (i32::MIN as f64) {
                i32::MIN
            } else if cost == 0.0 {
                0
            } else {
                (scaled.ceil() as i32).saturating_add(1)
            }
        };

        let mut best_cost = query.max_cost;
        let mut best_q_upper = to_q_upper(best_cost);
        let root_lb = root.min_q_reluctance.saturating_add(aabb_dist_sq_i16_sound(
            &root.min_q,
            &root.max_q,
            q_i16,
        ));
        if root_lb >= best_q_upper {
            return SearchHit {
                frame: 0,
                cost: f32::INFINITY,
                visited_blocks: 0,
            };
        }

        let q = &query.features;
        let mut best_frame = 0usize;
        let mut found = false;
        let mut visited_blocks = 0u32;

        let mut stack = [(0u32, 0i32); MAX_STACK];
        let mut sp = 0usize;
        let mut node_idx = 0usize;

        loop {
            let node = &self.nodes_q16[node_idx];
            if node.is_leaf() {
                let block = &self.f32_blocks[node.right_or_block as usize];
                visited_blocks += 1;

                if let Some((frame, cost)) = eval_block_f32(
                    block,
                    q,
                    query.allowed_groups,
                    query.allow_sideways,
                    best_cost,
                ) {
                    best_frame = frame;
                    best_cost = cost;
                    best_q_upper = to_q_upper(cost);
                    found = true;
                }

                loop {
                    if sp == 0 {
                        return SearchHit {
                            frame: best_frame,
                            cost: if found { best_cost } else { f32::INFINITY },
                            visited_blocks,
                        };
                    }
                    sp -= 1;
                    let (next_idx, next_lb) = stack[sp];
                    if next_lb < best_q_upper {
                        node_idx = next_idx as usize;
                        break;
                    }
                }
            } else {
                let left_idx = node_idx + 1;
                let right_idx = node.right_or_block as usize;
                let left = &self.nodes_q16[left_idx];
                let right = &self.nodes_q16[right_idx];

                let lb_l = if left.eligible(query.allowed_groups, query.allow_sideways) {
                    left.min_q_reluctance.saturating_add(aabb_dist_sq_i16_sound(
                        &left.min_q,
                        &left.max_q,
                        q_i16,
                    ))
                } else {
                    i32::MAX
                };
                let lb_r = if right.eligible(query.allowed_groups, query.allow_sideways) {
                    right.min_q_reluctance.saturating_add(aabb_dist_sq_i16_sound(
                        &right.min_q,
                        &right.max_q,
                        q_i16,
                    ))
                } else {
                    i32::MAX
                };

                let go_l = lb_l < best_q_upper;
                let go_r = lb_r < best_q_upper;

                match (go_l, go_r) {
                    (true, true) => {
                        let left_first = if lb_l != lb_r {
                            lb_l < lb_r
                        } else {
                            q_i16[node.split_dim as usize] <= node.split_val_q
                        };
                        if left_first {
                            stack[sp] = (right_idx as u32, lb_r);
                            sp += 1;
                            node_idx = left_idx;
                        } else {
                            stack[sp] = (left_idx as u32, lb_l);
                            sp += 1;
                            node_idx = right_idx;
                        }
                    }
                    (true, false) => node_idx = left_idx,
                    (false, true) => node_idx = right_idx,
                    (false, false) => loop {
                        if sp == 0 {
                            return SearchHit {
                                frame: best_frame,
                                cost: if found { best_cost } else { f32::INFINITY },
                                visited_blocks,
                            };
                        }
                        sp -= 1;
                        let (next_idx, next_lb) = stack[sp];
                        if next_lb < best_q_upper {
                            node_idx = next_idx as usize;
                            break;
                        }
                    },
                }
            }
        }
    }

    /// Full-precision f32 tree fallback for extreme scale disparities or out-of-range queries.
    #[inline(never)]
    fn search_exact_f32(&self, query: &SearchQuery) -> SearchHit {
        let root = &self.nodes[0];
        if (root.mask(query.allow_sideways) & query.allowed_groups) == 0 {
            return SearchHit {
                frame: 0,
                cost: f32::INFINITY,
                visited_blocks: 0,
            };
        }

        let q = &query.features;
        let root_lb = root.min_reluctance + aabb_dist_sq(&root.min, &root.max, q);
        if root_lb >= query.max_cost {
            return SearchHit {
                frame: 0,
                cost: f32::INFINITY,
                visited_blocks: 0,
            };
        }

        let mut best_frame = 0usize;
        let mut best_cost = query.max_cost;
        let mut found = false;
        let mut visited_blocks = 0u32;

        let mut stack = [(0u32, 0.0f32); MAX_STACK];
        let mut sp = 0usize;
        let mut node_idx = 0usize;

        loop {
            let node = &self.nodes[node_idx];
            if node.is_leaf() {
                let block = &self.f32_blocks[node.right_or_block as usize];
                visited_blocks += 1;

                if let Some((frame, cost)) = eval_block_f32(
                    block,
                    q,
                    query.allowed_groups,
                    query.allow_sideways,
                    best_cost,
                ) {
                    best_frame = frame;
                    best_cost = cost;
                    found = true;
                }

                loop {
                    if sp == 0 {
                        return SearchHit {
                            frame: best_frame,
                            cost: if found { best_cost } else { f32::INFINITY },
                            visited_blocks,
                        };
                    }
                    sp -= 1;
                    let (next_idx, next_lb) = stack[sp];
                    if next_lb < best_cost {
                        node_idx = next_idx as usize;
                        break;
                    }
                }
            } else {
                let left_idx = node_idx + 1;
                let right_idx = node.right_or_block as usize;
                let left = &self.nodes[left_idx];
                let right = &self.nodes[right_idx];

                let lb_l = if (left.mask(query.allow_sideways) & query.allowed_groups) != 0 {
                    left.min_reluctance + aabb_dist_sq(&left.min, &left.max, q)
                } else {
                    f32::INFINITY
                };
                let lb_r = if (right.mask(query.allow_sideways) & query.allowed_groups) != 0 {
                    right.min_reluctance + aabb_dist_sq(&right.min, &right.max, q)
                } else {
                    f32::INFINITY
                };

                let go_l = lb_l < best_cost;
                let go_r = lb_r < best_cost;

                match (go_l, go_r) {
                    (true, true) => {
                        let left_first = if lb_l != lb_r {
                            lb_l < lb_r
                        } else {
                            q[node.split_dim as usize] <= node.split_val
                        };
                        if left_first {
                            stack[sp] = (right_idx as u32, lb_r);
                            sp += 1;
                            node_idx = left_idx;
                        } else {
                            stack[sp] = (left_idx as u32, lb_l);
                            sp += 1;
                            node_idx = right_idx;
                        }
                    }
                    (true, false) => node_idx = left_idx,
                    (false, true) => node_idx = right_idx,
                    (false, false) => loop {
                        if sp == 0 {
                            return SearchHit {
                                frame: best_frame,
                                cost: if found { best_cost } else { f32::INFINITY },
                                visited_blocks,
                            };
                        }
                        sp -= 1;
                        let (next_idx, next_lb) = stack[sp];
                        if next_lb < best_cost {
                            node_idx = next_idx as usize;
                            break;
                        }
                    },
                }
            }
        }
    }

    /// Pure-integer Int16/Int32 branch-and-bound traversal over 128-byte `KdNodeQ16` nodes
    /// and decoupled 960-byte `Q16Block` leaf slabs.
    #[inline(never)]
    fn search_fast_i32(&self, query: &SearchQuery, q_i16: &[i16; DIMS]) -> SearchHit {
        let root = &self.nodes_q16[0];
        if !root.eligible(query.allowed_groups, query.allow_sideways) {
            return SearchHit {
                frame: 0,
                cost: f32::INFINITY,
                visited_blocks: 0,
            };
        }

        let inv_scale_sq = 1.0 / (self.uniform_scale_sq as f64);
        let mut best_q = if query.max_cost.is_finite() {
            let scaled = (query.max_cost as f64) * inv_scale_sq;
            if scaled >= (i32::MAX as f64) {
                i32::MAX
            } else if scaled <= (i32::MIN as f64) {
                return SearchHit {
                    frame: 0,
                    cost: f32::INFINITY,
                    visited_blocks: 0,
                };
            } else {
                scaled.ceil() as i32
            }
        } else {
            i32::MAX
        };

        let root_lb = root
            .min_q_reluctance
            .saturating_add(aabb_dist_sq_i16(&root.min_q, &root.max_q, q_i16));
        if root_lb >= best_q {
            return SearchHit {
                frame: 0,
                cost: f32::INFINITY,
                visited_blocks: 0,
            };
        }

        let mut best_block = 0u32;
        let mut best_lane = 0usize;
        let mut found = false;
        let mut visited_blocks = 0u32;

        let mut stack = [(0u32, 0i32); MAX_STACK];
        let mut sp = 0usize;
        let mut node_idx = 0usize;

        loop {
            let node = &self.nodes_q16[node_idx];
            if node.is_leaf() {
                let block_idx = node.right_or_block;
                let q_block = &self.q16_blocks[block_idx as usize];
                visited_blocks += 1;

                let active = active_lane_mask_q16(
                    q_block,
                    &self.f32_blocks,
                    block_idx as usize,
                    query.allowed_groups,
                    query.allow_sideways,
                );
                if active != 0 {
                    if let Some((lane, q_cost)) =
                        eval_block_i16_uniform(q_block, q_i16, active, best_q)
                    {
                        best_q = q_cost;
                        best_block = block_idx;
                        best_lane = lane;
                        found = true;
                    }
                }

                loop {
                    if sp == 0 {
                        if !found {
                            return SearchHit {
                                frame: 0,
                                cost: f32::INFINITY,
                                visited_blocks,
                            };
                        }
                        let win_block = &self.f32_blocks[best_block as usize];
                        let exact_cost = eval_lane_exact(win_block, best_lane, &query.features);
                        if exact_cost >= query.max_cost {
                            return SearchHit {
                                frame: 0,
                                cost: f32::INFINITY,
                                visited_blocks,
                            };
                        }
                        return SearchHit {
                            frame: win_block.frame_idx[best_lane] as usize,
                            cost: exact_cost,
                            visited_blocks,
                        };
                    }
                    sp -= 1;
                    let (next_idx, next_lb) = stack[sp];
                    if next_lb < best_q {
                        node_idx = next_idx as usize;
                        break;
                    }
                }
            } else {
                let left_idx = node_idx + 1;
                let right_idx = node.right_or_block as usize;
                let left = &self.nodes_q16[left_idx];
                let right = &self.nodes_q16[right_idx];

                let lb_l = if left.eligible(query.allowed_groups, query.allow_sideways) {
                    left.min_q_reluctance
                        .saturating_add(aabb_dist_sq_i16(&left.min_q, &left.max_q, q_i16))
                } else {
                    i32::MAX
                };
                let lb_r = if right.eligible(query.allowed_groups, query.allow_sideways) {
                    right.min_q_reluctance
                        .saturating_add(aabb_dist_sq_i16(&right.min_q, &right.max_q, q_i16))
                } else {
                    i32::MAX
                };

                let go_l = lb_l < best_q;
                let go_r = lb_r < best_q;

                match (go_l, go_r) {
                    (true, true) => {
                        let left_first = if lb_l != lb_r {
                            lb_l < lb_r
                        } else {
                            q_i16[node.split_dim as usize] <= node.split_val_q
                        };
                        if left_first {
                            stack[sp] = (right_idx as u32, lb_r);
                            sp += 1;
                            node_idx = left_idx;
                        } else {
                            stack[sp] = (left_idx as u32, lb_l);
                            sp += 1;
                            node_idx = right_idx;
                        }
                    }
                    (true, false) => node_idx = left_idx,
                    (false, true) => node_idx = right_idx,
                    (false, false) => loop {
                        if sp == 0 {
                            if !found {
                                return SearchHit {
                                    frame: 0,
                                    cost: f32::INFINITY,
                                    visited_blocks,
                                };
                            }
                            let win_block = &self.f32_blocks[best_block as usize];
                            let exact_cost = eval_lane_exact(win_block, best_lane, &query.features);
                            if exact_cost >= query.max_cost {
                                return SearchHit {
                                    frame: 0,
                                    cost: f32::INFINITY,
                                    visited_blocks,
                                };
                            }
                            return SearchHit {
                                frame: win_block.frame_idx[best_lane] as usize,
                                cost: exact_cost,
                                visited_blocks,
                            };
                        }
                        sp -= 1;
                        let (next_idx, next_lb) = stack[sp];
                        if next_lb < best_q {
                            node_idx = next_idx as usize;
                            break;
                        }
                    },
                }
            }
        }
    }

    /// Per-dim weighted Int16 fallback for extreme scale disparities or out-of-range queries.
    #[inline(never)]
    fn search_fast_weighted(&self, query: &SearchQuery) -> SearchHit {
        let root = &self.nodes[0];
        if (root.mask(query.allow_sideways) & query.allowed_groups) == 0 {
            return SearchHit {
                frame: 0,
                cost: f32::INFINITY,
                visited_blocks: 0,
            };
        }

        let q = &query.features;
        let root_lb = root.min_reluctance + aabb_dist_sq(&root.min, &root.max, q);
        if root_lb >= query.max_cost {
            return SearchHit {
                frame: 0,
                cost: f32::INFINITY,
                visited_blocks: 0,
            };
        }

        let mut q_centered = [0.0f32; DIMS];
        let mut q_scale_ord = [0.0f32; DIMS];
        for k in 0..DIMS {
            let d = self.dim_order[k] as usize;
            q_centered[k] = q[d] - self.q_offset[d];
            q_scale_ord[k] = if self.q_inv_scale[d] != 0.0 {
                self.q_scale[d]
            } else {
                0.0
            };
        }

        let mut best_frame = 0usize;
        let mut best_cost = query.max_cost;
        let mut found = false;
        let mut visited_blocks = 0u32;

        let mut stack = [(0u32, 0.0f32); MAX_STACK];
        let mut sp = 0usize;
        let mut node_idx = 0usize;

        loop {
            let node = &self.nodes[node_idx];
            if node.is_leaf() {
                let block_idx = node.right_or_block as usize;
                let q_block = &self.q16_blocks[block_idx];
                let f_block = &self.f32_blocks[block_idx];
                visited_blocks += 1;

                if let Some(lane) = eval_block_i16_weighted(
                    q_block,
                    f_block,
                    &q_centered,
                    &q_scale_ord,
                    query.allowed_groups,
                    query.allow_sideways,
                    best_cost,
                ) {
                    let exact_c = eval_lane_exact(f_block, lane, q);
                    if exact_c < best_cost {
                        best_cost = exact_c;
                        best_frame = f_block.frame_idx[lane] as usize;
                        found = true;
                    }
                }

                loop {
                    if sp == 0 {
                        return SearchHit {
                            frame: best_frame,
                            cost: if found { best_cost } else { f32::INFINITY },
                            visited_blocks,
                        };
                    }
                    sp -= 1;
                    let (next_idx, next_lb) = stack[sp];
                    if next_lb < best_cost {
                        node_idx = next_idx as usize;
                        break;
                    }
                }
            } else {
                let left_idx = node_idx + 1;
                let right_idx = node.right_or_block as usize;
                let left = &self.nodes[left_idx];
                let right = &self.nodes[right_idx];

                let lb_l = if (left.mask(query.allow_sideways) & query.allowed_groups) != 0 {
                    left.min_reluctance + aabb_dist_sq(&left.min, &left.max, q)
                } else {
                    f32::INFINITY
                };
                let lb_r = if (right.mask(query.allow_sideways) & query.allowed_groups) != 0 {
                    right.min_reluctance + aabb_dist_sq(&right.min, &right.max, q)
                } else {
                    f32::INFINITY
                };

                let go_l = lb_l < best_cost;
                let go_r = lb_r < best_cost;

                match (go_l, go_r) {
                    (true, true) => {
                        let left_first = if lb_l != lb_r {
                            lb_l < lb_r
                        } else {
                            q[node.split_dim as usize] <= node.split_val
                        };
                        if left_first {
                            stack[sp] = (right_idx as u32, lb_r);
                            sp += 1;
                            node_idx = left_idx;
                        } else {
                            stack[sp] = (left_idx as u32, lb_l);
                            sp += 1;
                            node_idx = right_idx;
                        }
                    }
                    (true, false) => node_idx = left_idx,
                    (false, true) => node_idx = right_idx,
                    (false, false) => loop {
                        if sp == 0 {
                            return SearchHit {
                                frame: best_frame,
                                cost: if found { best_cost } else { f32::INFINITY },
                                visited_blocks,
                            };
                        }
                        sp -= 1;
                        let (next_idx, next_lb) = stack[sp];
                        if next_lb < best_cost {
                            node_idx = next_idx as usize;
                            break;
                        }
                    },
                }
            }
        }
    }

    /// Exact brute-force scan across all indexed blocks for parity testing and benchmarking.
    pub fn search_brute(&self, query: &SearchQuery) -> SearchHit {
        if self.f32_blocks.is_empty() || query.allowed_groups == 0 {
            return SearchHit {
                frame: 0,
                cost: f32::INFINITY,
                visited_blocks: 0,
            };
        }

        let q = &query.features;
        let mut best_frame = 0usize;
        let mut best_cost = query.max_cost;
        let mut found = false;

        for block in &self.f32_blocks {
            if let Some((frame, cost)) = eval_block_f32(
                block,
                q,
                query.allowed_groups,
                query.allow_sideways,
                best_cost,
            ) {
                best_frame = frame;
                best_cost = cost;
                found = true;
            }
        }

        SearchHit {
            frame: best_frame,
            cost: if found { best_cost } else { f32::INFINITY },
            visited_blocks: self.f32_blocks.len() as u32,
        }
    }
}

impl FeatureIndex for QuantizedSoaIndex {
    /// Exact branch-and-bound KD/AABB search with zero heap allocations.
    fn search(&self, query: &SearchQuery) -> SearchHit {
        if self.nodes.is_empty() || query.allowed_groups == 0 {
            return SearchHit {
                frame: 0,
                cost: f32::INFINITY,
                visited_blocks: 0,
            };
        }

        if let Some(q_i16) = self.try_quantize_query(&query.features) {
            return self.search_exact_q16_accel(query, &q_i16);
        }

        self.search_exact_f32(query)
    }

    #[inline]
    fn len(&self) -> usize {
        self.valid_count
    }
}

/// 4-way unrolled branchless auto-vectorized f32 squared Euclidean distance to AABB.
#[inline(always)]
fn aabb_dist_sq(min: &[f32; DIMS], max: &[f32; DIMS], q: &[f32; DIMS]) -> f32 {
    let mut acc = [0.0f32; 4];
    for chunk in 0..6 {
        let base = chunk * 4;
        for k in 0..4 {
            let d = base + k;
            let v = q[d];
            let c = v.max(min[d]).min(max[d]);
            let diff = v - c;
            acc[k] += diff * diff;
        }
    }
    let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for d in 24..DIMS {
        let v = q[d];
        let c = v.max(min[d]).min(max[d]);
        let diff = v - c;
        sum += diff * diff;
    }
    sum
}

/// Auto-vectorized Int16 -> Int32 squared distance to quantized AABB.
/// Uses `i16::abs_diff` (widening difference into `u16`, zero `i16` overflow hazard in debug
/// builds). Keeps the 24-dim core as a single counted loop so LLVM vectorizes `q_i16` as
/// 128-bit `v8i16` loads (`sabd.8h` + `umlal.4s`) instead of hoisting 24 scalar `ldrh` spills.
#[inline(always)]
fn aabb_dist_sq_i16(min_q: &[i16; DIMS], max_q: &[i16; DIMS], q_i16: &[i16; DIMS]) -> i32 {
    let mut sum = 0u32;
    for d in 0..24 {
        let v = q_i16[d];
        let c = v.max(min_q[d]).min(max_q[d]);
        let diff = v.abs_diff(c) as u32;
        sum += diff * diff;
    }
    for d in 24..DIMS {
        let v = q_i16[d];
        let c = v.max(min_q[d]).min(max_q[d]);
        let diff = v.abs_diff(c) as u32;
        sum += diff * diff;
    }
    sum as i32
}

/// Sound conservative Int16 -> Int32 lower bound on exact f32 AABB squared distance:
/// uses `i16::abs_diff` (zero `i16` overflow hazard) and subtracts 1 quantized tick from each
/// non-zero axis distance to account for `|q_u - round(q_u)| <= 0.5`.
#[inline(always)]
fn aabb_dist_sq_i16_sound(min_q: &[i16; DIMS], max_q: &[i16; DIMS], q_i16: &[i16; DIMS]) -> i32 {
    let mut sum = 0u32;
    for d in 0..24 {
        let v = q_i16[d];
        let c = v.max(min_q[d]).min(max_q[d]);
        let diff = v.abs_diff(c).saturating_sub(1) as u32;
        sum += diff * diff;
    }
    for d in 24..DIMS {
        let v = q_i16[d];
        let c = v.max(min_q[d]).min(max_q[d]);
        let diff = v.abs_diff(c).saturating_sub(1) as u32;
        sum += diff * diff;
    }
    sum as i32
}

/// Filters `mask` lanes against per-lane `group_bits` (cold path when a block holds mixed groups
/// and `allowed_groups` is a strict subset of the block's `union_mask`).
#[inline(never)]
fn filter_lanes_by_group(group_bits: &[u64; BLOCK], mask: u16, allowed_groups: u64) -> u16 {
    let mut filtered = 0u16;
    let mut rem = mask;
    while rem != 0 {
        let lane = rem.trailing_zeros() as usize;
        if (group_bits[lane] & allowed_groups) != 0 {
            filtered |= 1u16 << lane;
        }
        rem &= rem - 1;
    }
    filtered
}

/// Computes the bitmask of active lanes in an `F32Block` passing validity, sideways, and group filters.
#[inline(always)]
fn active_lane_mask_f32(block: &F32Block, allowed_groups: u64, allow_sideways: bool) -> u16 {
    let block_union = if allow_sideways {
        block.union_mask
    } else {
        block.non_sideways_union_mask
    };
    if (block_union & allowed_groups) == 0 {
        return 0;
    }

    let mut mask = block.valid_mask;
    if !allow_sideways {
        mask &= !block.sideways;
    }
    // Sound because `valid_mask` only marks lanes with non-zero `group_bits`: if every group bit
    // in `block_union` is allowed, every valid lane has `(group_bits[lane] & allowed_groups) != 0`.
    if block.uniform_group || (block_union & !allowed_groups) == 0 || mask == 0 {
        return mask;
    }

    filter_lanes_by_group(&block.group_bits, mask, allowed_groups)
}

/// Computes the bitmask of active lanes in a `Q16Block` without touching `F32Block` on the hot path.
#[inline(always)]
fn active_lane_mask_q16(
    q_block: &Q16Block,
    f32_blocks: &[F32Block],
    block_idx: usize,
    allowed_groups: u64,
    allow_sideways: bool,
) -> u16 {
    let block_union = if allow_sideways {
        q_block.union_mask
    } else {
        q_block.non_sideways_union_mask
    };
    if (block_union & allowed_groups) == 0 {
        return 0;
    }

    let mut mask = q_block.valid_mask;
    if !allow_sideways {
        mask &= !q_block.sideways;
    }
    if q_block.uniform_group || (block_union & !allowed_groups) == 0 || mask == 0 {
        return mask;
    }

    filter_lanes_by_group(&f32_blocks[block_idx].group_bits, mask, allowed_groups)
}

/// Auto-vectorized 16-lane exact `f32` squared-L2 block evaluator in canonical `0..DIMS`
/// summation order (0-ULP parity with `Database::search`) with mid-dimension early exit.
#[inline(always)]
fn eval_block_f32(
    block: &F32Block,
    q: &[f32; DIMS],
    allowed_groups: u64,
    allow_sideways: bool,
    best_cost: f32,
) -> Option<(usize, f32)> {
    let active = active_lane_mask_f32(block, allowed_groups, allow_sideways);
    if active == 0 {
        return None;
    }

    let mut costs = block.reluctance;

    for d in 0..14 {
        let qd = q[d];
        let col = &block.dims[d];
        for lane in 0..BLOCK {
            let diff = col[lane] - qd;
            costs[lane] += diff * diff;
        }
    }
    let mut min_c = costs[0];
    for lane in 1..BLOCK {
        if costs[lane] < min_c {
            min_c = costs[lane];
        }
    }
    if min_c >= best_cost {
        return None;
    }

    for d in 14..DIMS {
        let qd = q[d];
        let col = &block.dims[d];
        for lane in 0..BLOCK {
            let diff = col[lane] - qd;
            costs[lane] += diff * diff;
        }
    }

    let mut local_best = best_cost;
    let mut local_lane = usize::MAX;
    let mut rem = active;
    while rem != 0 {
        let lane = rem.trailing_zeros() as usize;
        let c = costs[lane];
        if c < local_best {
            local_best = c;
            local_lane = lane;
        }
        rem &= rem - 1;
    }

    if local_lane != usize::MAX {
        Some((block.frame_idx[local_lane] as usize, local_best))
    } else {
        None
    }
}

/// Accumulates one 16-lane quantized dimension column into split 8-lane `i32` accumulators.
/// Compiles to 7 NEON instructions (`ldp q` + 2x `sabd.8h` + 4x `umlal/umlal2.4s`) with
/// zero `i16` overflow hazard in debug builds.
#[inline(always)]
fn accum_q16_dim(lo: &mut [i32; 8], hi: &mut [i32; 8], col: &[i16; BLOCK], qd: i16) {
    for lane in 0..8 {
        let diff = col[lane].abs_diff(qd) as u32;
        lo[lane] = lo[lane].wrapping_add((diff * diff) as i32);
    }
    for lane in 0..8 {
        let diff = col[8 + lane].abs_diff(qd) as u32;
        hi[lane] = hi[lane].wrapping_add((diff * diff) as i32);
    }
}

#[inline(always)]
fn min16_i32(lo: &[i32; 8], hi: &[i32; 8]) -> i32 {
    let mut m = lo[0].min(hi[0]);
    for lane in 1..8 {
        m = m.min(lo[lane].min(hi[lane]));
    }
    m
}

/// Auto-vectorized 16-lane Int16 -> Int32 widening squared-L2 block evaluator (uniform scale).
///
/// Streams `Q16Block` in three 9-dimension stages ordered by descending global variance:
/// - Stage 1 (`0..9`, offsets `0..384` = 3 Apple Silicon cache lines) -> early reject
/// - Stage 2 (`9..18`, offsets `384..672`) -> early reject
/// - Stage 3 (`18..27`, offsets `672..960`) -> final check
/// Each 9-dim stage unrolls cleanly into 7 NEON instructions/dim (`ldp q` + `sabd.8h` +
/// `umlal/umlal2.4s`) with zero `i16` overflow hazard.
#[inline(always)]
fn eval_block_i16_uniform(
    q_block: &Q16Block,
    q_i16: &[i16; DIMS],
    active: u16,
    best_q_bound: i32,
) -> Option<(usize, i32)> {
    let rel = &q_block.q_reluctance;
    let mut lo: [i32; 8] = [
        rel[0], rel[1], rel[2], rel[3], rel[4], rel[5], rel[6], rel[7],
    ];
    let mut hi: [i32; 8] = [
        rel[8], rel[9], rel[10], rel[11], rel[12], rel[13], rel[14], rel[15],
    ];

    for d in 0..Q16_EARLY_EXIT_DIM {
        accum_q16_dim(&mut lo, &mut hi, &q_block.q16[d], q_i16[d]);
    }
    if min16_i32(&lo, &hi) >= best_q_bound {
        return None;
    }

    for d in Q16_EARLY_EXIT_DIM..18 {
        accum_q16_dim(&mut lo, &mut hi, &q_block.q16[d], q_i16[d]);
    }
    if min16_i32(&lo, &hi) >= best_q_bound {
        return None;
    }

    for d in 18..DIMS {
        accum_q16_dim(&mut lo, &mut hi, &q_block.q16[d], q_i16[d]);
    }
    if min16_i32(&lo, &hi) >= best_q_bound {
        return None;
    }

    let acc: [i32; BLOCK] = [
        lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7], hi[0], hi[1], hi[2], hi[3], hi[4],
        hi[5], hi[6], hi[7],
    ];

    let mut local_best = best_q_bound;
    let mut local_lane = usize::MAX;
    let mut rem = active;
    while rem != 0 {
        let lane = rem.trailing_zeros() as usize;
        let c = acc[lane];
        if c < local_best {
            local_best = c;
            local_lane = lane;
        }
        rem &= rem - 1;
    }

    if local_lane != usize::MAX {
        Some((local_lane, local_best))
    } else {
        None
    }
}

/// Fallback per-dim weighted Int16 -> f32 block evaluator for extreme scale disparities
/// or out-of-range queries (e.g. `±1e6`). Dequantizes before squaring to avoid overflow.
#[inline(always)]
fn eval_block_i16_weighted(
    q_block: &Q16Block,
    f_block: &F32Block,
    q_centered: &[f32; DIMS],
    q_scale_ord: &[f32; DIMS],
    allowed_groups: u64,
    allow_sideways: bool,
    best_cost: f32,
) -> Option<usize> {
    let active = active_lane_mask_f32(f_block, allowed_groups, allow_sideways);
    if active == 0 {
        return None;
    }

    let mut costs = f_block.reluctance;
    for k in 0..DIMS {
        let qc = q_centered[k];
        let s = q_scale_ord[k];
        let col = &q_block.q16[k];
        for lane in 0..BLOCK {
            let diff = (col[lane] as f32) * s - qc;
            costs[lane] += diff * diff;
        }
    }

    let mut local_best = best_cost;
    let mut local_lane = usize::MAX;
    let mut rem = active;
    while rem != 0 {
        let lane = rem.trailing_zeros() as usize;
        let c = costs[lane];
        if c < local_best {
            local_best = c;
            local_lane = lane;
        }
        rem &= rem - 1;
    }

    if local_lane != usize::MAX {
        Some(local_lane)
    } else {
        None
    }
}

/// Computes exact f32 cost for a single lane in an `F32Block` in canonical `0..DIMS` order.
#[inline(always)]
fn eval_lane_exact(block: &F32Block, lane: usize, q: &[f32; DIMS]) -> f32 {
    let mut sum = block.reluctance[lane];
    for d in 0..DIMS {
        let diff = block.dims[d][lane] - q[d];
        sum += diff * diff;
    }
    sum
}

struct BuildContext<'a> {
    features: &'a [[f32; DIMS]],
    reluctance: &'a [f32],
    sideways: &'a [bool],
    groups: &'a [u64],
    dim_order: [u8; DIMS],
    inv_dim_order: [u8; DIMS],
    q_inv_scale: [f32; DIMS],
    q_offset: [f32; DIMS],
    uniform_i32_fast: bool,
    uniform_inv_scale: f32,
    uniform_inv_scale_sq: f32,
}

fn pack_q16_node(
    ctx: &BuildContext<'_>,
    min: &[f32; DIMS],
    max: &[f32; DIMS],
    union_mask: u64,
    non_sideways_union_mask: u64,
    min_reluctance: f32,
    split_dim: u8,
    split_val: f32,
    right_or_block: u32,
) -> KdNodeQ16 {
    let mut min_q = [0i16; DIMS];
    let mut max_q = [0i16; DIMS];
    for k in 0..DIMS {
        let d = ctx.dim_order[k] as usize;
        min_q[k] = ((min[d] - ctx.q_offset[d]) * ctx.uniform_inv_scale)
            .floor()
            .clamp(-UNIFORM_Q_RANGE, UNIFORM_Q_RANGE) as i16;
        max_q[k] = ((max[d] - ctx.q_offset[d]) * ctx.uniform_inv_scale)
            .ceil()
            .clamp(-UNIFORM_Q_RANGE, UNIFORM_Q_RANGE) as i16;
    }
    let min_q_reluctance = ((min_reluctance as f64) * (ctx.uniform_inv_scale_sq as f64))
        .floor()
        .clamp((i32::MIN / 4) as f64, (i32::MAX / 4) as f64) as i32;
    let (split_dim_q, split_val_q) = if split_dim < DIMS as u8 {
        let orig_d = split_dim as usize;
        let qv = ((split_val - ctx.q_offset[orig_d]) * ctx.uniform_inv_scale)
            .round()
            .clamp(-UNIFORM_Q_RANGE, UNIFORM_Q_RANGE) as i16;
        (ctx.inv_dim_order[orig_d], qv)
    } else {
        (LEAF_SPLIT_DIM, 0)
    };
    KdNodeQ16 {
        union_mask,
        right_or_block,
        min_q_reluctance,
        min_q,
        max_q,
        split_val_q,
        split_dim: split_dim_q,
        has_non_sideways: u8::from(non_sideways_union_mask != 0),
    }
}

fn build_node(
    ctx: &BuildContext<'_>,
    indices: &mut [usize],
    depth: usize,
    nodes: &mut Vec<KdNode>,
    nodes_q16: &mut Vec<KdNodeQ16>,
    q16_blocks: &mut Vec<Q16Block>,
    f32_blocks: &mut Vec<F32Block>,
) {
    let count = indices.len();
    debug_assert!(count > 0);

    let mut min = [f32::INFINITY; DIMS];
    let mut max = [f32::NEG_INFINITY; DIMS];
    let mut sum = [0.0f64; DIMS];
    let mut sum_sq = [0.0f64; DIMS];
    let mut union_mask = 0u64;
    let mut non_sideways_union_mask = 0u64;
    let mut min_reluctance = f32::INFINITY;

    for &idx in indices.iter() {
        let f = &ctx.features[idx];
        for d in 0..DIMS {
            let v = f[d];
            if v < min[d] {
                min[d] = v;
            }
            if v > max[d] {
                max[d] = v;
            }
            let vd = v as f64;
            sum[d] += vd;
            sum_sq[d] += vd * vd;
        }
        let g = ctx.groups.get(idx).copied().unwrap_or(u64::MAX);
        let sw = ctx.sideways.get(idx).copied().unwrap_or(false);
        union_mask |= g;
        if !sw {
            non_sideways_union_mask |= g;
        }
        let rel = ctx.reluctance.get(idx).copied().unwrap_or(0.0);
        if rel < min_reluctance {
            min_reluctance = rel;
        }
    }

    if count <= BLOCK {
        let block_idx = f32_blocks.len() as u32;
        let (qb, fb) = pack_blocks(ctx, indices, union_mask, non_sideways_union_mask);
        q16_blocks.push(qb);
        f32_blocks.push(fb);
        nodes.push(KdNode {
            min,
            max,
            union_mask,
            non_sideways_union_mask,
            min_reluctance,
            split_val: 0.0,
            right_or_block: block_idx,
            split_dim: LEAF_SPLIT_DIM,
        });
        if ctx.uniform_i32_fast {
            nodes_q16.push(pack_q16_node(
                ctx,
                &min,
                &max,
                union_mask,
                non_sideways_union_mask,
                min_reluctance,
                LEAF_SPLIT_DIM,
                0.0,
                block_idx,
            ));
        }
        return;
    }

    // Choose split axis with highest variance (tie-break by spread).
    let inv_n = 1.0 / (count as f64);
    let mut split_dim = 0usize;
    let mut best_var = -1.0f64;
    let mut best_spread = -1.0f32;
    for d in 0..DIMS {
        let mean = sum[d] * inv_n;
        let var = (sum_sq[d] * inv_n - mean * mean).max(0.0);
        let spread = max[d] - min[d];
        if var > best_var || (var == best_var && spread > best_spread) {
            best_var = var;
            best_spread = spread;
            split_dim = d;
        }
    }

    let lo = min[split_dim];
    let spread = max[split_dim] - lo;

    let (mid, split_val) = if count <= 4 * BLOCK || spread <= 1e-12 || depth >= MAX_BINNED_DEPTH {
        median_block_aligned_split(ctx.features, indices, split_dim)
    } else if let Some((part_mid, sv)) =
        binned_diag_split(ctx.features, indices, split_dim, lo, spread)
    {
        (part_mid, sv)
    } else {
        median_block_aligned_split(ctx.features, indices, split_dim)
    };

    let my_idx = nodes.len();
    nodes.push(KdNode {
        min,
        max,
        union_mask,
        non_sideways_union_mask,
        min_reluctance,
        split_val,
        right_or_block: 0,
        split_dim: split_dim as u8,
    });
    if ctx.uniform_i32_fast {
        nodes_q16.push(pack_q16_node(
            ctx,
            &min,
            &max,
            union_mask,
            non_sideways_union_mask,
            min_reluctance,
            split_dim as u8,
            split_val,
            0,
        ));
    }

    let (left_slice, right_slice) = indices.split_at_mut(mid);
    build_node(
        ctx,
        left_slice,
        depth + 1,
        nodes,
        nodes_q16,
        q16_blocks,
        f32_blocks,
    );
    let right_idx = nodes.len() as u32;
    nodes[my_idx].right_or_block = right_idx;
    if ctx.uniform_i32_fast {
        nodes_q16[my_idx].right_or_block = right_idx;
    }
    build_node(
        ctx,
        right_slice,
        depth + 1,
        nodes,
        nodes_q16,
        q16_blocks,
        f32_blocks,
    );
}

/// Splits `indices` along `split_dim` at a `BLOCK`-aligned median to keep leaf SIMD lanes full.
fn median_block_aligned_split(
    features: &[[f32; DIMS]],
    indices: &mut [usize],
    split_dim: usize,
) -> (usize, f32) {
    let count = indices.len();
    let total_blocks = count.div_ceil(BLOCK);
    let mut mid = (total_blocks / 2) * BLOCK;
    if mid == 0 || mid >= count {
        mid = count / 2;
    }
    indices.select_nth_unstable_by(mid, |&a, &b| {
        features[a][split_dim].total_cmp(&features[b][split_dim])
    });
    let split_val = features[indices[mid]][split_dim];
    (mid, split_val)
}

/// Evaluates `SPLIT_BINS - 1` candidate planes along `split_dim`, picking the split that
/// minimizes `n_L * diag_sq(L) + n_R * diag_sq(R)` for tight, non-overlapping 27D AABBs.
fn binned_diag_split(
    features: &[[f32; DIMS]],
    indices: &mut [usize],
    split_dim: usize,
    lo: f32,
    spread: f32,
) -> Option<(usize, f32)> {
    let count = indices.len();
    let mut bin_count = [0usize; SPLIT_BINS];
    let mut bin_min = [[f32::INFINITY; DIMS]; SPLIT_BINS];
    let mut bin_max = [[f32::NEG_INFINITY; DIMS]; SPLIT_BINS];

    let scale = (SPLIT_BINS as f32) / spread;
    for &idx in indices.iter() {
        let f = &features[idx];
        let b = (((f[split_dim] - lo) * scale) as usize).min(SPLIT_BINS - 1);
        bin_count[b] += 1;
        for d in 0..DIMS {
            let v = f[d];
            if v < bin_min[b][d] {
                bin_min[b][d] = v;
            }
            if v > bin_max[b][d] {
                bin_max[b][d] = v;
            }
        }
    }

    let mut left_count = [0usize; SPLIT_BINS];
    let mut left_diag = [0.0f64; SPLIT_BINS];
    let mut cur_min = [f32::INFINITY; DIMS];
    let mut cur_max = [f32::NEG_INFINITY; DIMS];
    let mut cur_n = 0usize;
    for b in 0..SPLIT_BINS - 1 {
        cur_n += bin_count[b];
        if bin_count[b] > 0 {
            for d in 0..DIMS {
                cur_min[d] = cur_min[d].min(bin_min[b][d]);
                cur_max[d] = cur_max[d].max(bin_max[b][d]);
            }
        }
        left_count[b] = cur_n;
        left_diag[b] = if cur_n > 0 {
            aabb_diag_sq(&cur_min, &cur_max)
        } else {
            0.0
        };
    }

    let mut cur_min_r = [f32::INFINITY; DIMS];
    let mut cur_max_r = [f32::NEG_INFINITY; DIMS];
    let mut cur_nr = 0usize;
    let mut best_cost = f64::INFINITY;
    let mut best_plane = 0usize;
    let min_side = BLOCK.min(count / 4).max(1);

    for b in (1..SPLIT_BINS).rev() {
        cur_nr += bin_count[b];
        if bin_count[b] > 0 {
            for d in 0..DIMS {
                cur_min_r[d] = cur_min_r[d].min(bin_min[b][d]);
                cur_max_r[d] = cur_max_r[d].max(bin_max[b][d]);
            }
        }
        let nl = left_count[b - 1];
        if nl >= min_side && cur_nr >= min_side {
            let r_diag = aabb_diag_sq(&cur_min_r, &cur_max_r);
            let cost = (nl as f64) * left_diag[b - 1] + (cur_nr as f64) * r_diag;
            if cost < best_cost {
                best_cost = cost;
                best_plane = b;
            }
        }
    }

    if best_plane == 0 {
        return None;
    }

    let split_val = lo + (best_plane as f32) * (spread / (SPLIT_BINS as f32));
    // In-place Hoare-style partition into `< split_val` and `>= split_val`.
    let mut i = 0usize;
    let mut j = count;
    while i < j {
        if features[indices[i]][split_dim] < split_val {
            i += 1;
        } else {
            j -= 1;
            indices.swap(i, j);
        }
    }

    if i >= min_side && (count - i) >= min_side {
        Some((i, split_val))
    } else {
        None
    }
}

#[inline(always)]
fn aabb_diag_sq(min: &[f32; DIMS], max: &[f32; DIMS]) -> f64 {
    let mut sum = 0.0f64;
    for d in 0..DIMS {
        let span = (max[d] - min[d]) as f64;
        sum += span * span;
    }
    sum
}

fn pack_blocks(
    ctx: &BuildContext<'_>,
    indices: &[usize],
    union_mask: u64,
    non_sideways_union_mask: u64,
) -> (Q16Block, F32Block) {
    let mut dims = [[0.0f32; BLOCK]; DIMS];
    let mut q16 = [[0i16; BLOCK]; DIMS];
    let mut reluctance = [f32::INFINITY; BLOCK];
    let mut q_reluctance = [Q_RELUCTANCE_PAD; BLOCK];
    let mut frame_idx = [0u32; BLOCK];
    let mut group_bits = [0u64; BLOCK];
    let mut sideways = 0u16;
    let mut valid_mask = 0u16;

    let q_clamp = if ctx.uniform_i32_fast {
        UNIFORM_Q_RANGE
    } else {
        PER_DIM_Q_RANGE
    };

    let mut first_group: Option<u64> = None;
    let mut uniform_group = true;

    for (lane, &idx) in indices.iter().enumerate() {
        let f = &ctx.features[idx];
        for d in 0..DIMS {
            dims[d][lane] = f[d];
        }
        for k in 0..DIMS {
            let d = ctx.dim_order[k] as usize;
            let qv = ((f[d] - ctx.q_offset[d]) * ctx.q_inv_scale[d])
                .round()
                .clamp(-q_clamp, q_clamp) as i16;
            q16[k][lane] = qv;
        }
        let g = ctx.groups.get(idx).copied().unwrap_or(u64::MAX);
        frame_idx[lane] = idx as u32;
        group_bits[lane] = g;

        if g != 0 {
            let rel = ctx.reluctance.get(idx).copied().unwrap_or(0.0);
            reluctance[lane] = rel;
            q_reluctance[lane] = if ctx.uniform_i32_fast {
                ((rel as f64) * (ctx.uniform_inv_scale_sq as f64))
                    .round()
                    .clamp((i32::MIN / 4) as f64, (i32::MAX / 4) as f64) as i32
            } else {
                0
            };
            match first_group {
                None => first_group = Some(g),
                Some(fg) if fg != g => uniform_group = false,
                _ => {}
            }
            if ctx.sideways.get(idx).copied().unwrap_or(false) {
                sideways |= 1u16 << lane;
            }
            valid_mask |= 1u16 << lane;
        }
    }

    let q_block = Q16Block {
        q_reluctance,
        union_mask,
        non_sideways_union_mask,
        sideways,
        valid_mask,
        uniform_group,
        _pad: [0; 11],
        q16,
    };

    let f_block = F32Block {
        reluctance,
        union_mask,
        non_sideways_union_mask,
        sideways,
        valid_mask,
        uniform_group,
        _pad: [0; 43],
        dims,
        frame_idx,
        group_bits,
    };

    (q_block, f_block)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next_u64(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0
        }
        fn next_f32(&mut self) -> f32 {
            ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
        }
        fn next_signed(&mut self) -> f32 {
            self.next_f32() * 2.0 - 1.0
        }
    }

    fn synth_structured(
        n: usize,
        seed: u64,
    ) -> (Vec<[f32; DIMS]>, Vec<f32>, Vec<bool>, Vec<bool>, Vec<u64>) {
        let mut rng = Lcg(seed);
        let mut features = Vec::with_capacity(n);
        let mut reluctance = Vec::with_capacity(n);
        let mut sideways = Vec::with_capacity(n);
        let mut valid = Vec::with_capacity(n);
        let mut groups = Vec::with_capacity(n);

        let clips = 8usize;
        let per_clip = n.div_ceil(clips);
        for i in 0..n {
            let clip = i / per_clip;
            let t = (i % per_clip) as f32 * (1.0 / 60.0);
            let speed = 0.5 + (clip as f32) * 0.65 + 0.25 * (t * 0.7).sin();
            let omega = 0.6 * (t * 0.4 + clip as f32).sin();
            let phase = t * (1.5 + speed * 1.4);
            let is_sw = clip == 6 || clip == 7;

            let mut f = [0.0f32; DIMS];
            // Feet pos (0..6)
            f[0] = -0.14 + 0.05 * phase.cos();
            f[1] = (phase.sin().max(0.0)) * 0.18 * speed.min(2.5);
            f[2] = 0.35 * speed.min(3.0) * phase.sin();
            f[3] = 0.14 - 0.05 * phase.cos();
            f[4] = ((-phase.sin()).max(0.0)) * 0.18 * speed.min(2.5);
            f[5] = -0.35 * speed.min(3.0) * phase.sin();
            // Feet vel (6..12)
            f[6] = -0.15 * phase.sin() + if is_sw { speed * 0.6 } else { 0.0 };
            f[7] = 0.3 * phase.cos();
            f[8] = speed * phase.cos();
            f[9] = 0.15 * phase.sin() + if is_sw { speed * 0.6 } else { 0.0 };
            f[10] = -0.3 * phase.cos();
            f[11] = -speed * phase.cos();
            // Hips vel (12..15)
            f[12] = if is_sw { speed * 0.85 } else { 0.1 * omega };
            f[13] = 0.08 * (2.0 * phase).sin();
            f[14] = if is_sw { speed * 0.3 } else { speed };
            // Future traj pos (15..21) and dir (21..27)
            for k in 0..3 {
                let dt = (k + 1) as f32 / 3.0;
                let yaw = omega * dt;
                f[15 + k * 2] =
                    (if is_sw { speed * 0.8 } else { 0.0 }) * dt + 0.5 * speed * yaw * dt;
                f[16 + k * 2] = (if is_sw { speed * 0.3 } else { speed }) * dt * yaw.cos();
                f[21 + k * 2] = yaw.sin() * 1.5;
                f[22 + k * 2] = yaw.cos() * 1.5;
            }
            for d in 0..DIMS {
                f[d] += rng.next_signed() * 0.06;
            }
            features.push(f);
            reluctance.push(if clip % 3 == 0 { 0.5 } else { 0.0 });
            sideways.push(is_sw);
            valid.push((i % per_clip) + MIN_RUNWAY < per_clip);
            groups.push(1u64 << (clip % 8));
        }

        (features, reluctance, sideways, valid, groups)
    }

    #[test]
    fn exact_matches_brute_random() {
        let mut rng = Lcg(0x1234_5678_9abc_def0);
        let n = 1500;
        let mut features = Vec::with_capacity(n);
        let mut reluctance = Vec::with_capacity(n);
        let mut sideways = Vec::with_capacity(n);
        let mut valid = Vec::with_capacity(n);
        let mut groups = Vec::with_capacity(n);

        for i in 0..n {
            let mut f = [0.0f32; DIMS];
            for d in 0..DIMS {
                f[d] = rng.next_signed() * 3.0;
            }
            features.push(f);
            reluctance.push(rng.next_f32() * 0.8);
            sideways.push(i % 5 == 0);
            valid.push(i % 13 != 0);
            groups.push(1u64 << (i % 6));
        }

        let idx =
            QuantizedSoaIndex::from_features(&features, &reluctance, &sideways, &valid, &groups);
        assert_eq!(idx.len(), valid.iter().filter(|&&v| v).count());

        for q_i in 0..120 {
            let mut qf = [0.0f32; DIMS];
            for d in 0..DIMS {
                qf[d] = rng.next_signed() * 3.2;
            }
            let query = SearchQuery {
                features: qf,
                allowed_groups: match q_i % 4 {
                    0 => u64::MAX,
                    1 => 0b0011,
                    2 => 0b10101,
                    _ => 1u64 << (q_i % 6),
                },
                allow_sideways: q_i % 2 == 0,
                max_cost: f32::INFINITY,
            };
            let brute = idx.search_brute(&query);
            let exact = idx.search(&query);
            assert!(
                (exact.cost - brute.cost).abs() <= 1e-5,
                "q={q_i}: exact={} brute={} diff={}",
                exact.cost,
                brute.cost,
                (exact.cost - brute.cost).abs()
            );
        }
    }

    #[test]
    fn exact_matches_brute_structured() {
        let (features, reluctance, sideways, valid, groups) = synth_structured(4000, 0xCAFE_BABE);
        let idx =
            QuantizedSoaIndex::from_features(&features, &reluctance, &sideways, &valid, &groups);
        let mut rng = Lcg(0xDEAD_BEEF);

        let mut total_visited = 0u64;
        for q_i in 0..200 {
            let base = &features[(rng.next_u64() as usize) % features.len()];
            let mut qf = *base;
            for d in 0..DIMS {
                qf[d] += rng.next_signed() * 0.25;
            }
            let query = SearchQuery {
                features: qf,
                allowed_groups: if q_i % 3 == 0 {
                    0b0000_1111
                } else {
                    u64::MAX
                },
                allow_sideways: q_i % 4 != 0,
                max_cost: f32::INFINITY,
            };
            let brute = idx.search_brute(&query);
            let exact = idx.search(&query);
            total_visited += exact.visited_blocks as u64;
            assert!(
                (exact.cost - brute.cost).abs() <= 1e-5,
                "q={q_i}: exact={} brute={}",
                exact.cost,
                brute.cost
            );
        }

        let avg_visited = (total_visited as f64) / 200.0;
        assert!(
            avg_visited < (idx.block_count() as f64) * 0.25,
            "expected tree pruning on structured data, avg_visited={avg_visited}, total_blocks={}",
            idx.block_count()
        );
    }

    #[test]
    fn bitmask_gating_and_subtree_skip() {
        let (features, reluctance, sideways, valid, groups) = synth_structured(2048, 42);
        let idx =
            QuantizedSoaIndex::from_features(&features, &reluctance, &sideways, &valid, &groups);

        // Disjoint missing group returns INFINITY with 0 visited blocks.
        let miss = idx.search(&SearchQuery {
            features: features[100],
            allowed_groups: 1u64 << 40,
            allow_sideways: true,
            max_cost: f32::INFINITY,
        });
        assert!(miss.cost.is_infinite());
        assert_eq!(miss.visited_blocks, 0);

        // Single group strictly filters returned frame.
        let mask = 1u64 << 3;
        let hit = idx.search(&SearchQuery {
            features: features[100],
            allowed_groups: mask,
            allow_sideways: true,
            max_cost: f32::INFINITY,
        });
        assert!(hit.cost.is_finite());
        assert_ne!(groups[hit.frame] & mask, 0);
        let brute = idx.search_brute(&SearchQuery {
            features: features[100],
            allowed_groups: mask,
            allow_sideways: true,
            max_cost: f32::INFINITY,
        });
        assert!((hit.cost - brute.cost).abs() <= 1e-5);
    }

    #[test]
    fn sideways_filter_respected() {
        let mut features = Vec::new();
        let mut sideways = Vec::new();
        for i in 0..64 {
            let is_sw = i < 32;
            let val = if is_sw {
                0.0
            } else {
                2.0 + (i as f32) * 0.01
            };
            features.push([val; DIMS]);
            sideways.push(is_sw);
        }
        let idx = QuantizedSoaIndex::from_features(&features, &[], &sideways, &[], &[]);

        let q_no_sw = SearchQuery {
            features: [0.0; DIMS],
            allowed_groups: u64::MAX,
            allow_sideways: false,
            max_cost: f32::INFINITY,
        };
        let hit_no_sw = idx.search(&q_no_sw);
        assert!(!sideways[hit_no_sw.frame]);
        assert!((hit_no_sw.cost - idx.search_brute(&q_no_sw).cost).abs() <= 1e-5);
        let fast_no_sw = idx.search_fast(&q_no_sw);
        assert!(!sideways[fast_no_sw.frame]);

        let q_sw = SearchQuery {
            allow_sideways: true,
            ..q_no_sw
        };
        let hit_sw = idx.search(&q_sw);
        assert!(sideways[hit_sw.frame]);
        assert!(hit_sw.cost < 1e-6);
    }

    #[test]
    fn int16_fast_mode_within_one_percent() {
        let (features, reluctance, sideways, valid, groups) = synth_structured(4000, 0x9999);
        let idx =
            QuantizedSoaIndex::from_features(&features, &reluctance, &sideways, &valid, &groups);
        assert!(idx.uniform_i32_fast);

        let mut rng = Lcg(0x7777);
        let mut max_rel_delta = 0.0f32;
        for q_i in 0..250 {
            let base = &features[(rng.next_u64() as usize) % features.len()];
            let mut qf = *base;
            for d in 0..DIMS {
                qf[d] += rng.next_signed() * 0.25;
            }
            let query = SearchQuery {
                features: qf,
                allowed_groups: if q_i % 5 == 0 { 0b1111 } else { u64::MAX },
                allow_sideways: q_i % 3 != 0,
                max_cost: f32::INFINITY,
            };
            let exact = idx.search(&query);
            let fast = idx.search_fast(&query);
            let denom = exact.cost.max(1e-4);
            let rel_delta = (fast.cost - exact.cost).abs() / denom;
            if rel_delta > max_rel_delta {
                max_rel_delta = rel_delta;
            }
        }
        assert!(
            max_rel_delta <= 0.01,
            "Int16 top-1 cost delta exceeded 1%: {:.4}%",
            max_rel_delta * 100.0
        );

        // Also test extreme scale disparity (non-uniform per-dim fallback path).
        let mut wild_features = features.clone();
        for f in &mut wild_features {
            f[0] *= 5000.0;
            f[1] *= 0.01;
        }
        let wild_idx = QuantizedSoaIndex::from_features(
            &wild_features,
            &reluctance,
            &sideways,
            &valid,
            &groups,
        );
        assert!(!wild_idx.uniform_i32_fast);
        let q = SearchQuery {
            features: wild_features[123],
            ..SearchQuery::default()
        };
        let exact = wild_idx.search(&q);
        let fast = wild_idx.search_fast(&q);
        assert!((fast.cost - exact.cost).abs() / exact.cost.max(1e-4) <= 0.01);
    }

    #[test]
    fn extreme_queries_and_i16_extrema_zero_overflow_panic() {
        let (features, reluctance, sideways, valid, groups) = synth_structured(512, 0xABCD);
        let idx =
            QuantizedSoaIndex::from_features(&features, &reluctance, &sideways, &valid, &groups);
        assert!(idx.uniform_i32_fast);

        // Extreme ±1e6 queries (both uniform sign and alternating signs) must never panic in debug.
        let extreme_vectors = [
            [1e6f32; DIMS],
            [-1e6f32; DIMS],
            core::array::from_fn(|d| if d % 2 == 0 { 1e6f32 } else { -1e6f32 }),
            core::array::from_fn(|d| if d % 3 == 0 { 1e6f32 } else { 0.0 }),
        ];
        for qf in extreme_vectors {
            let query = SearchQuery {
                features: qf,
                allowed_groups: u64::MAX,
                allow_sideways: true,
                max_cost: f32::INFINITY,
            };
            let brute = idx.search_brute(&query);
            let exact = idx.search(&query);
            let fast = idx.search_fast(&query);
            assert!(exact.cost.is_finite());
            assert!(fast.cost.is_finite());
            assert!((exact.cost - brute.cost).abs() / brute.cost.max(1.0) <= 1e-5);
            assert!((fast.cost - brute.cost).abs() / brute.cost.max(1.0) <= 1e-2);
        }

        // Corpus spanning ±1e6 (exercises uniform i32 fast path right up to ±UNIFORM_Q_QUERY_LIMIT).
        let huge_feats: Vec<[f32; DIMS]> = (0..64)
            .map(|i| {
                let s = if i % 2 == 0 { 1.0 } else { -1.0 };
                let mag = 1e6 * ((i as f32) / 63.0);
                core::array::from_fn(|d| s * mag * (1.0 - 0.01 * (d as f32)))
            })
            .collect();
        let huge_idx = QuantizedSoaIndex::from_features(&huge_feats, &[], &[], &[], &[]);
        assert!(huge_idx.uniform_i32_fast);
        for sign in [1.0f32, -1.0f32] {
            let q = SearchQuery {
                features: [sign * 1e6; DIMS],
                ..SearchQuery::default()
            };
            let e = huge_idx.search(&q);
            let f = huge_idx.search_fast(&q);
            assert!(e.cost.is_finite() && f.cost.is_finite());
        }

        // Direct i16 extrema check on the widening subtract kernels (catches any i16 - i16 regression).
        let min_q = [-20_000i16; DIMS];
        let max_q = [-19_000i16; DIMS];
        let far_q = [20_000i16; DIMS];
        // Note: |20_000 - (-19_000)| = 39_000 > i16::MAX (32_767), which panics under `i16 - i16`
        // in debug builds, while widening to `i32` before subtraction succeeds cleanly.
        let mut single_min = [0i16; DIMS];
        let mut single_max = [0i16; DIMS];
        let mut single_q = [0i16; DIMS];
        single_min[0] = min_q[0];
        single_max[0] = max_q[0];
        single_q[0] = far_q[0];
        assert_eq!(
            aabb_dist_sq_i16(&single_min, &single_max, &single_q),
            39_000i32 * 39_000i32
        );
        assert_eq!(
            aabb_dist_sq_i16_sound(&single_min, &single_max, &single_q),
            38_999i32 * 38_999i32
        );

        let mut q_block = Q16Block {
            q_reluctance: [0; BLOCK],
            union_mask: u64::MAX,
            non_sideways_union_mask: u64::MAX,
            sideways: 0,
            valid_mask: 1,
            uniform_group: true,
            _pad: [0; 11],
            q16: [[0; BLOCK]; DIMS],
        };
        q_block.q16[0][0] = -20_000;
        let hit = eval_block_i16_uniform(&q_block, &single_q, 1, i32::MAX);
        assert_eq!(hit, Some((0, 40_000i32 * 40_000i32)));
    }

    #[test]
    fn max_cost_and_empty_tiny_edge_cases() {
        // Empty index
        let empty = QuantizedSoaIndex::from_features(&[], &[], &[], &[], &[]);
        assert!(empty.is_empty());
        assert!(empty.search(&SearchQuery::default()).cost.is_infinite());
        assert!(empty.search_fast(&SearchQuery::default()).cost.is_infinite());
        assert!(empty.search_brute(&SearchQuery::default()).cost.is_infinite());

        // All invalid
        let all_inv =
            QuantizedSoaIndex::from_features(&[[1.0; DIMS]; 20], &[], &[], &[false; 20], &[]);
        assert!(all_inv.is_empty());
        assert!(all_inv.search(&SearchQuery::default()).cost.is_infinite());

        // Tiny sizes around BLOCK boundary + duplicates
        for &n in &[1usize, 2, 15, 16, 17, 31, 32, 33] {
            let feats: Vec<[f32; DIMS]> = (0..n).map(|i| [(i as f32) * 0.5; DIMS]).collect();
            let idx = QuantizedSoaIndex::from_features(&feats, &[], &[], &[], &[]);
            assert_eq!(idx.len(), n);
            let q = SearchQuery {
                features: [2.2; DIMS],
                ..SearchQuery::default()
            };
            let b = idx.search_brute(&q);
            let e = idx.search(&q);
            let f = idx.search_fast(&q);
            assert!((e.cost - b.cost).abs() <= 1e-5);
            assert!((f.cost - b.cost).abs() / b.cost.max(1e-4) <= 0.01);

            // Tight max_cost rejects everything cleanly.
            let tight = idx.search(&SearchQuery {
                max_cost: (b.cost * 0.5).max(0.0),
                ..q
            });
            assert!(tight.cost.is_infinite());
            let tight_fast = idx.search_fast(&SearchQuery {
                max_cost: (b.cost * 0.5).max(0.0),
                ..q
            });
            assert!(tight_fast.cost.is_infinite());
        }

        // All identical points (zero variance across every dimension)
        let dup = QuantizedSoaIndex::from_features(&[[3.0; DIMS]; 50], &[], &[], &[], &[]);
        assert_eq!(dup.len(), 50);
        let hit = dup.search(&SearchQuery {
            features: [3.0; DIMS],
            ..SearchQuery::default()
        });
        assert!(hit.cost < 1e-6);
    }

    #[test]
    fn from_database_matches_database_search() {
        let db = crate::own::database(&crate::own::Style::default());
        let idx = QuantizedSoaIndex::from_database(&db, |clip| 1u64 << (clip % 64));
        let mut rng = Lcg(0x55AA_33CC);

        for i in 0..40 {
            let base = &db.features[(rng.next_u64() as usize) % db.features.len()];
            let mut q = *base;
            for d in 0..DIMS {
                q[d] += rng.next_signed() * 0.2;
            }
            let allow_sw = i % 2 == 0;
            let (_db_frame, db_cost) = db.search(&q, &[], allow_sw);
            let hit = idx.search(&SearchQuery {
                features: q,
                allowed_groups: u64::MAX,
                allow_sideways: allow_sw,
                max_cost: f32::INFINITY,
            });
            assert!(
                (hit.cost - db_cost).abs() <= 1e-5,
                "iter={i}: idx={} db={}",
                hit.cost,
                db_cost
            );
        }
    }
}
