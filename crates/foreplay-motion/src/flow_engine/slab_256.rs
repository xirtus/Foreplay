// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Exact 256-clip `[u64; 4]` SoA `Q16` slab pruning index (`Slab256Index`).
//!
//! Upgrades the 64-bit `union_mask` in [`crate::flow_engine::kdtree::Q16Block`] to an exact
//! 256-bit [`Mask256`] (`[u64; 4]`) stored per KD/AABB internal node and per 16-lane SoA leaf
//! block, eliminating `clip % 64` aliasing across up to 256 clips while preserving an exact
//! overflow-tag fallback (`Vec<u32>`) for libraries exceeding 256 clips (e.g. Rocketbox 326).
//!
//! Every node and leaf lower bound widens quantized `Q16` bounds by `+1` quantization step
//! before pruning, and surviving lanes are verified in exact `f32`, mathematically guaranteeing
//! zero false negatives against exact `f32` brute-force search.

use crate::database::DIMS;
use crate::flow_engine::kdtree::BLOCK;

/// Exact 256-bit clip availability mask (`[u64; 4]`) with zero `clip % 64` aliasing.
///
/// Bit `c` (for `0 <= c < 256`) lives in word `c >> 6` at shift `c & 63`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct Mask256(pub [u64; 4]);

impl Mask256 {
    /// Empty mask permitting no clips in `0..256`.
    pub const EMPTY: Self = Self([0; 4]);

    /// Full mask permitting all clips in `0..256`.
    pub const ALL: Self = Self([u64::MAX; 4]);

    /// Returns a mask with only `clip` enabled, or `None` if `clip >= 256`.
    #[inline]
    pub const fn from_clip(clip: usize) -> Option<Self> {
        if clip >= 256 {
            return None;
        }
        let mut words = [0u64; 4];
        words[clip >> 6] = 1u64 << (clip & 63);
        Some(Self(words))
    }

    /// Branchless overlap test between two 256-bit masks.
    #[inline]
    pub const fn intersects(self, other: Self) -> bool {
        ((self.0[0] & other.0[0])
            | (self.0[1] & other.0[1])
            | (self.0[2] & other.0[2])
            | (self.0[3] & other.0[3]))
            != 0
    }

    /// Branchless bitwise union.
    #[inline]
    pub const fn or(self, other: Self) -> Self {
        Self([
            self.0[0] | other.0[0],
            self.0[1] | other.0[1],
            self.0[2] | other.0[2],
            self.0[3] | other.0[3],
        ])
    }

    /// Branchless bitwise intersection.
    #[inline]
    pub const fn and(self, other: Self) -> Self {
        Self([
            self.0[0] & other.0[0],
            self.0[1] & other.0[1],
            self.0[2] & other.0[2],
            self.0[3] & other.0[3],
        ])
    }

    /// Branchless empty test.
    #[inline]
    pub const fn is_empty(self) -> bool {
        (self.0[0] | self.0[1] | self.0[2] | self.0[3]) == 0
    }

    /// Returns `true` iff `clip < 256` and its corresponding bit is set.
    #[inline]
    pub const fn contains_clip(self, clip: usize) -> bool {
        if clip >= 256 {
            return false;
        }
        (self.0[clip >> 6] & (1u64 << (clip & 63))) != 0
    }

    /// Enables `clip` when `clip < 256` (no-op for `clip >= 256`).
    #[inline]
    pub fn set_clip(&mut self, clip: usize) {
        if clip < 256 {
            self.0[clip >> 6] |= 1u64 << (clip & 63);
        }
    }

    /// Number of enabled clips in `0..256`.
    #[inline]
    pub const fn count_ones(self) -> u32 {
        self.0[0].count_ones()
            + self.0[1].count_ones()
            + self.0[2].count_ones()
            + self.0[3].count_ones()
    }
}

/// Bit flag tagging a child reference as a leaf index into `Slab256Index::blocks`.
const LEAF_FLAG: u32 = 1u32 << 31;

/// Sentinel root value for an empty index.
const EMPTY_ROOT: u32 = u32::MAX;

/// Maximum explicit DFS stack depth (balanced median splits keep depth <= 32 for trillions of frames).
const MAX_STACK: usize = 64;

/// Uniform `i16` quantization half-range keeping `27 * (3501 + 4500)^2 < i32::MAX`.
const UNIFORM_Q_HALF: f64 = 3500.0;

/// Maximum absolute quantized query coordinate accepted by the pure-`i32` fast loop.
const UNIFORM_Q_QUERY_LIMIT: f64 = 4500.0;

/// Per-dim `i16` quantization half-range used when feature spans vary by > 64x across dims.
const PER_DIM_Q_HALF: f64 = 32000.0;

/// Maximum allowed `max_span / min_nonzero_span` ratio for the uniform pure-`i32` fast path.
const UNIFORM_MAX_SPAN_RATIO: f64 = 64.0;

/// Early-exit checkpoint dimension in `Slab256Block` (header 128 B + 9 * 32 B = 416 B).
const EARLY_EXIT_DIM: usize = 9;

/// Exact 192-byte (`1.5 × 128 B` cache line) internal KD/AABB node with 256-bit masks.
///
/// Masks occupy bytes `0..64` so mask-pruned subtrees never fault in `q_min`/`q_max`.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
struct Slab256Node {
    /// Exact union mask of all valid frames with `clip < 256` in this subtree.
    union_mask: Mask256,
    /// Exact union mask of all valid non-sideways frames with `clip < 256`.
    non_sideways_mask: Mask256,
    /// Left child reference (internal index or `LEAF_FLAG | block_idx`).
    left_child: u32,
    /// Right child reference (internal index or `LEAF_FLAG | block_idx`).
    right_child: u32,
    /// Split coordinate in quantized `ordered_dim` space for near-child-first DFS.
    split_q: i16,
    /// Ordered split dimension index (`0..DIMS`).
    split_dim: u8,
    /// Non-zero if this subtree holds any valid frame with `clip >= 256`.
    has_overflow: u8,
    /// Non-zero if this subtree holds any valid non-sideways frame with `clip >= 256`.
    non_sideways_has_overflow: u8,
    _pad: [u8; 7],
    /// Quantized per-ordered-dim AABB minimum (`[-Q_HALF, Q_HALF]`).
    q_min: [i16; DIMS],
    /// Quantized per-ordered-dim AABB maximum (`[-Q_HALF, Q_HALF]`).
    q_max: [i16; DIMS],
}

const _: () = assert!(core::mem::size_of::<Slab256Node>() == 192);

/// Exact 1,024-byte (`8 × 128 B` cache line) hot quantized SoA leaf slab block.
///
/// Header, 256-bit masks, overflow slice descriptor, and per-lane `clip_ids` all fit inside
/// the first 128-byte Apple Silicon cache line (`offset 0..128`).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
struct Slab256Block {
    /// Exact union mask of all valid frames with `clip < 256` in this block.
    union_mask: Mask256,
    /// Exact union mask of all valid non-sideways frames with `clip < 256`.
    non_sideways_mask: Mask256,
    /// Start index into `Slab256Index::overflow_tags`.
    overflow_start: u32,
    /// Number of sorted unique `clip >= 256` tags belonging to this block.
    overflow_len: u16,
    /// Bit `k` is 1 iff lane `k` belongs to a sideways clip.
    sideways: u16,
    /// Bit `k` is 1 iff lane `k` holds a valid searchable frame.
    valid_mask: u16,
    /// Non-zero iff all valid lanes in this block share the exact same `clip_id`.
    uniform_clip: u8,
    /// Non-zero iff this block contains any valid frame with `clip >= 256`.
    has_overflow: u8,
    /// Non-zero iff this block contains any valid non-sideways frame with `clip >= 256`.
    non_sideways_has_overflow: u8,
    _pad: [u8; 19],
    /// Exact `u16` clip id per lane (supports up to 65,535 clips without aliasing).
    clip_ids: [u16; BLOCK],
    /// Quantized feature coordinates transposed as `[ordered_dim][lane]`.
    q16: [[i16; BLOCK]; DIMS],
    _tail: [u8; 32],
}

const _: () = assert!(core::mem::size_of::<Slab256Block>() == 1024);

/// Scratch item carried during KD-tree construction.
struct BuildItem {
    frame_idx: u32,
    clip_id: u16,
    sideways: bool,
    q16: [i16; DIMS],
    features: [f32; DIMS],
}

/// Exact 256-clip `[u64; 4]` SoA `Q16` quantized KD/AABB pruning index.
///
/// Hot traversal touches only 192-byte internal [`Slab256Node`]s and 1,024-byte [`Slab256Block`]
/// leaves (`~76 B/frame` hot working set vs `108 B/frame` raw `f32` AoS). The cold exact `f32`
/// table (`exact_features` / `exact_frame_idx`) is read only for lanes surviving the widened
/// `Q16` lower bound.
#[derive(Clone, Debug)]
pub struct Slab256Index {
    root: u32,
    frame_count: usize,
    uniform_i32: bool,
    uniform_inv_step: f64,
    uniform_inv_step2: f64,
    dim_order: [u8; DIMS],
    mid_ord: [f64; DIMS],
    step_ord: [f64; DIMS],
    nodes: Vec<Slab256Node>,
    blocks: Vec<Slab256Block>,
    /// Flat per-block sorted unique overflow clip tags (`clip_id >= 256`).
    overflow_tags: Vec<u32>,
    /// Sorted unique overflow clip tags (`clip_id >= 256`) across the whole index.
    all_overflow_tags: Vec<u32>,
    /// Cold canonical-order exact `f32` feature rows laid out by `block_idx * BLOCK + lane`.
    exact_features: Vec<[f32; DIMS]>,
    /// Cold original frame indices laid out by `block_idx * BLOCK + lane`.
    exact_frame_idx: Vec<u32>,
}

impl Slab256Index {
    /// Builds an exact 256-clip `Slab256Index` from raw feature rows and per-frame metadata.
    ///
    /// Frames with `runway_ok[i] == false` (such as clips shorter than
    /// [`crate::database::MIN_RUNWAY`]) or non-finite feature values are excluded.
    /// Clip IDs in `0..256` populate exact [`Mask256`] bits; clip IDs `>= 256` (e.g. Rocketbox
    /// 326) are tracked in `overflow_tags` with zero bit aliasing.
    pub fn build(
        features: &[[f32; DIMS]],
        clip_ids: &[u16],
        sideways: &[bool],
        runway_ok: &[bool],
    ) -> Self {
        let n = features
            .len()
            .min(clip_ids.len())
            .min(sideways.len())
            .min(runway_ok.len());

        let mut valid_indices = Vec::with_capacity(n);
        for i in 0..n {
            if runway_ok[i] && features[i].iter().all(|v| v.is_finite()) {
                valid_indices.push(i);
            }
        }

        if valid_indices.is_empty() {
            return Self::empty();
        }

        // Compute per-dim bounds, mean, and variance in f64 for precision.
        let mut lo = [f64::INFINITY; DIMS];
        let mut hi = [f64::NEG_INFINITY; DIMS];
        let mut sum = [0.0f64; DIMS];
        let mut sum_sq = [0.0f64; DIMS];

        for &idx in &valid_indices {
            let row = &features[idx];
            for d in 0..DIMS {
                let v = row[d] as f64;
                if v < lo[d] {
                    lo[d] = v;
                }
                if v > hi[d] {
                    hi[d] = v;
                }
                sum[d] += v;
                sum_sq[d] += v * v;
            }
        }

        let inv_n = 1.0 / (valid_indices.len() as f64);
        let mut var = [0.0f64; DIMS];
        let mut mid_canon = [0.0f64; DIMS];
        let mut span_canon = [0.0f64; DIMS];
        let mut max_span = 0.0f64;
        let mut min_nonzero_span = f64::INFINITY;

        for d in 0..DIMS {
            let mean = sum[d] * inv_n;
            var[d] = (sum_sq[d] * inv_n - mean * mean).max(0.0);
            mid_canon[d] = 0.5 * (lo[d] + hi[d]);
            let s = 0.5 * (hi[d] - lo[d]);
            span_canon[d] = s;
            if s > max_span {
                max_span = s;
            }
            if s > 0.0 && s < min_nonzero_span {
                min_nonzero_span = s;
            }
        }

        // Order dimensions by descending global variance for maximum early rejection.
        let mut dim_order = [0u8; DIMS];
        for (k, slot) in dim_order.iter_mut().enumerate() {
            *slot = k as u8;
        }
        dim_order.sort_by(|&a, &b| {
            var[b as usize]
                .partial_cmp(&var[a as usize])
                .unwrap_or(core::cmp::Ordering::Equal)
        });

        let uniform_i32 = max_span > 0.0
            && min_nonzero_span.is_finite()
            && (max_span / min_nonzero_span) <= UNIFORM_MAX_SPAN_RATIO;

        let (uniform_inv_step, uniform_inv_step2) = if uniform_i32 {
            // Inflate by 1e-6 so every valid frame maps strictly inside [-3500, 3500] without clamping.
            let step = (max_span * (1.0 + 1e-6)) / UNIFORM_Q_HALF;
            let inv = 1.0 / step;
            (inv, inv * inv)
        } else {
            (0.0, 0.0)
        };

        let mut mid_ord = [0.0f64; DIMS];
        let mut step_ord = [0.0f64; DIMS];
        let mut inv_step_ord = [0.0f64; DIMS];

        for k in 0..DIMS {
            let d = dim_order[k] as usize;
            mid_ord[k] = mid_canon[d];
            if uniform_i32 {
                let s = (max_span * (1.0 + 1e-6)) / UNIFORM_Q_HALF;
                step_ord[k] = s;
                inv_step_ord[k] = uniform_inv_step;
            } else if span_canon[d] > 0.0 {
                let s = (span_canon[d] * (1.0 + 1e-6)) / PER_DIM_Q_HALF;
                step_ord[k] = s;
                inv_step_ord[k] = 1.0 / s;
            } else {
                step_ord[k] = 0.0;
                inv_step_ord[k] = 0.0;
            }
        }

        let q_limit = if uniform_i32 {
            UNIFORM_Q_HALF
        } else {
            PER_DIM_Q_HALF
        };

        let mut items = Vec::with_capacity(valid_indices.len());
        let mut all_overflow_tags = Vec::new();
        for &idx in &valid_indices {
            let row = features[idx];
            let clip_id = clip_ids[idx];
            if clip_id as usize >= 256 {
                all_overflow_tags.push(clip_id as u32);
            }
            let mut q16 = [0i16; DIMS];
            for k in 0..DIMS {
                let d = dim_order[k] as usize;
                let inv = inv_step_ord[k];
                if inv > 0.0 {
                    let qv = ((row[d] as f64 - mid_ord[k]) * inv)
                        .round()
                        .clamp(-q_limit, q_limit);
                    q16[k] = qv as i16;
                } else {
                    q16[k] = 0;
                }
            }
            items.push(BuildItem {
                frame_idx: idx as u32,
                clip_id,
                sideways: sideways[idx],
                q16,
                features: row,
            });
        }
        all_overflow_tags.sort_unstable();
        all_overflow_tags.dedup();

        let n_blocks = items.len().div_ceil(BLOCK);
        let mut nodes = Vec::with_capacity(n_blocks.saturating_sub(1));
        let mut blocks = Vec::with_capacity(n_blocks);
        let mut overflow_tags = Vec::new();
        let mut exact_features = Vec::with_capacity(n_blocks * BLOCK);
        let mut exact_frame_idx = Vec::with_capacity(n_blocks * BLOCK);

        let (root, _, _, _, _, _, _) = build_subtree(
            &mut items,
            &mut nodes,
            &mut blocks,
            &mut overflow_tags,
            &mut exact_features,
            &mut exact_frame_idx,
        );

        Self {
            root,
            frame_count: valid_indices.len(),
            uniform_i32,
            uniform_inv_step,
            uniform_inv_step2,
            dim_order,
            mid_ord,
            step_ord,
            nodes,
            blocks,
            overflow_tags,
            all_overflow_tags,
            exact_features,
            exact_frame_idx,
        }
    }

    /// Empty index constructor.
    #[inline]
    pub fn empty() -> Self {
        Self {
            root: EMPTY_ROOT,
            frame_count: 0,
            uniform_i32: false,
            uniform_inv_step: 0.0,
            uniform_inv_step2: 0.0,
            dim_order: [0; DIMS],
            mid_ord: [0.0; DIMS],
            step_ord: [0.0; DIMS],
            nodes: Vec::new(),
            blocks: Vec::new(),
            overflow_tags: Vec::new(),
            all_overflow_tags: Vec::new(),
            exact_features: Vec::new(),
            exact_frame_idx: Vec::new(),
        }
    }

    /// Exact squared-distance nearest-neighbor search over clips permitted by `allowed` (`0..256`).
    ///
    /// Returns `Some((frame_idx, exact_f32_dist_sq))` matching brute-force `f32` search with
    /// zero false negatives. Clips `>= 256` are excluded here (zero aliasing); use
    /// [`Self::search_exact_with_overflow`] when querying overflow clip IDs.
    #[inline]
    pub fn search_exact(
        &self,
        q: &[f32; DIMS],
        allowed: &Mask256,
        allow_sideways: bool,
    ) -> Option<(usize, f32)> {
        self.search_exact_with_overflow(q, allowed, &[], allow_sideways)
    }

    /// Exact squared-distance nearest-neighbor search supporting both `0..256` [`Mask256`] bits
    /// and overflow clip IDs `>= 256` (e.g. Rocketbox 326) with zero false negatives.
    #[inline]
    pub fn search_exact_with_overflow(
        &self,
        q: &[f32; DIMS],
        allowed: &Mask256,
        allowed_overflow: &[u32],
        allow_sideways: bool,
    ) -> Option<(usize, f32)> {
        self.search_exact_with_overflow_and_max_cost(
            q,
            allowed,
            allowed_overflow,
            allow_sideways,
            f32::INFINITY,
        )
    }

    /// Exact squared-distance nearest-neighbor search supporting `0..256` [`Mask256`] bits,
    /// overflow clip IDs `>= 256`, and a tight upper-bound cutoff `max_cost` (`d2 <= max_cost`
    /// when `max_cost` is finite) so multi-tree forests prune cross-tree DFS immediately.
    pub fn search_exact_with_overflow_and_max_cost(
        &self,
        q: &[f32; DIMS],
        allowed: &Mask256,
        allowed_overflow: &[u32],
        allow_sideways: bool,
        max_cost: f32,
    ) -> Option<(usize, f32)> {
        if self.root == EMPTY_ROOT || max_cost.is_nan() || max_cost < 0.0 {
            return None;
        }
        let overflow_active = !allowed_overflow.is_empty() && !self.all_overflow_tags.is_empty();
        if allowed.is_empty() && !overflow_active {
            return None;
        }
        if !q.iter().all(|v| v.is_finite()) {
            return None;
        }

        if self.uniform_i32 {
            let mut qq = [0i16; DIMS];
            let mut in_range = true;
            for k in 0..DIMS {
                let d = self.dim_order[k] as usize;
                let qv = (q[d] as f64 - self.mid_ord[k]) * self.uniform_inv_step;
                if qv.abs() > UNIFORM_Q_QUERY_LIMIT {
                    in_range = false;
                    break;
                }
                qq[k] = qv.round() as i16;
            }
            if in_range {
                return self.search_uniform_i32(
                    q,
                    &qq,
                    allowed,
                    allowed_overflow,
                    overflow_active,
                    allow_sideways,
                    max_cost,
                );
            }
        }

        self.search_per_dim_f64(
            q,
            allowed,
            allowed_overflow,
            overflow_active,
            allow_sideways,
            max_cost,
        )
    }

    /// Number of valid searchable frames stored in this index.
    #[inline]
    pub fn len(&self) -> usize {
        self.frame_count
    }

    /// Returns `true` if the index contains no searchable frames.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.frame_count == 0
    }

    /// Number of internal KD/AABB nodes.
    #[inline]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Number of 16-lane SoA leaf blocks.
    #[inline]
    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    /// Returns `true` if the pure-`i32` uniform quantization path is active.
    #[inline]
    pub fn uses_uniform_i32(&self) -> bool {
        self.uniform_i32
    }

    /// Returns `true` if any indexed frame has `clip_id >= 256`.
    #[inline]
    pub fn has_overflow_clips(&self) -> bool {
        !self.all_overflow_tags.is_empty()
    }

    /// Sorted unique clip IDs `>= 256` present in this index.
    #[inline]
    pub fn overflow_tags(&self) -> &[u32] {
        &self.all_overflow_tags
    }

    /// Hot quantized working-set footprint in bytes (`nodes + blocks + overflow_tags`).
    ///
    /// This is the entire footprint scanned during branch-and-bound traversal and is
    /// substantially smaller than raw `f32` AoS features (`108 B/frame`).
    #[inline]
    pub fn hot_bytes(&self) -> usize {
        self.nodes.len() * core::mem::size_of::<Slab256Node>()
            + self.blocks.len() * core::mem::size_of::<Slab256Block>()
            + self.overflow_tags.len() * core::mem::size_of::<u32>()
    }

    /// Cold exact `f32` verification store footprint in bytes.
    #[inline]
    pub fn exact_slab_bytes(&self) -> usize {
        self.exact_features.len() * core::mem::size_of::<[f32; DIMS]>()
            + self.exact_frame_idx.len() * core::mem::size_of::<u32>()
    }

    /// Equivalent raw `f32` AoS feature buffer size (`len * 27 * 4` bytes).
    #[inline]
    pub fn raw_aos_bytes(&self) -> usize {
        self.frame_count * core::mem::size_of::<[f32; DIMS]>()
    }

    /// Exact total memory footprint of this index (inline struct + hot slabs + cold exact store).
    #[inline]
    pub fn bytes(&self) -> usize {
        core::mem::size_of::<Self>()
            + self.hot_bytes()
            + self.all_overflow_tags.len() * core::mem::size_of::<u32>()
            + self.exact_slab_bytes()
    }

    /// Converts an exact `f32` squared distance into a mathematically safe `i32` lower-bound cutoff.
    #[inline]
    fn f32_to_q_cutoff(&self, best_d2: f32) -> i32 {
        if !best_d2.is_finite() {
            return i32::MAX;
        }
        // Cushion covers worst-case f32 summation rounding (~1.6e-6) by >60x.
        let scaled = (best_d2 as f64) * self.uniform_inv_step2 * (1.0 + 1e-4) + 2.0;
        if scaled >= (i32::MAX - 1) as f64 {
            i32::MAX
        } else {
            scaled.ceil() as i32
        }
    }

    #[inline]
    fn node_eligible(
        node: &Slab256Node,
        allowed: &Mask256,
        overflow_active: bool,
        allow_sideways: bool,
    ) -> bool {
        let mask = if allow_sideways {
            node.union_mask
        } else {
            node.non_sideways_mask
        };
        if mask.intersects(*allowed) {
            return true;
        }
        if overflow_active {
            return if allow_sideways {
                node.has_overflow != 0
            } else {
                node.non_sideways_has_overflow != 0
            };
        }
        false
    }

    #[inline]
    fn block_eligible(
        &self,
        block: &Slab256Block,
        allowed: &Mask256,
        allowed_overflow: &[u32],
        overflow_active: bool,
        allow_sideways: bool,
    ) -> bool {
        let mask = if allow_sideways {
            block.union_mask
        } else {
            block.non_sideways_mask
        };
        if mask.intersects(*allowed) {
            return true;
        }
        if overflow_active {
            let has_ov = if allow_sideways {
                block.has_overflow != 0
            } else {
                block.non_sideways_has_overflow != 0
            };
            if has_ov {
                let start = block.overflow_start as usize;
                let end = start + block.overflow_len as usize;
                return self.overflow_tags[start..end]
                    .iter()
                    .any(|tag| allowed_overflow.contains(tag));
            }
        }
        false
    }

    fn search_uniform_i32(
        &self,
        q: &[f32; DIMS],
        qq: &[i16; DIMS],
        allowed: &Mask256,
        allowed_overflow: &[u32],
        overflow_active: bool,
        allow_sideways: bool,
        max_cost: f32,
    ) -> Option<(usize, f32)> {
        let mut best_d2 = max_cost;
        let mut best_frame = usize::MAX;
        let mut q_cutoff = self.f32_to_q_cutoff(best_d2);

        let mut stack = [(0u32, 0i32); MAX_STACK];
        let mut sp = 0usize;
        let mut cur = self.root;

        loop {
            if (cur & LEAF_FLAG) != 0 {
                let block_idx = (cur & !LEAF_FLAG) as usize;
                self.scan_block_uniform_i32(
                    block_idx,
                    q,
                    qq,
                    allowed,
                    allowed_overflow,
                    overflow_active,
                    allow_sideways,
                    &mut best_d2,
                    &mut best_frame,
                    &mut q_cutoff,
                );
            } else {
                let node = &self.nodes[cur as usize];
                if Self::node_eligible(node, allowed, overflow_active, allow_sideways)
                    && node_lb_i32(node, qq, q_cutoff) <= q_cutoff
                {
                    let go_left = qq[node.split_dim as usize] <= node.split_q;
                    let (near, far) = if go_left {
                        (node.left_child, node.right_child)
                    } else {
                        (node.right_child, node.left_child)
                    };

                    // Evaluate far child bound only if internal; leaf bounds are deferred directly to scan.
                    if let Some(far_lb) = self.child_lb_if_eligible(
                        far,
                        qq,
                        q_cutoff,
                        allowed,
                        allowed_overflow,
                        overflow_active,
                        allow_sideways,
                    ) {
                        if sp < MAX_STACK {
                            stack[sp] = (far, far_lb);
                            sp += 1;
                        }
                    }

                    // Descend directly into near child without touching the stack.
                    if self.child_eligible_shallow(
                        near,
                        allowed,
                        allowed_overflow,
                        overflow_active,
                        allow_sideways,
                    ) {
                        cur = near;
                        continue;
                    }
                }
            }

            // Pop next unpruned branch from the explicit DFS stack.
            loop {
                if sp == 0 {
                    return if best_frame != usize::MAX {
                        Some((best_frame, best_d2))
                    } else {
                        None
                    };
                }
                sp -= 1;
                let (child, lb) = stack[sp];
                if lb <= q_cutoff {
                    cur = child;
                    break;
                }
            }
        }
    }

    #[inline]
    fn child_eligible_shallow(
        &self,
        child: u32,
        allowed: &Mask256,
        allowed_overflow: &[u32],
        overflow_active: bool,
        allow_sideways: bool,
    ) -> bool {
        if (child & LEAF_FLAG) != 0 {
            let block = &self.blocks[(child & !LEAF_FLAG) as usize];
            self.block_eligible(block, allowed, allowed_overflow, overflow_active, allow_sideways)
        } else {
            let node = &self.nodes[child as usize];
            Self::node_eligible(node, allowed, overflow_active, allow_sideways)
        }
    }

    #[inline]
    fn child_lb_if_eligible(
        &self,
        child: u32,
        qq: &[i16; DIMS],
        q_cutoff: i32,
        allowed: &Mask256,
        allowed_overflow: &[u32],
        overflow_active: bool,
        allow_sideways: bool,
    ) -> Option<i32> {
        if (child & LEAF_FLAG) != 0 {
            let block = &self.blocks[(child & !LEAF_FLAG) as usize];
            if self.block_eligible(block, allowed, allowed_overflow, overflow_active, allow_sideways)
            {
                // Leaf has no separate node AABB; defer straight to exact block scan.
                Some(0)
            } else {
                None
            }
        } else {
            let node = &self.nodes[child as usize];
            if !Self::node_eligible(node, allowed, overflow_active, allow_sideways) {
                return None;
            }
            let lb = node_lb_i32(node, qq, q_cutoff);
            if lb <= q_cutoff { Some(lb) } else { None }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn scan_block_uniform_i32(
        &self,
        block_idx: usize,
        q: &[f32; DIMS],
        qq: &[i16; DIMS],
        allowed: &Mask256,
        allowed_overflow: &[u32],
        overflow_active: bool,
        allow_sideways: bool,
        best_d2: &mut f32,
        best_frame: &mut usize,
        q_cutoff: &mut i32,
    ) {
        let block = &self.blocks[block_idx];
        let mut elig = block.valid_mask;
        if !allow_sideways {
            elig &= !block.sideways;
        }
        if elig == 0 {
            return;
        }

        if block.uniform_clip == 0 {
            let mut rem = elig;
            while rem != 0 {
                let lane = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                let clip = block.clip_ids[lane] as usize;
                let ok = if clip < 256 {
                    allowed.contains_clip(clip)
                } else {
                    overflow_active && allowed_overflow.contains(&(clip as u32))
                };
                if !ok {
                    elig &= !(1u16 << lane);
                }
            }
            if elig == 0 {
                return;
            }
        } else if !self.block_eligible(
            block,
            allowed,
            allowed_overflow,
            overflow_active,
            allow_sideways,
        ) {
            return;
        }

        // Accumulate lower bound across top-variance dimensions first for early exit.
        let mut sums = [0i32; BLOCK];
        let cutoff = *q_cutoff;
        for d in 0..EARLY_EXIT_DIM {
            let qd = qq[d];
            let col = &block.q16[d];
            for lane in 0..BLOCK {
                let g = qd.abs_diff(col[lane]).saturating_sub(1) as i32;
                sums[lane] += g * g;
            }
        }

        if cutoff < i32::MAX {
            let mut rem = elig;
            while rem != 0 {
                let lane = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                if sums[lane] > cutoff {
                    elig &= !(1u16 << lane);
                }
            }
            if elig == 0 {
                return;
            }
        }

        for d in EARLY_EXIT_DIM..DIMS {
            let qd = qq[d];
            let col = &block.q16[d];
            for lane in 0..BLOCK {
                let g = qd.abs_diff(col[lane]).saturating_sub(1) as i32;
                sums[lane] += g * g;
            }
        }

        let base = block_idx * BLOCK;
        let mut rem = elig;
        while rem != 0 {
            let lane = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            if sums[lane] <= *q_cutoff {
                let exact = dist2_f32(&self.exact_features[base + lane], q);
                let frame = self.exact_frame_idx[base + lane] as usize;
                if exact < *best_d2 || (exact == *best_d2 && frame < *best_frame) {
                    *best_d2 = exact;
                    *best_frame = frame;
                    *q_cutoff = self.f32_to_q_cutoff(exact);
                }
            }
        }
    }

    /// Exact fallback traversal using widened per-dimension `f64` AABB bounds (`next_down`/`next_up`).
    ///
    /// Handles >64x feature-scale spans, zero-variance constant databases, and out-of-range
    /// queries (`|q_quantized| > 4500`) with zero false negatives.
    fn search_per_dim_f64(
        &self,
        q: &[f32; DIMS],
        allowed: &Mask256,
        allowed_overflow: &[u32],
        overflow_active: bool,
        allow_sideways: bool,
        max_cost: f32,
    ) -> Option<(usize, f32)> {
        let mut q_ord = [0.0f64; DIMS];
        for k in 0..DIMS {
            q_ord[k] = q[self.dim_order[k] as usize] as f64;
        }

        let mut best_d2 = max_cost;
        let mut best_frame = usize::MAX;
        let mut best_d2_cap = if max_cost.is_finite() {
            (max_cost as f64) * (1.0 + 1e-4) + 1e-12
        } else {
            f64::INFINITY
        };

        let mut stack = [(0u32, 0.0f64); MAX_STACK];
        let mut sp = 0usize;
        let mut cur = self.root;

        loop {
            if (cur & LEAF_FLAG) != 0 {
                let block_idx = (cur & !LEAF_FLAG) as usize;
                let block = &self.blocks[block_idx];
                let mut elig = block.valid_mask;
                if !allow_sideways {
                    elig &= !block.sideways;
                }
                if elig != 0
                    && self.block_eligible(
                        block,
                        allowed,
                        allowed_overflow,
                        overflow_active,
                        allow_sideways,
                    )
                {
                    let base = block_idx * BLOCK;
                    while elig != 0 {
                        let lane = elig.trailing_zeros() as usize;
                        elig &= elig - 1;
                        if block.uniform_clip == 0 {
                            let clip = block.clip_ids[lane] as usize;
                            let ok = if clip < 256 {
                                allowed.contains_clip(clip)
                            } else {
                                overflow_active && allowed_overflow.contains(&(clip as u32))
                            };
                            if !ok {
                                continue;
                            }
                        }
                        let exact = dist2_f32(&self.exact_features[base + lane], q);
                        let frame = self.exact_frame_idx[base + lane] as usize;
                        if exact < best_d2 || (exact == best_d2 && frame < best_frame) {
                            best_d2 = exact;
                            best_frame = frame;
                            best_d2_cap = (exact as f64) * (1.0 + 1e-4) + 1e-12;
                        }
                    }
                }
            } else {
                let node = &self.nodes[cur as usize];
                if Self::node_eligible(node, allowed, overflow_active, allow_sideways)
                    && self.node_lb_f64(node, &q_ord, best_d2_cap) <= best_d2_cap
                {
                    let sd = node.split_dim as usize;
                    let split_val = self.mid_ord[sd] + (node.split_q as f64) * self.step_ord[sd];
                    let (near, far) = if q_ord[sd] <= split_val {
                        (node.left_child, node.right_child)
                    } else {
                        (node.right_child, node.left_child)
                    };

                    if (far & LEAF_FLAG) != 0 {
                        let fb = &self.blocks[(far & !LEAF_FLAG) as usize];
                        if self.block_eligible(
                            fb,
                            allowed,
                            allowed_overflow,
                            overflow_active,
                            allow_sideways,
                        ) && sp < MAX_STACK
                        {
                            stack[sp] = (far, 0.0);
                            sp += 1;
                        }
                    } else {
                        let fn_node = &self.nodes[far as usize];
                        if Self::node_eligible(fn_node, allowed, overflow_active, allow_sideways) {
                            let lb = self.node_lb_f64(fn_node, &q_ord, best_d2_cap);
                            if lb <= best_d2_cap && sp < MAX_STACK {
                                stack[sp] = (far, lb);
                                sp += 1;
                            }
                        }
                    }

                    if self.child_eligible_shallow(
                        near,
                        allowed,
                        allowed_overflow,
                        overflow_active,
                        allow_sideways,
                    ) {
                        cur = near;
                        continue;
                    }
                }
            }

            loop {
                if sp == 0 {
                    return if best_frame != usize::MAX {
                        Some((best_frame, best_d2))
                    } else {
                        None
                    };
                }
                sp -= 1;
                let (child, lb) = stack[sp];
                if lb <= best_d2_cap {
                    cur = child;
                    break;
                }
            }
        }
    }

    #[inline]
    fn node_lb_f64(&self, node: &Slab256Node, q_ord: &[f64; DIMS], cutoff: f64) -> f64 {
        let mut sum = 0.0f64;
        for k in 0..DIMS {
            let step = self.step_ord[k];
            let mid = self.mid_ord[k];
            let qv = q_ord[k];
            let gap = if step == 0.0 {
                qv - mid
            } else {
                // Widen by +1 quantization step on both sides with IEEE-754 outward rounding.
                let lo = (mid + (node.q_min[k] as f64 - 1.0) * step).next_down();
                let hi = (mid + (node.q_max[k] as f64 + 1.0) * step).next_up();
                if qv < lo {
                    lo - qv
                } else if qv > hi {
                    qv - hi
                } else {
                    0.0
                }
            };
            sum += gap * gap;
            if sum > cutoff {
                return sum;
            }
        }
        sum
    }
}

/// Pure-`i32` lower bound from quantized query `qq` to `node`'s `+1`-step-widened AABB.
///
/// Widening `[q_min, q_max]` to `[q_min - 1, q_max + 1]` absorbs both the frame rounding error
/// (`<= 0.5` step) and the query rounding error (`<= 0.5` step) simultaneously.
#[inline(always)]
fn node_lb_i32(node: &Slab256Node, qq: &[i16; DIMS], cutoff: i32) -> i32 {
    let mut sum = 0i32;
    for d in 0..DIMS {
        let q = qq[d] as i32;
        let lo = node.q_min[d] as i32 - 1;
        let hi = node.q_max[d] as i32 + 1;
        let g = if q < lo {
            lo - q
        } else if q > hi {
            q - hi
        } else {
            0
        };
        sum += g * g;
        if sum > cutoff {
            return sum;
        }
    }
    sum
}

/// Canonical `0..DIMS` exact `f32` squared Euclidean distance.
#[inline(always)]
fn dist2_f32(a: &[f32; DIMS], b: &[f32; DIMS]) -> f32 {
    let mut s = 0.0f32;
    for d in 0..DIMS {
        let diff = a[d] - b[d];
        s += diff * diff;
    }
    s
}

type BuildSummary = (u32, [i16; DIMS], [i16; DIMS], Mask256, Mask256, u8, u8);

fn build_subtree(
    items: &mut [BuildItem],
    nodes: &mut Vec<Slab256Node>,
    blocks: &mut Vec<Slab256Block>,
    overflow_tags: &mut Vec<u32>,
    exact_features: &mut Vec<[f32; DIMS]>,
    exact_frame_idx: &mut Vec<u32>,
) -> BuildSummary {
    if items.len() <= BLOCK {
        return emit_leaf(
            items,
            blocks,
            overflow_tags,
            exact_features,
            exact_frame_idx,
        );
    }

    // Choose the ordered dimension with the widest quantized span.
    let mut q_min = [i16::MAX; DIMS];
    let mut q_max = [i16::MIN; DIMS];
    for it in items.iter() {
        for d in 0..DIMS {
            if it.q16[d] < q_min[d] {
                q_min[d] = it.q16[d];
            }
            if it.q16[d] > q_max[d] {
                q_max[d] = it.q16[d];
            }
        }
    }

    let mut split_dim = 0usize;
    let mut best_spread = -1i32;
    for d in 0..DIMS {
        let spread = q_max[d] as i32 - q_min[d] as i32;
        if spread > best_spread {
            best_spread = spread;
            split_dim = d;
        }
    }

    // Block-aligned median split keeps every leaf except at most one 100% full and bounds depth <= log2(N/16).
    let n_blocks = items.len().div_ceil(BLOCK);
    let mid = (n_blocks / 2) * BLOCK;
    items.select_nth_unstable_by_key(mid, |it| it.q16[split_dim]);
    let split_q = items[mid].q16[split_dim];

    // Reserve node slot before recursing so parents sit ahead of children in DFS memory order.
    let node_idx = nodes.len();
    nodes.push(Slab256Node {
        union_mask: Mask256::EMPTY,
        non_sideways_mask: Mask256::EMPTY,
        left_child: 0,
        right_child: 0,
        split_q,
        split_dim: split_dim as u8,
        has_overflow: 0,
        non_sideways_has_overflow: 0,
        _pad: [0; 7],
        q_min,
        q_max,
    });

    let (left_slice, right_slice) = items.split_at_mut(mid);
    let (left_ref, l_min, l_max, l_mask, l_ns_mask, l_ov, l_ns_ov) = build_subtree(
        left_slice,
        nodes,
        blocks,
        overflow_tags,
        exact_features,
        exact_frame_idx,
    );
    let (right_ref, r_min, r_max, r_mask, r_ns_mask, r_ov, r_ns_ov) = build_subtree(
        right_slice,
        nodes,
        blocks,
        overflow_tags,
        exact_features,
        exact_frame_idx,
    );

    let mut out_min = [0i16; DIMS];
    let mut out_max = [0i16; DIMS];
    for d in 0..DIMS {
        out_min[d] = l_min[d].min(r_min[d]);
        out_max[d] = l_max[d].max(r_max[d]);
    }
    let union_mask = l_mask.or(r_mask);
    let non_sideways_mask = l_ns_mask.or(r_ns_mask);
    let has_overflow = l_ov | r_ov;
    let non_sideways_has_overflow = l_ns_ov | r_ns_ov;

    let node = &mut nodes[node_idx];
    node.union_mask = union_mask;
    node.non_sideways_mask = non_sideways_mask;
    node.left_child = left_ref;
    node.right_child = right_ref;
    node.has_overflow = has_overflow;
    node.non_sideways_has_overflow = non_sideways_has_overflow;
    node.q_min = out_min;
    node.q_max = out_max;

    (
        node_idx as u32,
        out_min,
        out_max,
        union_mask,
        non_sideways_mask,
        has_overflow,
        non_sideways_has_overflow,
    )
}

fn emit_leaf(
    items: &[BuildItem],
    blocks: &mut Vec<Slab256Block>,
    overflow_tags: &mut Vec<u32>,
    exact_features: &mut Vec<[f32; DIMS]>,
    exact_frame_idx: &mut Vec<u32>,
) -> BuildSummary {
    let block_idx = blocks.len();
    let mut q_min = [i16::MAX; DIMS];
    let mut q_max = [i16::MIN; DIMS];
    let mut union_mask = Mask256::EMPTY;
    let mut non_sideways_mask = Mask256::EMPTY;
    let mut sideways = 0u16;
    let mut valid_mask = 0u16;
    let mut has_overflow = 0u8;
    let mut non_sideways_has_overflow = 0u8;
    let mut clip_ids = [0u16; BLOCK];
    let mut q16 = [[0i16; BLOCK]; DIMS];
    let mut local_overflow = Vec::new();

    let first_clip = items.first().map(|it| it.clip_id).unwrap_or(0);
    let mut uniform_clip = 1u8;

    for (lane, it) in items.iter().enumerate() {
        valid_mask |= 1u16 << lane;
        clip_ids[lane] = it.clip_id;
        if it.clip_id != first_clip {
            uniform_clip = 0;
        }

        if it.sideways {
            sideways |= 1u16 << lane;
        }

        let clip = it.clip_id as usize;
        if clip < 256 {
            union_mask.set_clip(clip);
            if !it.sideways {
                non_sideways_mask.set_clip(clip);
            }
        } else {
            has_overflow = 1;
            if !it.sideways {
                non_sideways_has_overflow = 1;
            }
            local_overflow.push(clip as u32);
        }

        for d in 0..DIMS {
            let v = it.q16[d];
            q16[d][lane] = v;
            if v < q_min[d] {
                q_min[d] = v;
            }
            if v > q_max[d] {
                q_max[d] = v;
            }
        }

        exact_features.push(it.features);
        exact_frame_idx.push(it.frame_idx);
    }

    for _ in items.len()..BLOCK {
        exact_features.push([0.0; DIMS]);
        exact_frame_idx.push(u32::MAX);
    }

    let overflow_start = overflow_tags.len() as u32;
    if !local_overflow.is_empty() {
        local_overflow.sort_unstable();
        local_overflow.dedup();
        overflow_tags.extend_from_slice(&local_overflow);
    }
    let overflow_len = local_overflow.len() as u16;

    blocks.push(Slab256Block {
        union_mask,
        non_sideways_mask,
        overflow_start,
        overflow_len,
        sideways,
        valid_mask,
        uniform_clip,
        has_overflow,
        non_sideways_has_overflow,
        _pad: [0; 19],
        clip_ids,
        q16,
        _tail: [0; 32],
    });

    (
        LEAF_FLAG | (block_idx as u32),
        q_min,
        q_max,
        union_mask,
        non_sideways_mask,
        has_overflow,
        non_sideways_has_overflow,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);

    impl Rng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }

        fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
            let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
            lo + (hi - lo) * u
        }

        fn next_usize(&mut self, limit: usize) -> usize {
            (self.next_u64() as usize) % limit
        }
    }

    fn brute_force(
        features: &[[f32; DIMS]],
        clip_ids: &[u16],
        sideways: &[bool],
        runway_ok: &[bool],
        q: &[f32; DIMS],
        allowed: &Mask256,
        allowed_overflow: &[u32],
        allow_sideways: bool,
    ) -> Option<(usize, f32)> {
        let mut best = None::<(usize, f32)>;
        for i in 0..features.len() {
            if !runway_ok[i] {
                continue;
            }
            if !allow_sideways && sideways[i] {
                continue;
            }
            let c = clip_ids[i] as usize;
            let ok = if c < 256 {
                allowed.contains_clip(c)
            } else {
                allowed_overflow.contains(&(c as u32))
            };
            if !ok {
                continue;
            }
            let d2 = dist2_f32(&features[i], q);
            match best {
                None => best = Some((i, d2)),
                Some((bi, bd)) if d2 < bd || (d2 == bd && i < bi) => best = Some((i, d2)),
                _ => {}
            }
        }
        best
    }

    #[test]
    fn mask256_primitives_and_bounds() {
        assert!(Mask256::EMPTY.is_empty());
        assert!(!Mask256::ALL.is_empty());
        assert_eq!(Mask256::ALL.count_ones(), 256);
        assert!(Mask256::from_clip(256).is_none());
        assert!(Mask256::from_clip(325).is_none());

        let boundary = [0usize, 63, 64, 127, 128, 191, 255];
        for &a in &boundary {
            let ma = Mask256::from_clip(a).unwrap();
            assert!(ma.contains_clip(a));
            assert_eq!(ma.count_ones(), 1);
            assert!(ma.intersects(Mask256::ALL));
            assert!(!ma.intersects(Mask256::EMPTY));
            for &b in &boundary {
                let mb = Mask256::from_clip(b).unwrap();
                assert_eq!(ma.intersects(mb), a == b);
                assert_eq!(ma.or(mb).count_ones(), if a == b { 1 } else { 2 });
            }
        }
    }

    #[test]
    fn zero_aliasing_across_word_boundaries_and_overflow() {
        let clips = [0u16, 63, 64, 127, 128, 191, 255, 256, 300, 325];
        let mut features = Vec::new();
        let mut clip_ids = Vec::new();
        let mut sideways = Vec::new();
        let mut runway_ok = Vec::new();

        // Put every clip right near the origin so any aliasing immediately causes a wrong match.
        for (i, &c) in clips.iter().enumerate() {
            let mut row = [0.0f32; DIMS];
            row[0] = (i as f32) * 0.01;
            row[1] = 1.0 - (i as f32) * 0.02;
            features.push(row);
            clip_ids.push(c);
            sideways.push(false);
            runway_ok.push(true);
        }

        let idx = Slab256Index::build(&features, &clip_ids, &sideways, &runway_ok);
        assert!(idx.has_overflow_clips());
        assert_eq!(idx.overflow_tags(), &[256, 300, 325]);

        let q = [0.0f32; DIMS];
        // Clips 0..256 must match strictly themselves with zero mod-64 aliasing.
        for (i, &c) in clips[..7].iter().enumerate() {
            let mask = Mask256::from_clip(c as usize).unwrap();
            let hit = idx.search_exact(&q, &mask, true).unwrap();
            assert_eq!(hit.0, i, "aliasing detected for clip {c}");
        }

        // Overflow clips (256, 300, 325) must NOT alias into 0, 44, 69 under Mask256::ALL or singles.
        let alias_check = [0usize, 44, 69];
        for &c in &alias_check {
            if c != 0 {
                let mask = Mask256::from_clip(c).unwrap();
                assert!(idx.search_exact(&q, &mask, true).is_none());
            }
        }
        let all_hit = idx.search_exact(&q, &Mask256::ALL, true).unwrap();
        assert!(clip_ids[all_hit.0] < 256);

        // With overflow tags explicitly allowed, every overflow clip matches exactly with 0 FN.
        for (offset, &ov) in [256u32, 300, 325].iter().enumerate() {
            let hit = idx
                .search_exact_with_overflow(&q, &Mask256::EMPTY, &[ov], true)
                .unwrap();
            assert_eq!(hit.0, 7 + offset);
        }
    }

    #[test]
    fn random_and_structured_zero_false_negatives_256_clips() {
        let mut rng = Rng(0xDEAD_BEEF_CAFE_2560);
        let n = 4096usize;
        let mut features = Vec::with_capacity(n);
        let mut clip_ids = Vec::with_capacity(n);
        let mut sideways = Vec::with_capacity(n);
        let mut runway_ok = Vec::with_capacity(n);

        for i in 0..n {
            let clip = (i % 256) as u16;
            let mut row = [0.0f32; DIMS];
            let base = (clip as f32 / 256.0) * 6.0 - 3.0;
            for d in 0..DIMS {
                row[d] = base * 0.35 + rng.next_f32(-2.5, 2.5);
            }
            features.push(row);
            clip_ids.push(clip);
            sideways.push((clip % 5) == 0);
            runway_ok.push((i % 17) != 0);
        }

        let idx = Slab256Index::build(&features, &clip_ids, &sideways, &runway_ok);
        assert!(idx.uses_uniform_i32());
        assert!(
            idx.hot_bytes() < idx.raw_aos_bytes(),
            "hot_bytes={} must be < raw_aos_bytes={}",
            idx.hot_bytes(),
            idx.raw_aos_bytes()
        );
        assert!(idx.bytes() >= idx.hot_bytes() + idx.exact_slab_bytes());

        // Test full mask, single boundary clips, sparse masks, and sideways filter.
        let mut test_masks = vec![Mask256::ALL];
        for c in [0usize, 63, 64, 127, 128, 191, 255] {
            test_masks.push(Mask256::from_clip(c).unwrap());
        }
        let mut sparse = Mask256::EMPTY;
        for c in [3usize, 63, 64, 100, 128, 191, 222, 255] {
            sparse.set_clip(c);
        }
        test_masks.push(sparse);

        for _ in 0..40 {
            let mut q = [0.0f32; DIMS];
            for d in 0..DIMS {
                q[d] = rng.next_f32(-3.5, 3.5);
            }
            for mask in &test_masks {
                for allow_sideways in [false, true] {
                    let got = idx.search_exact(&q, mask, allow_sideways);
                    let exp = brute_force(
                        &features,
                        &clip_ids,
                        &sideways,
                        &runway_ok,
                        &q,
                        mask,
                        &[],
                        allow_sideways,
                    );
                    assert_eq!(got, exp, "mismatch for allow_sideways={allow_sideways}");
                }
            }
        }
    }

    #[test]
    fn empty_tiny_constant_extreme_scale_and_out_of_range_queries() {
        // Empty
        let empty = Slab256Index::build(&[], &[], &[], &[]);
        assert!(empty.is_empty());
        assert_eq!(empty.search_exact(&[0.0; DIMS], &Mask256::ALL, true), None);

        // Single frame
        let one_f = [[1.0f32; DIMS]];
        let one = Slab256Index::build(&one_f, &[7], &[false], &[true]);
        assert!(!one.uses_uniform_i32()); // zero variance falls back cleanly
        let hit = one.search_exact(&[2.0; DIMS], &Mask256::ALL, true).unwrap();
        assert_eq!(hit.0, 0);
        assert!((hit.1 - DIMS as f32).abs() < 1e-5);
        assert_eq!(one.search_exact(&[2.0; DIMS], &Mask256::from_clip(8).unwrap(), true), None);

        // Sub-block (5 frames) and boundary sizes (16, 17)
        let mut rng = Rng(0x1234_5678_9ABC_DEF0);
        for n in [5usize, 16, 17] {
            let mut f = Vec::with_capacity(n);
            let mut c = Vec::with_capacity(n);
            let mut s = Vec::with_capacity(n);
            let mut r = Vec::with_capacity(n);
            for i in 0..n {
                let mut row = [0.0f32; DIMS];
                for d in 0..DIMS {
                    row[d] = rng.next_f32(-1.0, 1.0);
                }
                f.push(row);
                c.push((i * 37 % 256) as u16);
                s.push(i % 2 == 1);
                r.push(true);
            }
            let idx = Slab256Index::build(&f, &c, &s, &r);
            let q = [0.25f32; DIMS];
            for allow_sideways in [false, true] {
                assert_eq!(
                    idx.search_exact(&q, &Mask256::ALL, allow_sideways),
                    brute_force(&f, &c, &s, &r, &q, &Mask256::ALL, &[], allow_sideways)
                );
            }
        }

        // Extreme scale ratio (> 64x) triggers per-dim f64 fallback.
        let mut ext_f = Vec::with_capacity(64);
        let mut ext_c = Vec::with_capacity(64);
        let mut ext_s = Vec::with_capacity(64);
        let mut ext_r = Vec::with_capacity(64);
        for i in 0..64 {
            let mut row = [0.0f32; DIMS];
            row[0] = rng.next_f32(-500.0, 500.0);
            for d in 1..DIMS {
                row[d] = rng.next_f32(-0.5, 0.5);
            }
            ext_f.push(row);
            ext_c.push((i % 256) as u16);
            ext_s.push(false);
            ext_r.push(true);
        }
        let ext_idx = Slab256Index::build(&ext_f, &ext_c, &ext_s, &ext_r);
        assert!(!ext_idx.uses_uniform_i32());
        for _ in 0..20 {
            let mut q = [0.0f32; DIMS];
            q[0] = rng.next_f32(-1000.0, 1000.0);
            for d in 1..DIMS {
                q[d] = rng.next_f32(-2.0, 2.0);
            }
            assert_eq!(
                ext_idx.search_exact(&q, &Mask256::ALL, true),
                brute_force(&ext_f, &ext_c, &ext_s, &ext_r, &q, &Mask256::ALL, &[], true)
            );
        }

        // Out-of-range query (> 4500 quantization steps) on a uniform-i32 index.
        let mut uni_f = Vec::with_capacity(64);
        let mut uni_c = Vec::with_capacity(64);
        for _i in 0..64 {
            let mut row = [0.0f32; DIMS];
            for d in 0..DIMS {
                row[d] = rng.next_f32(-1.0, 1.0);
            }
            uni_f.push(row);
            uni_c.push(rng.next_usize(256) as u16);
        }
        let uni_s = [false; 64];
        let uni_r = [true; 64];
        let uni_idx = Slab256Index::build(&uni_f, &uni_c, &uni_s, &uni_r);
        assert!(uni_idx.uses_uniform_i32());
        let far_q = [100.0f32; DIMS];
        assert_eq!(
            uni_idx.search_exact(&far_q, &Mask256::ALL, true),
            brute_force(&uni_f, &uni_c, &uni_s, &uni_r, &far_q, &Mask256::ALL, &[], true)
        );
    }
}
