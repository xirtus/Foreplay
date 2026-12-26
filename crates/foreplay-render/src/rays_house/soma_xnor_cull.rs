// SPDX-License-Identifier: MPL-2.0
//! `1-Bit XNOR-POPCNT` Hamming Pre-Filter (`LK-M17-r001`)
//! (`foreplay-render::rays_house::soma_xnor_cull`, `MPL-2.0`, zero `unsafe`).
//!
//! Compresses centered probe / reservoir / light descriptors into compact 1-bit sign signatures:
//! - [`XnorDesc32`] (`u32`, `4 B` for 32-dim descriptors),
//! - [`XnorDesc64`] (`[u32; 2]`, `8 B` for 64-dim descriptors).
//!
//! Ranks candidates via `(!(q ^ k)).count_ones()` (WGSL `countOneBits(~(q ^ k))`) to cull
//! irrelevant candidates in O(1) bitwise ops and return Top-K indices before exact cosine or BRDF
//! evaluation.

#![forbid(unsafe_code)]

use std::mem::size_of;

use bytemuck::{Pod, Zeroable};

/// Compact `4 B` 1-bit sign descriptor for 32-dim probe/reservoir/light keys (`sign(k - mu_k)`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Pod, Zeroable)]
pub struct XnorDesc32 {
    pub bits: u32,
}

const _: () = assert!(size_of::<XnorDesc32>() == 4);

impl XnorDesc32 {
    /// Encode a 32-dim vector into a `4 B` sign signature relative to mean `mu`.
    #[must_use]
    pub fn from_centered(vec: &[f32; 32], mu: &[f32; 32]) -> Self {
        let mut bits = 0u32;
        for i in 0..32 {
            if vec[i] >= mu[i] {
                bits |= 1u32 << i;
            }
        }
        Self { bits }
    }

    /// Encode a 32-dim vector directly using its zero-centered sign bits.
    #[must_use]
    pub fn from_signed(vec: &[f32; 32]) -> Self {
        Self::from_centered(vec, &[0.0_f32; 32])
    }

    /// XNOR-POPCNT similarity score in `0..=32` (higher = closer angular alignment).
    #[inline]
    #[must_use]
    pub const fn xnor_score(self, other: Self) -> u32 {
        (!(self.bits ^ other.bits)).count_ones()
    }

    /// Hamming distance in `0..=32` (lower = closer angular alignment).
    #[inline]
    #[must_use]
    pub const fn hamming_distance(self, other: Self) -> u32 {
        (self.bits ^ other.bits).count_ones()
    }
}

/// Compact `8 B` 1-bit sign descriptor for 64-dim probe/reservoir/light keys (`sign(k - mu_k)`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Pod, Zeroable)]
pub struct XnorDesc64 {
    pub words: [u32; 2],
}

const _: () = assert!(size_of::<XnorDesc64>() == 8);

impl XnorDesc64 {
    /// Encode a 64-dim vector into an `8 B` sign signature relative to mean `mu`.
    #[must_use]
    pub fn from_centered(vec: &[f32; 64], mu: &[f32; 64]) -> Self {
        let mut lo = 0u32;
        let mut hi = 0u32;
        for i in 0..32 {
            if vec[i] >= mu[i] {
                lo |= 1u32 << i;
            }
            if vec[i + 32] >= mu[i + 32] {
                hi |= 1u32 << i;
            }
        }
        Self { words: [lo, hi] }
    }

    /// Encode a 64-dim vector directly using its zero-centered sign bits.
    #[must_use]
    pub fn from_signed(vec: &[f32; 64]) -> Self {
        Self::from_centered(vec, &[0.0_f32; 64])
    }

    /// XNOR-POPCNT similarity score in `0..=64` (higher = closer angular alignment).
    #[inline]
    #[must_use]
    pub const fn xnor_score(self, other: Self) -> u32 {
        (!(self.words[0] ^ other.words[0])).count_ones()
            + (!(self.words[1] ^ other.words[1])).count_ones()
    }

    /// Hamming distance in `0..=64` (lower = closer angular alignment).
    #[inline]
    #[must_use]
    pub const fn hamming_distance(self, other: Self) -> u32 {
        (self.words[0] ^ other.words[0]).count_ones()
            + (self.words[1] ^ other.words[1]).count_ones()
    }
}

/// Candidate index and XNOR-POPCNT score returned by CPU pre-filtering helpers.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct XnorCandidateResult {
    pub index: u32,
    pub score: u32,
}

const _: () = assert!(size_of::<XnorCandidateResult>() == 8);

/// Compute per-dimension mean `mu_k` over a slice of 32-dim descriptors.
#[must_use]
pub fn compute_mean_32(vectors: &[[f32; 32]]) -> [f32; 32] {
    let mut mu = [0.0_f32; 32];
    if vectors.is_empty() {
        return mu;
    }
    for v in vectors {
        for i in 0..32 {
            mu[i] += v[i];
        }
    }
    let inv = 1.0 / (vectors.len() as f32);
    for m in &mut mu {
        *m *= inv;
    }
    mu
}

/// Compute per-dimension mean `mu_k` over a slice of 64-dim descriptors.
#[must_use]
pub fn compute_mean_64(vectors: &[[f32; 64]]) -> [f32; 64] {
    let mut mu = [0.0_f32; 64];
    if vectors.is_empty() {
        return mu;
    }
    for v in vectors {
        for i in 0..64 {
            mu[i] += v[i];
        }
    }
    let inv = 1.0 / (vectors.len() as f32);
    for m in &mut mu {
        *m *= inv;
    }
    mu
}

/// Exact cosine similarity between two equal-length descriptor vectors.
#[must_use]
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut dot = 0.0_f32;
    let mut na = 0.0_f32;
    let mut nb = 0.0_f32;
    for i in 0..n {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    let denom = (na * nb).sqrt();
    if denom <= 1e-12 { 0.0 } else { dot / denom }
}

/// Pre-filter 32-dim candidates using XNOR-POPCNT and return Top-K indices sorted descending by score.
#[must_use]
pub fn xnor_prefilter_top_k_32(
    query: XnorDesc32,
    candidates: &[XnorDesc32],
    top_k: usize,
) -> Vec<u32> {
    if candidates.is_empty() || top_k == 0 {
        return Vec::new();
    }
    let mut scored: Vec<XnorCandidateResult> = candidates
        .iter()
        .enumerate()
        .map(|(i, &c)| XnorCandidateResult {
            index: i as u32,
            score: query.xnor_score(c),
        })
        .collect();
    let k = top_k.min(scored.len());
    scored.select_nth_unstable_by(k - 1, |a, b| {
        b.score.cmp(&a.score).then_with(|| a.index.cmp(&b.index))
    });
    scored.truncate(k);
    scored.sort_unstable_by(|a, b| b.score.cmp(&a.score).then_with(|| a.index.cmp(&b.index)));
    scored.into_iter().map(|r| r.index).collect()
}

/// Pre-filter 64-dim candidates using XNOR-POPCNT and return Top-K indices sorted descending by score.
#[must_use]
pub fn xnor_prefilter_top_k_64(
    query: XnorDesc64,
    candidates: &[XnorDesc64],
    top_k: usize,
) -> Vec<u32> {
    if candidates.is_empty() || top_k == 0 {
        return Vec::new();
    }
    let mut scored: Vec<XnorCandidateResult> = candidates
        .iter()
        .enumerate()
        .map(|(i, &c)| XnorCandidateResult {
            index: i as u32,
            score: query.xnor_score(c),
        })
        .collect();
    let k = top_k.min(scored.len());
    scored.select_nth_unstable_by(k - 1, |a, b| {
        b.score.cmp(&a.score).then_with(|| a.index.cmp(&b.index))
    });
    scored.truncate(k);
    scored.sort_unstable_by(|a, b| b.score.cmp(&a.score).then_with(|| a.index.cmp(&b.index)));
    scored.into_iter().map(|r| r.index).collect()
}

/// GPU uniform block (`32 B`) for [`WGSL_XNOR_POPCNT_PREFILTER`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct XnorPrefilterUniforms {
    /// `[query_lo, query_hi, candidate_count, top_k]`
    pub query_and_counts: [u32; 4],
    /// `[mode_32bit, reserved0, reserved1, reserved2]`
    pub flags: [u32; 4],
}

const _: () = assert!(size_of::<XnorPrefilterUniforms>() == 32);

/// `wgpu 30` WGSL compute shader performing 1-bit XNOR-POPCNT Hamming scoring and exact
/// workgroup-histogram Top-K index emission (`65` bins for `0..=64` bit matches).
///
/// Note: WGSL's bitwise NOT operator is `~` (`countOneBits(~(q ^ k))`), matching Rust's
/// `(!(q ^ k)).count_ones()`.
pub const WGSL_XNOR_POPCNT_PREFILTER: &str = r#"
struct XnorPrefilterUniforms {
    query_and_counts: vec4<u32>,
    flags: vec4<u32>,
};

struct XnorDesc64Gpu {
    lo: u32,
    hi: u32,
};

@group(0) @binding(0) var<uniform> u: XnorPrefilterUniforms;
@group(0) @binding(1) var<storage, read> candidates: array<XnorDesc64Gpu>;
@group(0) @binding(2) var<storage, read_write> scores: array<u32>;
@group(0) @binding(3) var<storage, read_write> top_k_indices: array<u32>;

var<workgroup> wg_hist: array<atomic<u32>, 65>;
var<workgroup> wg_cursor: atomic<u32>;
var<workgroup> wg_threshold: u32;

fn xnor_score_candidate(cand: XnorDesc64Gpu, q_lo: u32, q_hi: u32, mode_32bit: u32) -> u32 {
    let s_lo = countOneBits(~(q_lo ^ cand.lo));
    if (mode_32bit != 0u) {
        return s_lo;
    }
    let s_hi = countOneBits(~(q_hi ^ cand.hi));
    return s_lo + s_hi;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let lane = lid.x;
    let q_lo = u.query_and_counts.x;
    let q_hi = u.query_and_counts.y;
    let count = u.query_and_counts.z;
    let requested_k = u.query_and_counts.w;
    let mode_32bit = u.flags.x;

    // Bound all buffer accesses against actual storage array lengths to prevent any OOB
    // read/write even on undersized or degenerate dispatches.
    let safe_count = min(count, min(arrayLength(&candidates), arrayLength(&scores)));
    let top_k = min(requested_k, safe_count);
    let out_cap = min(top_k, arrayLength(&top_k_indices));
    let has_work = (safe_count > 0u) && (top_k > 0u);

    // Clear 65-bucket popcount histogram in workgroup SRAM.
    atomicStore(&wg_hist[lane], 0u);
    if (lane == 0u) {
        atomicStore(&wg_hist[64u], 0u);
        atomicStore(&wg_cursor, 0u);
        wg_threshold = 0u;
    }
    workgroupBarrier();

    // Pass 1: score every candidate with XNOR-POPCNT and populate histogram.
    // Guarded by `has_work` while keeping every `workgroupBarrier()` in uniform control flow.
    if (has_work) {
        for (var i = lane; i < safe_count; i = i + 64u) {
            let s = min(xnor_score_candidate(candidates[i], q_lo, q_hi, mode_32bit), 64u);
            scores[i] = s;
            atomicAdd(&wg_hist[s], 1u);
        }
    }
    workgroupBarrier();

    // Lane 0 determines exact Top-K cutoff threshold from descending cumulative histogram.
    if (lane == 0u && has_work) {
        var accum = 0u;
        var thresh = 0u;
        var bin = 64i;
        loop {
            if (bin < 0i) {
                break;
            }
            let b_u = u32(bin);
            accum = accum + atomicLoad(&wg_hist[b_u]);
            if (accum >= top_k) {
                thresh = b_u;
                break;
            }
            bin = bin - 1i;
        }
        wg_threshold = thresh;
    }
    workgroupBarrier();

    let thresh = wg_threshold;

    // Pass 2a: emit all strictly above-threshold candidates first (reusing cached scores[i]).
    if (has_work && out_cap > 0u) {
        for (var i = lane; i < safe_count; i = i + 64u) {
            let s = scores[i];
            if (s > thresh) {
                let slot = atomicAdd(&wg_cursor, 1u);
                if (slot < out_cap) {
                    top_k_indices[slot] = i;
                }
            }
        }
    }
    workgroupBarrier();

    // Pass 2b: fill remaining Top-K slots with threshold ties (reusing cached scores[i]).
    if (has_work && out_cap > 0u) {
        for (var i = lane; i < safe_count; i = i + 64u) {
            let s = scores[i];
            if (s == thresh) {
                let slot = atomicAdd(&wg_cursor, 1u);
                if (slot < out_cap) {
                    top_k_indices[slot] = i;
                }
            }
        }
    }
}
"#;

/// Lazy `wgpu 30` compute runner for [`WGSL_XNOR_POPCNT_PREFILTER`] with persistent pooled
/// GPU and CPU scratch buffers (zero per-frame allocations at steady-state capacity).
///
/// Both [`Self::run_top_k_32`] and [`Self::run_top_k_64`] share the exact same single compiled
/// compute pipeline via `XnorPrefilterUniforms::flags[0]` (`mode_32bit`).
#[derive(Debug, Default)]
pub struct XnorPrefilterGpuRunner {
    bgl: Option<wgpu::BindGroupLayout>,
    pipeline: Option<wgpu::ComputePipeline>,
    uniform_buf: Option<wgpu::Buffer>,
    candidates_buf: Option<wgpu::Buffer>,
    scores_buf: Option<wgpu::Buffer>,
    top_k_buf: Option<wgpu::Buffer>,
    readback_buf: Option<wgpu::Buffer>,
    bind_group: Option<wgpu::BindGroup>,
    candidate_capacity: usize,
    top_k_capacity: usize,
    scratch_candidates_64: Vec<XnorDesc64>,
}

impl XnorPrefilterGpuRunner {
    /// Create an empty runner; the pipeline and buffers are initialized lazily on first use.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Lazily compile the shared [`WGSL_XNOR_POPCNT_PREFILTER`] compute pipeline and layout.
    pub fn ensure_pipeline(&mut self, device: &wgpu::Device) {
        if self.pipeline.is_some() && self.bgl.is_some() {
            return;
        }
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("soma_xnor_prefilter_wgsl"),
            source: wgpu::ShaderSource::Wgsl(WGSL_XNOR_POPCNT_PREFILTER.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("soma_xnor_prefilter_bgl"),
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
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("soma_xnor_prefilter_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("soma_xnor_prefilter_pipeline"),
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

    fn ensure_buffers(
        &mut self,
        device: &wgpu::Device,
        candidate_count: usize,
        top_k_count: usize,
    ) -> Result<(), String> {
        self.ensure_pipeline(device);

        let req_cands = candidate_count.max(1);
        let req_k = top_k_count.max(1);
        let mut rebind = false;

        if self.uniform_buf.is_none() {
            self.uniform_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("soma_xnor_prefilter_uniforms"),
                size: size_of::<XnorPrefilterUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            rebind = true;
        }

        if self.candidates_buf.is_none()
            || self.scores_buf.is_none()
            || req_cands > self.candidate_capacity
        {
            let new_cap = if self.candidate_capacity == 0 {
                req_cands
            } else {
                req_cands.max(self.candidate_capacity.saturating_mul(2))
            };
            let cand_bytes = new_cap
                .checked_mul(size_of::<XnorDesc64>())
                .ok_or_else(|| "xnor prefilter candidate buffer size overflow".to_string())?
                as u64;
            let scores_bytes = new_cap
                .checked_mul(size_of::<u32>())
                .ok_or_else(|| "xnor prefilter scores buffer size overflow".to_string())?
                as u64;

            self.candidates_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("soma_xnor_prefilter_candidates"),
                size: cand_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.scores_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("soma_xnor_prefilter_scores"),
                size: scores_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.candidate_capacity = new_cap;
            rebind = true;
        }

        if self.top_k_buf.is_none() || self.readback_buf.is_none() || req_k > self.top_k_capacity {
            let new_k = if self.top_k_capacity == 0 {
                req_k
            } else {
                req_k.max(self.top_k_capacity.saturating_mul(2))
            };
            let top_k_bytes = new_k
                .checked_mul(size_of::<u32>())
                .ok_or_else(|| "xnor prefilter top_k buffer size overflow".to_string())?
                as u64;

            self.top_k_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("soma_xnor_prefilter_top_k"),
                size: top_k_bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.readback_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("soma_xnor_prefilter_readback"),
                size: top_k_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.top_k_capacity = new_k;
            rebind = true;
        }

        if rebind || self.bind_group.is_none() {
            let bgl = self
                .bgl
                .as_ref()
                .ok_or_else(|| "xnor prefilter bind group layout missing".to_string())?;
            let uniform_buf = self
                .uniform_buf
                .as_ref()
                .ok_or_else(|| "xnor prefilter uniform buffer missing".to_string())?;
            let candidates_buf = self
                .candidates_buf
                .as_ref()
                .ok_or_else(|| "xnor prefilter candidates buffer missing".to_string())?;
            let scores_buf = self
                .scores_buf
                .as_ref()
                .ok_or_else(|| "xnor prefilter scores buffer missing".to_string())?;
            let top_k_buf = self
                .top_k_buf
                .as_ref()
                .ok_or_else(|| "xnor prefilter top_k buffer missing".to_string())?;
            self.bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("soma_xnor_prefilter_bg"),
                layout: bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: candidates_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: scores_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: top_k_buf.as_entire_binding(),
                    },
                ],
            }));
        }

        Ok(())
    }

    fn dispatch_and_readback(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uniforms: XnorPrefilterUniforms,
        candidates: &[XnorDesc64],
        output_len: usize,
        initial_top_k: Option<&[u32]>,
    ) -> Result<Vec<u32>, String> {
        self.ensure_buffers(device, candidates.len(), output_len)?;

        let pipeline = self
            .pipeline
            .as_ref()
            .ok_or_else(|| "xnor prefilter compute pipeline missing".to_string())?;
        let bind_group = self
            .bind_group
            .as_ref()
            .ok_or_else(|| "xnor prefilter bind group missing".to_string())?;
        let uniform_buf = self
            .uniform_buf
            .as_ref()
            .ok_or_else(|| "xnor prefilter uniform buffer missing".to_string())?;
        let candidates_buf = self
            .candidates_buf
            .as_ref()
            .ok_or_else(|| "xnor prefilter candidates buffer missing".to_string())?;
        let top_k_buf = self
            .top_k_buf
            .as_ref()
            .ok_or_else(|| "xnor prefilter top_k buffer missing".to_string())?;
        let readback_buf = self
            .readback_buf
            .as_ref()
            .ok_or_else(|| "xnor prefilter readback buffer missing".to_string())?;

        queue.write_buffer(uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        if !candidates.is_empty() {
            queue.write_buffer(candidates_buf, 0, bytemuck::cast_slice(candidates));
        }
        if let Some(seed) = initial_top_k
            && !seed.is_empty()
        {
            queue.write_buffer(top_k_buf, 0, bytemuck::cast_slice(seed));
        }

        let output_bytes = output_len
            .checked_mul(size_of::<u32>())
            .ok_or_else(|| "xnor prefilter output byte size overflow".to_string())?
            as u64;

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("soma_xnor_prefilter_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("soma_xnor_prefilter_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        if output_bytes > 0 {
            encoder.copy_buffer_to_buffer(top_k_buf, 0, readback_buf, 0, output_bytes);
        }
        queue.submit(Some(encoder.finish()));

        readback_u32(device, readback_buf, output_bytes)
    }

    /// Execute 32-bit 1-bit XNOR-POPCNT Top-K pre-filtering on the GPU (`mode_32bit = 1`).
    ///
    /// Widens each [`XnorDesc32`] into a reusable scratch buffer and shares the exact same
    /// single [`WGSL_XNOR_POPCNT_PREFILTER`] compute pipeline as [`Self::run_top_k_64`].
    pub fn run_top_k_32(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        query: XnorDesc32,
        candidates: &[XnorDesc32],
        top_k: usize,
    ) -> Result<Vec<u32>, String> {
        let count = candidates.len();
        let k = top_k.min(count);
        if count == 0 || k == 0 {
            return Ok(Vec::new());
        }
        let count_u32 = u32::try_from(count)
            .map_err(|_| format!("xnor prefilter candidate count {count} exceeds u32::MAX"))?;
        let k_u32 =
            u32::try_from(k).map_err(|_| format!("xnor prefilter top_k {k} exceeds u32::MAX"))?;

        let mut scratch = std::mem::take(&mut self.scratch_candidates_64);
        scratch.clear();
        scratch.reserve(count);
        scratch.extend(candidates.iter().map(|c| XnorDesc64 { words: [c.bits, 0] }));

        let uniforms = XnorPrefilterUniforms {
            query_and_counts: [query.bits, 0, count_u32, k_u32],
            flags: [1, 0, 0, 0],
        };
        let result = self.dispatch_and_readback(device, queue, uniforms, &scratch, k, None);
        scratch.clear();
        self.scratch_candidates_64 = scratch;
        result
    }

    /// Execute 64-bit 1-bit XNOR-POPCNT Top-K pre-filtering on the GPU (`mode_32bit = 0`).
    ///
    /// Shares the exact same single [`WGSL_XNOR_POPCNT_PREFILTER`] compute pipeline and
    /// persistent pooled buffers as [`Self::run_top_k_32`].
    pub fn run_top_k_64(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        query: XnorDesc64,
        candidates: &[XnorDesc64],
        top_k: usize,
    ) -> Result<Vec<u32>, String> {
        let count = candidates.len();
        let k = top_k.min(count);
        if count == 0 || k == 0 {
            return Ok(Vec::new());
        }
        let count_u32 = u32::try_from(count)
            .map_err(|_| format!("xnor prefilter candidate count {count} exceeds u32::MAX"))?;
        let k_u32 =
            u32::try_from(k).map_err(|_| format!("xnor prefilter top_k {k} exceeds u32::MAX"))?;

        let uniforms = XnorPrefilterUniforms {
            query_and_counts: [query.words[0], query.words[1], count_u32, k_u32],
            flags: [0, 0, 0, 0],
        };
        self.dispatch_and_readback(device, queue, uniforms, candidates, k, None)
    }
}

fn readback_u32(
    device: &wgpu::Device,
    readback_buf: &wgpu::Buffer,
    byte_len: u64,
) -> Result<Vec<u32>, String> {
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
        .map_err(|e| format!("xnor prefilter device.poll failed: {e:?}"))?;
    rx.recv()
        .map_err(|e| format!("xnor prefilter map_async channel closed: {e}"))?
        .map_err(|e| format!("xnor prefilter map_async failed: {e:?}"))?;
    let mapped = match slice.get_mapped_range() {
        Ok(view) => view,
        Err(e) => {
            readback_buf.unmap();
            return Err(format!("xnor prefilter get_mapped_range failed: {e:?}"));
        }
    };
    let out: Vec<u32> = bytemuck::cast_slice(&mapped).to_vec();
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
            *state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = ((*state >> 32) as u32) as f32 / (u32::MAX as f32);
            sum += u - 0.5;
        }
        sum * 1.414_213_5
    }

    #[test]
    fn xnor_popcnt_top_k_high_recall_vs_exact_cosine() {
        const N_CANDS: usize = 256;
        const TOP_K: usize = 32;
        const N_QUERIES: usize = 32;

        let mut state = 0x504D_A117_2026_u64;
        // Generate 8 realistic angular probe/light clusters spanning [-1, 1]^64.
        let mut centers = [[0.0_f32; 64]; 8];
        for center in &mut centers {
            for slot in center.iter_mut() {
                *slot = lcg_normal_approx(&mut state);
            }
        }

        let mut vectors = Vec::with_capacity(N_CANDS);
        for i in 0..N_CANDS {
            let c = &centers[i % centers.len()];
            let mut v = [0.0_f32; 64];
            for d in 0..64 {
                // Realistic cluster spread so cosine similarity varies smoothly over [0.2, 0.96].
                v[d] = c[d] + 0.35 * lcg_normal_approx(&mut state);
            }
            vectors.push(v);
        }

        let mu = compute_mean_64(&vectors);
        let xnor_cands: Vec<XnorDesc64> = vectors
            .iter()
            .map(|v| XnorDesc64::from_centered(v, &mu))
            .collect();

        let mut top4_hits = 0usize;
        let mut top4_total = 0usize;
        let mut recall_k_sum = 0.0_f64;

        for q_idx in 0..N_QUERIES {
            let base = &centers[q_idx % centers.len()];
            let mut q = [0.0_f32; 64];
            for d in 0..64 {
                q[d] = base[d] + 0.20 * lcg_normal_approx(&mut state);
            }
            let q_centered: Vec<f32> = (0..64).map(|d| q[d] - mu[d]).collect();
            let q_xnor = XnorDesc64::from_centered(&q, &mu);

            let mut exact: Vec<(usize, f32)> = vectors
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    let vc: Vec<f32> = (0..64).map(|d| v[d] - mu[d]).collect();
                    (i, cosine_similarity(&q_centered, &vc))
                })
                .collect();
            exact.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

            let xnor_top_k = xnor_prefilter_top_k_64(q_xnor, &xnor_cands, TOP_K);
            assert_eq!(xnor_top_k.len(), TOP_K);

            for &(idx, _) in exact.iter().take(4) {
                top4_total += 1;
                if xnor_top_k.contains(&(idx as u32)) {
                    top4_hits += 1;
                }
            }
            let exact_k_hits = exact
                .iter()
                .take(TOP_K)
                .filter(|(idx, _)| xnor_top_k.contains(&(*idx as u32)))
                .count();
            recall_k_sum += (exact_k_hits as f64) / (TOP_K as f64);
        }

        let top4_containment = (top4_hits as f64) / (top4_total as f64);
        let mean_recall_k = recall_k_sum / (N_QUERIES as f64);
        assert!(
            top4_containment >= 0.95,
            "XNOR Top-{TOP_K} must contain >=95% of exact Top-4 candidates, got {:.3}",
            top4_containment
        );
        assert!(
            mean_recall_k >= 0.80,
            "expected high recall@{TOP_K}, got {:.3}",
            mean_recall_k
        );

        // Sanity-check 32-bit descriptor identity & complement symmetry.
        let m32 = compute_mean_32(&[[0.0_f32; 32]]);
        let d_pos = XnorDesc32::from_centered(&[1.0_f32; 32], &m32);
        let d_neg = XnorDesc32::from_centered(&[-1.0_f32; 32], &m32);
        assert_eq!(d_pos.xnor_score(d_pos), 32);
        assert_eq!(d_pos.hamming_distance(d_neg), 32);
        let res = xnor_prefilter_top_k_32(d_pos, &[d_neg, d_pos], 1);
        assert_eq!(res, vec![1]);
    }

    #[test]
    fn wgsl_xnor_popcnt_validates_in_naga() {
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

        let module = wgpu::naga::front::wgsl::parse_str(WGSL_XNOR_POPCNT_PREFILTER)
            .expect("WGSL_XNOR_POPCNT_PREFILTER must parse cleanly in naga");
        let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
        validator
            .validate(&module)
            .expect("WGSL_XNOR_POPCNT_PREFILTER must validate cleanly in naga");
    }

    #[test]
    fn xnor_popcnt_gpu_matches_cpu_top_k_64() {
        use std::collections::BTreeSet;

        let rd = crate::WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (rd.device(), rd.queue()) else {
            eprintln!("skipping xnor_popcnt_gpu_matches_cpu_top_k_64: no wgpu adapter available");
            return;
        };

        const N_CANDS: usize = 256;
        const TOP_K: usize = 32;

        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next_u32 = || -> u32 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 32) as u32
        };

        let query = XnorDesc64 {
            words: [next_u32(), next_u32()],
        };
        let candidates: Vec<XnorDesc64> = (0..N_CANDS)
            .map(|_| XnorDesc64 {
                words: [next_u32(), next_u32()],
            })
            .collect();

        let cpu_top_k = xnor_prefilter_top_k_64(query, &candidates, TOP_K);
        assert_eq!(cpu_top_k.len(), TOP_K);

        let mut runner = XnorPrefilterGpuRunner::new();
        let gpu_top_k = runner
            .run_top_k_64(device, queue, query, &candidates, TOP_K)
            .expect("GPU XNOR-POPCNT Top-K 64-bit dispatch failed");
        assert_eq!(gpu_top_k.len(), TOP_K);

        let cpu_set: BTreeSet<u32> = cpu_top_k.iter().copied().collect();
        let gpu_set: BTreeSet<u32> = gpu_top_k.iter().copied().collect();
        assert_eq!(gpu_set.len(), TOP_K, "GPU Top-K indices must be unique");
        assert!(
            gpu_set.iter().all(|&idx| (idx as usize) < N_CANDS),
            "GPU Top-K indices must be in bounds"
        );

        let mut cpu_scores: Vec<u32> = cpu_top_k
            .iter()
            .map(|&idx| query.xnor_score(candidates[idx as usize]))
            .collect();
        let mut gpu_scores: Vec<u32> = gpu_top_k
            .iter()
            .map(|&idx| query.xnor_score(candidates[idx as usize]))
            .collect();
        cpu_scores.sort_unstable_by(|a, b| b.cmp(a));
        gpu_scores.sort_unstable_by(|a, b| b.cmp(a));
        assert_eq!(
            gpu_scores, cpu_scores,
            "GPU and CPU Top-K score multisets and cutoff threshold must match exactly"
        );

        let cutoff = *cpu_scores.last().expect("TOP_K > 0");
        let cpu_strict_above: BTreeSet<u32> = cpu_set
            .iter()
            .copied()
            .filter(|&idx| query.xnor_score(candidates[idx as usize]) > cutoff)
            .collect();
        let gpu_strict_above: BTreeSet<u32> = gpu_set
            .iter()
            .copied()
            .filter(|&idx| query.xnor_score(candidates[idx as usize]) > cutoff)
            .collect();
        assert_eq!(
            gpu_strict_above, cpu_strict_above,
            "all strictly above-cutoff candidates must match identically"
        );
        let eligible_count = candidates
            .iter()
            .filter(|&&c| query.xnor_score(c) >= cutoff)
            .count();
        if eligible_count == TOP_K {
            assert_eq!(
                gpu_set, cpu_set,
                "tie-free Top-K index set must match CPU exactly"
            );
        }

        // Reuse the exact same single compiled pipeline for 32-bit mode without reallocating.
        let saved_cand_cap = runner.candidate_capacity;
        let saved_k_cap = runner.top_k_capacity;
        let query32 = XnorDesc32 {
            bits: query.words[0],
        };
        let cands32: Vec<XnorDesc32> = candidates
            .iter()
            .map(|c| XnorDesc32 { bits: c.words[0] })
            .collect();
        let cpu32 = xnor_prefilter_top_k_32(query32, &cands32, TOP_K);
        let gpu32 = runner
            .run_top_k_32(device, queue, query32, &cands32, TOP_K)
            .expect("GPU XNOR-POPCNT Top-K 32-bit dispatch failed");
        assert_eq!(gpu32.len(), TOP_K);
        assert_eq!(runner.candidate_capacity, saved_cand_cap);
        assert_eq!(runner.top_k_capacity, saved_k_cap);
        let mut cpu32_scores: Vec<u32> = cpu32
            .iter()
            .map(|&idx| query32.xnor_score(cands32[idx as usize]))
            .collect();
        let mut gpu32_scores: Vec<u32> = gpu32
            .iter()
            .map(|&idx| query32.xnor_score(cands32[idx as usize]))
            .collect();
        cpu32_scores.sort_unstable_by(|a, b| b.cmp(a));
        gpu32_scores.sort_unstable_by(|a, b| b.cmp(a));
        assert_eq!(gpu32_scores, cpu32_scores);

        // High-level empty guards return cleanly with zero elements.
        assert!(
            runner
                .run_top_k_64(device, queue, query, &[], TOP_K)
                .expect("count=0 64-bit must succeed")
                .is_empty()
        );
        assert!(
            runner
                .run_top_k_64(device, queue, query, &candidates, 0)
                .expect("top_k=0 64-bit must succeed")
                .is_empty()
        );
        assert!(
            runner
                .run_top_k_32(device, queue, query32, &[], TOP_K)
                .expect("count=0 32-bit must succeed")
                .is_empty()
        );
        assert!(
            runner
                .run_top_k_32(device, queue, query32, &cands32, 0)
                .expect("top_k=0 32-bit must succeed")
                .is_empty()
        );

        // Direct GPU shader guard proof: count == 0 and top_k == 0 leave sentinel output intact.
        let sentinel = [0xDEAD_BEEF_u32; 4];
        let after_zero_count = runner
            .dispatch_and_readback(
                device,
                queue,
                XnorPrefilterUniforms {
                    query_and_counts: [query.words[0], query.words[1], 0, 4],
                    flags: [0, 0, 0, 0],
                },
                &[],
                sentinel.len(),
                Some(&sentinel),
            )
            .expect("direct count=0 shader dispatch failed");
        assert_eq!(after_zero_count, sentinel);

        let after_zero_k = runner
            .dispatch_and_readback(
                device,
                queue,
                XnorPrefilterUniforms {
                    query_and_counts: [query.words[0], query.words[1], 4, 0],
                    flags: [0, 0, 0, 0],
                },
                &candidates[..4],
                sentinel.len(),
                Some(&sentinel),
            )
            .expect("direct top_k=0 shader dispatch failed");
        assert_eq!(after_zero_k, sentinel);
    }
}
