// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Pure-WGSL `var<workgroup>` 10,000-agent Instinct crowd MLP compute runner.
//!
//! Strictly portable WGSL (`Capabilities::empty()`, **zero** `enable f16;`):
//! - Parses `FPINST03` binary weight files directly (standalone, zero `crate::` deps).
//! - Packs dense layer weights as either [`WeightFormat::Int8RowScaled`] (`4×` smaller,
//!   4 signed `i8` per `u32`, tiled `var<workgroup>` **4,352 B** kernel) or
//!   [`WeightFormat::Fp16Packed`] (`2×` smaller, 2 IEEE-754 `f16` per `u32` decoded via
//!   core WGSL `unpack2x16float`, **0 B `var<workgroup>`**, zero barriers, pre-transposed
//!   `[kw][out_row]` contiguous uniform broadcasts on a 2D agent-major dispatch).

#![forbid(unsafe_code)]

use std::fs;
use std::path::Path;
use std::sync::mpsc;

/// Binary magic header for `FPINST03` models.
pub const FPINST03_MAGIC: &[u8; 8] = b"FPINST03";

/// Supported `FPINST03` schema version.
pub const FPINST03_VERSION: u32 = 1;

const FLAG_HAS_ADAPTERS: u32 = 1 << 0;
const MAX_LAYERS: usize = 16;
const MAX_SOURCES_BYTES: usize = 1_048_576;
const MAX_DIM: usize = 512;

/// Expected Instinct body input feature count.
pub const INSTINCT_IN_DIM: usize = 18;
/// Expected Instinct body output count (`22` joints × `6D` ortho6d rotation).
pub const INSTINCT_OUT_DIM: usize = 132;
/// Number of body joints represented by [`INSTINCT_OUT_DIM`] (`132 / 6`).
pub const INSTINCT_BODY_JOINTS: usize = 22;

/// Compute workgroup width (`64` threads per workgroup).
pub const WORKGROUP_SIZE: u32 = 64;
/// Agents handled per workgroup for `Fp16Packed` (`64` threads × `1` agent/thread).
pub const FP16_AGENTS_PER_WG: u32 = 64;
/// Output rows tiled per outer pass (`Int8RowScaled`: `8 × vec4<f32>` register accumulators).
#[allow(dead_code)]
pub const OUT_TILE: u32 = 32;
/// Input features loaded per cooperative `var<workgroup>` weight tile (`Int8RowScaled`).
#[allow(dead_code)]
pub const K_TILE: u32 = 64;
/// Total `var<workgroup>` memory bytes used by the `Int8RowScaled` kernel (`4096 + 128 + 128 = 4352 B`).
pub const WORKGROUP_MEMORY_BYTES: usize = 1024 * 4 + 32 * 4 + 32 * 4;
/// Total `var<workgroup>` memory bytes used by the `Fp16Packed` zero-barrier uniform broadcast kernel (`0 B`).
#[allow(dead_code)]
pub const FP16_WORKGROUP_MEMORY_BYTES: usize = 0;

/// Number of timestamp query slots allocated when `TIMESTAMP_QUERY` is enabled
/// (`2` per layer across `3` layers).
const TIMESTAMP_QUERY_COUNT: u32 = 6;
const TIMESTAMP_BUFFER_BYTES: u64 = (TIMESTAMP_QUERY_COUNT as u64) * 8;

/// Weight quantization / packing mode for GPU compute inference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightFormat {
    /// 4 signed `i8` weights packed little-endian per `u32`, with per-row `f32` scale
    /// applied once in the output epilogue (`4×` smaller than `f32`).
    Int8RowScaled,
    /// 2 IEEE-754 `f16` weights packed little-endian per `u32`, decoded via core WGSL
    /// `unpack2x16float` with zero `enable f16;` extension (`2×` smaller than `f32`).
    Fp16Packed,
}

impl WeightFormat {
    /// Short human-readable label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Int8RowScaled => "Int8RowScaled",
            Self::Fp16Packed => "Fp16Packed",
        }
    }
}

/// Metadata for one packed dense layer inside [`InstinctGpuNetwork`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackedLayerDesc {
    pub in_dim: usize,
    /// `in_dim` rounded up to a multiple of `4`.
    pub k_pad: usize,
    pub out_dim: usize,
    /// Offset in `u32` words into [`InstinctGpuNetwork::weights_u32`].
    pub w_offset_u32: usize,
    /// Number of packed `u32` words per output row (`k_pad / 4` or `k_pad / 2`).
    pub words_per_row: usize,
    /// Offset in `f32` elements into [`InstinctGpuNetwork::biases`].
    pub b_offset: usize,
    /// Offset in `f32` elements into [`InstinctGpuNetwork::scales`].
    pub s_offset: usize,
}

/// Parsed `FPINST03` network holding both the original `f32` reference parameters
/// and the GPU-packed weight/bias/scale arenas.
#[derive(Clone, Debug)]
pub struct InstinctGpuNetwork {
    format: WeightFormat,
    #[allow(dead_code)]
    sizes: Vec<usize>,
    #[allow(dead_code)]
    sources: String,
    mean: Vec<f32>,
    scale: Vec<f32>,
    /// Original row-major `f32` weights `(out_dim, in_dim)` per layer for CPU reference parity.
    ref_weights: Vec<Vec<f32>>,
    /// Original bias vector `(out_dim)` per layer for CPU reference parity.
    ref_biases: Vec<Vec<f32>>,
    /// Packed GPU layer descriptors (`len == 3` for standard Instinct body models).
    pub layers: Vec<PackedLayerDesc>,
    /// Packed GPU weights (`u32` words; `4× i8` or `2× f16`).
    pub weights_u32: Vec<u32>,
    /// Contiguous GPU biases (`f32`).
    pub biases: Vec<f32>,
    /// Contiguous GPU per-row dequantization scales (`f32`; all `1.0` for [`WeightFormat::Fp16Packed`]).
    pub scales: Vec<f32>,
}

impl InstinctGpuNetwork {
    /// Load and pack an `FPINST03` network from disk.
    pub fn from_fpinst03_file(
        path: impl AsRef<Path>,
        format: WeightFormat,
    ) -> Result<Self, String> {
        let p = path.as_ref();
        let data = fs::read(p).map_err(|e| format!("failed to read {}: {e}", p.display()))?;
        Self::from_fpinst03_bytes(&data, format)
    }

    /// Parse and strictly validate an `FPINST03` byte buffer, packing weights into `format`.
    pub fn from_fpinst03_bytes(bytes: &[u8], format: WeightFormat) -> Result<Self, String> {
        let mut cur = ByteCursor(
            bytes
                .strip_prefix(FPINST03_MAGIC)
                .ok_or_else(|| "invalid FPINST03 magic header".to_string())?,
        );

        let version = cur.take_u32()?;
        if version != FPINST03_VERSION {
            return Err(format!("unsupported FPINST03 version {version}"));
        }

        let flags = cur.take_u32()?;
        if (flags & !FLAG_HAS_ADAPTERS) != 0 {
            return Err(format!("unsupported FPINST03 flags 0x{flags:x}"));
        }
        let has_adapters = (flags & FLAG_HAS_ADAPTERS) != 0;

        let count = cur.take_u32()? as usize;
        if !(2..=MAX_LAYERS).contains(&count) {
            return Err(format!("invalid FPINST03 layer count {count}"));
        }

        let mut sizes = Vec::with_capacity(count);
        for _ in 0..count {
            let d = cur.take_u32()? as usize;
            if d == 0 || d > MAX_DIM {
                return Err(format!("invalid FPINST03 dimension {d} (expected 1..={MAX_DIM})"));
            }
            sizes.push(d);
        }

        let sources_len = cur.take_u32()? as usize;
        if sources_len > MAX_SOURCES_BYTES {
            return Err(format!("invalid FPINST03 sources length {sources_len}"));
        }
        let sources_raw = cur.take(sources_len)?;
        let sources = String::from_utf8(sources_raw.to_vec())
            .map_err(|_| "invalid UTF-8 in FPINST03 sources metadata".to_string())?;

        let in_dim0 = sizes[0];
        let mean = cur.take_f32_vec(in_dim0)?;
        let scale = cur.take_f32_vec(in_dim0)?;

        let num_layers = count - 1;
        let mut ref_weights = Vec::with_capacity(num_layers);
        let mut ref_biases = Vec::with_capacity(num_layers);
        for pair in sizes.windows(2) {
            let (li, lo) = (pair[0], pair[1]);
            let w_count = li
                .checked_mul(lo)
                .ok_or_else(|| "FPINST03 weight count overflow".to_string())?;
            ref_weights.push(cur.take_f32_vec(w_count)?);
            ref_biases.push(cur.take_f32_vec(lo)?);
        }

        // Validate and consume optional rank-4 FiLM StyleAdapter payload if present.
        if has_adapters {
            let rank = cur.take_u32()? as usize;
            let style_dim = cur.take_u32()? as usize;
            if rank == 0 || rank > 64 || style_dim == 0 || style_dim > 256 {
                return Err(format!(
                    "invalid FPINST03 adapter schema (rank={rank}, style_dim={style_dim})"
                ));
            }
            let hidden_count = num_layers.saturating_sub(1);
            for pair in sizes.windows(2).take(hidden_count) {
                let lo = pair[1];
                let proj_n = rank
                    .checked_mul(style_dim)
                    .ok_or_else(|| "adapter proj overflow".to_string())?;
                let basis_n = rank
                    .checked_mul(lo)
                    .ok_or_else(|| "adapter basis overflow".to_string())?;
                let _ = cur.take_f32_vec(proj_n)?;
                let _ = cur.take_f32_vec(basis_n)?;
                let _ = cur.take_f32_vec(basis_n)?;
            }
        }

        if cur.remaining() != 0 {
            return Err(format!(
                "unexpected {} trailing bytes in FPINST03 buffer",
                cur.remaining()
            ));
        }

        if num_layers != 3 || sizes[0] != INSTINCT_IN_DIM || sizes[3] != INSTINCT_OUT_DIM {
            return Err(format!(
                "expected 3-layer Instinct network ({INSTINCT_IN_DIM}->H->H->{INSTINCT_OUT_DIM}), got {sizes:?}"
            ));
        }

        let mut layers = Vec::with_capacity(num_layers);
        let mut weights_u32 = Vec::new();
        let mut biases = Vec::new();
        let mut scales = Vec::new();

        for (l, pair) in sizes.windows(2).enumerate() {
            let (li, lo) = (pair[0], pair[1]);
            let k_pad = li.div_ceil(4) * 4;
            let words_per_row = match format {
                WeightFormat::Int8RowScaled => k_pad / 4,
                WeightFormat::Fp16Packed => k_pad / 2,
            };
            let w_offset_u32 = weights_u32.len();
            let b_offset = biases.len();
            let s_offset = scales.len();

            let w_src = &ref_weights[l];
            biases.extend_from_slice(&ref_biases[l]);

            match format {
                WeightFormat::Int8RowScaled => {
                    for r in 0..lo {
                        let row = &w_src[r * li..(r + 1) * li];
                        let max_abs = row.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
                        let (row_scale, inv_scale) = if max_abs > 0.0 {
                            (max_abs / 127.0, 127.0 / max_abs)
                        } else {
                            (0.0, 0.0)
                        };
                        scales.push(row_scale);
                        for k_base in (0..k_pad).step_by(4) {
                            let mut q = [0u8; 4];
                            for j in 0..4 {
                                let k = k_base + j;
                                if k < li {
                                    let val = (row[k] * inv_scale).round().clamp(-127.0, 127.0) as i8;
                                    q[j] = val as u8;
                                }
                            }
                            weights_u32.push(u32::from_le_bytes(q));
                        }
                    }
                }
                WeightFormat::Fp16Packed => {
                    // Store transposed `[kw][out_row]` so zero-barrier SIMD uniform broadcasts
                    // read 32 contiguous `u32` words (one single 128-byte cache line) per k step!
                    scales.resize(scales.len() + lo, 1.0);
                    let num_kw = k_pad / 2;
                    for kw in 0..num_kw {
                        let k0 = kw * 2;
                        let k1 = k0 + 1;
                        for r in 0..lo {
                            let row = &w_src[r * li..(r + 1) * li];
                            let h0 = if k0 < li { f32_to_f16_bits(row[k0]) } else { 0 };
                            let h1 = if k1 < li { f32_to_f16_bits(row[k1]) } else { 0 };
                            weights_u32.push(u32::from(h0) | (u32::from(h1) << 16));
                        }
                    }
                }
            }

            layers.push(PackedLayerDesc {
                in_dim: li,
                k_pad,
                out_dim: lo,
                w_offset_u32,
                words_per_row,
                b_offset,
                s_offset,
            });
        }

        Ok(Self {
            format,
            sizes,
            sources,
            mean,
            scale,
            ref_weights,
            ref_biases,
            layers,
            weights_u32,
            biases,
            scales,
        })
    }

    /// Total GPU-resident model parameter bytes (packed weights + biases + scales + norm).
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.weights_u32.len() * 4
            + self.biases.len() * 4
            + self.scales.len() * 4
            + (self.mean.len() + self.scale.len()) * 4
    }

    /// Packed weight format.
    #[allow(dead_code)]
    #[inline]
    #[must_use]
    pub const fn format(&self) -> WeightFormat {
        self.format
    }

    /// Network layer dimensions (`[18, H, H, 132]`).
    #[allow(dead_code)]
    #[inline]
    #[must_use]
    pub fn sizes(&self) -> &[usize] {
        &self.sizes
    }

    /// Model provenance metadata string.
    #[allow(dead_code)]
    #[inline]
    #[must_use]
    pub fn sources(&self) -> &str {
        &self.sources
    }

    /// Exact unconditioned `f32` CPU reference forward pass for GPU-vs-CPU parity checks.
    #[must_use]
    pub fn eval_cpu_reference_f32(&self, input: &[f32; INSTINCT_IN_DIM]) -> [f32; INSTINCT_OUT_DIM] {
        let mut a = [0.0_f32; MAX_DIM];
        let mut b = [0.0_f32; MAX_DIM];

        for i in 0..INSTINCT_IN_DIM {
            a[i] = (input[i] - self.mean[i]) * self.scale[i];
        }

        let mut src_is_a = true;
        let last = self.layers.len() - 1;
        for (l, desc) in self.layers.iter().enumerate() {
            let w = &self.ref_weights[l];
            let bias = &self.ref_biases[l];
            let (src, dst): (&[f32], &mut [f32]) = if src_is_a {
                (&a[..desc.in_dim], &mut b[..desc.out_dim])
            } else {
                (&b[..desc.in_dim], &mut a[..desc.out_dim])
            };

            for r in 0..desc.out_dim {
                let row = &w[r * desc.in_dim..(r + 1) * desc.in_dim];
                let mut acc = bias[r];
                for (k, &wv) in row.iter().enumerate() {
                    acc = wv.mul_add(src[k], acc);
                }
                dst[r] = if l != last { exact_silu(acc) } else { acc };
            }
            src_is_a = !src_is_a;
        }

        let out_slice = if src_is_a {
            &a[..INSTINCT_OUT_DIM]
        } else {
            &b[..INSTINCT_OUT_DIM]
        };
        let mut out = [0.0_f32; INSTINCT_OUT_DIM];
        out.copy_from_slice(out_slice);
        out
    }
}

/// GPU compute runner executing 3-layer Instinct MLPs across up to `max_agents`
/// in parallel using cooperatively tiled `var<workgroup>` shared weights.
pub struct InstinctCrowdGpuRunner {
    format: WeightFormat,
    max_agents: usize,
    agent_stride: usize,
    in_dim: usize,
    out_dim: usize,
    pipeline: wgpu::ComputePipeline,
    bind_groups: [wgpu::BindGroup; 3],
    uniform_buffers: [wgpu::Buffer; 3],
    layers: [PackedLayerDesc; 3],
    input_buffer: wgpu::Buffer,
    output_buffer: wgpu::Buffer,
    readback_buffer: wgpu::Buffer,
    soa_scratch: Vec<f32>,
    /// Scratch buffers kept alive for the lifetime of the pre-built bind groups.
    _weights_buffer: wgpu::Buffer,
    _biases_buffer: wgpu::Buffer,
    _scales_buffer: wgpu::Buffer,
    _norm_buffer: wgpu::Buffer,
    _scratch_a: wgpu::Buffer,
    _scratch_b: wgpu::Buffer,
    /// Optional timestamp query resources when `Features::TIMESTAMP_QUERY` is enabled.
    timestamp_query_set: Option<wgpu::QuerySet>,
    timestamp_resolve_buffer: Option<wgpu::Buffer>,
    timestamp_readback_buffer: Option<wgpu::Buffer>,
    timestamp_period_ns: f64,
}

impl InstinctCrowdGpuRunner {
    /// Allocate persistent GPU buffers, upload packed weights, and compile the portable
    /// WGSL compute pipeline for `net`.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        net: &InstinctGpuNetwork,
        max_agents: usize,
    ) -> Result<Self, String> {
        if net.layers.len() != 3 {
            return Err(format!("expected 3 layers, got {}", net.layers.len()));
        }
        if max_agents == 0 {
            return Err("max_agents must be >= 1".to_string());
        }

        let layers: [PackedLayerDesc; 3] = [net.layers[0], net.layers[1], net.layers[2]];
        let in_dim = layers[0].in_dim;
        let out_dim = layers[2].out_dim;
        let max_hid = layers[0].out_dim.max(layers[1].out_dim);
        let stride_align = match net.format {
            WeightFormat::Int8RowScaled => WORKGROUP_SIZE as usize,
            WeightFormat::Fp16Packed => FP16_AGENTS_PER_WG as usize,
        };
        let agent_stride = max_agents.div_ceil(stride_align) * stride_align;

        let wgsl = match net.format {
            WeightFormat::Int8RowScaled => INSTINCT_INT8_WGSL,
            WeightFormat::Fp16Packed => INSTINCT_FP16_WGSL,
        };
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(match net.format {
                WeightFormat::Int8RowScaled => "instinct_crowd_int8_shader",
                WeightFormat::Fp16Packed => "instinct_crowd_fp16_shader",
            }),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("instinct_crowd_bgl"),
            entries: &[
                bgl_buffer_entry(0, wgpu::BufferBindingType::Uniform),
                bgl_buffer_entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buffer_entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buffer_entry(3, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buffer_entry(4, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buffer_entry(5, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buffer_entry(6, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });

        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("instinct_crowd_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(match net.format {
                WeightFormat::Int8RowScaled => "instinct_crowd_int8_pipeline",
                WeightFormat::Fp16Packed => "instinct_crowd_fp16_pipeline",
            }),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let weights_bytes = u32_slice_to_le_bytes(&net.weights_u32);
        let biases_bytes = f32_slice_to_le_bytes(&net.biases);
        let scales_bytes = f32_slice_to_le_bytes(&net.scales);
        let mut norm_vec = Vec::with_capacity(net.mean.len() + net.scale.len());
        norm_vec.extend_from_slice(&net.mean);
        norm_vec.extend_from_slice(&net.scale);
        let norm_bytes = f32_slice_to_le_bytes(&norm_vec);

        let weights_buffer = create_buffer_with_bytes(
            device,
            queue,
            "instinct_weights",
            &weights_bytes,
            wgpu::BufferUsages::STORAGE,
        );
        let biases_buffer = create_buffer_with_bytes(
            device,
            queue,
            "instinct_biases",
            &biases_bytes,
            wgpu::BufferUsages::STORAGE,
        );
        let scales_buffer = create_buffer_with_bytes(
            device,
            queue,
            "instinct_scales",
            &scales_bytes,
            wgpu::BufferUsages::STORAGE,
        );
        let norm_buffer = create_buffer_with_bytes(
            device,
            queue,
            "instinct_norm",
            &norm_bytes,
            wgpu::BufferUsages::STORAGE,
        );

        let input_bytes = ((in_dim * agent_stride * 4) as u64).max(16);
        let scratch_bytes = ((max_hid * agent_stride * 4) as u64).max(16);
        let output_bytes = ((out_dim * agent_stride * 4) as u64).max(16);

        let input_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("instinct_input_soa"),
            size: input_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let scratch_a = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("instinct_scratch_a"),
            size: scratch_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let scratch_b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("instinct_scratch_b"),
            size: scratch_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let output_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("instinct_output_soa"),
            size: output_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("instinct_output_readback"),
            size: output_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let u0 = LayerUniforms::for_layer(max_agents, agent_stride, &layers[0], true, true);
        let u1 = LayerUniforms::for_layer(max_agents, agent_stride, &layers[1], false, true);
        let u2 = LayerUniforms::for_layer(max_agents, agent_stride, &layers[2], false, false);

        let ub0 = create_buffer_with_bytes(
            device,
            queue,
            "instinct_u_layer0",
            &u0.to_le_bytes(),
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let ub1 = create_buffer_with_bytes(
            device,
            queue,
            "instinct_u_layer1",
            &u1.to_le_bytes(),
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let ub2 = create_buffer_with_bytes(
            device,
            queue,
            "instinct_u_layer2",
            &u2.to_le_bytes(),
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );

        let make_bg = |label: &str,
                       ub: &wgpu::Buffer,
                       inp: &wgpu::Buffer,
                       out: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &bgl,
                entries: &[
                    buf_entry(0, ub),
                    buf_entry(1, &weights_buffer),
                    buf_entry(2, &biases_buffer),
                    buf_entry(3, &scales_buffer),
                    buf_entry(4, &norm_buffer),
                    buf_entry(5, inp),
                    buf_entry(6, out),
                ],
            })
        };

        let bg0 = make_bg("instinct_bg_layer0", &ub0, &input_buffer, &scratch_a);
        let bg1 = make_bg("instinct_bg_layer1", &ub1, &scratch_a, &scratch_b);
        let bg2 = make_bg("instinct_bg_layer2", &ub2, &scratch_b, &output_buffer);

        let has_timestamps = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let (timestamp_query_set, timestamp_resolve_buffer, timestamp_readback_buffer) =
            if has_timestamps {
                let qs = device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("instinct_ts_queries"),
                    ty: wgpu::QueryType::Timestamp,
                    count: TIMESTAMP_QUERY_COUNT,
                });
                let res = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("instinct_ts_resolve"),
                    size: TIMESTAMP_BUFFER_BYTES,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                let rb = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("instinct_ts_readback"),
                    size: TIMESTAMP_BUFFER_BYTES,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                (Some(qs), Some(res), Some(rb))
            } else {
                (None, None, None)
            };

        Ok(Self {
            format: net.format,
            max_agents,
            agent_stride,
            in_dim,
            out_dim,
            pipeline,
            bind_groups: [bg0, bg1, bg2],
            uniform_buffers: [ub0, ub1, ub2],
            layers,
            input_buffer,
            output_buffer,
            readback_buffer,
            soa_scratch: vec![0.0_f32; in_dim * agent_stride],
            _weights_buffer: weights_buffer,
            _biases_buffer: biases_buffer,
            _scales_buffer: scales_buffer,
            _norm_buffer: norm_buffer,
            _scratch_a: scratch_a,
            _scratch_b: scratch_b,
            timestamp_query_set,
            timestamp_resolve_buffer,
            timestamp_readback_buffer,
            timestamp_period_ns: f64::from(queue.get_timestamp_period()),
        })
    }

    /// Whether hardware `TIMESTAMP_QUERY` pass timing is enabled on this runner.
    #[inline]
    #[must_use]
    pub fn supports_timestamps(&self) -> bool {
        self.timestamp_query_set.is_some()
    }

    /// Packed weight format executed by this runner.
    #[allow(dead_code)]
    #[inline]
    #[must_use]
    pub const fn format(&self) -> WeightFormat {
        self.format
    }

    /// Maximum agent capacity configured for this runner.
    #[inline]
    #[must_use]
    pub const fn max_agents(&self) -> usize {
        self.max_agents
    }

    /// Padded SoA agent stride (multiple of `64`).
    #[allow(dead_code)]
    #[inline]
    #[must_use]
    pub const fn agent_stride(&self) -> usize {
        self.agent_stride
    }

    /// Total `var<workgroup>` shared memory bytes used by the `Int8RowScaled` kernel (`4,352 B`).
    #[allow(dead_code)]
    #[inline]
    #[must_use]
    pub const fn workgroup_memory_bytes() -> usize {
        WORKGROUP_MEMORY_BYTES
    }

    /// GPU-resident SoA output buffer (`out[feature * agent_stride + agent]`).
    #[allow(dead_code)]
    #[inline]
    #[must_use]
    pub fn output_buffer(&self) -> &wgpu::Buffer {
        &self.output_buffer
    }

    /// Upload agent inputs (`&[[f32; 18]]`), transposing into coalesced SoA layout
    /// and updating per-layer `agent_count` uniforms.
    pub fn upload_inputs(&self, queue: &wgpu::Queue, inputs: &[[f32; INSTINCT_IN_DIM]]) {
        let count = inputs.len().min(self.max_agents);
        if count == 0 {
            return;
        }
        let mut soa = vec![0.0_f32; self.in_dim * self.agent_stride];
        for (agent, inp) in inputs.iter().take(count).enumerate() {
            for (feat, &v) in inp.iter().enumerate() {
                soa[feat * self.agent_stride + agent] = v;
            }
        }
        queue.write_buffer(&self.input_buffer, 0, &f32_slice_to_le_bytes(&soa));

        let uniforms = [
            LayerUniforms::for_layer(count, self.agent_stride, &self.layers[0], true, true),
            LayerUniforms::for_layer(count, self.agent_stride, &self.layers[1], false, true),
            LayerUniforms::for_layer(count, self.agent_stride, &self.layers[2], false, false),
        ];
        for (ub, u) in self.uniform_buffers.iter().zip(&uniforms) {
            queue.write_buffer(ub, 0, &u.to_le_bytes());
        }
    }

    /// Zero-allocation variant of [`Self::upload_inputs`] reusing an internal persistent
    /// SoA staging buffer. On little-endian hosts this performs zero heap allocations per frame.
    pub fn upload_inputs_reuse(&mut self, queue: &wgpu::Queue, inputs: &[[f32; INSTINCT_IN_DIM]]) {
        let count = inputs.len().min(self.max_agents);
        if count == 0 {
            return;
        }
        for (agent, inp) in inputs.iter().take(count).enumerate() {
            for (feat, &v) in inp.iter().enumerate() {
                self.soa_scratch[feat * self.agent_stride + agent] = v;
            }
        }
        #[cfg(target_endian = "little")]
        queue.write_buffer(&self.input_buffer, 0, bytemuck::cast_slice(&self.soa_scratch));
        #[cfg(not(target_endian = "little"))]
        queue.write_buffer(
            &self.input_buffer,
            0,
            &f32_slice_to_le_bytes(&self.soa_scratch),
        );

        let uniforms = [
            LayerUniforms::for_layer(count, self.agent_stride, &self.layers[0], true, true),
            LayerUniforms::for_layer(count, self.agent_stride, &self.layers[1], false, true),
            LayerUniforms::for_layer(count, self.agent_stride, &self.layers[2], false, false),
        ];
        for (ub, u) in self.uniform_buffers.iter().zip(&uniforms) {
            queue.write_buffer(ub, 0, &u.to_le_bytes());
        }
    }

    /// Encode all 3 Instinct MLP compute passes into `encoder` for `agent_count` agents.
    ///
    /// When [`Self::supports_timestamps`] is `true`, pass-boundary timestamps are recorded
    /// for all 3 layers (resolved via [`Self::resolve_and_read_timestamps_ms`] after submit).
    pub fn dispatch(&self, encoder: &mut wgpu::CommandEncoder, agent_count: usize) {
        let count = agent_count.min(self.max_agents);
        if count == 0 {
            return;
        }
        let (wg_x, wg_y) = match self.format {
            WeightFormat::Int8RowScaled => ((count as u32).div_ceil(WORKGROUP_SIZE), 1u32),
            WeightFormat::Fp16Packed => ((count as u32).div_ceil(FP16_AGENTS_PER_WG), 0u32),
        };
        let pass_labels = [
            "instinct_crowd_layer0",
            "instinct_crowd_layer1",
            "instinct_crowd_layer2",
        ];

        for l in 0..3 {
            let timestamp_writes = self.timestamp_query_set.as_ref().map(|qs| {
                let base = (l as u32) * 2;
                wgpu::ComputePassTimestampWrites {
                    query_set: qs,
                    beginning_of_pass_write_index: Some(base),
                    end_of_pass_write_index: Some(base + 1),
                }
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(pass_labels[l]),
                timestamp_writes,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_groups[l], &[]);
            if wg_y == 0 {
                // Agent-major Y so all row tiles for the same 64 agents run concurrently
                // and share the exact same 64–128 KiB input slice hot in L1/L2!
                let y_rows = (self.layers[l].out_dim as u32).div_ceil(16);
                pass.dispatch_workgroups(y_rows, wg_x, 1);
            } else {
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
        }
    }

    /// Resolve and read back the GPU timestamp query buffer recorded by the most recent
    /// [`Self::dispatch`], returning `Ok(Some([total_ms, l0_ms, l1_ms, l2_ms]))` when
    /// timestamps are supported and strictly monotonic, or `Ok(None)` otherwise.
    ///
    /// Call **after** the timed dispatch submission has completed so resolve/readback
    /// never pollutes the GPU pass timing.
    pub fn resolve_and_read_timestamps_ms(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Option<[f64; 4]>, String> {
        let (Some(qs), Some(resolve_buf), Some(read_buf)) = (
            self.timestamp_query_set.as_ref(),
            self.timestamp_resolve_buffer.as_ref(),
            self.timestamp_readback_buffer.as_ref(),
        ) else {
            return Ok(None);
        };

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("instinct_ts_resolve_enc"),
        });
        enc.resolve_query_set(qs, 0..TIMESTAMP_QUERY_COUNT, resolve_buf, 0);
        enc.copy_buffer_to_buffer(resolve_buf, 0, read_buf, 0, TIMESTAMP_BUFFER_BYTES);
        queue.submit(Some(enc.finish()));

        let raw = map_and_read_buffer(device, read_buf, TIMESTAMP_BUFFER_BYTES)?;
        if raw.len() < TIMESTAMP_BUFFER_BYTES as usize {
            return Err("timestamp readback buffer truncated".to_string());
        }

        let mut ticks = [0u64; TIMESTAMP_QUERY_COUNT as usize];
        for (i, chunk) in raw.chunks_exact(8).take(ticks.len()).enumerate() {
            ticks[i] = u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
        }

        let ns_to_ms = self.timestamp_period_ns * 1e-6;
        if !(ns_to_ms > 0.0 && ns_to_ms.is_finite()) {
            return Ok(None);
        }

        let mut layer_ms = [0.0_f64; 3];
        for l in 0..3 {
            let t0 = ticks[l * 2];
            let t1 = ticks[l * 2 + 1];
            if t1 <= t0 || t0 == 0 {
                return Ok(None);
            }
            layer_ms[l] = ((t1 - t0) as f64) * ns_to_ms;
        }
        if ticks[5] <= ticks[0] {
            return Ok(None);
        }
        let total_ms = ((ticks[5] - ticks[0]) as f64) * ns_to_ms;
        Ok(Some([total_ms, layer_ms[0], layer_ms[1], layer_ms[2]]))
    }

    /// Copy the SoA output buffer back to host memory and transpose the first
    /// `agent_count` agents into `Vec<[f32; 132]>`.
    pub fn read_outputs(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        agent_count: usize,
    ) -> Result<Vec<[f32; INSTINCT_OUT_DIM]>, String> {
        let count = agent_count.min(self.max_agents);
        if count == 0 {
            return Ok(Vec::new());
        }
        let total_bytes = (self.out_dim * self.agent_stride * 4) as u64;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("instinct_output_readback_enc"),
        });
        enc.copy_buffer_to_buffer(&self.output_buffer, 0, &self.readback_buffer, 0, total_bytes);
        queue.submit(Some(enc.finish()));

        let raw = map_and_read_buffer(device, &self.readback_buffer, total_bytes)?;
        let expected = self.out_dim * self.agent_stride * 4;
        if raw.len() < expected {
            return Err(format!(
                "output readback truncated: got {} bytes, expected {expected}",
                raw.len()
            ));
        }

        let mut out = vec![[0.0_f32; INSTINCT_OUT_DIM]; count];
        for feat in 0..self.out_dim {
            let feat_base = feat * self.agent_stride * 4;
            for (agent, dst) in out.iter_mut().enumerate() {
                let off = feat_base + agent * 4;
                dst[feat] = f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
            }
        }
        Ok(out)
    }
}

/// Compute exact SO(3) geodesic angle error `(mean_deg, max_deg)` over all 22 6D-ortho6d
/// body joints between two `[f32; 132]` pose predictions.
#[must_use]
pub fn pose_joint_deg_error(
    reference: &[f32; INSTINCT_OUT_DIM],
    got: &[f32; INSTINCT_OUT_DIM],
) -> (f64, f64) {
    let mut sum_deg = 0.0_f64;
    let mut max_deg = 0.0_f64;
    let rad_to_deg = 180.0_f64 / std::f64::consts::PI;

    for j in 0..INSTINCT_BODY_JOINTS {
        let s = j * 6;
        let r_ref = ortho6d_to_mat3(&reference[s..s + 6]);
        let r_got = ortho6d_to_mat3(&got[s..s + 6]);
        let mut trace = 0.0_f64;
        for col in 0..3 {
            trace += f64::from(r_ref[col][0]) * f64::from(r_got[col][0])
                + f64::from(r_ref[col][1]) * f64::from(r_got[col][1])
                + f64::from(r_ref[col][2]) * f64::from(r_got[col][2]);
        }
        let deg = if trace.is_finite() {
            ((trace - 1.0) * 0.5).clamp(-1.0, 1.0).acos() * rad_to_deg
        } else {
            180.0
        };
        sum_deg += deg;
        if deg > max_deg {
            max_deg = deg;
        }
    }
    (sum_deg / (INSTINCT_BODY_JOINTS as f64), max_deg)
}

// ---------------------------------------------------------------------------
// Portable WGSL Compute Shaders (NO `enable f16;`, 4,352 B var<workgroup>)
// ---------------------------------------------------------------------------

/// `Int8RowScaled` compute shader (`4× i8` packed per `u32`, `4,352 B` workgroup memory).
pub const INSTINCT_INT8_WGSL: &str = r#"
struct LayerUniforms {
    agent_count: u32,
    agent_stride: u32,
    in_dim: u32,
    k_pad: u32,
    out_dim: u32,
    w_offset: u32,
    words_per_row: u32,
    b_offset: u32,
    s_offset: u32,
    apply_input_norm: u32,
    apply_silu: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> u_layer: LayerUniforms;
@group(0) @binding(1) var<storage, read> b_weights: array<u32>;
@group(0) @binding(2) var<storage, read> b_biases: array<f32>;
@group(0) @binding(3) var<storage, read> b_scales: array<f32>;
@group(0) @binding(4) var<storage, read> b_norm: array<f32>;
@group(0) @binding(5) var<storage, read> b_in: array<f32>;
@group(0) @binding(6) var<storage, read_write> b_out: array<f32>;

// 1024 * 4 B + 32 * 4 B + 32 * 4 B = 4,352 B (<= 16 KiB everywhere)
var<workgroup> w_shared: array<u32, 1024>;
var<workgroup> b_shared: array<f32, 32>;
var<workgroup> s_shared: array<f32, 32>;

fn unpack4x_i8_f32(p: u32) -> vec4<f32> {
    let s = bitcast<i32>(p);
    return vec4<f32>(
        f32(extractBits(s, 0u, 8u)),
        f32(extractBits(s, 8u, 8u)),
        f32(extractBits(s, 16u, 8u)),
        f32(extractBits(s, 24u, 8u))
    );
}

fn silu(x: f32) -> f32 {
    let xc = clamp(x, -80.0, 80.0);
    return x / (1.0 + exp(-xc));
}

fn load_in(k: u32, agent: u32, is_active: bool) -> f32 {
    if (!is_active || k >= u_layer.in_dim) {
        return 0.0;
    }
    let v = b_in[k * u_layer.agent_stride + agent];
    if (u_layer.apply_input_norm != 0u) {
        return (v - b_norm[k]) * b_norm[u_layer.in_dim + k];
    }
    return v;
}

fn store_out(gr: u32, lr: u32, acc: f32, agent: u32, is_active: bool) {
    if (!is_active || gr >= u_layer.out_dim) {
        return;
    }
    var v = acc * s_shared[lr] + b_shared[lr];
    if (u_layer.apply_silu != 0u) {
        v = silu(v);
    }
    b_out[gr * u_layer.agent_stride + agent] = v;
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) lid_v: vec3<u32>,
    @builtin(workgroup_id) wid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    let agent = wid_v.x * 64u + lid;
    let is_active = agent < u_layer.agent_count;

    for (var row_base = 0u; row_base < u_layer.out_dim; row_base += 32u) {
        if (lid < 32u) {
            let gr = row_base + lid;
            if (gr < u_layer.out_dim) {
                b_shared[lid] = b_biases[u_layer.b_offset + gr];
                s_shared[lid] = b_scales[u_layer.s_offset + gr];
            } else {
                b_shared[lid] = 0.0;
                s_shared[lid] = 0.0;
            }
        }

        var a0 = vec4<f32>(0.0);
        var a1 = vec4<f32>(0.0);
        var a2 = vec4<f32>(0.0);
        var a3 = vec4<f32>(0.0);
        var a4 = vec4<f32>(0.0);
        var a5 = vec4<f32>(0.0);
        var a6 = vec4<f32>(0.0);
        var a7 = vec4<f32>(0.0);

        for (var k_base = 0u; k_base < u_layer.k_pad; k_base += 64u) {
            let kw_base = k_base >> 2u;
            // Cooperatively load 32 rows x 16 u32 words (64 i8 inputs) transposed as [lw][lr].
            for (var idx = lid; idx < 512u; idx += 64u) {
                let lr = idx >> 4u;
                let lw = idx & 15u;
                let gr = row_base + lr;
                let gw = kw_base + lw;
                var word = 0u;
                if (gr < u_layer.out_dim && gw < u_layer.words_per_row) {
                    word = b_weights[u_layer.w_offset + gr * u_layer.words_per_row + gw];
                }
                w_shared[lw * 32u + lr] = word;
            }
            workgroupBarrier();

            let k_chunk = min(64u, u_layer.k_pad - k_base);
            for (var lk = 0u; lk < k_chunk; lk += 4u) {
                let gk = k_base + lk;
                let xv = vec4<f32>(
                    load_in(gk + 0u, agent, is_active),
                    load_in(gk + 1u, agent, is_active),
                    load_in(gk + 2u, agent, is_active),
                    load_in(gk + 3u, agent, is_active),
                );
                let wb = (lk >> 2u) * 32u;

                a0.x += dot(unpack4x_i8_f32(w_shared[wb + 0u]), xv);
                a0.y += dot(unpack4x_i8_f32(w_shared[wb + 1u]), xv);
                a0.z += dot(unpack4x_i8_f32(w_shared[wb + 2u]), xv);
                a0.w += dot(unpack4x_i8_f32(w_shared[wb + 3u]), xv);

                a1.x += dot(unpack4x_i8_f32(w_shared[wb + 4u]), xv);
                a1.y += dot(unpack4x_i8_f32(w_shared[wb + 5u]), xv);
                a1.z += dot(unpack4x_i8_f32(w_shared[wb + 6u]), xv);
                a1.w += dot(unpack4x_i8_f32(w_shared[wb + 7u]), xv);

                a2.x += dot(unpack4x_i8_f32(w_shared[wb + 8u]), xv);
                a2.y += dot(unpack4x_i8_f32(w_shared[wb + 9u]), xv);
                a2.z += dot(unpack4x_i8_f32(w_shared[wb + 10u]), xv);
                a2.w += dot(unpack4x_i8_f32(w_shared[wb + 11u]), xv);

                a3.x += dot(unpack4x_i8_f32(w_shared[wb + 12u]), xv);
                a3.y += dot(unpack4x_i8_f32(w_shared[wb + 13u]), xv);
                a3.z += dot(unpack4x_i8_f32(w_shared[wb + 14u]), xv);
                a3.w += dot(unpack4x_i8_f32(w_shared[wb + 15u]), xv);

                a4.x += dot(unpack4x_i8_f32(w_shared[wb + 16u]), xv);
                a4.y += dot(unpack4x_i8_f32(w_shared[wb + 17u]), xv);
                a4.z += dot(unpack4x_i8_f32(w_shared[wb + 18u]), xv);
                a4.w += dot(unpack4x_i8_f32(w_shared[wb + 19u]), xv);

                a5.x += dot(unpack4x_i8_f32(w_shared[wb + 20u]), xv);
                a5.y += dot(unpack4x_i8_f32(w_shared[wb + 21u]), xv);
                a5.z += dot(unpack4x_i8_f32(w_shared[wb + 22u]), xv);
                a5.w += dot(unpack4x_i8_f32(w_shared[wb + 23u]), xv);

                a6.x += dot(unpack4x_i8_f32(w_shared[wb + 24u]), xv);
                a6.y += dot(unpack4x_i8_f32(w_shared[wb + 25u]), xv);
                a6.z += dot(unpack4x_i8_f32(w_shared[wb + 26u]), xv);
                a6.w += dot(unpack4x_i8_f32(w_shared[wb + 27u]), xv);

                a7.x += dot(unpack4x_i8_f32(w_shared[wb + 28u]), xv);
                a7.y += dot(unpack4x_i8_f32(w_shared[wb + 29u]), xv);
                a7.z += dot(unpack4x_i8_f32(w_shared[wb + 30u]), xv);
                a7.w += dot(unpack4x_i8_f32(w_shared[wb + 31u]), xv);
            }
            workgroupBarrier();
        }

        store_out(row_base + 0u, 0u, a0.x, agent, is_active);
        store_out(row_base + 1u, 1u, a0.y, agent, is_active);
        store_out(row_base + 2u, 2u, a0.z, agent, is_active);
        store_out(row_base + 3u, 3u, a0.w, agent, is_active);

        store_out(row_base + 4u, 4u, a1.x, agent, is_active);
        store_out(row_base + 5u, 5u, a1.y, agent, is_active);
        store_out(row_base + 6u, 6u, a1.z, agent, is_active);
        store_out(row_base + 7u, 7u, a1.w, agent, is_active);

        store_out(row_base + 8u, 8u, a2.x, agent, is_active);
        store_out(row_base + 9u, 9u, a2.y, agent, is_active);
        store_out(row_base + 10u, 10u, a2.z, agent, is_active);
        store_out(row_base + 11u, 11u, a2.w, agent, is_active);

        store_out(row_base + 12u, 12u, a3.x, agent, is_active);
        store_out(row_base + 13u, 13u, a3.y, agent, is_active);
        store_out(row_base + 14u, 14u, a3.z, agent, is_active);
        store_out(row_base + 15u, 15u, a3.w, agent, is_active);

        store_out(row_base + 16u, 16u, a4.x, agent, is_active);
        store_out(row_base + 17u, 17u, a4.y, agent, is_active);
        store_out(row_base + 18u, 18u, a4.z, agent, is_active);
        store_out(row_base + 19u, 19u, a4.w, agent, is_active);

        store_out(row_base + 20u, 20u, a5.x, agent, is_active);
        store_out(row_base + 21u, 21u, a5.y, agent, is_active);
        store_out(row_base + 22u, 22u, a5.z, agent, is_active);
        store_out(row_base + 23u, 23u, a5.w, agent, is_active);

        store_out(row_base + 24u, 24u, a6.x, agent, is_active);
        store_out(row_base + 25u, 25u, a6.y, agent, is_active);
        store_out(row_base + 26u, 26u, a6.z, agent, is_active);
        store_out(row_base + 27u, 27u, a6.w, agent, is_active);

        store_out(row_base + 28u, 28u, a7.x, agent, is_active);
        store_out(row_base + 29u, 29u, a7.y, agent, is_active);
        store_out(row_base + 30u, 30u, a7.z, agent, is_active);
        store_out(row_base + 31u, 31u, a7.w, agent, is_active);
        // Finish reading this tile's bias and scale before any lane replaces them.
        workgroupBarrier();
    }
}
"#;

/// `Fp16Packed` compute shader (`2× f16` packed per `u32`, core WGSL `unpack2x16float`,
/// NO `enable f16;`, **ZERO `var<workgroup>`, ZERO `workgroupBarrier()`**).
///
/// Weights are pre-transposed to `[kw][out_row]` during upload so every uniform SIMD
/// broadcast reads `32` **contiguous** `u32` words (a single 128-byte cache line) per
/// input pair with zero threadgroup SRAM overhead and maximum occupancy.
pub const INSTINCT_FP16_WGSL: &str = r#"
struct LayerUniforms {
    agent_count: u32,
    agent_stride: u32,
    in_dim: u32,
    k_pad: u32,
    out_dim: u32,
    w_offset: u32,
    words_per_row: u32,
    b_offset: u32,
    s_offset: u32,
    apply_input_norm: u32,
    apply_silu: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> u_layer: LayerUniforms;
@group(0) @binding(1) var<storage, read> b_weights: array<u32>;
@group(0) @binding(2) var<storage, read> b_biases: array<f32>;
@group(0) @binding(3) var<storage, read> b_scales: array<f32>;
@group(0) @binding(4) var<storage, read> b_norm: array<f32>;
@group(0) @binding(5) var<storage, read> b_in: array<f32>;
@group(0) @binding(6) var<storage, read_write> b_out: array<f32>;

fn silu(x: f32) -> f32 {
    let xc = clamp(x, -80.0, 80.0);
    return x / (1.0 + exp(-xc));
}

fn load_in(k: u32, agent: u32) -> f32 {
    if (k >= u_layer.in_dim) {
        return 0.0;
    }
    let v = b_in[k * u_layer.agent_stride + agent];
    if (u_layer.apply_input_norm != 0u) {
        return (v - b_norm[k]) * b_norm[u_layer.in_dim + k];
    }
    return v;
}

fn store_out(gr: u32, acc: f32, agent: u32) {
    if (gr >= u_layer.out_dim) {
        return;
    }
    var v = acc + b_biases[u_layer.b_offset + gr];
    if (u_layer.apply_silu != 0u) {
        v = silu(v);
    }
    b_out[gr * u_layer.agent_stride + agent] = v;
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) lid_v: vec3<u32>,
    @builtin(workgroup_id) wid_v: vec3<u32>,
) {
    let agent = wid_v.y * 64u + lid_v.x;
    if (agent >= u_layer.agent_count) {
        return;
    }
    let use_norm = u_layer.apply_input_norm != 0u;
    let stride = u_layer.agent_stride;
    let w_off = u_layer.w_offset;
    let out_dim = u_layer.out_dim;
    let num_kw = u_layer.words_per_row;
    let fast_full = !use_norm && u_layer.k_pad == u_layer.in_dim;

    // 2D agent-major dispatch: 16 output rows (4 × vec4 = 16 f32 accumulators)
    // per thread with zero threadgroup SRAM, zero barriers, and contiguous weight broadcasts.
    let row_base = wid_v.x * 16u;
    if (row_base >= out_dim) {
        return;
    }

    var a0 = vec4<f32>(0.0);
    var a1 = vec4<f32>(0.0);
    var a2 = vec4<f32>(0.0);
    var a3 = vec4<f32>(0.0);

    let full_rows = (row_base + 16u) <= out_dim;
    if (fast_full && full_rows) {
        var off = agent;
        var wb = w_off + row_base;
        for (var k = 0u; k < u_layer.k_pad; k += 4u) {
            let xv0 = vec2<f32>(b_in[off], b_in[off + stride]);
            let xv1 = vec2<f32>(b_in[off + stride * 2u], b_in[off + stride * 3u]);
            off += stride * 4u;
            let wb1 = wb + out_dim;

            a0.x += dot(unpack2x16float(b_weights[wb + 0u]), xv0) + dot(unpack2x16float(b_weights[wb1 + 0u]), xv1);
            a0.y += dot(unpack2x16float(b_weights[wb + 1u]), xv0) + dot(unpack2x16float(b_weights[wb1 + 1u]), xv1);
            a0.z += dot(unpack2x16float(b_weights[wb + 2u]), xv0) + dot(unpack2x16float(b_weights[wb1 + 2u]), xv1);
            a0.w += dot(unpack2x16float(b_weights[wb + 3u]), xv0) + dot(unpack2x16float(b_weights[wb1 + 3u]), xv1);

            a1.x += dot(unpack2x16float(b_weights[wb + 4u]), xv0) + dot(unpack2x16float(b_weights[wb1 + 4u]), xv1);
            a1.y += dot(unpack2x16float(b_weights[wb + 5u]), xv0) + dot(unpack2x16float(b_weights[wb1 + 5u]), xv1);
            a1.z += dot(unpack2x16float(b_weights[wb + 6u]), xv0) + dot(unpack2x16float(b_weights[wb1 + 6u]), xv1);
            a1.w += dot(unpack2x16float(b_weights[wb + 7u]), xv0) + dot(unpack2x16float(b_weights[wb1 + 7u]), xv1);

            a2.x += dot(unpack2x16float(b_weights[wb + 8u]), xv0) + dot(unpack2x16float(b_weights[wb1 + 8u]), xv1);
            a2.y += dot(unpack2x16float(b_weights[wb + 9u]), xv0) + dot(unpack2x16float(b_weights[wb1 + 9u]), xv1);
            a2.z += dot(unpack2x16float(b_weights[wb + 10u]), xv0) + dot(unpack2x16float(b_weights[wb1 + 10u]), xv1);
            a2.w += dot(unpack2x16float(b_weights[wb + 11u]), xv0) + dot(unpack2x16float(b_weights[wb1 + 11u]), xv1);

            a3.x += dot(unpack2x16float(b_weights[wb + 12u]), xv0) + dot(unpack2x16float(b_weights[wb1 + 12u]), xv1);
            a3.y += dot(unpack2x16float(b_weights[wb + 13u]), xv0) + dot(unpack2x16float(b_weights[wb1 + 13u]), xv1);
            a3.z += dot(unpack2x16float(b_weights[wb + 14u]), xv0) + dot(unpack2x16float(b_weights[wb1 + 14u]), xv1);
            a3.w += dot(unpack2x16float(b_weights[wb + 15u]), xv0) + dot(unpack2x16float(b_weights[wb1 + 15u]), xv1);

            wb += out_dim * 2u;
        }
    } else if (full_rows) {
        var wb = w_off + row_base;
        for (var kw = 0u; kw < num_kw; kw += 1u) {
            let k = kw * 2u;
            let xv = vec2<f32>(load_in(k, agent), load_in(k + 1u, agent));
            a0.x += dot(unpack2x16float(b_weights[wb + 0u]), xv);  a0.y += dot(unpack2x16float(b_weights[wb + 1u]), xv);
            a0.z += dot(unpack2x16float(b_weights[wb + 2u]), xv);  a0.w += dot(unpack2x16float(b_weights[wb + 3u]), xv);
            a1.x += dot(unpack2x16float(b_weights[wb + 4u]), xv);  a1.y += dot(unpack2x16float(b_weights[wb + 5u]), xv);
            a1.z += dot(unpack2x16float(b_weights[wb + 6u]), xv);  a1.w += dot(unpack2x16float(b_weights[wb + 7u]), xv);
            a2.x += dot(unpack2x16float(b_weights[wb + 8u]), xv);  a2.y += dot(unpack2x16float(b_weights[wb + 9u]), xv);
            a2.z += dot(unpack2x16float(b_weights[wb + 10u]), xv); a2.w += dot(unpack2x16float(b_weights[wb + 11u]), xv);
            a3.x += dot(unpack2x16float(b_weights[wb + 12u]), xv); a3.y += dot(unpack2x16float(b_weights[wb + 13u]), xv);
            a3.z += dot(unpack2x16float(b_weights[wb + 14u]), xv); a3.w += dot(unpack2x16float(b_weights[wb + 15u]), xv);
            wb += out_dim;
        }
    } else {
        let n_rows = out_dim - row_base;
        var wb = w_off + row_base;
        for (var kw = 0u; kw < num_kw; kw += 1u) {
            let k = kw * 2u;
            let xv = vec2<f32>(load_in(k, agent), load_in(k + 1u, agent));
            if (n_rows > 0u)  { a0.x += dot(unpack2x16float(b_weights[wb + 0u]), xv); }
            if (n_rows > 1u)  { a0.y += dot(unpack2x16float(b_weights[wb + 1u]), xv); }
            if (n_rows > 2u)  { a0.z += dot(unpack2x16float(b_weights[wb + 2u]), xv); }
            if (n_rows > 3u)  { a0.w += dot(unpack2x16float(b_weights[wb + 3u]), xv); }
            if (n_rows > 4u)  { a1.x += dot(unpack2x16float(b_weights[wb + 4u]), xv); }
            if (n_rows > 5u)  { a1.y += dot(unpack2x16float(b_weights[wb + 5u]), xv); }
            if (n_rows > 6u)  { a1.z += dot(unpack2x16float(b_weights[wb + 6u]), xv); }
            if (n_rows > 7u)  { a1.w += dot(unpack2x16float(b_weights[wb + 7u]), xv); }
            if (n_rows > 8u)  { a2.x += dot(unpack2x16float(b_weights[wb + 8u]), xv); }
            if (n_rows > 9u)  { a2.y += dot(unpack2x16float(b_weights[wb + 9u]), xv); }
            if (n_rows > 10u) { a2.z += dot(unpack2x16float(b_weights[wb + 10u]), xv); }
            if (n_rows > 11u) { a2.w += dot(unpack2x16float(b_weights[wb + 11u]), xv); }
            if (n_rows > 12u) { a3.x += dot(unpack2x16float(b_weights[wb + 12u]), xv); }
            if (n_rows > 13u) { a3.y += dot(unpack2x16float(b_weights[wb + 13u]), xv); }
            if (n_rows > 14u) { a3.z += dot(unpack2x16float(b_weights[wb + 14u]), xv); }
            wb += out_dim;
        }
    }

    store_out(row_base + 0u, a0.x, agent);  store_out(row_base + 1u, a0.y, agent);
    store_out(row_base + 2u, a0.z, agent);  store_out(row_base + 3u, a0.w, agent);
    store_out(row_base + 4u, a1.x, agent);  store_out(row_base + 5u, a1.y, agent);
    store_out(row_base + 6u, a1.z, agent);  store_out(row_base + 7u, a1.w, agent);
    store_out(row_base + 8u, a2.x, agent);  store_out(row_base + 9u, a2.y, agent);
    store_out(row_base + 10u, a2.z, agent); store_out(row_base + 11u, a2.w, agent);
    store_out(row_base + 12u, a3.x, agent); store_out(row_base + 13u, a3.y, agent);
    store_out(row_base + 14u, a3.z, agent); store_out(row_base + 15u, a3.w, agent);
}
"#;

// ---------------------------------------------------------------------------
// Internal helpers (zero `unsafe`, zero non-test `unwrap()`)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct LayerUniforms {
    agent_count: u32,
    agent_stride: u32,
    in_dim: u32,
    k_pad: u32,
    out_dim: u32,
    w_offset: u32,
    words_per_row: u32,
    b_offset: u32,
    s_offset: u32,
    apply_input_norm: u32,
    apply_silu: u32,
    _pad: u32,
}

impl LayerUniforms {
    fn for_layer(
        agent_count: usize,
        agent_stride: usize,
        desc: &PackedLayerDesc,
        apply_input_norm: bool,
        apply_silu: bool,
    ) -> Self {
        Self {
            agent_count: agent_count as u32,
            agent_stride: agent_stride as u32,
            in_dim: desc.in_dim as u32,
            k_pad: desc.k_pad as u32,
            out_dim: desc.out_dim as u32,
            w_offset: desc.w_offset_u32 as u32,
            words_per_row: desc.words_per_row as u32,
            b_offset: desc.b_offset as u32,
            s_offset: desc.s_offset as u32,
            apply_input_norm: u32::from(apply_input_norm),
            apply_silu: u32::from(apply_silu),
            _pad: 0,
        }
    }

    fn to_le_bytes(self) -> [u8; 48] {
        let words = [
            self.agent_count,
            self.agent_stride,
            self.in_dim,
            self.k_pad,
            self.out_dim,
            self.w_offset,
            self.words_per_row,
            self.b_offset,
            self.s_offset,
            self.apply_input_norm,
            self.apply_silu,
            self._pad,
        ];
        let mut out = [0u8; 48];
        for (i, w) in words.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }
}

struct ByteCursor<'a>(&'a [u8]);

impl<'a> ByteCursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let (head, tail) = self
            .0
            .split_at_checked(n)
            .ok_or_else(|| "unexpected end of FPINST03 buffer".to_string())?;
        self.0 = tail;
        Ok(head)
    }

    fn take_u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn take_f32_vec(&mut self, count: usize) -> Result<Vec<f32>, String> {
        let byte_len = count
            .checked_mul(4)
            .ok_or_else(|| "FPINST03 float array overflow".to_string())?;
        let raw = self.take(byte_len)?;
        let mut v = Vec::with_capacity(count);
        for c in raw.chunks_exact(4) {
            let x = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            if !x.is_finite() {
                return Err("non-finite f32 encountered in FPINST03 payload".to_string());
            }
            v.push(x);
        }
        Ok(v)
    }

    fn remaining(&self) -> usize {
        self.0.len()
    }
}

#[inline]
fn exact_silu(x: f32) -> f32 {
    let xc = x.clamp(-80.0, 80.0);
    x / (1.0 + (-xc).exp())
}

/// Convert `f32` to IEEE-754 binary16 bit pattern (round-to-nearest-even).
#[inline]
fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        let nan_mant = if mant != 0 { 0x0200 } else { 0 };
        return sign | 0x7C00 | nan_mant;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased < -24 {
        return sign;
    }
    if unbiased < -14 {
        let shift = (-unbiased - 14) + 13;
        let full = mant | 0x0080_0000;
        let rounded = full.saturating_add(1u32 << (shift - 1));
        return sign | ((rounded >> shift) as u16);
    }

    let h_exp = ((unbiased + 15) as u16) << 10;
    let round_bit = (mant >> 12) & 1;
    let sticky = u32::from((mant & 0x0FFF) != 0);
    let h_mant = (mant >> 13) as u16;
    let inc = u16::from(round_bit != 0 && (sticky != 0 || (h_mant & 1) != 0));
    sign | (h_exp + h_mant + inc)
}

/// Convert 6D ortho6d rotation `[a, b]` to column-major orthonormal `Mat3`.
fn ortho6d_to_mat3(v: &[f32]) -> [[f32; 3]; 3] {
    let a = norm3_or([v[0], v[1], v[2]], [1.0, 0.0, 0.0]);
    let b = [v[3], v[4], v[5]];
    let c_raw = [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ];
    let c = norm3_or(c_raw, [0.0, 0.0, 1.0]);
    let b_ortho = [
        c[1] * a[2] - c[2] * a[1],
        c[2] * a[0] - c[0] * a[2],
        c[0] * a[1] - c[1] * a[0],
    ];
    [a, b_ortho, c]
}

fn norm3_or(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let len2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if len2 > 1e-12 && len2.is_finite() {
        let inv = 1.0 / len2.sqrt();
        [v[0] * inv, v[1] * inv, v[2] * inv]
    } else {
        fallback
    }
}

fn bgl_buffer_entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn buf_entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn u32_slice_to_le_bytes(data: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 4);
    for &w in data {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn f32_slice_to_le_bytes(data: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 4);
    for &v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn create_buffer_with_bytes(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    data: &[u8],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    let padded_size = (data.len() as u64).div_ceil(4).max(4) * 4;
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: padded_size.max(16),
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    if !data.is_empty() {
        queue.write_buffer(&buf, 0, data);
    }
    buf
}

fn map_and_read_buffer(
    device: &wgpu::Device,
    buf: &wgpu::Buffer,
    size_bytes: u64,
) -> Result<Vec<u8>, String> {
    let slice = buf.slice(0..size_bytes);
    let (tx, rx) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .map_err(|e| format!("device.poll failed: {e:?}"))?;
    rx.recv()
        .map_err(|_| "buffer readback channel closed".to_string())?
        .map_err(|e| format!("buffer map_async failed: {e:?}"))?;

    let view = slice
        .get_mapped_range()
        .map_err(|e| format!("get_mapped_range failed: {e}"))?;
    let bytes = view.to_vec();
    drop(view);
    buf.unmap();
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f16_bits_to_f32(bits: u16) -> f32 {
        let sign = u32::from(bits >> 15) << 31;
        let exp = u32::from((bits >> 10) & 0x1F);
        let mant = u32::from(bits & 0x03FF);
        let f32_bits = if exp == 0 {
            if mant == 0 {
                sign
            } else {
                let mut m = mant;
                let mut e: i32 = -14;
                while (m & 0x0400) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                m &= 0x03FF;
                sign | (((e + 127) as u32) << 23) | (m << 13)
            }
        } else if exp == 31 {
            sign | 0x7F80_0000 | (mant << 13)
        } else {
            sign | ((exp + 112) << 23) | (mant << 13)
        };
        f32::from_bits(f32_bits)
    }

    #[test]
    fn f16_roundtrip_accuracy() {
        for &v in &[0.0_f32, -0.0, 1.0, -1.0, 0.125, -0.375, 12.5, -0.001_953_125] {
            let h = f32_to_f16_bits(v);
            let r = f16_bits_to_f32(h);
            assert!((v - r).abs() <= v.abs() * 1e-3 + 1e-5, "v={v} r={r}");
        }
        assert_eq!(f32_to_f16_bits(1.0), 0x3C00);
        assert_eq!(f32_to_f16_bits(-1.0), 0xBC00);
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
    }

    #[test]
    fn ortho6d_identity_has_zero_deg_error() {
        let mut pose = [0.0_f32; INSTINCT_OUT_DIM];
        for j in 0..INSTINCT_BODY_JOINTS {
            let s = j * 6;
            pose[s] = 1.0;
            pose[s + 4] = 1.0;
        }
        let (mean_deg, max_deg) = pose_joint_deg_error(&pose, &pose);
        assert!(mean_deg < 1e-6);
        assert!(max_deg < 1e-6);
    }

    #[test]
    fn workgroup_memory_under_16kib() {
        assert_eq!(WORKGROUP_MEMORY_BYTES, 4_352);
        assert!(WORKGROUP_MEMORY_BYTES <= 16_384);
    }

    #[test]
    fn parser_rejects_bad_magic_and_truncation() {
        assert!(InstinctGpuNetwork::from_fpinst03_bytes(b"NOPE", WeightFormat::Fp16Packed).is_err());
        assert!(
            InstinctGpuNetwork::from_fpinst03_bytes(FPINST03_MAGIC, WeightFormat::Int8RowScaled)
                .is_err()
        );
    }

    #[test]
    fn gpu_matches_reference_across_padded_and_partial_tiles() {
        let instance = wgpu::Instance::default();
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
            eprintln!("No GPU adapter available for Instinct parity");
            return;
        };
        eprintln!("Instinct parity on {:?}", adapter.get_info().backend);
        let (device, queue) = pollster::block_on(adapter.request_device(&Default::default()))
            .expect("Instinct parity device");
        let dims = [INSTINCT_IN_DIM, 65, 37, INSTINCT_OUT_DIM];
        let mut bytes = FPINST03_MAGIC.to_vec();
        for n in [FPINST03_VERSION, 0, dims.len() as u32]
            .into_iter()
            .chain(dims.map(|dim| dim as u32))
            .chain([0])
        {
            bytes.extend(n.to_le_bytes());
        }
        let mean = (0..INSTINCT_IN_DIM).map(|i| (i as f32 - 5.0) / 16.0);
        let scale = std::iter::repeat_n(0.75, INSTINCT_IN_DIM);
        bytes.extend(mean.chain(scale).flat_map(f32::to_le_bytes));
        for pair in dims.windows(2) {
            let (input, output) = (pair[0], pair[1]);
            for row in 0..output {
                for col in 0..input {
                    let value: f32 = if col == (row * 7 + 3) % input { 0.5 } else { 0.0 };
                    bytes.extend(value.to_le_bytes());
                }
            }
            for row in 0..output {
                bytes.extend(((row as f32 - 35.0) / 128.0).to_le_bytes());
            }
        }
        let inputs: Vec<_> = (0..65)
            .map(|agent| std::array::from_fn(|i| ((agent * 7 + i * 17) % 103) as f32 / 32.0))
            .collect();
        for format in [WeightFormat::Int8RowScaled, WeightFormat::Fp16Packed] {
            let net = InstinctGpuNetwork::from_fpinst03_bytes(&bytes, format).unwrap();
            let runner = InstinctCrowdGpuRunner::new(&device, &queue, &net, inputs.len()).unwrap();
            runner.upload_inputs(&queue, &inputs);
            for _ in 0..3 {
                let mut encoder = device.create_command_encoder(&Default::default());
                runner.dispatch(&mut encoder, inputs.len());
                queue.submit([encoder.finish()]);
                let output = runner.read_outputs(&device, &queue, inputs.len()).unwrap();
                for (input, actual) in inputs.iter().zip(output) {
                    let expected = net.eval_cpu_reference_f32(input);
                    assert!(actual.iter().all(|value| value.is_finite()));
                    let error = actual
                        .into_iter()
                        .zip(expected)
                        .map(|(actual, expected)| (actual - expected).abs())
                        .fold(0.0_f32, f32::max);
                    assert!(error < 1e-4, "{format:?} GPU/CPU error {error}");
                }
            }
        }
    }
}
