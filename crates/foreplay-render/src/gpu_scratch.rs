// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Shared zero-allocation GPU scratch pool, concise `wgpu` compute/bind-group builders,
//! and deduplicated math/encoding utilities for `foreplay-render` (`MPL-2.0`, zero `unsafe`).

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};

use bevy_math::Vec3;
use bytemuck::Pod;
use foreplay_core::frame_upload_arena::{
    DEFAULT_FRAME_CAPACITY_BYTES, FrameUploadArena, WGPU_COPY_BUFFER_ALIGNMENT,
};
pub use foreplay_core::frame_upload_arena::ArenaFrameStats;
use wgpu::util::DeviceExt;

use crate::wgpu_backend::RenderHardwareError;

// ============================================================================
// 1. Deduplicated Math, Packing, Hashing & Encoding Utilities
// ============================================================================

/// 64-bit FNV-1a offset basis.
pub const FNV1A_64_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
/// 64-bit FNV-1a prime.
pub const FNV1A_64_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Mix one `u64` value into an FNV-1a hash state.
#[inline]
pub fn fnv1a_mix_u64(hash: &mut u64, value: u64) {
    *hash ^= value;
    *hash = hash.wrapping_mul(FNV1A_64_PRIME);
}

/// Deterministic 64-bit FNV-1a hash over a byte slice.
#[inline]
#[must_use]
pub fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    let mut h = FNV1A_64_OFFSET;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV1A_64_PRIME);
    }
    h
}

/// Round `value` up to a multiple of `align` (power of two).
#[inline]
#[must_use]
pub const fn align_up_u32(value: u32, align: u32) -> u32 {
    let a = if align == 0 { 1 } else { align };
    value.div_ceil(a) * a
}

/// Round `value` up to a multiple of `align` (`u64`).
#[inline]
#[must_use]
pub const fn align_up_u64(value: u64, align: u64) -> u64 {
    let a = if align == 0 { 1 } else { align };
    value.div_ceil(a) * a
}

/// Van der Corput / Halton radical inverse in `[0, 1)` for low-discrepancy sampling.
#[inline]
#[must_use]
pub fn halton_sequence(mut index: u32, base: u32) -> f32 {
    let base = base.max(2);
    let mut f = 1.0_f32;
    let mut r = 0.0_f32;
    let b = base as f32;
    while index > 0 {
        f /= b;
        r += f * ((index % base) as f32);
        index /= base;
    }
    r
}

/// Octahedral direction encoding: maps a unit 3D direction vector onto `[0, 1]^2`.
#[inline]
#[must_use]
pub fn octahedral_encode(dir: Vec3) -> [f32; 2] {
    let n = dir.normalize_or_zero();
    let l1 = n.x.abs() + n.y.abs() + n.z.abs();
    if l1 <= 1e-7 {
        return [0.5, 0.5];
    }
    let mut ox = n.x / l1;
    let mut oy = n.y / l1;
    if n.z < 0.0 {
        let (old_x, old_y) = (ox, oy);
        ox = (1.0 - old_y.abs()) * if old_x >= 0.0 { 1.0 } else { -1.0 };
        oy = (1.0 - old_x.abs()) * if old_y >= 0.0 { 1.0 } else { -1.0 };
    }
    [ox * 0.5 + 0.5, oy * 0.5 + 0.5]
}

/// Octahedral direction decoding: maps `[0, 1]^2` back to a unit 3D direction vector.
#[inline]
#[must_use]
pub fn octahedral_decode(uv: [f32; 2]) -> Vec3 {
    let fx = uv[0] * 2.0 - 1.0;
    let fy = uv[1] * 2.0 - 1.0;
    let mut n = Vec3::new(fx, fy, 1.0 - fx.abs() - fy.abs());
    if n.z < 0.0 {
        let (old_x, old_y) = (n.x, n.y);
        n.x = (1.0 - old_y.abs()) * if old_x >= 0.0 { 1.0 } else { -1.0 };
        n.y = (1.0 - old_x.abs()) * if old_y >= 0.0 { 1.0 } else { -1.0 };
    }
    n.normalize_or_zero()
}

/// Convert IEEE 754 binary16 (`f16` bit pattern) to `f32`.
#[inline]
#[must_use]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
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

/// Convert `f32` to IEEE 754 binary16 (`f16` bit pattern).
#[inline]
#[must_use]
pub fn f32_to_f16_bits(val: f32) -> u16 {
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
        let m = (mant | 0x0080_0000) >> ((-unbiased - 14) + 13);
        return sign | (m as u16);
    }

    let h_exp = ((unbiased + 15) as u16) << 10;
    let h_mant = (mant >> 13) as u16;
    sign | h_exp | h_mant
}

/// Concise alias for [`f16_bits_to_f32`].
pub use f16_bits_to_f32 as f16_to_f32;
/// Concise alias for [`f32_to_f16_bits`].
pub use f32_to_f16_bits as f32_to_f16;

/// Exact sRGB transfer function (linear `[0, 1]` -> sRGB `[0, 1]`).
#[inline]
#[must_use]
pub fn linear_to_srgb_channel(c: f32) -> f32 {
    let x = c.clamp(0.0, 1.0);
    if x <= 0.003_130_8 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

/// Concise alias for [`linear_to_srgb_channel`].
pub use linear_to_srgb_channel as linear_to_srgb;

/// Linearize Vulkan/wgpu `[0, 1]` NDC depth to positive view-space distance.
#[inline]
#[must_use]
pub fn linearize_depth_ndc(z_ndc: f32, near: f32, far: f32) -> f32 {
    let denom = far - z_ndc * (far - near);
    if denom.abs() > 1e-6 {
        (near * far) / denom
    } else {
        far
    }
}

/// Hermite smoothstep in `[0, 1]` matching GLSL/WGSL semantics (supports `edge0 > edge1`).
#[inline]
#[must_use]
pub fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let span = edge1 - edge0;
    if span.abs() < 1e-6 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / span).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Deterministic PCG-style `u32 -> [0, 1)` unit hash matching WGSL particle/lightmap shaders.
#[inline]
#[must_use]
pub fn hash_pcg_u32_unit(mut seed: u32) -> f32 {
    seed = seed.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    seed = ((seed >> ((seed >> 28).wrapping_add(4))) ^ seed).wrapping_mul(277_803_737);
    seed ^= seed >> 22;
    ((seed >> 8) as f32) / 16_777_216.0
}

/// Ramamoorthi & Hanrahan L2 SH9 irradiance convolution constants normalized by `1/PI`.
pub const SH9_IRRADIANCE_CONV: [f32; 9] = [
    1.0,
    2.0 / 3.0,
    2.0 / 3.0,
    2.0 / 3.0,
    0.25,
    0.25,
    0.25,
    0.25,
    0.25,
];

/// Evaluate real orthonormal L2 spherical harmonics basis `[Y_0..Y_8]` for direction `dir`.
#[inline]
#[must_use]
pub fn sh9_basis(dir: Vec3) -> [f32; 9] {
    let d = dir.normalize_or_zero();
    let (x, y, z) = (d.x, d.y, d.z);
    [
        0.282_094_8,
        0.488_602_52 * y,
        0.488_602_52 * z,
        0.488_602_52 * x,
        1.092_548_5 * x * y,
        1.092_548_5 * y * z,
        0.315_391_57 * (3.0 * z * z - 1.0),
        1.092_548_5 * x * z,
        0.546_274_24 * (x * x - y * y),
    ]
}

/// Pack linear `RGBA32F` pixels into little-endian `Rgba16Float` bytes into a reusable `Vec<u8>`.
pub fn pack_rgba32f_to_rgba16f_bytes_into(src: &[[f32; 4]], dst: &mut Vec<u8>) {
    dst.clear();
    let needed = src.len() * 8;
    if dst.capacity() < needed {
        dst.reserve(needed - dst.capacity());
    }
    for px in src {
        for &ch in px {
            dst.extend_from_slice(&f32_to_f16_bits(ch).to_le_bytes());
        }
    }
}

// ============================================================================
// 2. Concise `wgpu` Bind Group Layout, Buffer, Texture & Pipeline Builders
// ============================================================================

/// Compact descriptor for compute-stage buffer bindings at sequential indices `0..N`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComputeBinding {
    Uniform,
    UniformDynamic(u64),
    StorageRo,
    StorageRw,
}

/// Create a `COMPUTE`-visible uniform buffer `BindGroupLayoutEntry`.
#[inline]
#[must_use]
pub const fn bgl_uniform(binding: u32) -> wgpu::BindGroupLayoutEntry {
    bgl_buffer(
        binding,
        wgpu::ShaderStages::COMPUTE,
        wgpu::BufferBindingType::Uniform,
    )
}

/// Create a `COMPUTE`-visible storage buffer `BindGroupLayoutEntry`.
#[inline]
#[must_use]
pub const fn bgl_storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    bgl_buffer(
        binding,
        wgpu::ShaderStages::COMPUTE,
        wgpu::BufferBindingType::Storage { read_only },
    )
}

/// Create a general buffer `BindGroupLayoutEntry`.
#[inline]
#[must_use]
pub const fn bgl_buffer(
    binding: u32,
    visibility: wgpu::ShaderStages,
    ty: wgpu::BufferBindingType,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// Create a dynamic-offset uniform buffer `BindGroupLayoutEntry`.
#[inline]
#[must_use]
pub fn bgl_uniform_dynamic(
    binding: u32,
    visibility: wgpu::ShaderStages,
    min_binding_size: u64,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: true,
            min_binding_size: wgpu::BufferSize::new(min_binding_size),
        },
        count: None,
    }
}

/// Create a texture `BindGroupLayoutEntry`.
#[inline]
#[must_use]
pub const fn bgl_texture(
    binding: u32,
    visibility: wgpu::ShaderStages,
    sample_type: wgpu::TextureSampleType,
    view_dimension: wgpu::TextureViewDimension,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension,
            multisampled: false,
        },
        count: None,
    }
}

/// Create a sampler `BindGroupLayoutEntry`.
#[inline]
#[must_use]
pub const fn bgl_sampler(
    binding: u32,
    visibility: wgpu::ShaderStages,
    ty: wgpu::SamplerBindingType,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Sampler(ty),
        count: None,
    }
}

/// Build a `COMPUTE` `BindGroupLayout` from sequential [`ComputeBinding`] slots `0..N`.
#[must_use]
pub fn create_compute_bgl(
    device: &wgpu::Device,
    label: &str,
    bindings: &[ComputeBinding],
) -> wgpu::BindGroupLayout {
    let entries: Vec<wgpu::BindGroupLayoutEntry> = bindings
        .iter()
        .enumerate()
        .map(|(i, &kind)| {
            let b = i as u32;
            match kind {
                ComputeBinding::Uniform => bgl_uniform(b),
                ComputeBinding::UniformDynamic(min_sz) => {
                    bgl_uniform_dynamic(b, wgpu::ShaderStages::COMPUTE, min_sz)
                }
                ComputeBinding::StorageRo => bgl_storage(b, true),
                ComputeBinding::StorageRw => bgl_storage(b, false),
            }
        })
        .collect();
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &entries,
    })
}

/// Compile one WGSL module and create one `ComputePipeline` per entry point sharing `bgl`.
#[must_use]
pub fn create_compute_pipelines(
    device: &wgpu::Device,
    label: &str,
    wgsl: &str,
    bgl: &wgpu::BindGroupLayout,
    entry_points: &[&str],
    cache: Option<&wgpu::PipelineCache>,
) -> Vec<wgpu::ComputePipeline> {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });
    entry_points
        .iter()
        .map(|&entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pl),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache,
            })
        })
        .collect()
}

/// Build a `BindGroup` binding `buffers[0..N]` at sequential bindings `0..N`.
#[must_use]
pub fn create_buffer_bind_group(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    buffers: &[&wgpu::Buffer],
) -> wgpu::BindGroup {
    let entries: Vec<wgpu::BindGroupEntry<'_>> = buffers
        .iter()
        .enumerate()
        .map(|(i, buf)| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: buf.as_entire_binding(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &entries,
    })
}

/// Create a `UNIFORM` buffer initialized from a single `Pod` value.
#[must_use]
pub fn create_uniform_buffer<T: Pod>(device: &wgpu::Device, label: &str, val: &T) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::bytes_of(val),
        usage: wgpu::BufferUsages::UNIFORM,
    })
}

/// Create a `STORAGE` buffer initialized from a `Pod` slice (with optional extra usages).
#[must_use]
pub fn create_storage_init_buffer<T: Pod>(
    device: &wgpu::Device,
    label: &str,
    data: &[T],
    extra_usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(data),
        usage: wgpu::BufferUsages::STORAGE | extra_usage,
    })
}

/// Create an uninitialized `STORAGE` buffer (at least 16 bytes).
#[must_use]
pub fn create_storage_buffer(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    copy_src: bool,
) -> wgpu::Buffer {
    let mut usage = wgpu::BufferUsages::STORAGE;
    if copy_src {
        usage |= wgpu::BufferUsages::COPY_SRC;
    }
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage,
        mapped_at_creation: false,
    })
}

/// Create a `MAP_READ | COPY_DST` staging readback buffer (at least 16 bytes).
#[must_use]
pub fn create_readback_buffer(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Create a 2D (or 2D-array / cubemap-array) `wgpu::Texture`.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn create_texture_2d(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    layers: u32,
    mip_levels: u32,
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: layers.max(1),
        },
        mip_level_count: mip_levels.max(1),
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    })
}

/// Upload raw tightly/strided bytes to one `(mip, layer)` slice of a 2D/array `wgpu::Texture`.
#[allow(clippy::too_many_arguments)]
pub fn write_texture_2d(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    mip_level: u32,
    layer: u32,
    width: u32,
    height: u32,
    bytes_per_row: u32,
    data: &[u8],
) {
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level,
            origin: wgpu::Origin3d {
                x: 0,
                y: 0,
                z: layer,
            },
            aspect: wgpu::TextureAspect::All,
        },
        data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(bytes_per_row),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
}

// ============================================================================
// 3. Synchronized & Batched Zero-Allocation GPU Readback Helpers
// ============================================================================

/// Process-wide observability probe: number of blocking readback map batches
/// ([`map_and_wait_read_buffers`] calls with at least one buffer) issued since process start.
///
/// This is a diagnostic counter only (it inspects no GPU state). A readback-free frame path
/// should show a delta of zero across its frame calls. Because it is process-wide it is meant
/// for single-threaded proof binaries, not as a per-renderer metric.
static BLOCKING_READBACK_MAP_BATCHES: AtomicU64 = AtomicU64::new(0);

/// Process-wide observability probe: number of individual buffers mapped by
/// [`map_and_wait_read_buffers`] since process start.
static BLOCKING_READBACK_MAPPED_BUFFERS: AtomicU64 = AtomicU64::new(0);

/// Process-wide count of [`map_and_wait_read_buffers`] calls (non-empty batches).
#[must_use]
pub fn blocking_readback_map_batches() -> u64 {
    BLOCKING_READBACK_MAP_BATCHES.load(Ordering::Relaxed)
}

/// Process-wide count of buffers mapped by [`map_and_wait_read_buffers`].
#[must_use]
pub fn blocking_readback_mapped_buffers() -> u64 {
    BLOCKING_READBACK_MAPPED_BUFFERS.load(Ordering::Relaxed)
}

/// Issue `map_async(Read)` on all `buffers` and wait with a **single** `device.poll(Wait)`.
///
/// On `wasm32`, blocking `device.poll(Wait)` is unsupported on the browser main thread; returns
/// a typed [`RenderHardwareError::Execution`] instead of hanging or panicking. Use
/// [`AsyncReadbackHandle`] or [`map_read_buffer_callback`] for non-blocking/async readback.
///
/// In wgpu 30, buffers whose `map_async` returned `Err(_)` are already `Idle`; on partial batch
/// failure this function unmaps only buffers that actually mapped `Ok(())`.
pub fn map_and_wait_read_buffers(
    device: &wgpu::Device,
    buffers: &[&wgpu::Buffer],
) -> Result<(), RenderHardwareError> {
    if buffers.is_empty() {
        return Ok(());
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (device, buffers);
        return Err(RenderHardwareError::Execution(
            "blocking GPU readback via device.poll(Wait) is unsupported on wasm32; use AsyncReadbackHandle or map_read_buffer_callback".into(),
        ));
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        BLOCKING_READBACK_MAP_BATCHES.fetch_add(1, Ordering::Relaxed);
        BLOCKING_READBACK_MAPPED_BUFFERS.fetch_add(buffers.len() as u64, Ordering::Relaxed);
        let mut receivers = Vec::with_capacity(buffers.len());
        for &buf in buffers {
            let (tx, rx) = std::sync::mpsc::channel();
            buf.slice(..).map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            receivers.push(rx);
        }
        if let Err(poll_err) = device.poll(wgpu::PollType::wait_indefinitely()) {
            // Drain any callbacks that already completed so we unmap ONLY actually-mapped buffers
            // (avoiding wgpu 30 validation errors on Idle/failed buffers).
            for (buf, rx) in buffers.iter().zip(receivers.into_iter()) {
                if matches!(rx.try_recv(), Ok(Ok(()))) {
                    buf.unmap();
                }
            }
            return Err(RenderHardwareError::from(poll_err));
        }
        let mut first_err: Option<RenderHardwareError> = None;
        let mut mapped_ok = Vec::with_capacity(buffers.len());
        for rx in receivers {
            match rx.recv() {
                Ok(Ok(())) => mapped_ok.push(true),
                Ok(Err(e)) => {
                    mapped_ok.push(false);
                    if first_err.is_none() {
                        first_err = Some(RenderHardwareError::BufferMap(e));
                    }
                }
                Err(_) => {
                    mapped_ok.push(false);
                    if first_err.is_none() {
                        first_err = Some(RenderHardwareError::Execution(
                            "GPU readback channel closed".into(),
                        ));
                    }
                }
            }
        }
        if let Some(err) = first_err {
            for (&buf, ok) in buffers.iter().zip(mapped_ok) {
                if ok {
                    buf.unmap();
                }
            }
            return Err(err);
        }
        Ok(())
    }
}

/// Non-blocking, async-ready callback readback seam (safe on both native and `wasm32`).
///
/// Issues `map_async(Read)` immediately without blocking. When the GPU finishes and the device
/// is polled (or the browser microtask fires on `wasm32`), copies `byte_len` bytes, unmaps the
/// buffer ONLY on `Ok(())` (wgpu-30 Idle-safe), and invokes `on_complete`.
pub fn map_read_buffer_callback<F>(buffer: wgpu::Buffer, byte_len: usize, on_complete: F)
where
    F: FnOnce(Result<Vec<u8>, RenderHardwareError>) + Send + 'static,
{
    let buf_for_cb = buffer.clone();
    buffer.slice(..).map_async(wgpu::MapMode::Read, move |res| {
        let outcome = match res {
            Ok(()) => {
                let mut out = Vec::with_capacity(byte_len);
                match copy_mapped_bytes_into(&buf_for_cb, byte_len, &mut out) {
                    Ok(()) => Ok(out),
                    Err(err) => {
                        buf_for_cb.unmap();
                        Err(err)
                    }
                }
            }
            Err(e) => Err(RenderHardwareError::BufferMap(e)),
        };
        on_complete(outcome);
    });
}

const READBACK_PENDING: u8 = 0;
const READBACK_READY_OK: u8 = 1;
const READBACK_READY_ERR: u8 = 2;
const READBACK_ABANDONED: u8 = 3;

/// Callback-side transition: returns `true` iff the callback must unmap the buffer.
#[inline]
fn on_readback_callback_complete(state: &std::sync::atomic::AtomicU8, mapped_ok: bool) -> bool {
    let next = if mapped_ok {
        READBACK_READY_OK
    } else {
        READBACK_READY_ERR
    };
    let prev = state.compare_exchange(
        READBACK_PENDING,
        next,
        std::sync::atomic::Ordering::AcqRel,
        std::sync::atomic::Ordering::Acquire,
    );
    mapped_ok && prev == Err(READBACK_ABANDONED)
}

/// Drop-side transition for an unconsumed handle: returns `true` iff `Drop` must unmap.
#[inline]
fn on_readback_handle_drop(state: &std::sync::atomic::AtomicU8) -> bool {
    state.swap(READBACK_ABANDONED, std::sync::atomic::Ordering::AcqRel) == READBACK_READY_OK
}

/// Non-blocking poll handle for an in-flight GPU readback (`map_async(Read)`), safe on both
/// native and `wasm32` WebGPU without ever blocking on `device.poll(Wait)`.
#[derive(Debug)]
pub struct AsyncReadbackHandle {
    buffer: wgpu::Buffer,
    byte_len: usize,
    rx: std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    state: std::sync::Arc<std::sync::atomic::AtomicU8>,
    completed: bool,
}

impl Drop for AsyncReadbackHandle {
    fn drop(&mut self) {
        if !self.completed && on_readback_handle_drop(&self.state) {
            self.buffer.unmap();
        }
    }
}

impl AsyncReadbackHandle {
    /// Issue `map_async(Read)` on `buffer` immediately and return a non-blocking handle.
    #[must_use]
    pub fn start(buffer: wgpu::Buffer, byte_len: usize) -> Self {
        let (tx, rx) = std::sync::mpsc::channel();
        let state = std::sync::Arc::new(std::sync::atomic::AtomicU8::new(READBACK_PENDING));
        let state_for_cb = std::sync::Arc::clone(&state);
        let buf_for_cb = buffer.clone();
        buffer.slice(..).map_async(wgpu::MapMode::Read, move |res| {
            let mapped_ok = res.is_ok();
            let _ = tx.send(res);
            if on_readback_callback_complete(&state_for_cb, mapped_ok) {
                buf_for_cb.unmap();
            }
        });
        Self {
            buffer,
            byte_len,
            rx,
            state,
            completed: false,
        }
    }

    /// Returns `true` once the readback has already been consumed or failed.
    #[must_use]
    pub const fn is_completed(&self) -> bool {
        self.completed
    }

    /// Non-blocking poll (`wgpu::PollType::Poll`): returns `Ok(None)` while still in flight,
    /// `Ok(Some(bytes))` once ready (unmapping cleanly), or a typed [`RenderHardwareError`].
    pub fn try_take_bytes(
        &mut self,
        device: &wgpu::Device,
    ) -> Result<Option<Vec<u8>>, RenderHardwareError> {
        if self.completed {
            return Err(RenderHardwareError::Execution(
                "AsyncReadbackHandle already completed".into(),
            ));
        }
        device.poll(wgpu::PollType::Poll)?;
        match self.rx.try_recv() {
            Err(std::sync::mpsc::TryRecvError::Empty) => Ok(None),
            Ok(Ok(())) => {
                self.completed = true;
                let mut out = Vec::with_capacity(self.byte_len);
                match copy_mapped_bytes_into(&self.buffer, self.byte_len, &mut out) {
                    Ok(()) => Ok(Some(out)),
                    Err(err) => {
                        self.buffer.unmap();
                        Err(err)
                    }
                }
            }
            Ok(Err(e)) => {
                // wgpu 30: failed map_async leaves buffer Idle; do NOT call unmap().
                self.completed = true;
                Err(RenderHardwareError::BufferMap(e))
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.completed = true;
                Err(RenderHardwareError::Execution(
                    "GPU readback channel closed".into(),
                ))
            }
        }
    }

    /// Typed `Pod` variant of [`Self::try_take_bytes`].
    pub fn try_take_pod<T: Pod>(
        &mut self,
        device: &wgpu::Device,
    ) -> Result<Option<Vec<T>>, RenderHardwareError> {
        let Some(bytes) = self.try_take_bytes(device)? else {
            return Ok(None);
        };
        let elem_size = std::mem::size_of::<T>();
        if elem_size == 0 {
            return Ok(Some(Vec::new()));
        }
        if bytes.len() % elem_size != 0 {
            return Err(RenderHardwareError::Execution(format!(
                "GPU readback byte length {} is not a multiple of element size {}",
                bytes.len(),
                elem_size
            )));
        }
        let mut out = vec![T::zeroed(); bytes.len() / elem_size];
        bytemuck::cast_slice_mut::<T, u8>(&mut out).copy_from_slice(&bytes);
        Ok(Some(out))
    }
}

/// Copy `byte_len` bytes from an **already-mapped** staging buffer into `dst` (reusing capacity) and unmap.
pub fn copy_mapped_bytes_into(
    buffer: &wgpu::Buffer,
    byte_len: usize,
    dst: &mut Vec<u8>,
) -> Result<(), RenderHardwareError> {
    let slice = buffer.slice(..);
    let mapped = slice
        .get_mapped_range()
        .map_err(|e| RenderHardwareError::Execution(format!("GPU buffer map failed: {e}")))?;
    let n = byte_len.min(mapped.len());
    dst.clear();
    dst.extend_from_slice(&mapped[..n]);
    drop(mapped);
    buffer.unmap();
    Ok(())
}

/// Copy `count` `Pod` elements from an **already-mapped** staging buffer into `dst` (zero alloc on steady-state reuse) and unmap.
pub fn copy_mapped_pod_into<T: Pod>(
    buffer: &wgpu::Buffer,
    count: usize,
    dst: &mut Vec<T>,
) -> Result<(), RenderHardwareError> {
    let elem_size = std::mem::size_of::<T>();
    let byte_len = count.saturating_mul(elem_size);
    let slice = buffer.slice(..);
    let mapped = slice
        .get_mapped_range()
        .map_err(|e| RenderHardwareError::Execution(format!("GPU buffer map failed: {e}")))?;
    let elem_count = if elem_size == 0 {
        0
    } else {
        byte_len.min(mapped.len()) / elem_size
    };
    let n = elem_count * elem_size;
    dst.clear();
    dst.resize(elem_count, T::zeroed());
    if n > 0 {
        bytemuck::cast_slice_mut::<T, u8>(dst).copy_from_slice(&mapped[..n]);
    }
    drop(mapped);
    buffer.unmap();
    Ok(())
}

/// Map `buffer`, copy `byte_len` bytes into a new `Vec<u8>`, and unmap.
pub fn read_mapped_bytes(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    byte_len: usize,
) -> Result<Vec<u8>, RenderHardwareError> {
    map_and_wait_read_buffers(device, &[buffer])?;
    let mut out = Vec::with_capacity(byte_len);
    copy_mapped_bytes_into(buffer, byte_len, &mut out)?;
    Ok(out)
}

/// Map `buffer`, copy `byte_len` bytes into reusable `dst`, and unmap.
pub fn read_mapped_bytes_into(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    byte_len: usize,
    dst: &mut Vec<u8>,
) -> Result<(), RenderHardwareError> {
    map_and_wait_read_buffers(device, &[buffer])?;
    copy_mapped_bytes_into(buffer, byte_len, dst)
}

/// Map `buffer`, copy `count` `Pod` elements into a new `Vec<T>`, and unmap.
pub fn read_mapped_pod<T: Pod>(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    count: usize,
) -> Result<Vec<T>, RenderHardwareError> {
    map_and_wait_read_buffers(device, &[buffer])?;
    let mut out = Vec::with_capacity(count);
    copy_mapped_pod_into(buffer, count, &mut out)?;
    Ok(out)
}

/// Map `buffer`, copy `count` `Pod` elements into reusable `dst`, and unmap.
pub fn read_mapped_pod_into<T: Pod>(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    count: usize,
    dst: &mut Vec<T>,
) -> Result<(), RenderHardwareError> {
    map_and_wait_read_buffers(device, &[buffer])?;
    copy_mapped_pod_into(buffer, count, dst)
}

// ============================================================================
// 4. ComputeEncoderHelper
// ============================================================================

/// Encode a single compute pass with 1+ bind groups directly onto an existing `CommandEncoder`.
pub fn encode_compute_pass(
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    pipeline: &wgpu::ComputePipeline,
    bind_groups: &[&wgpu::BindGroup],
    workgroups: [u32; 3],
) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some(label),
        timestamp_writes: None,
    });
    pass.set_pipeline(pipeline);
    for (idx, bg) in bind_groups.iter().enumerate() {
        pass.set_bind_group(idx as u32, *bg, &[]);
    }
    pass.dispatch_workgroups(workgroups[0], workgroups[1], workgroups[2]);
}

/// Ergonomic wrapper around `wgpu::CommandEncoder` eliminating compute-pass and copy boilerplate.
#[derive(Debug)]
pub struct ComputeEncoderHelper {
    encoder: wgpu::CommandEncoder,
}

impl ComputeEncoderHelper {
    /// Create a new command encoder labeled `label`.
    #[must_use]
    pub fn new(device: &wgpu::Device, label: &str) -> Self {
        Self {
            encoder: device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) }),
        }
    }

    /// Record a compute dispatch with a single bind group at index 0.
    pub fn dispatch(
        &mut self,
        label: &str,
        pipeline: &wgpu::ComputePipeline,
        bind_group: &wgpu::BindGroup,
        workgroups: [u32; 3],
    ) {
        encode_compute_pass(
            &mut self.encoder,
            label,
            pipeline,
            &[bind_group],
            workgroups,
        );
    }

    /// Record a compute dispatch with multiple sequential bind groups `0..N`.
    pub fn dispatch_groups(
        &mut self,
        label: &str,
        pipeline: &wgpu::ComputePipeline,
        bind_groups: &[&wgpu::BindGroup],
        workgroups: [u32; 3],
    ) {
        encode_compute_pass(&mut self.encoder, label, pipeline, bind_groups, workgroups);
    }

    /// Record a compute dispatch with a single bind group at index 0 and dynamic offsets.
    pub fn dispatch_dynamic(
        &mut self,
        label: &str,
        pipeline: &wgpu::ComputePipeline,
        bind_group: &wgpu::BindGroup,
        dynamic_offsets: &[u32],
        workgroups: [u32; 3],
    ) {
        let mut pass = self
            .encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: None,
            });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, dynamic_offsets);
        pass.dispatch_workgroups(workgroups[0], workgroups[1], workgroups[2]);
    }

    /// Copy `bytes` from `src` to `dst` at offset 0 (no-op if `bytes == 0`).
    pub fn copy_buf(&mut self, src: &wgpu::Buffer, dst: &wgpu::Buffer, bytes: u64) {
        if bytes > 0 {
            self.encoder.copy_buffer_to_buffer(src, 0, dst, 0, bytes);
        }
    }

    /// Access the underlying `wgpu::CommandEncoder` directly (e.g. for render passes or texture copies).
    #[inline]
    pub fn encoder_mut(&mut self) -> &mut wgpu::CommandEncoder {
        &mut self.encoder
    }

    /// Finish encoding and submit to `queue`.
    pub fn submit(self, queue: &wgpu::Queue) {
        queue.submit(Some(self.encoder.finish()));
    }
}

// ============================================================================
// 5. Grow-Only `GpuBufferPool`, `CachedTexture2D` & Generation-Keyed BindGroups
// ============================================================================

/// Cumulative GPU resource creation & reuse counters for verifying steady-state zero allocation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuAllocMetrics {
    pub buffers_created: u64,
    pub textures_created: u64,
    pub bind_groups_created: u64,
    pub buffer_bytes_allocated: u64,
    pub buffer_reuses: u64,
    pub texture_reuses: u64,
    pub bind_group_reuses: u64,
}

impl GpuAllocMetrics {
    /// Compute per-frame or per-interval delta relative to an earlier snapshot `before`.
    #[inline]
    #[must_use]
    pub const fn delta_since(self, before: Self) -> Self {
        Self {
            buffers_created: self.buffers_created.saturating_sub(before.buffers_created),
            textures_created: self
                .textures_created
                .saturating_sub(before.textures_created),
            bind_groups_created: self
                .bind_groups_created
                .saturating_sub(before.bind_groups_created),
            buffer_bytes_allocated: self
                .buffer_bytes_allocated
                .saturating_sub(before.buffer_bytes_allocated),
            buffer_reuses: self.buffer_reuses.saturating_sub(before.buffer_reuses),
            texture_reuses: self.texture_reuses.saturating_sub(before.texture_reuses),
            bind_group_reuses: self
                .bind_group_reuses
                .saturating_sub(before.bind_group_reuses),
        }
    }

    /// Sum two metric records (e.g. combining main renderer + subpass pools).
    #[inline]
    #[must_use]
    pub const fn add(self, other: Self) -> Self {
        Self {
            buffers_created: self.buffers_created + other.buffers_created,
            textures_created: self.textures_created + other.textures_created,
            bind_groups_created: self.bind_groups_created + other.bind_groups_created,
            buffer_bytes_allocated: self.buffer_bytes_allocated + other.buffer_bytes_allocated,
            buffer_reuses: self.buffer_reuses + other.buffer_reuses,
            texture_reuses: self.texture_reuses + other.texture_reuses,
            bind_group_reuses: self.bind_group_reuses + other.bind_group_reuses,
        }
    }
}

/// Persistent grow-only `wgpu::Buffer` slot tracking capacity, usage flags, reallocation generation,
/// and an optional CPU upload hash for opt-in dirty skipping via [`Self::write_bytes_if_changed`].
#[derive(Debug)]
pub struct GpuBufferSlot {
    buffer: Option<wgpu::Buffer>,
    capacity: u64,
    usage: wgpu::BufferUsages,
    generation: u64,
    last_write_hash: Option<u64>,
    last_write_len: usize,
}

impl Default for GpuBufferSlot {
    fn default() -> Self {
        Self {
            buffer: None,
            capacity: 0,
            usage: wgpu::BufferUsages::empty(),
            generation: 0,
            last_write_hash: None,
            last_write_len: 0,
        }
    }
}

impl GpuBufferSlot {
    /// Ensure the slot holds a buffer of at least `min_bytes` supporting `usage`, growing only on demand.
    pub fn ensure(
        &mut self,
        device: &wgpu::Device,
        label: &str,
        min_bytes: u64,
        usage: wgpu::BufferUsages,
        metrics: &mut GpuAllocMetrics,
    ) -> &wgpu::Buffer {
        let req = align_up_u64(min_bytes.max(16), 16);
        let fits = self.buffer.is_some() && self.capacity >= req && self.usage.contains(usage);
        if fits {
            metrics.buffer_reuses += 1;
            return self.buffer.as_ref().expect("checked");
        }
        let merged_usage = if self.buffer.is_some() {
            self.usage | usage
        } else {
            usage
        };
        let new_cap = if self.capacity == 0 {
            req
        } else {
            req.max(self.capacity.saturating_mul(2))
        };
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: new_cap,
            usage: merged_usage,
            mapped_at_creation: false,
        });
        self.buffer = Some(buf);
        self.capacity = new_cap;
        self.usage = merged_usage;
        self.generation += 1;
        self.last_write_hash = None;
        self.last_write_len = 0;
        metrics.buffers_created += 1;
        metrics.buffer_bytes_allocated += new_cap;
        self.buffer.as_ref().expect("just created")
    }

    /// Clear the cached upload hash so the next [`Self::write_bytes_if_changed`] uploads unconditionally.
    ///
    /// Call this after any GPU-side mutation (`clear_buffer`, `copy_buffer_to_buffer`, compute store).
    #[inline]
    pub fn invalidate_write_cache(&mut self) {
        self.last_write_hash = None;
        self.last_write_len = 0;
    }

    /// Ensure capacity + `COPY_DST`, then upload `bytes` via `queue.write_buffer` with zero reallocation in steady state.
    ///
    /// Unconditional (safe for buffers also mutated on the GPU). Resets the dirty-skip cache so a
    /// subsequent [`Self::write_bytes_if_changed`] never assumes stale CPU state.
    pub fn write_bytes(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        bytes: &[u8],
        usage: wgpu::BufferUsages,
        metrics: &mut GpuAllocMetrics,
    ) -> &wgpu::Buffer {
        self.invalidate_write_cache();
        let buf = self.ensure(
            device,
            label,
            bytes.len() as u64,
            usage | wgpu::BufferUsages::COPY_DST,
            metrics,
        );
        if !bytes.is_empty() {
            queue.write_buffer(buf, 0, bytes);
        }
        buf
    }

    /// Ensure capacity + `COPY_DST`, then upload `bytes` ONLY if the buffer was reallocated or
    /// `(bytes.len(), fnv1a_bytes(bytes))` differs from the last [`Self::write_bytes_if_changed`] call.
    ///
    /// Returns `true` when `queue.write_buffer` was issued and `false` when skipped.
    ///
    /// **Soundness:** Do not use on buffers mutated by GPU compute/copy/clear operations unless
    /// [`Self::invalidate_write_cache`] is called after each GPU mutation.
    /// Trade-off: relies on a 64-bit FNV-1a hash plus length check (not a cryptographic digest or byte-by-byte compare).
    pub fn write_bytes_if_changed(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        bytes: &[u8],
        usage: wgpu::BufferUsages,
        metrics: &mut GpuAllocMetrics,
    ) -> bool {
        let _ = self.ensure(
            device,
            label,
            bytes.len() as u64,
            usage | wgpu::BufferUsages::COPY_DST,
            metrics,
        );
        let hash = fnv1a_bytes(bytes);
        if self.last_write_hash == Some(hash) && self.last_write_len == bytes.len() {
            return false;
        }
        self.last_write_hash = Some(hash);
        self.last_write_len = bytes.len();
        if bytes.is_empty() {
            return false;
        }
        let buf = self.buffer.as_ref().expect("ensured");
        queue.write_buffer(buf, 0, bytes);
        true
    }

    /// Upload a single `Pod` value into this reusable buffer slot.
    pub fn write_pod<T: Pod>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        val: &T,
        usage: wgpu::BufferUsages,
        metrics: &mut GpuAllocMetrics,
    ) -> &wgpu::Buffer {
        self.write_bytes(
            device,
            queue,
            label,
            bytemuck::bytes_of(val),
            usage,
            metrics,
        )
    }

    /// Upload a `Pod` slice into this reusable buffer slot.
    pub fn write_slice<T: Pod>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        slice: &[T],
        usage: wgpu::BufferUsages,
        metrics: &mut GpuAllocMetrics,
    ) -> &wgpu::Buffer {
        self.write_bytes(
            device,
            queue,
            label,
            bytemuck::cast_slice(slice),
            usage,
            metrics,
        )
    }

    /// Current buffer reference, if allocated.
    #[inline]
    #[must_use]
    pub fn buffer(&self) -> Option<&wgpu::Buffer> {
        self.buffer.as_ref()
    }

    /// Current byte capacity.
    #[inline]
    #[must_use]
    pub const fn capacity(&self) -> u64 {
        self.capacity
    }

    /// Monotonic generation incremented only when the underlying `wgpu::Buffer` is recreated.
    #[inline]
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }
}

/// Descriptor key controlling resize-on-demand reuse for [`CachedTexture2D`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Texture2DKey {
    pub width: u32,
    pub height: u32,
    pub layers: u32,
    pub mip_levels: u32,
    pub format: wgpu::TextureFormat,
    pub usage: wgpu::TextureUsages,
    pub view_dim: wgpu::TextureViewDimension,
    pub per_layer_views: bool,
}

/// Resize-on-demand `wgpu::Texture` + cached primary/per-layer `TextureView`s.
#[derive(Debug)]
pub struct CachedTexture2D {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub layer_views: Vec<wgpu::TextureView>,
    pub key: Texture2DKey,
    pub generation: u64,
}

#[derive(Debug)]
struct CachedBindGroup {
    bind_group: wgpu::BindGroup,
    gen_hash: u64,
}

/// Read-only view of pooled buffers and textures passed into bind-group builders without borrow conflicts.
#[derive(Debug)]
pub struct GpuPoolViews<'a> {
    buffers: &'a BTreeMap<&'static str, GpuBufferSlot>,
    textures: &'a BTreeMap<&'static str, CachedTexture2D>,
}

impl<'a> GpuPoolViews<'a> {
    /// Borrow a pooled buffer by name.
    #[inline]
    #[must_use]
    pub fn buf(&self, key: &str) -> &'a wgpu::Buffer {
        self.buffers
            .get(key)
            .and_then(GpuBufferSlot::buffer)
            .unwrap_or_else(|| panic!("GpuBufferPool missing buffer '{key}'"))
    }

    /// Borrow a pooled texture's primary `TextureView` by name.
    #[inline]
    #[must_use]
    pub fn tex_view(&self, key: &str) -> &'a wgpu::TextureView {
        &self
            .textures
            .get(key)
            .unwrap_or_else(|| panic!("GpuBufferPool missing texture '{key}'"))
            .view
    }

    /// Borrow a pooled `CachedTexture2D` by name.
    #[inline]
    #[must_use]
    pub fn tex(&self, key: &str) -> &'a CachedTexture2D {
        self.textures
            .get(key)
            .unwrap_or_else(|| panic!("GpuBufferPool missing texture '{key}'"))
    }
}

/// Persistent named pool of resize-on-demand `wgpu::Buffer`s, `wgpu::Texture`s, and
/// generation-keyed `wgpu::BindGroup`s guaranteeing zero GPU allocations in steady state.
#[derive(Debug, Default)]
pub struct GpuBufferPool {
    buffers: BTreeMap<&'static str, GpuBufferSlot>,
    textures: BTreeMap<&'static str, CachedTexture2D>,
    bind_groups: BTreeMap<&'static str, CachedBindGroup>,
    metrics: GpuAllocMetrics,
}

impl GpuBufferPool {
    /// Create an empty GPU scratch pool.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Current cumulative allocation and reuse counters.
    #[inline]
    #[must_use]
    pub const fn metrics(&self) -> GpuAllocMetrics {
        self.metrics
    }

    /// Ensure named buffer `key` has capacity `>= min_bytes` and supports `usage`.
    pub fn ensure_buffer(
        &mut self,
        device: &wgpu::Device,
        key: &'static str,
        min_bytes: u64,
        usage: wgpu::BufferUsages,
    ) -> &wgpu::Buffer {
        self.buffers.entry(key).or_default().ensure(
            device,
            key,
            min_bytes,
            usage,
            &mut self.metrics,
        )
    }

    /// Ensure named `STORAGE` buffer (optionally `COPY_SRC` / `COPY_DST`).
    pub fn ensure_storage(
        &mut self,
        device: &wgpu::Device,
        key: &'static str,
        min_bytes: u64,
        extra_usage: wgpu::BufferUsages,
    ) -> &wgpu::Buffer {
        self.ensure_buffer(
            device,
            key,
            min_bytes,
            wgpu::BufferUsages::STORAGE | extra_usage,
        )
    }

    /// Ensure named `MAP_READ | COPY_DST` staging readback buffer.
    pub fn ensure_readback(
        &mut self,
        device: &wgpu::Device,
        key: &'static str,
        min_bytes: u64,
    ) -> &wgpu::Buffer {
        self.ensure_buffer(
            device,
            key,
            min_bytes,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        )
    }

    /// Upload raw bytes into named buffer `key`, allocating only if capacity grows.
    pub fn write_bytes(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        key: &'static str,
        bytes: &[u8],
        usage: wgpu::BufferUsages,
    ) -> &wgpu::Buffer {
        self.buffers.entry(key).or_default().write_bytes(
            device,
            queue,
            key,
            bytes,
            usage,
            &mut self.metrics,
        )
    }

    /// Upload raw bytes into named buffer `key` only if reallocated or payload bytes changed.
    /// Returns `true` when `queue.write_buffer` was issued.
    pub fn write_bytes_if_changed(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        key: &'static str,
        bytes: &[u8],
        usage: wgpu::BufferUsages,
    ) -> bool {
        self.buffers.entry(key).or_default().write_bytes_if_changed(
            device,
            queue,
            key,
            bytes,
            usage,
            &mut self.metrics,
        )
    }

    /// Invalidate the dirty-skip upload cache for named buffer `key` after a GPU-side mutation.
    pub fn invalidate_write_cache(&mut self, key: &str) {
        if let Some(slot) = self.buffers.get_mut(key) {
            slot.invalidate_write_cache();
        }
    }

    /// Upload a `Pod` value into named buffer `key` (typically `UNIFORM` or `STORAGE`).
    pub fn write_pod<T: Pod>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        key: &'static str,
        val: &T,
        usage: wgpu::BufferUsages,
    ) -> &wgpu::Buffer {
        self.buffers.entry(key).or_default().write_pod(
            device,
            queue,
            key,
            val,
            usage,
            &mut self.metrics,
        )
    }

    /// Upload a `Pod` slice into named buffer `key`.
    pub fn write_slice<T: Pod>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        key: &'static str,
        slice: &[T],
        usage: wgpu::BufferUsages,
    ) -> &wgpu::Buffer {
        self.buffers.entry(key).or_default().write_slice(
            device,
            queue,
            key,
            slice,
            usage,
            &mut self.metrics,
        )
    }

    /// Ensure a single-layer 2D texture (`D2` view) resized only when dimensions/format/usage change.
    pub fn ensure_texture_2d(
        &mut self,
        device: &wgpu::Device,
        key: &'static str,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        usage: wgpu::TextureUsages,
    ) -> &CachedTexture2D {
        self.ensure_texture(
            device,
            key,
            Texture2DKey {
                width: width.max(1),
                height: height.max(1),
                layers: 1,
                mip_levels: 1,
                format,
                usage,
                view_dim: wgpu::TextureViewDimension::D2,
                per_layer_views: false,
            },
        )
    }

    /// Ensure a general 2D / 2D-array / cubemap-array texture, recreating only when `spec` changes.
    pub fn ensure_texture(
        &mut self,
        device: &wgpu::Device,
        key: &'static str,
        spec: Texture2DKey,
    ) -> &CachedTexture2D {
        if let Some(existing) = self.textures.get(key)
            && existing.key == spec
        {
            self.metrics.texture_reuses += 1;
            return self.textures.get(key).expect("checked");
        }
        let prev_gen = self.textures.get(key).map_or(0, |t| t.generation);
        let texture = create_texture_2d(
            device,
            key,
            spec.width,
            spec.height,
            spec.layers,
            spec.mip_levels,
            spec.format,
            spec.usage,
        );
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some(key),
            dimension: Some(spec.view_dim),
            base_array_layer: 0,
            array_layer_count: if spec.layers > 1 || spec.view_dim != wgpu::TextureViewDimension::D2
            {
                Some(spec.layers)
            } else {
                None
            },
            ..Default::default()
        });
        let layer_views = if spec.per_layer_views {
            (0..spec.layers)
                .map(|layer| {
                    texture.create_view(&wgpu::TextureViewDescriptor {
                        label: Some(key),
                        dimension: Some(wgpu::TextureViewDimension::D2),
                        base_array_layer: layer,
                        array_layer_count: Some(1),
                        ..Default::default()
                    })
                })
                .collect()
        } else {
            Vec::new()
        };
        self.metrics.textures_created += 1;
        self.textures.insert(
            key,
            CachedTexture2D {
                texture,
                view,
                layer_views,
                key: spec,
                generation: prev_gen + 1,
            },
        );
        self.textures.get(key).expect("just inserted")
    }

    /// Borrow a pooled buffer immutably by name.
    #[inline]
    #[must_use]
    pub fn buffer(&self, key: &str) -> &wgpu::Buffer {
        self.buffers
            .get(key)
            .and_then(GpuBufferSlot::buffer)
            .unwrap_or_else(|| panic!("GpuBufferPool missing buffer '{key}'"))
    }

    /// Current reallocation generation of named buffer `key` (`0` if not yet allocated).
    #[inline]
    #[must_use]
    pub fn buffer_generation(&self, key: &str) -> u64 {
        self.buffers.get(key).map_or(0, GpuBufferSlot::generation)
    }

    /// Borrow a pooled texture immutably by name.
    #[inline]
    #[must_use]
    pub fn texture(&self, key: &str) -> &CachedTexture2D {
        self.textures
            .get(key)
            .unwrap_or_else(|| panic!("GpuBufferPool missing texture '{key}'"))
    }

    /// Borrow a cached bind group immutably by name.
    #[inline]
    #[must_use]
    pub fn bind_group(&self, key: &str) -> &wgpu::BindGroup {
        &self
            .bind_groups
            .get(key)
            .unwrap_or_else(|| panic!("GpuBufferPool missing bind group '{key}'"))
            .bind_group
    }

    /// Compute a combined FNV-1a generation hash over the listed pooled buffers, pooled textures,
    /// and any optional external version tags (e.g. dynamic UBO slice size).
    #[must_use]
    pub fn generation_hash(
        &self,
        buffer_keys: &[&str],
        texture_keys: &[&str],
        extra_tags: &[u64],
    ) -> u64 {
        let mut h = FNV1A_64_OFFSET;
        for &k in buffer_keys {
            let g = self.buffers.get(k).map_or(0, GpuBufferSlot::generation);
            fnv1a_mix_u64(&mut h, g);
        }
        fnv1a_mix_u64(&mut h, 0xA5A5_5A5A);
        for &k in texture_keys {
            let g = self.textures.get(k).map_or(0, |t| t.generation);
            fnv1a_mix_u64(&mut h, g);
        }
        for &t in extra_tags {
            fnv1a_mix_u64(&mut h, t);
        }
        h
    }

    /// Get or rebuild a cached pure-buffer `BindGroup` binding `buffer_keys[0..N]` at slots `0..N`.
    /// Rebuilds ONLY when any referenced buffer was reallocated.
    pub fn ensure_buffer_bind_group(
        &mut self,
        device: &wgpu::Device,
        key: &'static str,
        layout: &wgpu::BindGroupLayout,
        buffer_keys: &[&str],
    ) -> &wgpu::BindGroup {
        let gen_hash = self.generation_hash(buffer_keys, &[], &[]);
        self.ensure_bind_group_with(key, gen_hash, |views| {
            let entries: Vec<wgpu::BindGroupEntry<'_>> = buffer_keys
                .iter()
                .enumerate()
                .map(|(i, &k)| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: views.buf(k).as_entire_binding(),
                })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(key),
                layout,
                entries: &entries,
            })
        })
    }

    /// Get or rebuild a cached `BindGroup` keyed by `gen_hash` using split immutable resource views.
    pub fn ensure_bind_group_with<F>(
        &mut self,
        key: &'static str,
        gen_hash: u64,
        build: F,
    ) -> &wgpu::BindGroup
    where
        F: FnOnce(&GpuPoolViews<'_>) -> wgpu::BindGroup,
    {
        if let Some(existing) = self.bind_groups.get(key)
            && existing.gen_hash == gen_hash
        {
            self.metrics.bind_group_reuses += 1;
            return &self.bind_groups.get(key).expect("checked").bind_group;
        }
        let views = GpuPoolViews {
            buffers: &self.buffers,
            textures: &self.textures,
        };
        let bind_group = build(&views);
        self.metrics.bind_groups_created += 1;
        self.bind_groups.insert(
            key,
            CachedBindGroup {
                bind_group,
                gen_hash,
            },
        );
        &self.bind_groups.get(key).expect("just inserted").bind_group
    }
}

// ============================================================================
// 6. Triple-Buffered `GpuStagingRing` (`FrameUploadArena` -> Coalesced Blit)
// ============================================================================

/// Per-flush summary returned by [`GpuStagingRing::flush`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StagingFlushStats {
    /// Contiguous byte span uploaded in the single coalesced `queue.write_buffer` call.
    pub bytes_uploaded: usize,
    /// Number of `copy_buffer_to_buffer` blits emitted into the frame `CommandEncoder`.
    pub copies_emitted: usize,
    /// Number of oversized uploads that fell back to direct `queue.write_buffer` this frame.
    pub overflow_fallbacks: u64,
    /// Active triple-buffer frame slot index (`0..3`) flushed.
    pub slot_index: usize,
}

#[derive(Clone, Copy, Debug)]
struct PendingArenaCopy {
    src_offset: u64,
    dst_key: &'static str,
    dst_offset: u64,
    size: u64,
}

/// Triple-buffered GPU staging ring backed by [`FrameUploadArena`].
///
/// Coalesces all steady-state per-frame buffer uploads for [`GpuBufferPool`] slots into a single
/// contiguous `queue.write_buffer` call onto the active slot buffer plus one coalesced sequence
/// of `encoder.copy_buffer_to_buffer` commands (one Metal `MTLBlitCommandEncoder`).
/// Oversized uploads that exceed the active frame slot's remaining capacity fall back cleanly to
/// a direct `queue.write_buffer` on the destination pooled buffer without panicking.
#[derive(Debug)]
pub struct GpuStagingRing {
    arena: FrameUploadArena,
    gpu_slots: Option<[wgpu::Buffer; 3]>,
    pending_copies: Vec<PendingArenaCopy>,
    flushed_offset: usize,
    frame_overflow_fallbacks: u64,
    last_flush_stats: StagingFlushStats,
    overflow_pad_scratch: Vec<u8>,
}

impl Default for GpuStagingRing {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuStagingRing {
    /// Create a triple-buffered staging ring with the default 4 MiB capacity per frame slot.
    #[must_use]
    pub fn new() -> Self {
        Self::with_slot_capacity(DEFAULT_FRAME_CAPACITY_BYTES)
    }

    /// Create a triple-buffered staging ring with `capacity_per_frame` bytes per frame slot
    /// (rounded up to a multiple of WebGPU's 4-byte `COPY_BUFFER_ALIGNMENT`, minimum 4 bytes).
    #[must_use]
    pub fn with_slot_capacity(capacity_per_frame: usize) -> Self {
        let aligned_cap = (capacity_per_frame.max(WGPU_COPY_BUFFER_ALIGNMENT) + 3) & !3;
        Self {
            arena: FrameUploadArena::new(aligned_cap),
            gpu_slots: None,
            pending_copies: Vec::with_capacity(64),
            flushed_offset: 0,
            frame_overflow_fallbacks: 0,
            last_flush_stats: StagingFlushStats::default(),
            overflow_pad_scratch: Vec::new(),
        }
    }

    /// Rotate to the next triple-buffered frame slot, clear pending copies, and reset per-frame
    /// flush statistics (zero heap allocations).
    pub fn begin_frame(&mut self) {
        let slot_index = self.arena.begin_frame();
        self.pending_copies.clear();
        self.flushed_offset = 0;
        self.frame_overflow_fallbacks = 0;
        self.last_flush_stats = StagingFlushStats {
            bytes_uploaded: 0,
            copies_emitted: 0,
            overflow_fallbacks: 0,
            slot_index,
        };
    }

    /// Stage `bytes` destined for pooled buffer `key` (ensuring `usage | COPY_DST` and capacity
    /// `>= align_up(bytes.len(), 4)`).
    ///
    /// Returns `true` when staged in the ring arena (or when `bytes` is empty), and `false` when
    /// capacity was exceeded and the upload fell back directly to `queue.write_buffer`.
    pub fn stage_pool_bytes(
        &mut self,
        pool: &mut GpuBufferPool,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        key: &'static str,
        bytes: &[u8],
        usage: wgpu::BufferUsages,
    ) -> bool {
        let aligned_len = (bytes.len() + 3) & !3;
        let _ = pool.ensure_buffer(
            device,
            key,
            aligned_len as u64,
            usage | wgpu::BufferUsages::COPY_DST,
        );
        pool.invalidate_write_cache(key);
        if bytes.is_empty() {
            return true;
        }
        self.stage_ensured_pool_bytes(pool, queue, key, bytes, aligned_len)
    }

    /// Stage `bytes` for pooled buffer `key` ONLY when the buffer was reallocated or
    /// `(bytes.len(), fnv1a(bytes, generation))` differs from `dedup_cache`.
    ///
    /// Returns `true` when an upload was staged (or written via overflow fallback) and `false`
    /// when skipped as unchanged or empty.
    #[allow(clippy::too_many_arguments)]
    pub fn stage_pool_bytes_dedup(
        &mut self,
        pool: &mut GpuBufferPool,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        key: &'static str,
        bytes: &[u8],
        usage: wgpu::BufferUsages,
        dedup_cache: &mut HashMap<&'static str, (usize, u64)>,
    ) -> bool {
        let aligned_len = (bytes.len() + 3) & !3;
        let _ = pool.ensure_buffer(
            device,
            key,
            aligned_len as u64,
            usage | wgpu::BufferUsages::COPY_DST,
        );
        let generation = pool.buffer_generation(key);
        let mut digest = fnv1a_bytes(bytes);
        fnv1a_mix_u64(&mut digest, generation);
        if dedup_cache.get(key) == Some(&(bytes.len(), digest)) {
            return false;
        }
        dedup_cache.insert(key, (bytes.len(), digest));
        pool.invalidate_write_cache(key);
        if bytes.is_empty() {
            return false;
        }
        let _ = self.stage_ensured_pool_bytes(pool, queue, key, bytes, aligned_len);
        true
    }

    fn stage_ensured_pool_bytes(
        &mut self,
        pool: &GpuBufferPool,
        queue: &wgpu::Queue,
        key: &'static str,
        bytes: &[u8],
        aligned_len: usize,
    ) -> bool {
        match self.arena.alloc_slice(aligned_len, WGPU_COPY_BUFFER_ALIGNMENT) {
            Ok(slice) => {
                slice.bytes[..bytes.len()].copy_from_slice(bytes);
                if aligned_len > bytes.len() {
                    slice.bytes[bytes.len()..aligned_len].fill(0);
                }
                // Evict any earlier full-overwrite pending copy for the same key so last write wins.
                self.pending_copies.retain(|c| c.dst_key != key);
                self.pending_copies.push(PendingArenaCopy {
                    src_offset: slice.offset,
                    dst_key: key,
                    dst_offset: 0,
                    size: aligned_len as u64,
                });
                true
            }
            Err(_) => {
                // Evict any earlier pending staged copy for the same key so flush() cannot
                // overwrite this newer direct overflow write with stale data.
                self.pending_copies.retain(|c| c.dst_key != key);
                self.frame_overflow_fallbacks = self.frame_overflow_fallbacks.saturating_add(1);
                let dst_buf = pool.buffer(key);
                if aligned_len == bytes.len() {
                    queue.write_buffer(dst_buf, 0, bytes);
                } else {
                    self.overflow_pad_scratch.clear();
                    if self.overflow_pad_scratch.capacity() < aligned_len {
                        self.overflow_pad_scratch
                            .reserve(aligned_len - self.overflow_pad_scratch.capacity());
                    }
                    self.overflow_pad_scratch.extend_from_slice(bytes);
                    self.overflow_pad_scratch.resize(aligned_len, 0);
                    queue.write_buffer(dst_buf, 0, &self.overflow_pad_scratch);
                }
                false
            }
        }
    }

    /// Flush all pending staged writes into the active triple-buffered GPU slot via a single
    /// contiguous `queue.write_buffer` and emit `copy_buffer_to_buffer` blits into `encoder`.
    ///
    /// Performs zero GPU writes when nothing was staged since the last flush.
    pub fn flush(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pool: &GpuBufferPool,
        encoder: &mut wgpu::CommandEncoder,
    ) -> StagingFlushStats {
        let slot_index = self.arena.active_frame_slot();
        let total_written = self.arena.bytes_written_this_frame();
        if self.pending_copies.is_empty() || total_written <= self.flushed_offset {
            self.pending_copies.clear();
            let stats = StagingFlushStats {
                bytes_uploaded: 0,
                copies_emitted: 0,
                overflow_fallbacks: self.frame_overflow_fallbacks,
                slot_index,
            };
            self.last_flush_stats = stats;
            return stats;
        }

        let slot_cap = (self.arena.capacity_per_frame() as u64).max(WGPU_COPY_BUFFER_ALIGNMENT as u64);
        let slots = self.gpu_slots.get_or_insert_with(|| {
            [
                Self::create_slot_buffer(device, "gpu_staging_ring_slot_0", slot_cap),
                Self::create_slot_buffer(device, "gpu_staging_ring_slot_1", slot_cap),
                Self::create_slot_buffer(device, "gpu_staging_ring_slot_2", slot_cap),
            ]
        });
        let slot_buf = &slots[slot_index];
        let flush_slice = &self.arena.active_flush_slice()[self.flushed_offset..];
        queue.write_buffer(slot_buf, self.flushed_offset as u64, flush_slice);

        let copies_emitted = self.pending_copies.len();
        for copy in &self.pending_copies {
            let dst_buf = pool.buffer(copy.dst_key);
            encoder.copy_buffer_to_buffer(
                slot_buf,
                copy.src_offset,
                dst_buf,
                copy.dst_offset,
                copy.size,
            );
        }

        let bytes_uploaded = flush_slice.len();
        self.flushed_offset = total_written;
        self.pending_copies.clear();

        let stats = StagingFlushStats {
            bytes_uploaded,
            copies_emitted,
            overflow_fallbacks: self.frame_overflow_fallbacks,
            slot_index,
        };
        self.last_flush_stats = stats;
        stats
    }

    fn create_slot_buffer(device: &wgpu::Device, label: &'static str, size: u64) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Snapshot of underlying [`FrameUploadArena`] usage and high-water statistics.
    #[inline]
    #[must_use]
    pub fn stats(&self) -> ArenaFrameStats {
        self.arena.stats()
    }

    /// Statistics from the most recent [`Self::flush`] (or reset by [`Self::begin_frame`]).
    #[inline]
    #[must_use]
    pub const fn last_flush_stats(&self) -> StagingFlushStats {
        self.last_flush_stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_math_utilities_roundtrip_and_bounds() {
        // Halton sequence
        assert!((halton_sequence(1, 2) - 0.5).abs() < 1e-6);
        assert!((halton_sequence(2, 2) - 0.25).abs() < 1e-6);
        assert!((halton_sequence(1, 3) - (1.0 / 3.0)).abs() < 1e-6);

        // Octahedral encode/decode across all octants
        for dir in [
            Vec3::X,
            Vec3::NEG_X,
            Vec3::Y,
            Vec3::NEG_Y,
            Vec3::Z,
            Vec3::NEG_Z,
            Vec3::new(0.3, -0.7, -0.6).normalize(),
            Vec3::new(-0.8, 0.2, 0.5).normalize(),
        ] {
            let uv = octahedral_encode(dir);
            let dec = octahedral_decode(uv);
            assert!(
                (dir - dec).length() < 1e-5,
                "octahedral mismatch for {dir:?} -> {dec:?}"
            );
        }

        // f32 <-> f16
        for v in [0.0_f32, -0.0, 1.0, -2.5, 0.000_1, 65504.0] {
            let h = f32_to_f16(v);
            let back = f16_to_f32(h);
            assert!(
                (v - back).abs() <= v.abs() * 1e-3 + 1e-6,
                "f16 mismatch for {v}: {back}"
            );
        }

        // linear_to_srgb
        assert_eq!(linear_to_srgb(0.0), 0.0);
        assert!((linear_to_srgb(1.0) - 1.0).abs() < 1e-6);
        assert!(linear_to_srgb(0.5) > 0.7 && linear_to_srgb(0.5) < 0.75);

        // SH9 basis orthogonality sanity
        let b = sh9_basis(Vec3::Y);
        assert!((b[0] - 0.282_094_8).abs() < 1e-6);
        assert!((b[1] - 0.488_602_52).abs() < 1e-6);
    }

    #[test]
    fn gpu_buffer_pool_steady_state_zero_reallocations() {
        let dev = crate::wgpu_backend::WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = dev.device().zip(dev.queue()) else {
            return;
        };
        let bgl = create_compute_bgl(
            device,
            "scratch_test_bgl",
            &[ComputeBinding::Uniform, ComputeBinding::StorageRw],
        );
        let mut pool = GpuBufferPool::new();

        // Frame 1: creates buffers, texture, bind group
        pool.write_pod(
            device,
            queue,
            "u",
            &[1.0_f32, 2.0, 3.0, 4.0],
            wgpu::BufferUsages::UNIFORM,
        );
        pool.ensure_storage(device, "out", 256, wgpu::BufferUsages::COPY_SRC);
        pool.ensure_texture_2d(
            device,
            "rt",
            64,
            64,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let _ = pool.ensure_buffer_bind_group(device, "bg", &bgl, &["u", "out"]);
        let after_f1 = pool.metrics();
        assert_eq!(after_f1.buffers_created, 2);
        assert_eq!(after_f1.textures_created, 1);
        assert_eq!(after_f1.bind_groups_created, 1);

        // Frame 2..5: steady state at identical resolution -> 0 creations!
        for _ in 0..4 {
            pool.write_pod(
                device,
                queue,
                "u",
                &[5.0_f32, 6.0, 7.0, 8.0],
                wgpu::BufferUsages::UNIFORM,
            );
            pool.ensure_storage(device, "out", 256, wgpu::BufferUsages::COPY_SRC);
            pool.ensure_texture_2d(
                device,
                "rt",
                64,
                64,
                wgpu::TextureFormat::Rgba16Float,
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            );
            let _ = pool.ensure_buffer_bind_group(device, "bg", &bgl, &["u", "out"]);
        }
        let delta = pool.metrics().delta_since(after_f1);
        assert_eq!(delta.buffers_created, 0);
        assert_eq!(delta.textures_created, 0);
        assert_eq!(delta.bind_groups_created, 0);
        assert_eq!(delta.buffer_reuses, 8);
        assert_eq!(delta.texture_reuses, 4);
        assert_eq!(delta.bind_group_reuses, 4);
    }

    #[test]
    fn gpu_buffer_slot_write_bytes_if_changed_skips_identical_and_resets_on_grow() {
        let dev = crate::wgpu_backend::WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = dev.device().zip(dev.queue()) else {
            return;
        };
        let mut slot = GpuBufferSlot::default();
        let mut metrics = GpuAllocMetrics::default();
        let usage = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_SRC;

        let read_first = |device: &wgpu::Device, queue: &wgpu::Queue, buf: &wgpu::Buffer, n: usize| {
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("write_if_changed_readback"),
                size: n as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("write_if_changed_copy"),
            });
            enc.copy_buffer_to_buffer(buf, 0, &staging, 0, n as u64);
            queue.submit(Some(enc.finish()));
            read_mapped_bytes(device, &staging, n).expect("readback")
        };

        let a = [1u32, 2, 3, 4];
        let b = [1u32, 2, 3, 5];
        let big = [9u32; 16];

        assert!(slot.write_bytes_if_changed(
            device,
            queue,
            "dirty_u",
            bytemuck::cast_slice(&a),
            usage,
            &mut metrics,
        ));
        assert_eq!(
            read_first(device, queue, slot.buffer().expect("alloc"), 16),
            bytemuck::cast_slice::<u32, u8>(&a)
        );
        // Identical payload must be skipped.
        assert!(!slot.write_bytes_if_changed(
            device,
            queue,
            "dirty_u",
            bytemuck::cast_slice(&a),
            usage,
            &mut metrics,
        ));
        // Changed payload of identical length must upload.
        assert!(slot.write_bytes_if_changed(
            device,
            queue,
            "dirty_u",
            bytemuck::cast_slice(&b),
            usage,
            &mut metrics,
        ));
        assert_eq!(
            read_first(device, queue, slot.buffer().expect("alloc"), 16),
            bytemuck::cast_slice::<u32, u8>(&b)
        );
        // Explicit invalidation forces re-upload even for identical bytes.
        slot.invalidate_write_cache();
        assert!(slot.write_bytes_if_changed(
            device,
            queue,
            "dirty_u",
            bytemuck::cast_slice(&b),
            usage,
            &mut metrics,
        ));
        // Unconditional write_bytes resets cache so subsequent write_bytes_if_changed uploads.
        let _ = slot.write_bytes(
            device,
            queue,
            "dirty_u",
            bytemuck::cast_slice(&b),
            usage,
            &mut metrics,
        );
        assert!(slot.write_bytes_if_changed(
            device,
            queue,
            "dirty_u",
            bytemuck::cast_slice(&b),
            usage,
            &mut metrics,
        ));
        // Growing capacity invalidates the hash so even smaller matching bytes re-upload.
        let gen_before = slot.generation();
        assert!(slot.write_bytes_if_changed(
            device,
            queue,
            "dirty_u",
            bytemuck::cast_slice(&big),
            usage,
            &mut metrics,
        ));
        assert!(slot.generation() > gen_before);
        assert!(slot.write_bytes_if_changed(
            device,
            queue,
            "dirty_u",
            bytemuck::cast_slice(&a),
            usage,
            &mut metrics,
        ));
        assert_eq!(
            read_first(device, queue, slot.buffer().expect("alloc"), 16),
            bytemuck::cast_slice::<u32, u8>(&a)
        );
    }

    #[test]
    fn async_readback_handle_and_callback_seam_roundtrip_nonblocking() {
        let dev = crate::wgpu_backend::WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = dev.device().zip(dev.queue()) else {
            return;
        };

        #[repr(C, align(16))]
        #[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
        struct Aligned16([u32; 4]);

        let expected: [u32; 4] = [0x1122_3344, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF00];
        let src = create_storage_init_buffer(
            device,
            "async_rb_src",
            &expected,
            wgpu::BufferUsages::COPY_SRC,
        );
        let staging1 = create_readback_buffer(device, "async_rb_dst1", 16);
        let staging2 = create_readback_buffer(device, "async_rb_dst2", 16);
        let staging3 = create_readback_buffer(device, "async_rb_dst3", 16);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("async_rb_copy"),
        });
        enc.copy_buffer_to_buffer(&src, 0, &staging1, 0, 16);
        enc.copy_buffer_to_buffer(&src, 0, &staging2, 0, 16);
        enc.copy_buffer_to_buffer(&src, 0, &staging3, 0, 16);
        queue.submit(Some(enc.finish()));

        // 1. Non-blocking AsyncReadbackHandle::try_take_pod with over-aligned (16 B) Pod type
        let mut handle = AsyncReadbackHandle::start(staging1, 16);
        let mut got_pod: Option<Vec<Aligned16>> = None;
        for _ in 0..10_000 {
            if let Some(v) = handle.try_take_pod::<Aligned16>(device).expect("try_take_pod") {
                got_pod = Some(v);
                break;
            }
            std::thread::yield_now();
        }
        assert_eq!(got_pod.as_deref(), Some(&[Aligned16(expected)][..]));
        assert!(handle.is_completed());
        // Second call must return typed error instead of panicking.
        assert!(handle.try_take_bytes(device).is_err());

        // 1b. read_mapped_pod_into with over-aligned (16 B) Pod type
        let mut dst_aligned: Vec<Aligned16> = Vec::new();
        read_mapped_pod_into(device, &staging3, 1, &mut dst_aligned).expect("read_mapped_pod_into");
        assert_eq!(dst_aligned, vec![Aligned16(expected)]);

        // 2. Callback seam map_read_buffer_callback
        let (tx, rx) = std::sync::mpsc::channel();
        map_read_buffer_callback(staging2, 16, move |res| {
            let _ = tx.send(res);
        });
        let mut got_cb: Option<Vec<u8>> = None;
        for _ in 0..10_000 {
            let _ = device.poll(wgpu::PollType::Poll);
            if let Ok(res) = rx.try_recv() {
                got_cb = Some(res.expect("callback readback"));
                break;
            }
            std::thread::yield_now();
        }
        assert_eq!(
            got_cb.as_deref(),
            Some(bytemuck::cast_slice::<u32, u8>(&expected))
        );

        // 3. Dropping a pending AsyncReadbackHandle on a cloned staging buffer must unmap
        //    automatically once map_async fires so the staging buffer can be reused cleanly.
        let staging_reuse = create_readback_buffer(device, "async_rb_reuse", 16);
        let mut enc_drop = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("async_rb_drop_copy"),
        });
        enc_drop.copy_buffer_to_buffer(&src, 0, &staging_reuse, 0, 16);
        queue.submit(Some(enc_drop.finish()));
        let abandoned = AsyncReadbackHandle::start(staging_reuse.clone(), 16);
        drop(abandoned);
        let _ = device.poll(wgpu::PollType::wait_indefinitely());

        // Staging buffer must now be Idle and reusable for another copy + readback.
        let mut enc_reuse = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("async_rb_reuse_copy"),
        });
        enc_reuse.copy_buffer_to_buffer(&src, 0, &staging_reuse, 0, 16);
        queue.submit(Some(enc_reuse.finish()));
        let reused = read_mapped_pod::<Aligned16>(device, &staging_reuse, 1)
            .expect("reused staging buffer after dropped AsyncReadbackHandle");
        assert_eq!(reused, vec![Aligned16(expected)]);
    }

    #[test]
    fn async_readback_state_machine_prevents_toctou_leak_and_double_unmap() {
        use std::sync::atomic::AtomicU8;

        // Interleaving A: Drop sees Empty (channel still alive), callback sends Ok(()) and
        // completes ReadyOk before Drop destroys rx — Drop must unmap exactly once.
        let (tx_a, rx_a) = std::sync::mpsc::channel::<Result<(), ()>>();
        let state_a = AtomicU8::new(READBACK_PENDING);
        assert!(matches!(
            rx_a.try_recv(),
            Err(std::sync::mpsc::TryRecvError::Empty)
        ));
        assert!(tx_a.send(Ok(())).is_ok());
        let cb_unmap_a = on_readback_callback_complete(&state_a, true);
        let drop_unmap_a = on_readback_handle_drop(&state_a);
        drop(rx_a);
        assert_eq!((cb_unmap_a, drop_unmap_a), (false, true));

        // Interleaving B: Drop abandons first while callback is paused after tx.send(Ok(())) —
        // callback must unmap exactly once.
        let (tx_b, rx_b) = std::sync::mpsc::channel::<Result<(), ()>>();
        let state_b = AtomicU8::new(READBACK_PENDING);
        assert!(tx_b.send(Ok(())).is_ok());
        let drop_unmap_b = on_readback_handle_drop(&state_b);
        drop(rx_b);
        let cb_unmap_b = on_readback_callback_complete(&state_b, true);
        assert_eq!((drop_unmap_b, cb_unmap_b), (false, true));

        // Interleaving C: Failed map_async must never unmap in either ordering (wgpu-30 Idle-safe).
        let state_c1 = AtomicU8::new(READBACK_PENDING);
        assert!(!on_readback_callback_complete(&state_c1, false));
        assert!(!on_readback_handle_drop(&state_c1));

        let state_c2 = AtomicU8::new(READBACK_PENDING);
        assert!(!on_readback_handle_drop(&state_c2));
        assert!(!on_readback_callback_complete(&state_c2, false));

        // Interleaving D: Consumed handle skips drop transition; late callback must not unmap.
        let state_d = AtomicU8::new(READBACK_PENDING);
        assert!(!on_readback_callback_complete(&state_d, true));
    }
}
