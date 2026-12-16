//! GPU FFT ocean: the WGSL compute twin of [`crate::ocean`].
//!
//! One cascade per [`GpuOceanCascade`]. Each frame runs three stages on the GPU:
//!
//! 1. `cs_spectrum` evolves `h0(k)` to `h(k, t)` and writes the four packed spectra.
//! 2. `cs_fft` runs `2·log2(N)` Stockham radix-2 passes (rows, then columns) over all four
//!    spectra at once, ping-ponging between two buffers. The stage formula is the one in
//!    [`crate::ocean::inverse_fft_stockham`].
//! 3. `cs_assemble` turns the eight real fields into displacement `(-λDx, h, -λDz, J)` and
//!    slope `(∂h/∂x, ∂h/∂z)` buffers that a vertex shader, buoyancy or VFX can read directly.
//!
//! The initial spectrum comes from the CPU model, so CPU and GPU always describe the same sea.

use crate::ocean::{Complex32, OceanCascade, OceanFields};
use crate::wgpu_backend::RenderHardwareError;
use wgpu::util::DeviceExt;

/// WGSL for all three ocean stages.
pub const OCEAN_WGSL: &str = r#"
const PI: f32 = 3.14159265358979323846;

struct StageParams {
    n: u32,
    stage: u32,
    direction: u32,
    _pad: u32,
};

struct FrameParams {
    n: u32,
    time: f32,
    choppiness: f32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> stage_params: StageParams;
@group(0) @binding(1) var<storage, read> src: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec2<f32>>;

@group(1) @binding(0) var<uniform> frame: FrameParams;
@group(1) @binding(1) var<storage, read> h0: array<vec4<f32>>;
@group(1) @binding(2) var<storage, read> k_info: array<vec4<f32>>;
@group(1) @binding(3) var<storage, read_write> out_displacement: array<vec4<f32>>;
@group(1) @binding(4) var<storage, read_write> out_slope: array<vec4<f32>>;

fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

fn mul_i(a: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(-a.y, a.x);
}

// Stage 1: h(k,t) = h0(k) e^{iωt} + conj(h0(-k)) e^{-iωt}, then the four packed spectra
// [Dx + i Dz, h + i ∂h/∂x, ∂h/∂z + i ∂Dx/∂x, ∂Dz/∂z + i ∂Dx/∂z].
@compute @workgroup_size(8, 8, 1)
fn cs_spectrum(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = frame.n;
    if (gid.x >= n || gid.y >= n) {
        return;
    }
    let idx = gid.y * n + gid.x;
    let n2 = n * n;
    let amp = h0[idx];
    let info = k_info[idx];
    let phase = info.z * frame.time;
    let e = vec2<f32>(cos(phase), sin(phase));
    let h = cmul(amp.xy, e) + cmul(amp.zw, vec2<f32>(e.x, -e.y));
    let kx = info.x;
    let kz = info.y;
    let inv_k = info.w;
    let ih = mul_i(h);
    let dx = ih * (-kx * inv_k);
    let dz = ih * (-kz * inv_k);
    let sx = ih * kx;
    let sz = ih * kz;
    let jxx = h * (kx * kx * inv_k);
    let jzz = h * (kz * kz * inv_k);
    let jxz = h * (kx * kz * inv_k);
    dst[idx] = dx + mul_i(dz);
    dst[n2 + idx] = h + mul_i(sx);
    dst[2u * n2 + idx] = sz + mul_i(jxx);
    dst[3u * n2 + idx] = jzz + mul_i(jxz);
}

// Stage 2: one Stockham radix-2 inverse FFT pass along rows (direction 0) or columns (1).
// x = butterfly index in [0, N/2), y = line, z = packed field.
fn line_index(field: u32, line: u32, pos: u32) -> u32 {
    let n = stage_params.n;
    let base = field * n * n;
    if (stage_params.direction == 0u) {
        return base + line * n + pos;
    }
    return base + pos * n + line;
}

@compute @workgroup_size(64, 1, 1)
fn cs_fft(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = stage_params.n;
    let half = n / 2u;
    let i = gid.x;
    if (i >= half || gid.y >= n || gid.z >= 4u) {
        return;
    }
    let p = 1u << stage_params.stage;
    let k = i & (p - 1u);
    let u0 = src[line_index(gid.z, gid.y, i)];
    let angle = PI * f32(k) / f32(p);
    let u1 = cmul(src[line_index(gid.z, gid.y, i + half)], vec2<f32>(cos(angle), sin(angle)));
    let o = (i << 1u) - k;
    dst[line_index(gid.z, gid.y, o)] = u0 + u1;
    dst[line_index(gid.z, gid.y, o + p)] = u0 - u1;
}

// Stage 3: unpack the eight real fields into displacement and slope.
@compute @workgroup_size(8, 8, 1)
fn cs_assemble(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = frame.n;
    if (gid.x >= n || gid.y >= n) {
        return;
    }
    let idx = gid.y * n + gid.x;
    let n2 = n * n;
    let a = src[idx];
    let b = src[n2 + idx];
    let c = src[2u * n2 + idx];
    let d = src[3u * n2 + idx];
    // Negative so crests sharpen, matching the CPU model.
    let lambda = -frame.choppiness;
    let jacobian = (1.0 + lambda * c.y) * (1.0 + lambda * d.x) - (lambda * d.y) * (lambda * d.y);
    out_displacement[idx] = vec4<f32>(lambda * a.x, b.x, lambda * a.y, jacobian);
    out_slope[idx] = vec4<f32>(b.y, c.x, 0.0, 0.0);
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct StageParams {
    n: u32,
    stage: u32,
    direction: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct FrameParams {
    n: u32,
    time: f32,
    choppiness: f32,
    _pad: u32,
}

/// One ocean cascade simulated on the GPU.
#[derive(Debug)]
pub struct GpuOceanCascade {
    device: wgpu::Device,
    queue: wgpu::Queue,
    resolution: u32,
    patch_size: f32,
    choppiness: f32,
    frame_buf: wgpu::Buffer,
    displacement_buf: wgpu::Buffer,
    slope_buf: wgpu::Buffer,
    spectrum_pipeline: wgpu::ComputePipeline,
    fft_pipeline: wgpu::ComputePipeline,
    assemble_pipeline: wgpu::ComputePipeline,
    /// One group-0 bind group per FFT pass; pass `g` reads ping buffer `g % 2`.
    stage_groups: Vec<wgpu::BindGroup>,
    frame_group: wgpu::BindGroup,
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

impl GpuOceanCascade {
    /// Upload a CPU cascade's initial spectrum and build the compute pipelines.
    ///
    /// # Errors
    /// Fails if the resolution needs more than one workgroup grid dimension allows.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, cascade: &OceanCascade) -> Result<Self, RenderHardwareError> {
        let n = u32::try_from(cascade.resolution())
            .map_err(|_| RenderHardwareError::Execution("ocean resolution too large".into()))?;
        let n2 = u64::from(n) * u64::from(n);
        let log2n = n.trailing_zeros();

        let h0 = cascade.packed_h0();
        let h0_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ocean_h0"),
            contents: bytemuck::cast_slice(&h0),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let k_info_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ocean_k_info"),
            contents: bytemuck::cast_slice(cascade.k_info()),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let ping = [0, 1].map(|i| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(if i == 0 { "ocean_ping_a" } else { "ocean_ping_b" }),
                size: 4 * n2 * 8,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        });
        let out_usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::VERTEX;
        let displacement_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ocean_displacement"),
            size: n2 * 16,
            usage: out_usage,
            mapped_at_creation: false,
        });
        let slope_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ocean_slope"),
            size: n2 * 16,
            usage: out_usage,
            mapped_at_creation: false,
        });
        let frame_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ocean_frame_params"),
            size: std::mem::size_of::<FrameParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let stage_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ocean_stage_bgl"),
            entries: &[uniform_entry(0), storage_entry(1, true), storage_entry(2, false)],
        });
        let frame_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ocean_frame_bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                storage_entry(4, false),
            ],
        });

        // Pass g in 0..2·log2n: first log2n along rows, the rest along columns.
        let passes = 2 * log2n;
        let stage_groups = (0..passes)
            .map(|g| {
                let params = StageParams {
                    n,
                    stage: g % log2n,
                    direction: u32::from(g >= log2n),
                    _pad: 0,
                };
                let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("ocean_stage_params"),
                    contents: bytemuck::bytes_of(&params),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let (src, dst) = if g % 2 == 0 { (&ping[0], &ping[1]) } else { (&ping[1], &ping[0]) };
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("ocean_stage_group"),
                    layout: &stage_bgl,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: src.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: dst.as_entire_binding() },
                    ],
                })
            })
            .collect::<Vec<_>>();

        let frame_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ocean_frame_group"),
            layout: &frame_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: frame_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: h0_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: k_info_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: displacement_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: slope_buf.as_entire_binding() },
            ],
        });

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ocean_fft_shader"),
            source: wgpu::ShaderSource::Wgsl(OCEAN_WGSL.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ocean_layout"),
            bind_group_layouts: &[Some(&stage_bgl), Some(&frame_bgl)],
            immediate_size: 0,
        });
        let pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };

        Ok(Self {
            device: device.clone(),
            queue: queue.clone(),
            resolution: n,
            patch_size: cascade.patch_size(),
            choppiness: cascade.choppiness(),
            frame_buf,
            displacement_buf,
            slope_buf,
            spectrum_pipeline: pipeline("cs_spectrum"),
            fft_pipeline: pipeline("cs_fft"),
            assemble_pipeline: pipeline("cs_assemble"),
            stage_groups,
            frame_group,
        })
    }

    /// `(-λDx, h, -λDz, J)` per grid point, ready to bind as storage or vertex data.
    #[must_use]
    pub fn displacement_buffer(&self) -> &wgpu::Buffer {
        &self.displacement_buf
    }

    /// `(∂h/∂x, ∂h/∂z, 0, 0)` per grid point.
    #[must_use]
    pub fn slope_buffer(&self) -> &wgpu::Buffer {
        &self.slope_buf
    }

    /// Record one simulation step at `time` seconds into `encoder`.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder, time: f32) {
        let n = self.resolution;
        self.queue.write_buffer(
            &self.frame_buf,
            0,
            bytemuck::bytes_of(&FrameParams { n, time, choppiness: self.choppiness, _pad: 0 }),
        );
        let grid = n.div_ceil(8);
        let passes = self.stage_groups.len();
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("ocean_fft_pass"),
            timestamp_writes: None,
        });
        pass.set_bind_group(1, &self.frame_group, &[]);

        // The spectrum writes ping buffer A, which is the `dst` of every odd pass group.
        pass.set_pipeline(&self.spectrum_pipeline);
        pass.set_bind_group(0, &self.stage_groups[1], &[]);
        pass.dispatch_workgroups(grid, grid, 1);

        pass.set_pipeline(&self.fft_pipeline);
        for group in &self.stage_groups {
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups((n / 2).div_ceil(64), n, 4);
        }

        // An even number of passes leaves the result in A, the `src` of pass group 0.
        debug_assert!(passes.is_multiple_of(2));
        pass.set_pipeline(&self.assemble_pipeline);
        pass.set_bind_group(0, &self.stage_groups[0], &[]);
        pass.dispatch_workgroups(grid, grid, 1);
    }

    /// Simulate one step and read the fields back to the CPU (tests, gameplay buoyancy probes).
    ///
    /// # Errors
    /// Returns an error if the readback fails.
    pub fn simulate_and_read(&self, time: f32) -> Result<OceanFields, RenderHardwareError> {
        let n2 = u64::from(self.resolution) * u64::from(self.resolution);
        let size = n2 * 16;
        let staging = |label| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let disp_staging = staging("ocean_displacement_readback");
        let slope_staging = staging("ocean_slope_readback");

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("ocean_encoder") });
        self.encode(&mut encoder, time);
        encoder.copy_buffer_to_buffer(&self.displacement_buf, 0, &disp_staging, 0, size);
        encoder.copy_buffer_to_buffer(&self.slope_buf, 0, &slope_staging, 0, size);
        self.queue.submit(Some(encoder.finish()));

        let read = |buf: &wgpu::Buffer| -> Result<Vec<[f32; 4]>, RenderHardwareError> {
            let slice = buf.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            self.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None })?;
            rx.recv()
                .map_err(|_| RenderHardwareError::Execution("ocean readback channel failed".into()))?
                .map_err(RenderHardwareError::BufferMap)?;
            let data = {
                let mapped = slice
                    .get_mapped_range()
                    .map_err(|e| RenderHardwareError::Execution(format!("ocean map range failed: {e}")))?;
                bytemuck::cast_slice::<u8, [f32; 4]>(&mapped).to_vec()
            };
            buf.unmap();
            Ok(data)
        };
        let disp = read(&disp_staging)?;
        let slope = read(&slope_staging)?;

        Ok(OceanFields {
            resolution: self.resolution as usize,
            patch_size: self.patch_size,
            displacement: disp.iter().map(|d| [d[0], d[1], d[2]]).collect(),
            slope: slope.iter().map(|s| [s[0], s[1]]).collect(),
            jacobian: disp.iter().map(|d| d[3]).collect(),
        })
    }
}

/// Keep the CPU complex type and the GPU `vec2<f32>` layout in step.
const _: () = assert!(std::mem::size_of::<Complex32>() == 8);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ocean::OceanSpectrumParams;

    #[test]
    fn ocean_wgsl_validates() {
        let module = wgpu::naga::front::wgsl::parse_str(OCEAN_WGSL).expect("ocean WGSL parses");
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::default(),
        )
        .validate(&module)
        .expect("ocean WGSL validates");
        for entry in ["cs_spectrum", "cs_fft", "cs_assemble"] {
            assert!(module.entry_points.iter().any(|e| e.name == entry), "missing {entry}");
        }
    }

    fn test_device() -> Option<(wgpu::Device, wgpu::Queue, String)> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .ok()?;
        let name = format!("{} ({:?})", adapter.get_info().name, adapter.get_info().backend);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("ocean_test_device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::default(),
            experimental_features: wgpu::ExperimentalFeatures::default(),
        }))
        .ok()?;
        Some((device, queue, name))
    }

    #[test]
    fn gpu_ocean_matches_cpu_reference() {
        let Some((device, queue, name)) = test_device() else {
            eprintln!("gpu_ocean_matches_cpu_reference: no wgpu adapter, GPU comparison skipped");
            return;
        };
        for &(n, size, time) in &[(32usize, 40.0f32, 0.0f32), (128, 250.0, 6.25)] {
            let cascade = OceanCascade::new(&OceanSpectrumParams::gale(), n, size, 0.0, f32::INFINITY).unwrap();
            let cpu = cascade.evaluate(time);
            let gpu = GpuOceanCascade::new(&device, &queue, &cascade).unwrap().simulate_and_read(time).unwrap();
            let scale = cpu.displacement.iter().map(|d| d[1].abs()).fold(0.0f32, f32::max).max(1e-3);
            let max_err = cpu
                .displacement
                .iter()
                .zip(&gpu.displacement)
                .flat_map(|(a, b)| (0..3).map(move |i| (a[i] - b[i]).abs()))
                .fold(0.0f32, f32::max);
            let max_j_err = cpu.jacobian.iter().zip(&gpu.jacobian).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_err / scale < 1e-3, "{name} n={n}: displacement error {max_err} vs scale {scale}");
            assert!(max_j_err < 1e-2, "{name} n={n}: jacobian error {max_j_err}");
        }
    }
}
