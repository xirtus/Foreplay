//! Headless device + texture readback, used by tests and `--capture`.

/// Open a high-performance adapter and a device with the limits the island needs.
pub fn device() -> Result<(wgpu::Device, wgpu::Queue, wgpu::AdapterInfo), String> {
    device_with_options(DeviceOptions::default())
}

#[derive(Clone, Copy, Debug, Default)]
pub struct DeviceOptions {
    pub ray_queries: bool,
    pub frame_timestamps: bool,
}

pub fn device_with_options(
    options: DeviceOptions,
) -> Result<(wgpu::Device, wgpu::Queue, wgpu::AdapterInfo), String> {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .map_err(|e| format!("adapter: {e:?}"))?;
    let info = adapter.get_info();
    let (device, queue) = request_device_with_options(&adapter, options)?;
    Ok((device, queue, info))
}

/// Device limits: Ultra Water binds up to 16 sampled textures and 4 storage
/// textures per stage, and keeps 4 MiB storage buffers.
pub fn request_device(adapter: &wgpu::Adapter) -> Result<(wgpu::Device, wgpu::Queue), String> {
    request_device_with_options(adapter, DeviceOptions::default())
}

#[allow(unsafe_code)]
pub fn request_device_with_options(
    adapter: &wgpu::Adapter,
    options: DeviceOptions,
) -> Result<(wgpu::Device, wgpu::Queue), String> {
    let al = adapter.limits();
    let mut limits = wgpu::Limits::default();
    limits.max_storage_buffer_binding_size = al.max_storage_buffer_binding_size;
    limits.max_buffer_size = al.max_buffer_size;
    limits.max_storage_buffers_per_shader_stage = al.max_storage_buffers_per_shader_stage;
    limits.max_sampled_textures_per_shader_stage = al.max_sampled_textures_per_shader_stage.max(16);
    limits.max_storage_textures_per_shader_stage = al.max_storage_textures_per_shader_stage.max(4);
    let available = adapter.features();
    let mut features =
        available & (wgpu::Features::FLOAT32_FILTERABLE | wgpu::Features::TIMESTAMP_QUERY);
    if options.frame_timestamps {
        features |= available & wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
    }
    let experimental_features = if options.ray_queries {
        if !available.contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) {
            return Err(format!(
                "ray-traced Neptune needs wgpu ray queries; {} does not expose them",
                adapter.get_info().name
            ));
        }
        features |= wgpu::Features::EXPERIMENTAL_RAY_QUERY;
        limits = limits.using_acceleration_structure_values(al);
        // SAFETY: this explicit mode opts into wgpu's experimental ray-query API
        // after checking that the selected adapter advertises it.
        unsafe { wgpu::ExperimentalFeatures::enabled() }
    } else {
        wgpu::ExperimentalFeatures::disabled()
    };
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("ultra-water"),
        required_limits: limits,
        required_features: features,
        experimental_features,
        ..Default::default()
    }))
    .map_err(|e| format!("device: {e:?}"))
}

/// Read one mip level of one layer of an `Rgba16Float` texture as f32 RGBA.
pub fn read_rgba16f(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    tex: &wgpu::Texture,
    layer: u32,
    mip: u32,
) -> (u32, u32, Vec<[f32; 4]>) {
    let w = (tex.width() >> mip).max(1);
    let h = (tex.height() >> mip).max(1);
    let row = (w * 8).div_ceil(256) * 256;
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: (row * h) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: mip,
            origin: wgpu::Origin3d {
                x: 0,
                y: 0,
                z: layer,
            },
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buf,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: Some(h),
            },
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([enc.finish()]);
    let slice = buf.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    let data = slice.get_mapped_range().expect("map readback");
    let mut out = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        let r = &data[(y * row) as usize..(y * row + w * 8) as usize];
        for px in r.chunks_exact(8) {
            let c = |i: usize| f16_to_f32(u16::from_le_bytes([px[i], px[i + 1]]));
            out.push([c(0), c(2), c(4), c(6)]);
        }
    }
    drop(data);
    buf.unmap();
    (w, h, out)
}

/// IEEE binary16 -> f32.
pub fn f16_to_f32(h: u16) -> f32 {
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = ((h >> 10) & 0x1f) as i32;
    let m = (h & 0x3ff) as f32;
    match e {
        0 => s * m * 2f32.powi(-24),
        31 => {
            if m == 0.0 {
                s * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => s * (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}
