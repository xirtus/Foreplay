#![allow(dead_code)]
//! Helpers shared by the post / reflection / shadow GPU tests.

pub const OUT_DIR: &str = "/mnt/project-files/ultra-water/round1/";

pub fn gpu() -> Option<(wgpu::Device, wgpu::Queue)> {
    let Ok((device, queue, info)) = foreplay_ultrawater::gpu::headless::device() else {
        eprintln!("no GPU adapter, skipping");
        return None;
    };
    eprintln!("adapter {}", info.name);
    device.on_uncaptured_error(std::sync::Arc::new(|e| panic!("wgpu: {e}")));
    Some((device, queue))
}

/// f32 -> IEEE binary16 bits (round to nearest even; no NaN payloads).
pub fn f32_to_f16(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let man = b & 0x7f_ffff;
    if exp >= 31 {
        return sign | 0x7c00;
    }
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - exp) as u32;
        let half = 1u32 << (shift - 1);
        let rest = m & ((1 << shift) - 1);
        let mut h = m >> shift;
        if rest > half || (rest == half && h & 1 == 1) {
            h += 1;
        }
        return sign | h as u16;
    }
    let rest = man & 0x1fff;
    let mut h = ((exp as u32) << 10) | (man >> 13);
    if rest > 0x1000 || (rest == 0x1000 && h & 1 == 1) {
        h += 1;
    }
    sign | h as u16
}

pub fn texture(device: &wgpu::Device, label: &str, w: u32, h: u32, layers: u32, format: wgpu::TextureFormat, usage: wgpu::TextureUsages) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: layers },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    })
}

/// Upload f32 RGBA as Rgba16Float.
pub fn upload_rgba16f(queue: &wgpu::Queue, tex: &wgpu::Texture, w: u32, h: u32, layer: u32, px: &[[f32; 4]]) {
    let bytes: Vec<u8> = px.iter().flat_map(|p| p.iter().flat_map(|v| f32_to_f16(*v).to_le_bytes())).collect();
    queue.write_texture(
        wgpu::TexelCopyTextureInfo { texture: tex, mip_level: 0, origin: wgpu::Origin3d { x: 0, y: 0, z: layer }, aspect: wgpu::TextureAspect::All },
        &bytes,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 8), rows_per_image: Some(h) },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
}

/// Read an 8-bit RGBA texture (mip 0) as bytes, rows unpadded.
pub fn read_rgba8(device: &wgpu::Device, queue: &wgpu::Queue, tex: &wgpu::Texture) -> Vec<u8> {
    let (w, h) = (tex.width(), tex.height());
    let row = (w * 4).div_ceil(256) * 256;
    let buf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("readback8"), size: (row * h) as u64, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
    let mut enc = device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo { texture: tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) } },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    queue.submit([enc.finish()]);
    let slice = buf.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
    let data = slice.get_mapped_range().expect("map");
    let mut out = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        out.extend_from_slice(&data[(y * row) as usize..(y * row + w * 4) as usize]);
    }
    out
}

/// Read a whole buffer (must have COPY_SRC) as f32.
pub fn read_f32(device: &wgpu::Device, queue: &wgpu::Queue, src: &wgpu::Buffer) -> Vec<f32> {
    let buf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("readback-buf"), size: src.size(), usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
    let mut enc = device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(src, 0, &buf, 0, src.size());
    queue.submit([enc.finish()]);
    let slice = buf.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
    let data = slice.get_mapped_range().expect("map");
    bytemuck::cast_slice(&data).to_vec()
}

pub fn save_png(name: &str, w: u32, h: u32, rgba: &[u8]) {
    if std::fs::create_dir_all(OUT_DIR).is_err() {
        return;
    }
    let path = format!("{OUT_DIR}{name}");
    match image::save_buffer(&path, rgba, w, h, image::ColorType::Rgba8) {
        Ok(()) => eprintln!("wrote {path}"),
        Err(e) => eprintln!("could not write {path}: {e}"),
    }
}

/// The JS numbers printed by `tools/rec/post.mjs`, within `tol`.
pub fn assert_mat(name: &str, got: &[f32; 16], want: &[f64; 16], tol: f64) {
    for i in 0..16 {
        let d = (got[i] as f64 - want[i]).abs();
        assert!(d <= tol * want[i].abs().max(1.0), "{name}[{i}] = {} vs upstream {} (diff {d:e})\n got {got:?}", got[i], want[i]);
    }
}
