// SPDX-License-Identifier: MPL-2.0
//! Offline native parity for experimental packets from coastal_distill --paired.
mod codec;
use codec::{BYTES, Tile};
use foreplay_render::WgpuRenderDevice;
use std::{env, fs, path::PathBuf};
use wgpu::util::DeviceExt;

fn check_shader() {
    use wgpu::naga::{
        AddressSpace,
        front::wgsl,
        proc::Layouter,
        valid::{Capabilities, ValidationFlags, Validator},
    };
    let shader = wgsl::parse_str(include_str!("study.wgsl")).unwrap();
    Validator::new(
        ValidationFlags::all(),
        Capabilities::SHADER_FLOAT16_IN_FLOAT32,
    )
    .validate(&shader)
    .unwrap();
    let mut layout = Layouter::default();
    layout.update(shader.to_ctx()).unwrap();
    let bytes: u32 = shader
        .global_variables
        .iter()
        .filter(|(_, v)| v.space == AddressSpace::WorkGroup)
        .map(|(_, v)| layout[v.ty].size)
        .sum();
    assert_eq!(bytes, 9120);
}
#[test]
fn workgroup_bytes() {
    check_shader();
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    check_shader();
    let dir = PathBuf::from(
        env::args_os()
            .nth(1)
            .ok_or("Pass a coastal_distill --paired output directory")?,
    );
    let gpu = WgpuRenderDevice::new_or_fallback();
    let device = gpu.device().ok_or("No GPU")?;
    let queue = gpu.queue().ok_or("No GPU")?;
    println!("{}", gpu.adapter_summary());
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("paired"),
        source: wgpu::ShaderSource::Wgsl(include_str!("study.wgsl").into()),
    });
    let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        module: &module,
        label: None,
        entry_point: Some("paired"),
        layout: None,
        compilation_options: Default::default(),
        cache: None,
    });
    let size = 256 * 1024 * 9 * 4;
    let buffer = |usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let out = buffer(
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
    );
    // An unwritten value must fail even when the expected channel is zero
    // or would match a preceding alternative exactly.
    let poison = vec![0xff_u8; size as usize];
    let read = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    for name in [
        "rock_07",
        "bark_willow",
        "forrest_ground_01",
        "sandstone_blocks_04",
    ] {
        for mode in codec::MODES {
            let file = format!("{name}-{mode}.crs");
            let data = fs::read(dir.join(&file))?;
            let global = mode.ends_with("-global");
            let width: usize = if global { 1024 } else { 64 };
            let cells = width / 16;
            if data.len() != (1024 / width).pow(2u32) * BYTES {
                return Err("Truncated or oversized payload".into());
            }
            let tiles = data
                .chunks_exact(BYTES)
                .map(|p| {
                    if p[4] != u8::from(mode.starts_with("kan")) {
                        return None;
                    }
                    Tile::new(p).filter(|t| t.width == width)
                })
                .collect::<Option<Vec<_>>>()
                .ok_or("Unexpected packet")?;
            let raw = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                usage: wgpu::BufferUsages::STORAGE,
                contents: &data,
            });
            let entries = [&raw, &out]
                .into_iter()
                .enumerate()
                .map(|(binding, b)| wgpu::BindGroupEntry {
                    binding: binding as u32,
                    resource: b.as_entire_binding(),
                })
                .collect::<Vec<_>>();
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipe.get_bind_group_layout(0),
                entries: &entries,
            });
            queue.write_buffer(&out, 0, &poison);
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(
                    (tiles.len() as u32).div_ceil(6),
                    (cells * cells) as u32,
                    1,
                );
            }
            encoder.copy_buffer_to_buffer(&out, 0, &read, 0, size);
            queue.submit([encoder.finish()]);
            let slice = read.slice(..);
            slice.map_async(wgpu::MapMode::Read, |r| r.unwrap());
            device.poll(wgpu::PollType::wait_indefinitely())?;
            let mapped = slice.get_mapped_range()?;
            let values: &[f32] = bytemuck::cast_slice(&mapped);
            let mut peak = 0f32;
            for (i, pixel) in values.chunks_exact(9).enumerate() {
                let cell = i / 64 % (cells * cells);
                let expected = tiles[i / (cells * cells * 64)].sample(
                    cell % cells * 16 + 4 + i % 8,
                    cell / cells * 16 + 4 + i / 8 % 8,
                );
                for (a, b) in pixel.iter().zip(expected) {
                    let diff = (a - b).abs();
                    if !diff.is_finite() || diff > 5e-5 {
                        return Err(format!("{file} sample {i}: {a} vs {b}").into());
                    }
                    peak = peak.max(diff);
                }
            }
            println!("{file}: {} channel values, peak {peak:e}", values.len());
            drop(mapped);
            read.unmap();
        }
    }
    Ok(())
}

#[test]
fn rejects_bad_profile_or_nonfinite_coefficients() {
    let mut packet = [0; BYTES];
    packet[0..4].copy_from_slice(codec::MAGIC);
    packet[4..12].copy_from_slice(&[1, 6, 16, 8, 9, 1, 0, 0]);
    assert!(Tile::new(&packet).is_some());
    for off in [12, 604, 606, 622] {
        let mut copy = packet;
        copy[off + 1] = 0x7c;
        assert!(Tile::new(&copy).is_none());
    }
    for off in 0..12 {
        let mut copy = packet;
        copy[off] = 0xff;
        assert!(Tile::new(&copy).is_none());
    }
}
