// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

const DOWNSAMPLE_WGSL: &str = r#"
@group(0) @binding(0) var source: texture_2d<f32>;

@vertex
fn fullscreen_triangle(@builtin(vertex_index) vertex_index: u32) -> @builtin(position) vec4<f32> {
    let positions = array(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    return vec4(positions[vertex_index], 0.0, 1.0);
}

fn mip_finite_f32(v: f32) -> f32 {
    return select(0.0, v, (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u);
}

fn mip_finite_vec4(v: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        mip_finite_f32(v.x),
        mip_finite_f32(v.y),
        mip_finite_f32(v.z),
        mip_finite_f32(v.w),
    );
}

@fragment
fn downsample(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let source_size = textureDimensions(source);
    let dest_size = max(source_size / 2u, vec2(1u));
    let pixel = vec2<u32>(position.xy);

    // Express the box in source texels scaled by dest_size. This includes the
    // last row and column for odd-sized levels and preserves their area.
    let box_start = pixel * source_size;
    let box_end = (pixel + 1u) * source_size;
    let first = box_start / dest_size;
    let last = (box_end + dest_size - 1u) / dest_size;
    var color = vec4(0.0);
    for (var y = first.y; y < last.y; y++) {
        for (var x = first.x; x < last.x; x++) {
            let texel = vec2(x, y);
            let edge_start = max(texel * dest_size, box_start);
            let edge_end = min((texel + 1u) * dest_size, box_end);
            let overlap = edge_end - edge_start;
            let sample = mip_finite_vec4(textureLoad(source, vec2<i32>(texel), 0));
            color += sample * f32(overlap.x * overlap.y);
        }
    }
    let denom = max(f32(source_size.x * source_size.y), 1.0);
    return mip_finite_vec4(color / denom);
}
"#;

/// Fill existing mip levels through the main render encoder. Sampling and
/// rendering to the sRGB format handles transfer conversion on the GPU.
pub(crate) fn encode<'a>(
    device: &wgpu::Device,
    encoder: &mut wgpu::CommandEncoder,
    textures: impl Iterator<Item = &'a wgpu::Texture>,
) {
    let mut textures = textures
        .filter(|texture| texture.mip_level_count() > 1)
        .peekable();
    if textures.peek().is_none() {
        return;
    }
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("Persona material mip shader"),
        source: wgpu::ShaderSource::Wgsl(DOWNSAMPLE_WGSL.into()),
    });
    let mut color_pipeline = None;
    let mut data_pipeline = None;
    for texture in textures {
        let format = texture.format();
        let slot = if format.is_srgb() {
            &mut color_pipeline
        } else {
            &mut data_pipeline
        };
        let pipeline = slot.get_or_insert_with(|| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("Persona material mip pipeline"),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("fullscreen_triangle"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("downsample"),
                    compilation_options: Default::default(),
                    targets: &[Some(format.into())],
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        });
        let layout = pipeline.get_bind_group_layout(0);
        let view = |level| {
            texture.create_view(&wgpu::TextureViewDescriptor {
                base_mip_level: level,
                mip_level_count: Some(1),
                ..Default::default()
            })
        };
        let mut previous = view(0);
        for level in 1..texture.mip_level_count() {
            let current = view(level);
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Persona previous material mip"),
                layout: &layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&previous),
                }],
            });
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Persona material downsample"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &current,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.draw(0..3, 0..1);
            drop(pass);
            previous = current;
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn gpu_mip_averages_odd_edge_and_respects_srgb() {
        let gpu = crate::WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (gpu.device(), gpu.queue()) else {
            return;
        };
        for (format, expected) in [
            (wgpu::TextureFormat::Rgba8Unorm, 85_u8),
            (wgpu::TextureFormat::Rgba8UnormSrgb, 156_u8),
        ] {
            let size = wgpu::Extent3d {
                width: 3,
                height: 1,
                depth_or_array_layers: 1,
            };
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Odd-width Persona material fixture"),
                size,
                mip_level_count: 2,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            queue.write_texture(
                texture.as_image_copy(),
                &[0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 0],
                wgpu::TexelCopyBufferLayout::default(),
                size,
            );
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Persona mip pixel readback"),
                size: 4,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut encoder = device.create_command_encoder(&Default::default());
            super::encode(device, &mut encoder, std::iter::once(&texture));
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    mip_level: 1,
                    ..texture.as_image_copy()
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &buffer,
                    layout: wgpu::TexelCopyBufferLayout::default(),
                },
                wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
            queue.submit(Some(encoder.finish()));
            let pixel: [u8; 4] = crate::persona_skin_eye_gpu::map_buffer_read_pod_checked(
                device, &buffer,
            )
            .expect("Idle-safe Persona material mip readback must succeed");
            for &channel in &pixel[..3] {
                assert!(channel.abs_diff(expected) <= 1, "{format:?}: {channel}");
            }
            assert_eq!(pixel[3], 85);
        }
    }

    #[test]
    fn gpu_mip_strict_webgpu_limits_default_and_non_finite_hdr_guard() {
        let instance = wgpu::Instance::default();
        let Ok(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        else {
            return;
        };
        let Ok((device, queue)) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("persona_mip_strict_limits_dev"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                ..Default::default()
            }))
        else {
            return;
        };

        let size = wgpu::Extent3d {
            width: 2,
            height: 2,
            depth_or_array_layers: 1,
        };
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Persona HDR mip non-finite fixture"),
            size,
            mip_level_count: 2,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });

        // IEEE-754 binary16 bit patterns: 0.0=0x0000, 1.0=0x3C00, 2.0=0x4000, 4.0=0x4400,
        // 6.0=0x4600, qNaN=0x7E00, +Inf=0x7C00, -Inf=0xFC00.
        let texels: [[u16; 4]; 4] = [
            [0x4000, 0x4400, 0x4600, 0x3C00],
            [0x7E00, 0x7C00, 0xFC00, 0x3C00],
            [0x4000, 0x4400, 0x4600, 0x3C00],
            [0x0000, 0x0000, 0x0000, 0x3C00],
        ];
        queue.write_texture(
            texture.as_image_copy(),
            bytemuck::cast_slice(&texels),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(16),
                rows_per_image: Some(2),
            },
            size,
        );

        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Persona HDR mip readback"),
            size: 8,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut encoder = device.create_command_encoder(&Default::default());
        super::encode(&device, &mut encoder, std::iter::once(&texture));
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                mip_level: 1,
                ..texture.as_image_copy()
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(256),
                    rows_per_image: Some(1),
                },
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));

        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "Strict wgpu::Limits::default Persona material mip validation failed: {err:?}"
        );

        let raw: [u16; 4] =
            crate::persona_skin_eye_gpu::map_buffer_read_pod_checked(&device, &buffer)
                .expect("Idle-safe Persona HDR mip readback must succeed");
        let rgba = raw.map(crate::gpu_scratch::f16_bits_to_f32);
        assert!(
            rgba.iter().all(|c| c.is_finite()),
            "Poisoned NaN/Inf texels must produce finite mip output: {rgba:?}"
        );
        assert!((rgba[0] - 1.0).abs() < 0.05, "expected R~1.0, got {}", rgba[0]);
        assert!((rgba[1] - 2.0).abs() < 0.05, "expected G~2.0, got {}", rgba[1]);
        assert!((rgba[2] - 3.0).abs() < 0.05, "expected B~3.0, got {}", rgba[2]);
    }
}
