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
            color += textureLoad(source, vec2<i32>(texel), 0) * f32(overlap.x * overlap.y);
        }
    }
    return color / f32(source_size.x * source_size.y);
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
            let slice = buffer.slice(..);
            let (sent, received) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |result| {
                sent.send(result).unwrap();
            });
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            received.recv().unwrap().unwrap();
            let pixel = slice.get_mapped_range().unwrap();
            for &channel in &pixel[..3] {
                assert!(channel.abs_diff(expected) <= 1, "{format:?}: {channel}");
            }
            assert_eq!(pixel[3], 85);
        }
    }
}
