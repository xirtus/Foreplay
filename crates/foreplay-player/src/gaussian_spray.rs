// SPDX-License-Identifier: MPL-2.0
//! Scene-space Gaussian spray for emitters that produce Neptune's live droplet packets.

use bevy_math::{Mat4, Vec3, Vec4};
use neptune::{
    FluidParticle, FluidSprayVolume, FluidSprayVolumeParams, vapor::FluidSprayVolumeFrame,
};
use wgpu::util::DeviceExt;

pub const MAX_GAUSSIAN_SPRAY_PACKETS: u32 = 8_192;

#[derive(Clone, Copy, Debug)]
pub struct GaussianSprayShadow<'a> {
    pub view: &'a wgpu::TextureView,
    pub sampler: &'a wgpu::Sampler,
    pub view_proj: Mat4,
}

#[derive(Debug)]
pub struct GaussianSprayDraw<'a> {
    pub packets: &'a [FluidParticle],
    pub depth: &'a wgpu::TextureView,
    pub target: &'a wgpu::TextureView,
    pub extent: wgpu::Extent3d,
    pub frame: &'a FluidSprayVolumeFrame,
    pub time_s: f32,
    pub params: FluidSprayVolumeParams,
    pub shadow: Option<GaussianSprayShadow<'a>>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GaussianSprayReceipt {
    pub accepted_packets: usize,
    pub dropped_packets: usize,
    pub direct_sun: bool,
}

struct BoundSprayVolume {
    volume: FluidSprayVolume,
    depth: wgpu::TextureView,
    extent: wgpu::Extent3d,
    shadow: Option<(wgpu::TextureView, wgpu::Sampler)>,
}

/// Bounded native spray submission. Batch all emitters with shared lighting into one packet slice.
/// Each instance may draw once per queue submission because its buffers use queue writes.
pub struct GaussianSprayPass {
    format: wgpu::TextureFormat,
    capacity: usize,
    packets: Vec<FluidParticle>,
    packet_buffer: wgpu::Buffer,
    alive_buffer: wgpu::Buffer,
    indirect_args: wgpu::Buffer,
    bound: Option<BoundSprayVolume>,
}

impl std::fmt::Debug for GaussianSprayPass {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GaussianSprayPass")
            .field("format", &self.format)
            .field("capacity", &self.capacity)
            .finish_non_exhaustive()
    }
}

impl GaussianSprayPass {
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat, capacity: u32) -> Self {
        let capacity = capacity.clamp(1, MAX_GAUSSIAN_SPRAY_PACKETS);
        let packet_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Gaussian spray packets"),
            size: u64::from(capacity) * size_of::<FluidParticle>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let alive: Vec<_> = (0..capacity).collect();
        let alive_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Gaussian spray packet indices"),
            contents: bytemuck::cast_slice(&alive),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let indirect_args = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Gaussian spray packet count"),
            contents: bytemuck::bytes_of(&[6u32, 0, 0, 0]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        Self {
            format,
            capacity: capacity as usize,
            packets: Vec::with_capacity(capacity as usize),
            packet_buffer,
            alive_buffer,
            indirect_args,
            bound: None,
        }
    }

    /// Composite onto the current HDR target using the scene depth and world-space sun.
    pub fn draw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        draw: GaussianSprayDraw<'_>,
    ) -> GaussianSprayReceipt {
        let mut receipt = GaussianSprayReceipt {
            dropped_packets: draw.packets.len(),
            ..Default::default()
        };
        if !valid_frame(draw.frame)
            || !draw.time_s.is_finite()
            || draw.extent.width == 0
            || draw.extent.height == 0
            || draw.extent.depth_or_array_layers != 1
        {
            return receipt;
        }
        self.packets.clear();
        self.packets.extend(
            draw.packets
                .iter()
                .take(self.capacity)
                .copied()
                .filter(valid_packet),
        );
        if self.packets.is_empty() {
            return receipt;
        }

        let (frame, params, direct_sun) = validated_lighting(*draw.frame, draw.params);
        let bound = self.bound.get_or_insert_with(|| BoundSprayVolume {
            volume: FluidSprayVolume::new(
                device,
                &self.packet_buffer,
                &self.alive_buffer,
                self.format,
                draw.extent.width,
                draw.extent.height,
                draw.depth,
            ),
            depth: draw.depth.clone(),
            extent: draw.extent,
            shadow: None,
        });
        if bound.depth != *draw.depth || bound.extent != draw.extent {
            bound
                .volume
                .resize(device, draw.extent.width, draw.extent.height, draw.depth);
            bound.depth = draw.depth.clone();
            bound.extent = draw.extent;
        }
        if let Some(shadow) = draw
            .shadow
            .filter(|shadow| direct_sun && shadow.view_proj.is_finite())
        {
            let transform = shadow.view_proj.to_cols_array_2d();
            if bound
                .shadow
                .as_ref()
                .is_some_and(|(view, sampler)| view == shadow.view && sampler == shadow.sampler)
            {
                bound.volume.update_shadow_matrix(transform);
            } else {
                bound.volume.set_shadow_map(
                    device,
                    draw.depth,
                    shadow.view,
                    shadow.sampler,
                    transform,
                );
                bound.shadow = Some((shadow.view.clone(), shadow.sampler.clone()));
            }
        } else if bound.shadow.is_some() {
            // The pinned Neptune API retains the depth binding. Its composite skips
            // comparison sampling outside the light frustum.
            let outside_shadow = Mat4::from_cols(
                Vec4::ZERO,
                Vec4::ZERO,
                Vec4::ZERO,
                Vec4::new(2.0, 0.0, 0.0, 1.0),
            );
            bound
                .volume
                .update_shadow_matrix(outside_shadow.to_cols_array_2d());
        }
        bound.volume.params = params;
        bound.volume.set_time_s(draw.time_s);
        queue.write_buffer(&self.packet_buffer, 0, bytemuck::cast_slice(&self.packets));
        queue.write_buffer(
            &self.indirect_args,
            0,
            bytemuck::bytes_of(&[6u32, self.packets.len() as u32, 0, 0]),
        );
        bound
            .volume
            .encode(queue, encoder, &self.indirect_args, &frame, draw.target);
        receipt.accepted_packets = self.packets.len();
        receipt.dropped_packets -= receipt.accepted_packets;
        receipt.direct_sun = direct_sun;
        receipt
    }
}

fn valid_packet(packet: &FluidParticle) -> bool {
    packet.is_alive()
        && packet.kind_seed[0] <= 5
        && packet.is_finite()
        && packet.age() >= 0.0
        && packet.age() < packet.max_lifetime_s()
        && packet.size() > 0.0
        && packet.color_alpha[3] > 0.0
}

fn valid_frame(frame: &FluidSprayVolumeFrame) -> bool {
    Mat4::from_cols_array_2d(&frame.view_proj).is_finite()
        && Mat4::from_cols_array_2d(&frame.inv_view_proj).is_finite()
        && Mat4::from_cols_array_2d(&frame.sun_view_proj).is_finite()
        && [
            frame.cam_pos,
            frame.cam_right,
            frame.cam_up,
            frame.cam_forward,
        ]
        .into_iter()
        .flatten()
        .all(f32::is_finite)
        && frame.sun_depth_range_m.is_finite()
        && frame.sun_depth_range_m > 0.0
        && frame.near.is_finite()
        && frame.near > 0.0
        && frame.far.is_finite()
        && frame.far > frame.near
}

fn validated_lighting(
    mut frame: FluidSprayVolumeFrame,
    mut params: FluidSprayVolumeParams,
) -> (FluidSprayVolumeFrame, FluidSprayVolumeParams, bool) {
    let sun = Vec3::from_array(frame.sun_dir)
        .try_normalize()
        .filter(|direction| direction.y > 0.0);
    let radiance = Vec3::from_array(params.sun_radiance);
    let direct_sun = sun.is_some()
        && radiance.is_finite()
        && radiance.min_element() >= 0.0
        && radiance.max_element() > 0.0;
    frame.sun_dir = sun.unwrap_or(Vec3::Y).to_array();
    if direct_sun {
        params.rainbow_intensity = params.rainbow_intensity.max(0.0).min(8.0);
    } else {
        params.sun_radiance = [0.0; 3];
        params.rainbow_intensity = 0.0;
        params.glory_intensity = 0.0;
        params.sun_shaft_intensity = 0.0;
    }
    (frame, params, direct_sun)
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_core::causal_field::f16_bits_to_f32;
    use neptune::{FluidParticleEmitter, particles::build_initial_fluid_particles};

    const SIZE: wgpu::Extent3d = wgpu::Extent3d {
        width: 192,
        height: 128,
        depth_or_array_layers: 1,
    };
    const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
    const CENTER: Vec3 = Vec3::new(0.0, 2.0, -10.0);

    #[allow(deprecated)] // bevy_math reexports the projection API; Mat4 exposes its view builder.
    fn camera(sun: Vec3) -> FluidSprayVolumeFrame {
        let eye = Vec3::new(0.0, CENTER.y, 0.0);
        let projection = bevy_math::proj::perspective(
            55.0_f32.to_radians(),
            SIZE.width as f32 / SIZE.height as f32,
            0.2,
            80.0,
        );
        let view_proj = projection * Mat4::look_at_rh(eye, CENTER, Vec3::Y);
        let sun_view_proj = bevy_math::proj::orthographic(-10.0, 10.0, -10.0, 10.0, 0.5, 65.5)
            * Mat4::look_at_rh(CENTER + sun * 30.0, CENTER, Vec3::Y);
        FluidSprayVolumeFrame {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: view_proj.inverse().to_cols_array_2d(),
            sun_view_proj: sun_view_proj.to_cols_array_2d(),
            sun_depth_range_m: 65.0,
            cam_pos: eye.to_array(),
            cam_right: Vec3::X.to_array(),
            cam_up: Vec3::Y.to_array(),
            cam_forward: Vec3::NEG_Z.to_array(),
            sun_dir: sun.to_array(),
            near: 0.2,
            far: 80.0,
        }
    }

    fn texture(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        usage: wgpu::TextureUsages,
    ) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Gaussian spray fixture texture"),
            size: SIZE,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
    }

    fn read_pixels(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
    ) -> Vec<[f32; 3]> {
        let row = SIZE.width * 8;
        assert_eq!(row % wgpu::COPY_BYTES_PER_ROW_ALIGNMENT, 0);
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Gaussian spray fixture readback"),
            size: u64::from(row) * u64::from(SIZE.height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(SIZE.height),
                },
            },
            SIZE,
        );
        queue.submit([encoder.finish()]);
        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        rx.recv().unwrap().unwrap();
        slice
            .get_mapped_range()
            .unwrap()
            .chunks_exact(8)
            .map(|pixel| {
                [0, 2, 4].map(|offset| {
                    f16_bits_to_f32(u16::from_le_bytes([pixel[offset], pixel[offset + 1]]))
                })
            })
            .collect()
    }

    fn peak_delta(a: &[[f32; 3]], b: &[[f32; 3]]) -> f32 {
        a.iter()
            .zip(b)
            .flat_map(|(p, q)| [0, 1, 2].map(|i| (p[i] - q[i]).abs()))
            .fold(0.0, f32::max)
    }

    fn spray_snapshot(count: u32, emitter: FluidParticleEmitter) -> Vec<FluidParticle> {
        let mut packets = build_initial_fluid_particles(count, &[emitter], CENTER.y - 1.0);
        for packet in &mut packets {
            let age = 0.10 + 0.16 * ((packet.seed() & 255) as f32 / 255.0);
            let position = Vec3::from_array(packet.position())
                + Vec3::from_array(packet.velocity()) * age
                - Vec3::Y * (4.905 * age * age);
            packet.pos_age = [position.x, position.y, position.z, age];
        }
        packets
    }

    fn save_capture(name: &str, pixels: &[[f32; 3]]) {
        let Some(directory) = std::env::var_os("FOREPLAY_GAUSSIAN_SPRAY_CAPTURE_DIR") else {
            return;
        };
        let directory = std::path::PathBuf::from(directory);
        std::fs::create_dir_all(&directory).unwrap();
        let bytes: Vec<_> = pixels
            .iter()
            .flat_map(|pixel| {
                pixel.map(|channel| {
                    let mapped = 1.0 - (-channel.max(0.0) * 1.8).exp();
                    (mapped.powf(1.0 / 2.2) * 255.0).round() as u8
                })
            })
            .collect();
        image::save_buffer(
            directory.join(name),
            &bytes,
            SIZE.width,
            SIZE.height,
            image::ColorType::Rgb8,
        )
        .unwrap();
    }

    #[test]
    fn gaussian_spray_rejects_night_or_nonfinite_direct_sun() {
        let mut frame = camera(Vec3::new(0.6, 0.3, 0.7).normalize());
        frame.sun_dir = [3.0, 2.0, 4.0];
        let (normalized, _, active) = validated_lighting(frame, FluidSprayVolumeParams::default());
        assert!(active);
        assert!(Vec3::from_array(normalized.sun_dir).is_normalized());
        for sun_dir in [[0.0; 3], [0.0, -1.0, 0.0], [f32::NAN, 1.0, 0.0]] {
            frame.sun_dir = sun_dir;
            let (_, params, active) = validated_lighting(frame, FluidSprayVolumeParams::default());
            assert!(!active);
            assert_eq!(params.rainbow_intensity, 0.0);
            assert_eq!(params.sun_radiance, [0.0; 3]);
        }
    }

    #[test]
    fn gaussian_spray_neptune_burst_and_wake_follow_angle_density_and_occlusion() {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pollster::block_on(instance.request_adapter(&Default::default()))
            .expect("Neptune spray adapter");
        let backend = adapter.get_info().backend;
        let (device, queue) = pollster::block_on(adapter.request_device(&Default::default()))
            .expect("Neptune spray device");
        let target = texture(
            &device,
            HDR,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        );
        let depth = texture(
            &device,
            wgpu::TextureFormat::Depth32Float,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let shadow = texture(
            &device,
            wgpu::TextureFormat::Depth32Float,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let target_view = target.create_view(&Default::default());
        let depth_view = depth.create_view(&Default::default());
        let shadow_view = shadow.create_view(&Default::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let mut pass = GaussianSprayPass::new(&device, HDR, 512);
        let mut splash = FluidParticleEmitter::wade_splash(CENTER.to_array(), [1.2, 0.6], 5.6, 1.6);
        splash.size_life_bias[0] = 0.31;
        let mut wake = FluidParticleEmitter::surf_roller(
            CENTER.to_array(),
            [2.5, 0.20, 0.35],
            [0.8, 0.2, 0.15],
            11.0,
            0.45,
        );
        wake.size_life_bias[0] = 0.20;
        // Average post-ejection ages clear Neptune's spawn envelope. Unadvanced seeds have zero thickness.
        let dense = spray_snapshot(360, splash);
        let sparse = spray_snapshot(36, wake);
        let bow = 42.0_f32.to_radians();
        let aligned = camera(Vec3::new(bow.sin(), 0.08, bow.cos()).normalize());
        let outside = camera(Vec3::new(0.03, 0.2, -1.0).normalize());

        let mut render = |packets: &[FluidParticle],
                          frame: &FluidSprayVolumeFrame,
                          gain,
                          depth_clear,
                          shadowed,
                          direct| {
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let _clear = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &target_view,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                        depth_slice: None,
                        resolve_target: None,
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(depth_clear),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
            }
            if shadowed {
                let _clear = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &shadow_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(0.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
            }
            let receipt = pass.draw(
                &device,
                &queue,
                &mut encoder,
                GaussianSprayDraw {
                    packets,
                    depth: &depth_view,
                    target: &target_view,
                    extent: SIZE,
                    frame,
                    time_s: 0.5,
                    params: FluidSprayVolumeParams {
                        rainbow_intensity: gain,
                        glory_intensity: 0.0,
                        sun_shaft_intensity: 0.0,
                        sun_radiance: if direct { [1.4, 1.3, 1.2] } else { [0.0; 3] },
                        ..Default::default()
                    },
                    shadow: shadowed.then_some(GaussianSprayShadow {
                        view: &shadow_view,
                        sampler: &sampler,
                        view_proj: Mat4::from_cols_array_2d(&frame.sun_view_proj),
                    }),
                },
            );
            queue.submit([encoder.finish()]);
            assert_eq!(receipt.accepted_packets, packets.len());
            read_pixels(&device, &queue, &target)
        };

        let dense_on = render(&dense, &aligned, 1.35, 1.0, false, true);
        let dense_off = render(&dense, &aligned, 0.0, 1.0, false, true);
        let sparse_on = render(&sparse, &aligned, 1.35, 1.0, false, true);
        let sparse_off = render(&sparse, &aligned, 0.0, 1.0, false, true);
        let outside_on = render(&dense, &outside, 1.35, 1.0, false, true);
        let outside_off = render(&dense, &outside, 0.0, 1.0, false, true);
        let buried_on = render(&dense, &aligned, 1.35, 0.2, false, true);
        let empty = render(&[], &aligned, 1.35, 1.0, false, true);
        let shadow_on = render(&dense, &aligned, 1.35, 1.0, true, true);
        let shadow_off = render(&dense, &aligned, 0.0, 1.0, true, true);
        let unbound = render(&dense, &aligned, 1.35, 1.0, false, true);
        let night_on = render(&dense, &aligned, 1.35, 1.0, false, false);
        let night_off = render(&dense, &aligned, 0.0, 1.0, false, false);
        let wake_repeat = render(&sparse, &aligned, 0.0, 1.0, false, true);
        let measured = [
            peak_delta(&dense_on, &dense_off),
            peak_delta(&sparse_on, &sparse_off),
            peak_delta(&outside_on, &outside_off),
            peak_delta(&buried_on, &empty),
            peak_delta(&shadow_on, &shadow_off),
            peak_delta(&night_on, &night_off),
        ];
        eprintln!(
            "Gaussian spray {backend:?} HDR peak delta burst/wake/off-angle/depth/shadow/no-sun {measured:?}; wake repeat {:.8}",
            peak_delta(&sparse_off, &wake_repeat)
        );
        assert!(measured[0] > 0.10);
        assert!(measured[1] > 0.001 && measured[1] > 2.0 * peak_delta(&sparse_off, &wake_repeat));
        // Additive Gaussian raster scheduling can change half-float rounding. Compare
        // rejection to the aligned signal and keep scene-depth suppression exact.
        assert!(measured[2] < 0.06 * measured[0]);
        assert_eq!(measured[3], 0.0);
        assert!(measured[4] < 0.02 * measured[0] && measured[5] < 0.02 * measured[0]);
        assert!(peak_delta(&unbound, &dense_on) < 0.06 * measured[0]);
        save_capture("burst.png", &dense_on);
        save_capture("wake.png", &sparse_on);
        save_capture("burst-no-bow.png", &dense_off);
        save_capture("wake-no-bow.png", &sparse_off);
    }
}
