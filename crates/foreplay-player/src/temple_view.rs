// SPDX-License-Identifier: MPL-2.0
//! Live Coastal Temple presentation. Fixed simulation ticks are decoupled
//! from redraws and from the sound card's sample rate.

use crate::temple_sound::TempleSound;
use bevy_math::Vec2;
use foreplay_player::{HydratedGameSession, PlayerRuntime};
use foreplay_render::temple_dispatch::{TEMPLE_SEED, TempleProfile, TempleRenderer};
use std::time::Instant;
use winit::keyboard::KeyCode;

const WIDTH: u32 = 640;
const HEIGHT: u32 = 360;

#[derive(Debug, Default)]
struct Controls {
    manual: bool,
    keys: [bool; 6],
    paused: bool,
    yaw: f32,
    mute: bool,
}

impl Controls {
    fn key(&mut self, code: KeyCode, pressed: bool) {
        use KeyCode::*;
        let index = match code {
            KeyW => 0,
            KeyA => 1,
            KeyS => 2,
            KeyD => 3,
            ArrowLeft => 4,
            ArrowRight => 5,
            _ => {
                if pressed {
                    match code {
                        Space => self.paused = !self.paused,
                        KeyR => {
                            self.manual = false;
                            self.paused = false;
                            self.keys = [false; 6];
                            self.yaw = 0.0;
                        }
                        KeyM => self.mute = !self.mute,
                        _ => {}
                    }
                }
                return;
            }
        };
        self.keys[index] = pressed;
        self.manual |= pressed && index < 4;
    }

    fn advance(&mut self, elapsed: f32) -> Option<Vec2> {
        let k = |i: usize| f32::from(u8::from(self.keys[i]));
        self.yaw = (self.yaw + (k(5) - k(4)) * elapsed * 0.8).clamp(-0.45, 0.45);
        self.manual.then(|| Vec2::new(k(3) - k(1), k(2) - k(0)))
    }
}

#[derive(Debug)]
pub(crate) struct TempleView {
    session: HydratedGameSession,
    sound: TempleSound,
    renderer: TempleRenderer,
    pipeline: wgpu::RenderPipeline,
    group: wgpu::BindGroup,
    controls: Controls,
    last: Instant,
    accumulated: f64,
}

impl TempleView {
    pub(crate) fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        session: HydratedGameSession,
        mute: bool,
    ) -> Result<Self, String> {
        let profile = TempleProfile::supported(device.limits().max_compute_workgroup_storage_size)
            .ok_or("Coastal Temple requires at least 16 KiB of compute workgroup storage")?;
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let renderer = TempleRenderer::new(device, profile, WIDTH, HEIGHT, TEMPLE_SEED)?;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Temple presentation"),
            source: wgpu::ShaderSource::Wgsl(include_str!("temple_present.wgsl").into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Temple presentation"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("present"),
                targets: &[Some(format.into())],
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &[
                        ("width", WIDTH.into()),
                        ("height", HEIGHT.into()),
                        ("srgb_attachment", f64::from(u8::from(format.is_srgb()))),
                    ],
                    ..Default::default()
                },
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Temple display pixels"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: renderer.rgba().as_entire_binding(),
            }],
        });
        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(error.to_string());
        }
        println!(
            "Coastal Temple | {profile:?} at {WIDTH}x{HEIGHT} | WASD walk, arrows orbit, R route, Space pause, M audio, Esc exit"
        );
        Ok(Self {
            session,
            sound: TempleSound::new(),
            renderer,
            pipeline,
            group,
            controls: Controls {
                mute,
                ..Default::default()
            },
            last: Instant::now(),
            accumulated: 0.0,
        })
    }

    pub(crate) fn key(&mut self, code: KeyCode, down: bool) {
        self.controls.key(code, down);
    }
    // Rehydrate the authored spawn instead of steering to an old waypoint
    // from a manual position that might be behind a pillar.
    pub(crate) fn restart(&mut self, scene: &foreplay_ir::IrScene) {
        self.session = HydratedGameSession::from_ir_scene(scene.clone());
        self.sound = TempleSound::new();
        self.accumulated = 0.0;
        self.last = Instant::now();
    }
    pub(crate) fn focus_lost(&mut self) {
        self.controls.keys = [false; 6];
    }

    pub(crate) fn draw(
        &mut self,
        runtime: &PlayerRuntime,
        output: &wgpu::Texture,
    ) -> Result<(), &'static str> {
        let device = runtime.render_device.device().ok_or("lost Temple GPU")?;
        let queue = runtime.render_device.queue().ok_or("lost Temple queue")?;
        let now = Instant::now();
        let elapsed = now.duration_since(self.last).as_secs_f64().min(0.1);
        self.last = now;
        let stick = self.controls.advance(elapsed as f32);
        self.session
            .temple_walk
            .as_mut()
            .ok_or("missing Temple walker")?
            .set_input(stick);
        if !self.controls.paused && !runtime.is_paused() {
            self.accumulated += elapsed * 120.0;
            while self.accumulated >= 1.0 {
                self.session.step_120hz();
                self.accumulated -= 1.0;
                if !self.controls.mute
                    && let Some(walk) = &self.session.temple_walk
                {
                    self.sound
                        .push(&runtime.audio_driver, walk, self.session.frame_count);
                }
            }
        }
        let uniforms = self
            .session
            .temple_frame(WIDTH, HEIGHT, self.controls.yaw)
            .ok_or("lost Temple walker")?;
        let mut encoder = device.create_command_encoder(&Default::default());
        self.renderer.encode(queue, &mut encoder, &uniforms, None)?;
        let view = output.create_view(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Temple to surface"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            let w = output.width() as f32;
            let h = output.height() as f32;
            let scale = (w / WIDTH as f32).min(h / HEIGHT as f32);
            let vw = (scale * WIDTH as f32).min(w);
            let vh = (scale * HEIGHT as f32).min(h);
            pass.set_viewport(0.5 * (w - vw), 0.5 * (h - vh), vw, vh, 0.0, 1.0);
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.group, &[]);
            pass.draw(0..3, 0..1);
        }
        queue.submit([encoder.finish()]);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temple_surface_has_correct_color_orientation_and_bars() {
        let session = HydratedGameSession::from_fscn_str(include_str!(
            "../../../templates/coastal-temple-island/coastal_temple_island.fscn"
        ))
        .unwrap();
        let runtime = PlayerRuntime::new(session.scene.clone());
        let (Some(device), Some(queue)) = (
            runtime.render_device.device(),
            runtime.render_device.queue(),
        ) else {
            eprintln!("No hardware surface adapter, skipping Temple presentation readback");
            return;
        };
        const PAD: u32 = 20;
        let size = wgpu::Extent3d {
            width: WIDTH,
            height: HEIGHT + PAD * 2,
            depth_or_array_layers: 1,
        };
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Temple presentation test"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let mut view = TempleView::new(device, format, session, true).unwrap();
        view.key(KeyCode::Space, true);
        view.draw(&runtime, &target).unwrap();
        assert_eq!(view.session.frame_count, 0);
        let displayed = u64::from(size.width * size.height * 4);
        let raw = view.renderer.rgba();
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: displayed + raw.size(),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(size.width * 4),
                    rows_per_image: Some(size.height),
                },
            },
            size,
        );
        encoder.copy_buffer_to_buffer(raw, 0, &readback, displayed, raw.size());
        queue.submit([encoder.finish()]);
        let slice = readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |result| result.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let data = slice.get_mapped_range().unwrap();
        let (shown, original) = data.split_at(displayed as usize);
        let padding = (PAD * WIDTH * 4) as usize;
        for bar in [&shown[..padding], &shown[shown.len() - padding..]] {
            assert!(bar.chunks_exact(4).all(|p| p == [0, 0, 0, 255]));
        }
        let image = &shown[padding..shown.len() - padding];
        assert!(original.chunks_exact(4).any(|p| p[0] > 100 && p[3] == 255));
        assert_eq!(image.len(), original.len());
        assert!(image.iter().zip(original).all(|(a, b)| a.abs_diff(*b) <= 1));
    }

    #[test]
    fn stick_release_pause_and_route() {
        let mut c = Controls::default();
        assert_eq!(c.advance(0.0), None);
        c.key(KeyCode::KeyW, true);
        c.key(KeyCode::ArrowLeft, true);
        assert_eq!(c.advance(1.0), Some(Vec2::NEG_Y));
        assert_eq!(c.yaw, -0.45);
        c.key(KeyCode::KeyW, false);
        assert_eq!(c.advance(0.0), Some(Vec2::ZERO));
        c.key(KeyCode::Space, true);
        c.key(KeyCode::Space, false);
        assert!(c.paused);
        c.key(KeyCode::KeyR, true);
        assert_eq!(c.advance(0.0), None);
        assert_eq!(c.yaw, 0.0);
        assert!(!c.paused);
    }
}
