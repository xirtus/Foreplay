// SPDX-License-Identifier: MIT
//! Neptune's waterfall on the benchmark's existing valley and waterfall footprint.
//!
//! The nappe and microdroplets follow Neptune's analytic ribbons. The spray is
//! stepped and compacted by Neptune's persistent GPU particle solver.

use bevy_math::{Mat4, Vec3};
use neptune::lip_extractor::GpuLipSegment;
use neptune::particles::{
    FluidParticleEmitter, FluidParticlesConfig, FluidParticlesGpu, FluidParticlesNiagaraParams,
    FluidParticlesStats,
};
use neptune::waterfall::{
    FluidWaterfallStreaksCamera, FluidWaterfallStreaksConfig, FluidWaterfallStreaksGpu,
};

use crate::app::neptune_depth::{ForwardDepth, forward_view_proj};
use crate::engine::mat4::CameraState;
use crate::scene::terrain::{headwaters, valley};

const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const POOL_LEVEL: f32 = 0.0;
const GRAVITY: f32 = 9.81;
const LIP_COUNT: u32 = 16;
const PARTICLE_COUNT: u32 = 4_096;
const STREAK_COUNT: u32 = 65_536;

pub(crate) struct NeptuneFalls {
    ribbons: FluidWaterfallStreaksGpu,
    particles: FluidParticlesGpu,
    depth: ForwardDepth,
    bound_depth: Option<wgpu::TextureView>,
}

pub(crate) struct FallsFrame<'a> {
    pub camera: &'a CameraState,
    pub sun_direction: [f32; 3],
    pub elapsed_s: f32,
    pub width: u32,
    pub height: u32,
    pub opaque_color: &'a wgpu::TextureView,
    pub reverse_depth: &'a wgpu::TextureView,
    pub hdr: &'a wgpu::TextureView,
}

/// Sample the existing crest across its full cross section. The benchmark
/// stores the sill at z=0, with downstream flow along +z into the plunge pool.
fn lip_segments() -> Vec<GpuLipSegment> {
    let crest = headwaters::channel(0.0);
    let span = (2.0 * crest.width) as f32;
    let segment_width = span / LIP_COUNT as f32;
    let fall_time = (2.0 * (crest.level as f32 - POOL_LEVEL) / GRAVITY).sqrt();
    (0..LIP_COUNT)
        .map(|segment| {
            let x = crest.center as f32 - span * 0.5 + (segment as f32 + 0.5) * segment_width;
            let y = crest.level as f32;
            let depth = (y - valley::valley_height(f64::from(x), 0.0) as f32).max(0.05);
            let speed = crest.speed as f32;
            GpuLipSegment {
                pos_q: [x, y, 0.0, depth * speed],
                vel_tau: [0.0, 0.0, speed, fall_time],
                outward_meta: [0.0, 1.0, segment_width, depth],
            }
        })
        .collect()
}

fn spray_emitters(lips: &[GpuLipSegment]) -> [FluidParticleEmitter; 5] {
    let crest = headwaters::channel(0.0);
    let middle = &lips[lips.len() / 2];
    let impact_z = middle.pos_q[2] + middle.vel_tau[2] * middle.vel_tau[3];
    let mut stream = FluidParticleEmitter::waterfall_sheet_stream(
        [crest.center as f32, crest.level as f32 - 0.22, 0.08],
        [crest.width as f32, 0.13, 0.10],
        [0.0, -0.08, 1.0],
        1.6,
        2.4,
        0.10,
    );
    stream.extent_spread[3] = 0.4;
    stream.size_life_bias = [0.11, 1.8, 3.0, 0.09];

    let pool_emitters = [-0.72, -0.24, 0.24, 0.72].map(|span_fraction| {
        let x = (crest.center + crest.width * span_fraction) as f32;
        let mut emitter = FluidParticleEmitter::plunge_pool_boil(
            [x, POOL_LEVEL + 0.16, impact_z],
            0.65,
            1.8,
            0.67,
        );
        emitter.size_life_bias = [0.28, 0.9, 2.0, 0.67];
        emitter
    });
    let [left, left_inner, right_inner, right] = pool_emitters;
    [stream, left, left_inner, right_inner, right]
}

impl NeptuneFalls {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Result<Self, String> {
        let lips = lip_segments();
        let ribbons_config = FluidWaterfallStreaksConfig {
            color_format: COLOR_FORMAT,
            depth_format: DEPTH_FORMAT,
            droplet_count: STREAK_COUNT,
            max_lip_segments: LIP_COUNT,
            max_fall_tau_s: 1.95,
            max_streak_width_px: 1.8,
            sparkle_intensity: 0.72,
            ..Default::default()
        };
        let mut ribbons = FluidWaterfallStreaksGpu::new(device, ribbons_config)
            .map_err(|error| format!("Neptune waterfall ribbons: {error}"))?;
        ribbons.upload_lip_segments(queue, &lips);
        let particles_config = FluidParticlesConfig {
            particle_count: PARTICLE_COUNT,
            water_level_y: POOL_LEVEL,
            wind_velocity: [0.36, 0.0, 0.15],
            droplet_drag: 0.38,
            ..Default::default()
        };
        let mut particles =
            FluidParticlesGpu::new(device, particles_config, &spray_emitters(&lips))
                .with_render_pipeline(device, COLOR_FORMAT, DEPTH_FORMAT);
        particles.set_niagara_params(FluidParticlesNiagaraParams {
            mist_max_radius_m: 0.85,
        });
        // This central chute falls clear of the cliff. The library's emitter
        // preset would otherwise invent two collision shelves in midair.
        particles.set_rock_ledges(&[]);
        particles.update_lip_segments(queue, &lips);
        // Deterministically populate both the full 16 m fall and its impact spray
        // before the first capture. Subsequent steps use each frame's actual dt.
        particles.step_substeps(device, queue, 1.0 / 60.0, 180);

        Ok(Self {
            ribbons,
            particles,
            depth: ForwardDepth::new(device),
            bound_depth: None,
        })
    }

    pub(crate) fn encode_step(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        dt: f32,
    ) {
        if dt.is_finite() && dt > 0.0 {
            self.particles.upload_uniforms(queue, dt);
            self.particles.encode_step(encoder);
        }
    }

    pub(crate) fn encode_draw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        frame: FallsFrame<'_>,
    ) {
        let (scene_depth, draw_depth) = self.depth.prepare(
            device,
            encoder,
            frame.reverse_depth,
            frame.width,
            frame.height,
        );
        if self.bound_depth.as_ref() != Some(scene_depth) {
            if let Some(render_pass) = self.particles.render_pass_mut() {
                render_pass.set_scene_depth_view(device, Some(scene_depth));
            }
            self.bound_depth = Some(scene_depth.clone());
        }
        let view_proj = forward_view_proj(&frame.camera.view_proj_reversed_z);
        let camera = FluidWaterfallStreaksCamera {
            view_proj,
            inv_view_proj: Mat4::from_cols_array_2d(&view_proj)
                .inverse()
                .to_cols_array_2d(),
            camera_pos: frame.camera.eye.map(|v| v as f32),
            sun_dir: frame.sun_direction,
            viewport_w: frame.width,
            viewport_h: frame.height,
            time_s: frame.elapsed_s,
            water_level_y: POOL_LEVEL,
            exposure: 1.0,
            near_plane: frame.camera.near as f32,
            far_plane: frame.camera.far as f32,
        };
        self.ribbons.render_nappe(
            device,
            queue,
            encoder,
            &camera,
            frame.opaque_color,
            scene_depth,
            frame.hdr,
            None,
        );
        self.ribbons.render_streaks(
            device,
            queue,
            encoder,
            &camera,
            scene_depth,
            frame.hdr,
            None,
        );
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Neptune waterfall spray"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: frame.hdr,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: draw_depth,
                depth_ops: None,
                stencil_ops: None,
            }),
            ..Default::default()
        });
        let forward = Vec3::from_array(frame.camera.forward.map(|v| v as f32));
        let right = forward.cross(Vec3::Y).normalize_or_zero();
        let up = right.cross(forward);
        self.particles.encode_draw(
            &mut pass,
            queue,
            view_proj,
            right.to_array(),
            up.to_array(),
            frame.sun_direction,
            COLOR_FORMAT,
            DEPTH_FORMAT,
        );
    }

    pub(crate) fn stats(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<FluidParticlesStats, String> {
        self.particles
            .readback_stats(device, queue)
            .map_err(|error| format!("Neptune waterfall particles: {error}"))
    }

    pub(crate) fn allocated_simulation_bytes(&self) -> usize {
        self.particles.allocated_vram_bytes() + self.ribbons.allocated_vram_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waterfall_lips_meet_shared_sill_and_plunge_pool() {
        let crest = headwaters::channel(0.0);
        let lips = lip_segments();
        let width = lips.iter().map(|lip| lip.outward_meta[2]).sum::<f32>();
        assert!((width - 2.0 * crest.width as f32).abs() < 1e-5);
        for lip in lips {
            let [x, y, z, discharge] = lip.pos_q;
            let time = lip.vel_tau[3];
            let impact_z = z + time * lip.vel_tau[2];
            assert!((y - crest.level as f32).abs() < 1e-5);
            assert!((y - 0.5 * GRAVITY * time * time - POOL_LEVEL).abs() < 1e-5);
            assert!(discharge > 0.0 && impact_z > 0.0);
            assert!(valley::valley_height(f64::from(x), f64::from(impact_z)) < 0.0);
        }
    }
}
