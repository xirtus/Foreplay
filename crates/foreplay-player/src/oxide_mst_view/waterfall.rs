// SPDX-License-Identifier: MPL-2.0
//! The inlet rapids use Neptune's detached nappes and ballistic streak renderer.
//! The scene supplies crest positions, discharge and the first ground/pool contact.

use super::super::{
    DEPTH_FORMAT, HDR_FORMAT, OxideCollisionWorld, mat4_look_at_rh, mat4_orthographic_rh,
};
use bevy_math::{Mat4, Vec2, Vec3};
use neptune::{
    FluidParticle, FluidParticleEmitter, FluidSprayVolume, FluidSprayVolumeParams,
    FluidWaterfallStreaksCamera, FluidWaterfallStreaksConfig, FluidWaterfallStreaksGpu,
    GpuLipSegment, particles::build_initial_fluid_particles, vapor::FluidSprayVolumeFrame,
    waterfall::WATERFALL_GRAVITY_MPS2,
};
use std::cell::RefCell;
use wgpu::util::DeviceExt;

const CENTER: Vec3 = Vec3::new(-63.0, 5.5, 47.5);
const VISIBLE_RADIUS_M: f32 = 112.0;
const RISE_OVER_INLET_M: f32 = 0.08;
pub(super) const APRON_BOUNDS: [f32; 4] = [-54.8, 47.4, 14.0, 11.0];

pub(in crate::oxide_mst_view) const FALL_LOOKOUT: Vec3 = Vec3::new(-74.0, 7.4, 54.0);
pub(in crate::oxide_mst_view) const FALL_POOL: Vec3 = Vec3::new(-35.0, 0.6, 52.0);
pub(in crate::oxide_mst_view) const FALL_YAW: f32 = -0.96;
pub(in crate::oxide_mst_view) const FALL_CAPTURE: (Vec3, Vec3, f32) = (
    Vec3::new(-30.0, 2.65, 56.0),
    Vec3::new(-60.5, 4.25, 47.0),
    51.0,
);

pub(in crate::oxide_mst_view) struct FallFrame {
    pub(in crate::oxide_mst_view) view: Mat4,
    pub(in crate::oxide_mst_view) proj: Mat4,
    pub(in crate::oxide_mst_view) eye: Vec3,
    pub(in crate::oxide_mst_view) sun: Vec3,
    pub(in crate::oxide_mst_view) time: f32,
}

pub(in crate::oxide_mst_view) fn near_waterfall(position: Vec3) -> bool {
    position.distance_squared(CENTER) <= VISIBLE_RADIUS_M * VISIBLE_RADIUS_M
}

pub(super) fn apron_level(inlet_y: f32) -> f32 {
    inlet_y + RISE_OVER_INLET_M
}

pub(super) fn apron_weight(position: Vec2) -> f32 {
    let [x, z, half_x, half_z] = APRON_BOUNDS;
    let uv = (position - Vec2::new(x, z)) / Vec2::new(half_x, half_z);
    let edge = ((1.0 - uv.length_squared()) / 0.28).clamp(0.0, 1.0);
    edge * edge * (3.0 - 2.0 * edge)
}

pub(super) fn pool_flow(position: Vec2) -> Vec3 {
    let downstream = position - Vec2::new(-61.0, 47.4);
    let reach = Vec2::new(downstream.x / 10.0, downstream.y / 7.5);
    let speed = (1.0 - reach.length_squared()).clamp(0.0, 1.0) * apron_weight(position) * 0.64;
    Vec3::new(1.0, 0.0, (reach.y * 0.28).clamp(-0.22, 0.22)).normalize_or(Vec3::X) * speed
}

struct Chute {
    lip: Vec2,
    ledge_y: f32,
    width: f32,
    speed: f32,
    bearing: f32,
    crest_depth: f32,
}

// X and Z trace the west bank contour. The south crest uses the fitted
// boulder shoulders above the heightfield. The north crest follows the
// heightfield to leave the copper deposit exposed between the channels.
const CHUTES: [Chute; 8] = [
    Chute {
        lip: Vec2::new(-69.8, 41.4),
        ledge_y: 10.62,
        width: 1.1,
        speed: 8.2,
        bearing: 0.02,
        crest_depth: 0.18,
    },
    Chute {
        lip: Vec2::new(-69.1, 42.8),
        ledge_y: 10.62,
        width: 1.7,
        speed: 8.1,
        bearing: 0.05,
        crest_depth: 0.24,
    },
    Chute {
        lip: Vec2::new(-68.6, 44.55),
        ledge_y: 10.23,
        width: 2.1,
        speed: 7.9,
        bearing: 0.03,
        crest_depth: 0.29,
    },
    Chute {
        lip: Vec2::new(-68.9, 46.0),
        ledge_y: 10.23,
        width: 1.25,
        speed: 8.2,
        bearing: 0.02,
        crest_depth: 0.20,
    },
    Chute {
        lip: Vec2::new(-69.3, 49.6),
        ledge_y: f32::NEG_INFINITY,
        width: 1.45,
        speed: 7.6,
        bearing: 0.02,
        crest_depth: 0.22,
    },
    Chute {
        lip: Vec2::new(-69.7, 51.0),
        ledge_y: f32::NEG_INFINITY,
        width: 1.8,
        speed: 7.45,
        bearing: -0.04,
        crest_depth: 0.24,
    },
    Chute {
        lip: Vec2::new(-69.8, 52.5),
        ledge_y: f32::NEG_INFINITY,
        width: 1.4,
        speed: 7.1,
        bearing: -0.06,
        crest_depth: 0.19,
    },
    Chute {
        lip: Vec2::new(-70.6, 54.5),
        ledge_y: f32::NEG_INFINITY,
        width: 1.15,
        speed: 6.8,
        bearing: -0.03,
        crest_depth: 0.17,
    },
];

fn ballistic(lip: Vec3, velocity: Vec3, elapsed_s: f32) -> Vec3 {
    lip + velocity * elapsed_s - Vec3::Y * (0.5 * WATERFALL_GRAVITY_MPS2 * elapsed_s * elapsed_s)
}

fn first_impact(
    collider: &OxideCollisionWorld,
    lip: Vec3,
    velocity: Vec3,
    pool_y: f32,
) -> Option<f32> {
    let contact = |elapsed_s| {
        let position = ballistic(lip, velocity, elapsed_s);
        let bed = collider
            .heightfield
            .sample_height(position.x, position.z)
            .unwrap_or(pool_y);
        position.y <= bed.max(pool_y)
    };

    // Initial clearance is above the authored bed. A coarse sweep brackets the
    // first crossing; a bisection keeps the sheet's foot at the surface.
    for step in 1..=72 {
        let upper = step as f32 / 36.0;
        if !contact(upper) {
            continue;
        }
        let mut lo = (step - 1) as f32 / 36.0;
        let mut hi = upper;
        for _ in 0..8 {
            let mid = (lo + hi) * 0.5;
            if contact(mid) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        return Some(hi);
    }
    None
}

fn fit_chutes(collider: &OxideCollisionWorld) -> Vec<GpuLipSegment> {
    let pool_y = apron_level(collider.water_level_y);
    CHUTES
        .iter()
        .filter_map(|chute| {
            let crest_y = collider
                .heightfield
                .sample_height(chute.lip.x, chute.lip.y)?
                .max(chute.ledge_y);
            if crest_y < pool_y + 3.5 {
                return None;
            }
            let lip = Vec3::new(chute.lip.x, crest_y + chute.crest_depth + 0.12, chute.lip.y);
            let direction = Vec2::new(1.0, chute.bearing).normalize();
            let velocity = Vec3::new(direction.x * chute.speed, -0.22, direction.y * chute.speed);
            let impact_s = first_impact(collider, lip, velocity, pool_y)?;
            if impact_s < 0.25 {
                return None;
            }
            Some(GpuLipSegment {
                pos_q: [lip.x, lip.y, lip.z, chute.crest_depth * chute.speed],
                vel_tau: [velocity.x, velocity.y, velocity.z, impact_s],
                outward_meta: [direction.x, direction.y, chute.width, chute.crest_depth],
            })
        })
        .collect()
}

fn impact_emitters(segments: &[GpuLipSegment]) -> Vec<FluidParticleEmitter> {
    segments
        .iter()
        .map(|segment| {
            let [x, y, z, _] = segment.pos_q;
            let [vx, vy, vz, time] = segment.vel_tau;
            let [_, _, width, _] = segment.outward_meta;
            let impact = ballistic(Vec3::new(x, y, z), Vec3::new(vx, vy, vz), time);
            let center = impact + Vec3::new(0.22, 0.13, 0.0);
            let mut emitter = FluidParticleEmitter::plunge_pool_boil(
                center.to_array(),
                width * 0.37,
                1.50 + width * 0.35,
                1.0,
            );
            emitter.size_life_bias = [0.38, 0.65, 2.1, 1.0];
            emitter
        })
        .collect()
}

struct ImpactMist {
    seeds: Vec<FluidParticle>,
    packets: Vec<FluidParticle>,
    packet_buffer: wgpu::Buffer,
    alive_buffer: wgpu::Buffer,
    indirect_args: wgpu::Buffer,
    volume: Option<(FluidSprayVolume, wgpu::TextureView, wgpu::Extent3d)>,
}

impl ImpactMist {
    fn new(device: &wgpu::Device, segments: &[GpuLipSegment], pool_y: f32) -> Self {
        // A small analytic plume supplies Neptune's documented packets. The
        // general GPU particle simulator requires more bindings than a default
        // wgpu device grants, while the volume itself works with those limits.
        const PACKET_COUNT: u32 = 768;
        let seeds = build_initial_fluid_particles(PACKET_COUNT, &impact_emitters(segments), pool_y);
        let packet_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Oxide Neptune mist packets"),
            contents: bytemuck::cast_slice(&seeds),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let alive: Vec<_> = (0..PACKET_COUNT).collect();
        let alive_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Oxide Neptune mist packet indices"),
            contents: bytemuck::cast_slice(&alive),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let indirect_args = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Oxide Neptune mist packet count"),
            contents: bytemuck::cast_slice(&[6u32, PACKET_COUNT, 0, 0]),
            usage: wgpu::BufferUsages::STORAGE,
        });
        Self {
            packets: seeds.clone(),
            seeds,
            packet_buffer,
            alive_buffer,
            indirect_args,
            volume: None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        depth: &wgpu::TextureView,
        target: &wgpu::TextureView,
        viewport: wgpu::Extent3d,
        frame: &FallFrame,
    ) {
        let view_to_world = frame.view.inverse();
        let forward = -view_to_world.z_axis.truncate();
        let to_cascade = CENTER - frame.eye;
        if to_cascade.length_squared() > 72.0 * 72.0 || to_cascade.dot(forward) < -5.0 {
            return;
        }
        let (volume, bound_depth, extent) = self.volume.get_or_insert_with(|| {
            let mut volume = FluidSprayVolume::new(
                device,
                &self.packet_buffer,
                &self.alive_buffer,
                HDR_FORMAT,
                viewport.width,
                viewport.height,
                depth,
            );
            volume.params = FluidSprayVolumeParams {
                k_ext: 0.68,
                mist_radius_scale: 0.85,
                sun_radiance: [1.12, 1.05, 0.94],
                sky_ambient: [0.27, 0.34, 0.41],
                rainbow_intensity: 0.42,
                glory_intensity: 0.16,
                sun_shaft_intensity: 0.0,
                ..Default::default()
            };
            (volume, depth.clone(), viewport)
        });
        if *bound_depth != *depth || *extent != viewport {
            volume.resize(device, viewport.width, viewport.height, depth);
            *bound_depth = depth.clone();
            *extent = viewport;
        }

        for (packet, seed) in self.packets.iter_mut().zip(&self.seeds) {
            let lifetime = seed.max_lifetime_s();
            let phase = (seed.kind_seed[2] & 0xffff) as f32 / 65_536.0;
            let age = (frame.time + phase * lifetime).rem_euclid(lifetime);
            let [x, y, z, _] = seed.pos_age;
            let [vx, vy, vz, size] = seed.vel_size;
            let drag = (-1.9 * age).exp();
            let radial_drift = (1.0 - drag) * 0.21;
            let sway = (age * 3.1 + phase * std::f32::consts::TAU).sin();
            let lift = 0.35 + 0.22 * vy.abs().min(3.0);
            packet.pos_age = [
                x + vx * radial_drift + 0.72 * age,
                y + lift * age,
                z + vz * radial_drift + sway * 0.18 * age,
                age,
            ];
            packet.vel_size = [
                0.72 + vx * 0.40 * drag,
                lift,
                vz * 0.40 * drag + sway * 0.18,
                (size + 0.23 * age).min(1.10),
            ];
        }
        queue.write_buffer(&self.packet_buffer, 0, bytemuck::cast_slice(&self.packets));
        volume.set_time_s(frame.time);
        let sun = frame.sun.normalize_or(Vec3::Y);
        let sun_up = if sun.y.abs() > 0.95 { Vec3::Z } else { Vec3::Y };
        let mist_center = Vec3::new(-60.0, 1.8, 47.4);
        let sun_view = mat4_look_at_rh(mist_center + 30.0 * sun, mist_center, sun_up);
        let sun_proj = mat4_orthographic_rh(-14.0, 14.0, -10.0, 10.0, 0.1, 58.0);
        let view_proj = frame.proj * frame.view;
        volume.encode(
            queue,
            encoder,
            &self.indirect_args,
            &FluidSprayVolumeFrame {
                view_proj: view_proj.to_cols_array_2d(),
                inv_view_proj: view_proj.inverse().to_cols_array_2d(),
                sun_view_proj: (sun_proj * sun_view).to_cols_array_2d(),
                sun_depth_range_m: 57.9,
                cam_pos: frame.eye.to_array(),
                cam_right: view_to_world.x_axis.truncate().to_array(),
                cam_up: view_to_world.y_axis.truncate().to_array(),
                cam_forward: forward.to_array(),
                sun_dir: sun.to_array(),
                near: 0.12,
                far: 520.0,
            },
            target,
        );
    }
}

pub(super) struct WaterfallPass {
    gpu: FluidWaterfallStreaksGpu,
    impact_mist: RefCell<ImpactMist>,
    pool_y: f32,
}

impl WaterfallPass {
    pub(super) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        collider: &OxideCollisionWorld,
    ) -> Result<Self, String> {
        let segments = fit_chutes(collider);
        if segments.is_empty() {
            return Err("the inlet terrain does not contain the authored cascade".into());
        }
        let mut gpu = FluidWaterfallStreaksGpu::new(
            device,
            FluidWaterfallStreaksConfig {
                color_format: HDR_FORMAT,
                depth_format: DEPTH_FORMAT,
                droplet_count: 36_000,
                max_lip_segments: CHUTES.len() as u32,
                shutter_dt_s: 1.0 / 180.0,
                min_streak_len_px: 1.15,
                max_streak_len_px: 15.0,
                min_streak_width_px: 0.62,
                max_streak_width_px: 1.55,
                sparkle_intensity: 0.42,
                // Oxide applies its own AgX curve after the water and particle passes.
                sun_color: [2.95, 2.66, 2.26],
                absorption_rgb: [0.31, 0.12, 0.08],
                refraction_strength: 0.018,
                ..Default::default()
            },
        )
        .map_err(|error| error.to_string())?;
        let count = gpu.upload_lip_segments(queue, &segments);
        eprintln!("Oxide: Neptune inlet cascade configured with {count} chutes");
        let pool_y = apron_level(collider.water_level_y);
        let impact_mist = RefCell::new(ImpactMist::new(device, &segments, pool_y));
        Ok(Self {
            gpu,
            impact_mist,
            pool_y,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene_color: &wgpu::TextureView,
        target: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        viewport: wgpu::Extent3d,
        frame: FallFrame,
    ) {
        let mut camera = FluidWaterfallStreaksCamera::from_view_proj(
            frame.view,
            frame.proj,
            frame.eye.to_array(),
            frame.sun.to_array(),
            viewport.width,
            viewport.height,
            frame.time,
            self.pool_y,
        );
        camera.near_plane = 0.12;
        camera.far_plane = 520.0;
        self.gpu.encode_pass(
            device,
            queue,
            encoder,
            &camera,
            scene_color,
            depth,
            target,
            None,
        );
        self.impact_mist
            .borrow_mut()
            .draw(device, queue, encoder, depth, target, viewport, &frame);
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::{MstMapId, OxideArchive};
    use super::*;
    use std::sync::Arc;

    #[test]
    fn oxide_mst_waterfall_chutes_meet_the_mounted_inlet() {
        let archive_dir =
            super::super::super::find_oxide_mst_archive_dir().expect("mounted Oxide scene");
        let mut archive = OxideArchive::load_scene_from_dir(&archive_dir).unwrap();
        let heightfield = archive
            .get_or_load_heightfield(MstMapId::MstProIsland)
            .unwrap();
        let map = &archive.maps[MstMapId::MstProIsland.json_key()];
        let collider =
            OxideCollisionWorld::from_map(map, Arc::clone(&heightfield), &archive.fpm_cache);
        let pool = apron_level(collider.water_level_y);
        let chutes = fit_chutes(&collider);
        assert_eq!(chutes.len(), CHUTES.len());
        let emitters = impact_emitters(&chutes);
        assert_eq!(emitters.len(), chutes.len());
        assert!(emitters.iter().all(|emitter| {
            let [x, y, z, radius] = emitter.origin_radius;
            (y - pool - 0.13).abs() < 0.015 && apron_weight(Vec2::new(x, z)) > 0.45 && radius <= 0.8
        }));
        for chute in chutes {
            let [x, y, z, discharge] = chute.pos_q;
            let [vx, vy, vz, impact_s] = chute.vel_tau;
            assert!(y > pool + 4.0 && discharge >= 1.0);
            assert!((0.8..1.7).contains(&impact_s));
            let foot = ballistic(Vec3::new(x, y, z), Vec3::new(vx, vy, vz), impact_s);
            assert!((foot.y - pool).abs() < 0.015, "chute missed pool: {foot:?}");
            assert!(apron_weight(Vec2::new(foot.x, foot.z)) > 0.45);
        }
        let above_lookup = FALL_LOOKOUT + Vec3::Y * 1.6;
        assert!(near_waterfall(above_lookup));
        assert!(super::super::locomotion_water(&collider, above_lookup).is_none());
        let contact = super::super::locomotion_water(&collider, FALL_POOL).unwrap();
        assert!(contact.depth > 1.35);
        assert!(pool_flow(Vec2::new(-60.0, 47.4)).length() > 0.15);
        assert_eq!(pool_flow(Vec2::new(27.5, 102.0)), Vec3::ZERO);
    }
}
