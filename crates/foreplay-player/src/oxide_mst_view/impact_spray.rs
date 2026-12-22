// SPDX-License-Identifier: MPL-2.0

//! One-shot spray from the existing avatar physics water-entry event.

use bevy_math::{Mat4, Vec3};
use foreplay_player::gaussian_spray::{GaussianSprayDraw, GaussianSprayPass, GaussianSprayShadow};
use neptune::vapor::FluidSprayVolumeFrame;
use neptune::{CoastalWaterSample, FluidParticle, FluidParticleKind, FluidSprayVolumeParams};

use super::{HDR_FORMAT, mat4_look_at_rh, mat4_orthographic_rh};

const MIN_ENTRY_SPEED_MPS: f32 = 5.0;
pub(super) const MIN_WATER_DEPTH_M: f32 = 1.35;
const MIST_LIFETIME_S: f32 = 1.15;
const DROPLET_LIFETIME_S: f32 = 0.74;
const PACKET_COUNT: usize = 72;
const GOLDEN_ANGLE: f32 = 2.399_963_1;

#[derive(Debug, Clone, Copy)]
struct Burst {
    origin: Vec3,
    drift: Vec3,
    strength: f32,
    started_s: f32,
}

#[derive(Debug, Default)]
pub(super) struct ImpactSpray {
    burst: Option<Burst>,
}

impl ImpactSpray {
    pub(super) fn clear(&mut self) {
        self.burst = None;
    }

    pub(super) fn advance(&mut self, time_s: f32, enabled: bool) {
        if !enabled || self.active(time_s).is_none() {
            self.clear();
        }
    }

    /// The caller supplies the physics event on the same transition that enters swimming.
    pub(super) fn emit(
        &mut self,
        time_s: f32,
        position: Vec3,
        entry_velocity: Vec3,
        speed_mps: f32,
        water: CoastalWaterSample,
    ) {
        let flow = Vec3::from_array(water.flow_velocity);
        if speed_mps < MIN_ENTRY_SPEED_MPS
            || water.depth < MIN_WATER_DEPTH_M
            || !speed_mps.is_finite()
            || !water.depth.is_finite()
            || !water.surface_height.is_finite()
            || !time_s.is_finite()
            || !position.is_finite()
            || !entry_velocity.is_finite()
            || !flow.is_finite()
        {
            return;
        }
        self.burst = Some(Burst {
            origin: position.with_y(water.surface_height + 0.12),
            drift: flow.with_y(0.0).clamp_length_max(2.0)
                + entry_velocity.with_y(0.0).clamp_length_max(9.0) * 0.22,
            strength: ((speed_mps - MIN_ENTRY_SPEED_MPS) / 9.0).clamp(0.0, 1.0),
            started_s: time_s,
        });
    }

    fn active(&self, time_s: f32) -> Option<(Burst, f32)> {
        let burst = self.burst?;
        let age = time_s - burst.started_s;
        (0.0..MIST_LIFETIME_S)
            .contains(&age)
            .then_some((burst, age))
    }
}

impl Burst {
    fn packets(self, age: f32, output: &mut Vec<FluidParticle>) {
        output.clear();
        for index in 0..PACKET_COUNT {
            let mist = index < 48;
            let lifetime = if mist {
                MIST_LIFETIME_S
            } else {
                DROPLET_LIFETIME_S
            };
            // Offset births slightly within the same finite burst, without a respawn loop.
            let age = age - 0.11 * ((17 * index % PACKET_COUNT) as f32) / PACKET_COUNT as f32;
            if !(0.0..lifetime).contains(&age) {
                continue;
            }
            let spread = ((7 * index % PACKET_COUNT) as f32) / PACKET_COUNT as f32;
            let (sin, cos) = (index as f32 * GOLDEN_ANGLE).sin_cos();
            let radial = Vec3::new(cos, 0.0, sin);
            let horizontal_speed = 1.25 + 2.4 * self.strength + 0.80 * spread;
            let lift = if mist {
                1.35 + self.strength + spread
            } else {
                2.30 + 2.25 * self.strength + 2.2 * spread
            };
            let downward_accel = if mist { 1.5 } else { 9.81 };
            let drag = if mist { 2.8_f32 } else { 0.8_f32 };
            let attenuation = (-drag * age).exp();
            let position = self.origin
                + radial * (0.12 + horizontal_speed * (1.0 - attenuation) / drag)
                + self.drift * age
                + Vec3::Y * (lift * age - 0.5 * downward_accel * age * age);
            if position.y < self.origin.y - 0.12 {
                continue;
            }
            let velocity = self.drift
                + radial * (horizontal_speed * attenuation)
                + Vec3::Y * (lift - downward_accel * age);
            let radius = if mist {
                0.15 + 0.13 * age + 0.07 * self.strength
            } else {
                0.035 + 0.027 * spread
            };
            let density = (0.40 + 0.26 * self.strength) * (1.0 - age / lifetime);
            let mut packet = FluidParticle::new(
                position.to_array(),
                velocity.to_array(),
                radius,
                [0.88, 0.95, 1.0, density],
                if mist {
                    FluidParticleKind::WaterfallMist
                } else {
                    FluidParticleKind::PlungeSpray
                },
                0,
                index as u32,
                lifetime,
            );
            packet.pos_age[3] = age;
            output.push(packet);
        }
    }
}

pub(super) struct ImpactSprayFrame<'a> {
    pub(super) view_proj: Mat4,
    pub(super) view: Mat4,
    pub(super) eye: Vec3,
    pub(super) sun: Vec3,
    pub(super) sun_rgb: [f32; 3],
    pub(super) sky_rgb: [f32; 3],
    pub(super) extent: wgpu::Extent3d,
    pub(super) depth: &'a wgpu::TextureView,
    pub(super) target: &'a wgpu::TextureView,
    pub(super) shadow: Option<GaussianSprayShadow<'a>>,
}

#[derive(Default)]
pub(super) struct ImpactSprayPass {
    pass: Option<GaussianSprayPass>,
    packets: Vec<FluidParticle>,
}

impl ImpactSprayPass {
    pub(super) fn draw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        impact: &ImpactSpray,
        time_s: f32,
        frame: ImpactSprayFrame<'_>,
    ) {
        let Some((burst, age)) = impact.active(time_s) else {
            return;
        };
        let view_to_world = frame.view.inverse();
        let forward = -view_to_world.z_axis.truncate();
        let to_impact = burst.origin - frame.eye;
        if to_impact.length_squared() > 35.0 * 35.0 || to_impact.dot(forward) < -2.0 {
            return;
        }
        burst.packets(age, &mut self.packets);
        if self.packets.is_empty() {
            return;
        }

        let sun = frame.sun.normalize_or_zero();
        let thickness_sun = if sun == Vec3::ZERO { Vec3::Y } else { sun };
        let light_up = if thickness_sun.y.abs() > 0.95 {
            Vec3::Z
        } else {
            Vec3::Y
        };
        let sun_view = mat4_look_at_rh(burst.origin + thickness_sun * 9.0, burst.origin, light_up);
        let sun_proj = mat4_orthographic_rh(-4.0, 4.0, -4.0, 4.0, 0.05, 18.0);
        self.pass
            .get_or_insert_with(|| GaussianSprayPass::new(device, HDR_FORMAT, PACKET_COUNT as u32))
            .draw(
                device,
                queue,
                encoder,
                GaussianSprayDraw {
                    packets: &self.packets,
                    depth: frame.depth,
                    target: frame.target,
                    extent: frame.extent,
                    frame: &FluidSprayVolumeFrame {
                        view_proj: frame.view_proj.to_cols_array_2d(),
                        inv_view_proj: frame.view_proj.inverse().to_cols_array_2d(),
                        sun_view_proj: (sun_proj * sun_view).to_cols_array_2d(),
                        sun_depth_range_m: 17.95,
                        cam_pos: frame.eye.to_array(),
                        cam_right: view_to_world.x_axis.truncate().to_array(),
                        cam_up: view_to_world.y_axis.truncate().to_array(),
                        cam_forward: forward.to_array(),
                        sun_dir: sun.to_array(),
                        near: 0.12,
                        far: 520.0,
                    },
                    time_s,
                    params: FluidSprayVolumeParams {
                        sun_radiance: frame.sun_rgb.map(|rgb| rgb / core::f32::consts::PI),
                        sky_ambient: frame.sky_rgb.map(|rgb| rgb * 0.35),
                        k_ext: 0.82,
                        mist_radius_scale: 1.0,
                        rainbow_intensity: 0.74,
                        glory_intensity: 0.0,
                        sun_shaft_intensity: 0.0,
                        ..Default::default()
                    },
                    shadow: frame.shadow,
                },
            );
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use bevy_math::Vec2;

    use super::*;
    use crate::oxide_mst_view::{Heightfield, InputState, OxideCollisionWorld, OxideSim, water};

    fn flat_basin(bed_y: f32) -> OxideCollisionWorld {
        OxideCollisionWorld {
            heightfield: Arc::new(Heightfield {
                width: 2,
                height: 2,
                origin: Vec3::new(-12.0, 0.0, -12.0),
                step_x: 24.0,
                step_z: 24.0,
                heights: vec![bed_y; 4],
                road_detail: None,
            }),
            water_level_y: 0.0,
            tris: Vec::new(),
            normals: Vec::new(),
            tri_surfaces: Vec::new(),
            grid: Default::default(),
            large_tris: Vec::new(),
            bounds_min: Vec2::splat(-12.0),
            bounds_max: Vec2::splat(12.0),
            build_meshes: Default::default(),
            watershed_site: Default::default(),
        }
    }

    fn falling(y: f32, enabled: bool) -> OxideSim {
        let mut sim = OxideSim::new(true, true, true).unwrap();
        assert!(!sim.settings.impact_spray_rainbow);
        sim.settings.impact_spray_rainbow = enabled;
        sim.player_pos = Vec3::new(0.0, y, 0.0);
        sim.player_vel = Vec3::ZERO;
        sim.grounded = false;
        sim.swimming = false;
        sim.avatar.reset_pose(sim.player_pos, 0.0);
        sim
    }

    fn enter_water(sim: &mut OxideSim, collision: &OxideCollisionWorld) {
        let mut input = InputState::default();
        for _ in 0..240 {
            assert!(sim.impact_spray.active(sim.time_s).is_none());
            sim.step(0.01, &mut input, collision);
            if sim.swimming {
                return;
            }
        }
        panic!("expected the normal avatar to enter swimming");
    }

    #[test]
    fn oxide_impact_spray_needs_a_real_fast_swim_entry_and_expires() {
        let basin = flat_basin(-5.0);
        let surface = water::locomotion_water(&basin, Vec3::ZERO).unwrap();
        assert_eq!(surface.depth, 5.0);

        let mut quiet = falling(-1.13, true);
        enter_water(&mut quiet, &basin);
        assert!(quiet.impact_spray.active(quiet.time_s).is_none());

        let mut disabled = falling(5.0, false);
        enter_water(&mut disabled, &basin);
        assert!(disabled.impact_spray.active(disabled.time_s).is_none());

        let mut fast = falling(5.0, true);
        enter_water(&mut fast, &basin);
        let (burst, age) = fast.impact_spray.active(fast.time_s).unwrap();
        assert_eq!(age, 0.0);
        assert_eq!(burst.origin.y, surface.surface_height + 0.12);
        let mut first = Vec::new();
        let mut second = Vec::new();
        burst.packets(0.19, &mut first);
        burst.packets(0.19, &mut second);
        assert_eq!(first, second);
        assert_eq!(first.len(), PACKET_COUNT);
        assert!(first.iter().all(|p| p.is_finite() && p.is_alive()));
        assert!(
            first
                .iter()
                .any(|p| p.kind() == FluidParticleKind::WaterfallMist)
        );
        assert!(
            first
                .iter()
                .any(|p| p.kind() == FluidParticleKind::PlungeSpray)
        );

        let started = burst.started_s;
        let mut input = InputState::default();
        for _ in 0..130 {
            fast.step(0.01, &mut input, &basin);
            if let Some((active, _)) = fast.impact_spray.active(fast.time_s) {
                assert_eq!(
                    active.started_s, started,
                    "swimming cannot refresh the burst"
                );
            }
        }
        assert!(fast.impact_spray.burst.is_none());

        let mut landed = falling(5.0, true);
        let dry = flat_basin(1.0);
        for _ in 0..130 {
            landed.step(0.01, &mut input, &dry);
        }
        assert!(landed.grounded && !landed.swimming);
        assert!(landed.impact_spray.burst.is_none());
        println!(
            "Deep-water entry emitted {PACKET_COUNT} bounded packets and cleared by {MIST_LIFETIME_S:.2} s"
        );
    }

    #[test]
    fn oxide_impact_spray_mounted_inlet_draws_from_a_real_drop() {
        use crate::oxide_mst_view::tests::{render_graded_oxide_scene, save_bgra_if_requested};
        use crate::oxide_mst_view::{MstMapId, OxideMstView, scene_sun_direction};

        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .expect("Oxide impact spray render adapter");
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
                .expect("Oxide impact spray render device");
        let (width, height) = (480, 270);
        let format = wgpu::TextureFormat::Bgra8UnormSrgb;
        let mut view = OxideMstView::new(&device, &queue, format, width, height, true, true)
            .expect("mounted island render fixture");
        let map_id = MstMapId::MstProIsland;
        let collider = Arc::clone(&view.colliders[&map_id]);
        let entry = (-108..=-44)
            .step_by(2)
            .flat_map(|x| {
                (101..=131)
                    .step_by(2)
                    .map(move |z| Vec3::new(x as f32, 0.0, z as f32))
            })
            .filter_map(|point| {
                let sample = water::locomotion_water(&collider, point)?;
                let terrain_clear = collider
                    .ground_height_at(
                        point.x,
                        point.z,
                        sample.surface_height + 7.0,
                        sample.surface_height - 0.05,
                    )
                    .is_none();
                (sample.depth > 3.0 && terrain_clear).then_some(point.with_y(sample.surface_height))
            })
            .min_by(|a, b| {
                let pier = Vec3::new(-57.0, 0.0, 117.0);
                a.with_y(0.0)
                    .distance_squared(pier)
                    .total_cmp(&b.with_y(0.0).distance_squared(pier))
            })
            .expect("uncovered deep water near Tidewater Pier");
        let drop_start = entry + Vec3::Y * 5.0;
        view.sim.settings.impact_spray_rainbow = true;
        view.sim.player_pos = drop_start;
        view.sim.player_vel = Vec3::ZERO;
        view.sim.grounded = false;
        view.sim.swimming = false;
        view.sim.avatar.reset_pose(drop_start, 0.0);
        view.sim.creatures.clear();
        enter_water(&mut view.sim, &collider);
        let (burst, _) = view
            .sim
            .impact_spray
            .active(view.sim.time_s)
            .expect("mounted impact burst");
        for _ in 0..19 {
            view.sim.step(0.01, &mut InputState::default(), &collider);
        }
        let map = view
            .archive
            .island_art_map
            .as_ref()
            .unwrap_or(&view.archive.maps[map_id.json_key()]);
        let sun = scene_sun_direction(
            map.lights
                .iter()
                .find(|light| light.light_type == "DirectionalLight"),
        );
        let right = Vec3::Y.cross(sun).normalize_or(Vec3::X);
        let up = sun.cross(right);
        let focus = burst.origin + Vec3::Y * 0.34;
        let angle = 42.0_f32.to_radians();
        let eye = focus + (sun * angle.cos() + (right * 0.67 + up * 0.74) * angle.sin()) * 4.0;
        view.sim.capture_camera = Some((eye, focus, 42.0));
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Oxide Impact Spray Comparison"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
        view.sim.settings.impact_spray_rainbow = false;
        let before = render_graded_oxide_scene(&mut view, &device, &queue, &collider, &target);
        view.sim.settings.impact_spray_rainbow = true;
        let after = render_graded_oxide_scene(&mut view, &device, &queue, &collider, &target);
        assert!(
            pollster::block_on(guard.pop()).is_none(),
            "valid native impact spray frame"
        );
        let changed = before
            .chunks_exact(4)
            .zip(after.chunks_exact(4))
            .filter(|(base, spray)| {
                base.iter()
                    .zip(*spray)
                    .take(3)
                    .any(|(&a, &b)| a.abs_diff(b) >= 5)
            })
            .count();
        save_bgra_if_requested(&before, width, height, "oxide_impact_spray_base.png");
        save_bgra_if_requested(&after, width, height, "oxide_impact_spray_enabled.png");
        assert!(
            changed >= 30,
            "visible impact spray changed {changed} pixels at {entry:?}"
        );
        eprintln!(
            "Mounted Tidewater Pier drop at {entry:?} changed {changed} pixels at {width}×{height}"
        );
    }
}
