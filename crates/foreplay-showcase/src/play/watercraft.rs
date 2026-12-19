//! A personal watercraft driven by the same water query as swimmers and surfers.

use super::{DynDraw, PlayInput};
use crate::mesh::{Mesh, Paint, mat};
use bevy_math::{Mat3, Mat4, Quat, Vec2, Vec3};
use foreplay_gameplay::{WaterSample, WorldQuery};
use std::sync::Arc;

const DRAFT: f32 = 0.27;
const HALF_LENGTH: f32 = 1.15;
const HALF_BEAM: f32 = 0.48;

pub(super) struct Watercraft {
    pub pos: Vec3,
    pub yaw: f32,
    pub vel: Vec3,
    pub speed: f32,
    pub mounted: bool,
    pub wake_timer: f32,
    pub wake_pressure: f32,
    up: Vec3,
    bank: f32,
    hull: Arc<Mesh>,
}

impl Watercraft {
    pub fn new(pos: Vec3, yaw: f32) -> Self {
        Self {
            pos,
            yaw,
            vel: Vec3::ZERO,
            speed: 0.0,
            mounted: true,
            wake_timer: 0.0,
            wake_pressure: 0.0,
            up: Vec3::Y,
            bank: 0.0,
            hull: Arc::new(hull()),
        }
    }

    pub fn forward(&self) -> Vec3 {
        let (x, z) = self.yaw.sin_cos();
        Vec3::new(x, 0.0, z)
    }

    fn rotation(&self) -> Quat {
        let right = self.up.cross(self.forward()).normalize_or(Vec3::X);
        Quat::from_mat3(&Mat3::from_cols(right, self.up, right.cross(self.up)))
            * Quat::from_rotation_z(self.bank)
    }

    pub fn seat(&self) -> Vec3 {
        self.pos + self.rotation() * Vec3::new(0.0, 0.68, -0.24)
    }

    pub fn exit(&self, world: &dyn WorldQuery) -> Option<Vec3> {
        let side = Vec3::Y.cross(self.forward());
        [side, -side].into_iter().find_map(|offset| {
            let point = self.pos + offset * 1.12 + Vec3::Y * 0.24;
            let feet = point.with_y(point.y.max(world.ground_below(point)));
            (!world.blocked(feet, 0.32)).then_some(feet)
        })
    }

    pub fn near(&self, rider: Vec3) -> bool {
        !self.mounted && self.seat().distance_squared(rider) < 2.6 * 2.6
    }

    pub fn step(&mut self, input: &PlayInput, world: &dyn WorldQuery, t: f32, dt: f32) {
        let Some(water) = world.water_at(self.pos, t) else {
            return;
        };
        let throttle = if self.mounted {
            input.mv.y.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let steer = if self.mounted {
            input.mv.x.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let thrust = if throttle >= 0.0 {
            7.0 * throttle
        } else {
            10.0 * throttle
        };
        let drag = self.speed * 0.18 + self.speed * self.speed.abs() * 0.023;
        self.speed = (self.speed + (thrust - drag) * dt).clamp(-3.5, 16.0);

        let steering_authority = 0.32 + 0.84 * (self.speed.abs() / 5.0).min(1.0);
        let turn = if self.speed < -0.3 { -steer } else { steer };
        let yaw = self.yaw + turn * steering_authority * dt;
        let forward = Vec3::new(yaw.sin(), 0.0, yaw.cos());
        let current = Vec3::new(water.flow.x, 0.0, water.flow.y);
        let requested = self.pos + (forward * self.speed + current) * dt;
        let mut target_water = water;
        let mut bow_rise = 0.0;
        let before = self.pos;

        if let Some((sample, slope)) = hull_support(world, requested, forward, t) {
            self.pos.x = requested.x;
            self.pos.z = requested.z;
            self.yaw = yaw;
            target_water = sample;
            bow_rise = slope;
        } else {
            // Lose momentum at a bank. Allow the hull to turn in place freely
            // if the new orientation fits, so the driver can steer back out.
            self.speed *= (-8.0 * dt).exp();
            if let Some((sample, slope)) = hull_support(world, self.pos, forward, t) {
                self.yaw = yaw;
                target_water = sample;
                bow_rise = slope;
            }
        }

        let heave = 1.0 - (-12.0 * dt).exp();
        let planing = 0.12 * (self.speed.max(0.0) / 12.0).min(1.0);
        self.pos.y += (target_water.height + planing - self.pos.y) * heave;
        self.up = self
            .up
            .lerp(target_water.normal, heave)
            .normalize_or(Vec3::Y);
        let bank = -turn * 0.25 * (self.speed.abs() / 6.0).min(1.0);
        self.bank += (bank - self.bank) * heave;
        self.vel = (self.pos - before) / dt;
        let compression = (bow_rise * self.speed.signum()).max(0.0) * self.speed.abs();
        self.wake_pressure = (0.7 * target_water.breaking + compression * 0.32).clamp(0.0, 1.0);
    }

    pub fn draw(&self) -> DynDraw {
        DynDraw {
            mesh: self.hull.clone(),
            model: Mat4::from_rotation_translation(self.rotation(), self.pos),
        }
    }
}

fn hull_support(
    world: &dyn WorldQuery,
    pos: Vec3,
    forward: Vec3,
    t: f32,
) -> Option<(WaterSample, f32)> {
    let right = Vec3::Y.cross(forward);
    let sample = |offset| {
        let point: Vec3 = pos + offset;
        let water = world.water_at(point, t)?;
        let hull_base = point.with_y(water.height - DRAFT);
        let clear = world.ground_below(hull_base) <= hull_base.y
            && !world.blocked_span(hull_base, 0.28, 1.9);
        clear.then_some(water)
    };
    let mut centre = sample(Vec3::ZERO)?;
    let bow = sample(forward * HALF_LENGTH)?;
    let stern = sample(-forward * HALF_LENGTH)?;
    let port = sample(-right * HALF_BEAM)?;
    let starboard = sample(right * HALF_BEAM)?;
    let pitch = (bow.height - stern.height) / (2.0 * HALF_LENGTH);
    let roll = (starboard.height - port.height) / (2.0 * HALF_BEAM);
    centre.height =
        (2.0 * centre.height + bow.height + stern.height + port.height + starboard.height) / 6.0;
    centre.normal = (Vec3::Y - forward * pitch - right * roll).normalize();
    centre.breaking = centre.breaking.max(bow.breaking).max(stern.breaking);
    Some((centre, pitch))
}

fn hull() -> Mesh {
    let mut mesh = Mesh::new();
    let paint = Paint::new(mat::GLOSS_PAINT, [0.025, 0.34, 0.37]);
    let deck = Paint::new(mat::GLOSS_PAINT, [0.84, 0.88, 0.88]);
    let keel = Paint::new(mat::GLOSS_PAINT, [0.06, 0.08, 0.09]);
    let rubber = Paint::new(mat::FABRIC, [0.045, 0.05, 0.06]);
    let ring = |z, beam: f32, rail, bottom| {
        [
            Vec3::new(-beam, rail, z),
            Vec3::new(beam, rail, z),
            Vec3::new(beam * 0.76, bottom + 0.07, z),
            Vec3::new(0.0, bottom, z),
            Vec3::new(-beam * 0.76, bottom + 0.07, z),
        ]
    };
    let sections = [
        ring(-1.25, 0.50, 0.19, -0.17),
        ring(-0.72, 0.59, 0.20, -0.25),
        ring(0.35, 0.56, 0.28, -0.22),
        ring(0.97, 0.35, 0.36, -0.11),
        ring(1.39, 0.04, 0.43, 0.08),
    ];
    let materials = [deck, paint, keel, keel, paint];
    for pair in sections.windows(2) {
        for (i, finish) in materials.iter().enumerate() {
            let next = (i + 1) % materials.len();
            mesh.quad_metric(
                [pair[0][i], pair[1][i], pair[1][next], pair[0][next]],
                finish,
            );
        }
    }
    for (section, outward) in [(sections[0], -Vec3::Z), (sections[4], Vec3::Z)] {
        let center = section.iter().copied().sum::<Vec3>() / section.len() as f32;
        let tip = mesh.vertex(center, outward, Vec2::ZERO, &paint);
        let ring: Vec<_> = section
            .iter()
            .map(|&p| mesh.vertex(p, outward, p.truncate(), &paint))
            .collect();
        for (i, &a) in ring.iter().enumerate() {
            let b = ring[(i + 1) % ring.len()];
            if outward.z < 0.0 {
                mesh.tri(tip, a, b);
            } else {
                mesh.tri(tip, b, a);
            }
        }
    }
    let box_at = |mesh: &mut Mesh, x, y, z, w, h, l, finish| {
        mesh.cuboid(
            Mat4::from_translation(Vec3::new(x, y, z)),
            Vec3::new(w, h, l),
            finish,
        );
    };
    box_at(&mut mesh, 0.0, 0.34, -0.27, 0.22, 0.15, 0.62, &paint);
    box_at(&mut mesh, 0.0, 0.53, -0.35, 0.20, 0.055, 0.48, &rubber);
    box_at(&mut mesh, 0.0, 0.51, 0.51, 0.12, 0.21, 0.15, &paint);
    box_at(&mut mesh, 0.0, 0.74, 0.46, 0.42, 0.035, 0.035, &rubber);
    for side in [-1.0, 1.0] {
        box_at(
            &mut mesh,
            side * 0.38,
            0.24,
            -0.45,
            0.12,
            0.025,
            0.53,
            &rubber,
        );
    }
    mesh
}
