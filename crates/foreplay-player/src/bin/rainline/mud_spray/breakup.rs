// SPDX-License-Identifier: MPL-2.0
//! Resolve a tire-ejection carrier into coherent moving clods, drops and mist.
//! Surface and body impacts stay with the carrier's swept collision.

use super::{Kind, MAX_PARTICLES, Particle, SURFACE};
use crate::rainline::{Mesh, Vertex, View};
use bevy_math::Vec3;
use serde::Serialize;

const MAX_FRAGMENTS: usize = 32_768;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub(crate) struct FragmentCounts {
    pub clods: usize,
    pub droplets: usize,
    pub mist: usize,
    pub ligaments: usize,
}

impl FragmentCounts {
    pub fn total(self) -> usize {
        self.clods + self.droplets + self.mist + self.ligaments
    }

    fn add(&mut self, kind: Piece) {
        match kind {
            Piece::Mist => self.mist += 1,
            Piece::Drop => self.droplets += 1,
            Piece::Clod => self.clods += 1,
            Piece::Ligament => self.ligaments += 1,
        }
    }
}

#[derive(Clone, Copy)]
enum Piece {
    Mist = 0,
    Drop = 1,
    Clod = 2,
    Ligament = 3,
}

#[derive(Clone, Copy)]
struct Fragment {
    point: Vec3,
    velocity: Vec3,
    color: Vec3,
    radius_m: f32,
    optical_depth: f32,
    aspect: f32,
    seed: f32,
    kind: Piece,
}

struct Camera {
    eye: Vec3,
    forward: Vec3,
    right: Vec3,
    up: Vec3,
    tan_half_fov: f32,
}

impl Camera {
    fn new(view: View) -> Self {
        let forward = (view.target - view.eye).normalize_or(Vec3::NEG_Z);
        let right = forward.cross(Vec3::Y).normalize_or(Vec3::X);
        Self {
            eye: view.eye,
            forward,
            right,
            up: right.cross(forward),
            tan_half_fov: (0.5 * view.fov.to_radians()).tan(),
        }
    }

    fn depth(&self, point: Vec3, margin: f32) -> Option<f32> {
        let delta = point - self.eye;
        let depth = delta.dot(self.forward);
        let height = depth * self.tan_half_fov;
        (depth > 0.09
            && depth < 64.0
            && delta.dot(self.right).abs() < height * 1.83 + margin
            && delta.dot(self.up).abs() < height + margin)
            .then_some(depth)
    }
}

impl Particle {
    fn piece_counts(&self) -> [usize; 4] {
        match (self.kind, self.fan_side.is_some()) {
            (Kind::Sheet, true) => [5, 37, 8, usize::from(self.age < self.life * 0.76) * 7],
            (Kind::Drop, true) => [0, 8, 2, 0],
            (Kind::Clod, true) => [7, 3, 0, 0],
            (Kind::Sheet, false) => [2, 13, 4, usize::from(self.age < self.life * 0.73) * 4],
            (Kind::Drop, false) => [0, 4, 1, 0],
            (Kind::Clod, false) => [4, 2, 0, 0],
        }
    }

    fn fragment(&self, index: usize, counts: [usize; 4]) -> Fragment {
        let kind = if index < counts[0] {
            Piece::Clod
        } else if index < counts[0] + counts[1] {
            Piece::Drop
        } else if index < counts[0] + counts[1] + counts[2] {
            Piece::Mist
        } else {
            Piece::Ligament
        };

        let seed = self
            .render_seed
            .wrapping_add((index as u32).wrapping_mul(0x9e37_79b9));
        let u = |channel: u32| sample(seed.wrapping_add(channel.wrapping_mul(0xa511_e9b3)));
        // Volume-distributed, stable samples. They expand from the torn rim
        // and the two faces of the carrier instead of following a flat card.
        let radial = u(0).cbrt();
        let z = u(1) * 2.0 - 1.0;
        let (sin, cos) = (u(2) * std::f32::consts::TAU).sin_cos();
        let r = (1.0 - z * z).sqrt();
        let direction = Vec3::new(r * cos, r * sin, z) * radial;
        let along = self.ejection_axis;
        let across = (self.sideways - along * self.sideways.dot(along))
            .normalize_or(along.any_orthonormal_vector());
        let binormal = along.cross(across);
        let age = self.age;
        let phase = (age / self.life).clamp(0.0, 1.0);
        let spread = self.sigma * Vec3::new(1.36, 1.65, 1.12) + Vec3::new(0.31, 0.29, 0.25) * age;
        let drift = (u(3) * 2.0 - 1.0) * age * age;
        let curl = (age * (3.5 + u(4) * 4.0) + u(5) * 6.0).sin() * age;
        let offset = along * (direction.x * spread.x + drift * 0.22)
            + across * (direction.y * spread.y + curl * 0.095)
            + binormal * (direction.z * spread.z + drift * 0.16);
        let weighted_count = 4.4 * counts[0] as f32
            + counts[1] as f32
            + 0.12 * counts[2] as f32
            + 2.9 * counts[3] as f32;
        let volume_radius = (self.volume_m3 * 0.238_732_4 / weighted_count).cbrt();
        let size = 0.63 + 0.95 * u(6).powi(2);
        if matches!(kind, Piece::Ligament) {
            // Near the parent sheet's center, finite liquid strands survive
            // until stretching pinches them into the beads on the same carrier.
            let lane = (index + counts[3] - counts.iter().sum::<usize>()) as f32;
            let span = (lane + 0.38 + 0.52 * u(5)) / counts[3] as f32 * 2.0 - 1.0;
            let point = self.point
                + along * (spread.x * (0.14 + 0.24 * direction.x) - 0.20 * phase)
                + across * (span * spread.y * (0.55 + phase * 0.30) + curl * 0.051)
                + binormal * (direction.z * spread.z * 0.28);
            let radius_m =
                (volume_radius * (0.68 + 0.61 * u(7)) * (1.0 - 0.42 * phase)).clamp(0.006, 0.031);
            let aspect =
                ((0.075 + 0.22 * u(8)) * (0.82 + 0.33 * phase) / radius_m).clamp(2.8, 21.0);
            return Fragment {
                point,
                velocity: self.velocity + across * (0.38 * span) - binormal * curl,
                color: self.color * (0.76 + 0.37 * u(9)),
                radius_m,
                optical_depth: (1.31 + 1.11 * u(4)) * (1.0 - (phase / 0.76).powi(3)),
                aspect,
                seed: u(10),
                kind,
            };
        }
        let (radius, aspect, attenuation, tint, offset_y) = match kind {
            Piece::Clod => (
                (volume_radius * 1.76 * size).clamp(0.0105, 0.050),
                0.93 + 0.48 * u(7),
                2.31 * (1.0 - phase.powi(9)),
                Vec3::new(0.068, 0.030, 0.011).lerp(Vec3::new(0.028, 0.012, 0.006), self.sediment),
                -0.23 * age * age,
            ),
            Piece::Drop => (
                (volume_radius * size * 0.88).clamp(0.0023, 0.017),
                1.23 + 1.63 * u(7),
                1.6 * (1.0 - phase.powi(5)),
                self.color * 0.82,
                -0.045 * age * age,
            ),
            Piece::Mist => (
                (volume_radius * (2.12 + 1.7 * phase) * size).clamp(0.012, 0.051),
                1.0 + 0.65 * u(7),
                0.19 * (1.0 - phase.powi(2)),
                self.color.lerp(Vec3::new(0.18, 0.118, 0.080), 0.38),
                0.17 * age * age,
            ),
            Piece::Ligament => unreachable!(),
        };
        Fragment {
            point: self.point + offset + Vec3::Y * offset_y,
            velocity: self.velocity + across * (0.25 * direction.y + 0.35 * curl),
            color: tint * (0.63 + 0.74 * u(8)),
            radius_m: radius,
            optical_depth: attenuation * (0.63 + 0.68 * u(9)),
            aspect,
            seed: u(10),
            kind,
        }
    }
}

fn sample(mut bits: u32) -> f32 {
    bits ^= bits >> 16;
    bits = bits.wrapping_mul(0x7feb_352d);
    bits ^= bits >> 15;
    bits = bits.wrapping_mul(0x846c_a68b);
    bits ^= bits >> 16;
    (bits >> 8) as f32 * (1.0 / 16_777_216.0)
}

impl Fragment {
    fn append(self, mesh: &mut Mesh, camera: &Camera) {
        let facing = (camera.eye - self.point).normalize_or(-camera.forward);
        let motion = self.velocity - facing * self.velocity.dot(facing);
        let major = motion.normalize_or(camera.up);
        let minor = major.cross(facing).normalize_or(camera.right);
        let extent = match self.kind {
            Piece::Mist => 2.65,
            Piece::Drop => 1.38,
            Piece::Clod => 1.18,
            Piece::Ligament => 1.0,
        };
        let major = major * (self.radius_m * self.aspect * extent);
        let minor = minor * (self.radius_m * extent);
        let first = mesh.vertices.len() as u32;
        for [u, v] in [[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]] {
            let mut vertex = Vertex::new(
                self.point + u * minor + v * major,
                facing,
                self.color.to_array(),
                SURFACE,
            )
            .with_uv(u * extent, v * extent);
            vertex.hinge = [self.optical_depth, self.kind as u32 as f32, self.seed];
            mesh.vertices.push(vertex);
        }
        mesh.indices.extend_from_slice(&[
            first,
            first + 1,
            first + 2,
            first + 2,
            first + 1,
            first + 3,
        ]);
    }
}

pub(super) fn mesh(particles: &[Particle], view: View) -> (Mesh, FragmentCounts) {
    let camera = Camera::new(view);
    let carriers: Vec<_> = particles
        .iter()
        .take(MAX_PARTICLES)
        .filter(|particle| camera.depth(particle.point, 1.2).is_some())
        .map(|particle| (particle, particle.piece_counts()))
        .collect();
    let requested = carriers
        .iter()
        .map(|(_, counts)| counts.iter().sum::<usize>())
        .sum::<usize>();
    let stride = requested.div_ceil(MAX_FRAGMENTS).max(1);
    let mut visible = Vec::with_capacity(requested.min(MAX_FRAGMENTS));
    let mut counts = FragmentCounts::default();
    for (particle, piece_counts) in carriers {
        let start = particle.render_seed as usize % stride;
        for index in (start..piece_counts.iter().sum()).step_by(stride) {
            let fragment = particle.fragment(index, piece_counts);
            if let Some(depth) = camera.depth(fragment.point, fragment.radius_m * 3.0) {
                counts.add(fragment.kind);
                visible.push((depth, fragment));
            }
        }
    }
    visible.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let mut mesh = Mesh {
        vertices: Vec::with_capacity(counts.total() * 4),
        indices: Vec::with_capacity(counts.total() * 6),
    };
    for (_, fragment) in visible {
        fragment.append(&mut mesh, &camera);
    }
    (mesh, counts)
}
