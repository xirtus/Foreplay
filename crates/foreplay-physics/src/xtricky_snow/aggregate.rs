// SPDX-License-Identifier: MPL-2.0
//! Bounded positional model for a falling cohesive snow slab.
//!
//! A small bonded lattice represents clumps of snow at centimeter scale. Bond
//! strain gives the slab an explicit fracture mechanism. Detached groups and
//! grains still collide and settle in the same domain, with the same mass.

use bevy_math::{IVec3, Vec2, Vec3};

const DT: f32 = 1.0 / 240.0;
const MAX_STEPS: usize = 12;
const SOLVER_PASSES: usize = 3;
const BIN_COUNT: usize = 1024;
const BIN_M: f32 = 0.112;
const NONE: u16 = u16::MAX;
const SIZE: [usize; 3] = [7, 4, 6];
const PARTICLE_COUNT: usize = SIZE[0] * SIZE[1] * SIZE[2];
const SPACING_M: f32 = 0.095;
const SETTLING_DELAY_S: f32 = 0.70;
const STATIC_FRICTION_GRADE: f32 = 0.66;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SnowImpactParticle {
    pub position: Vec3,
    pub velocity: Vec3,
    pub mass_kg: f32,
    pub radius_m: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SnowImpactReceipt {
    pub elapsed_s: f32,
    pub initial_mass_kg: f64,
    pub total_mass_kg: f64,
    /// Mass partition at this instant. Settled and moving mass sum to total.
    pub airborne_mass_kg: f64,
    pub moving_grounded_mass_kg: f64,
    pub settled_mass_kg: f64,
    pub first_impact_s: Option<f32>,
    pub peak_impact_speed_mps: f32,
    pub initial_bonds: usize,
    pub broken_bonds: usize,
    pub fragment_count: usize,
    pub largest_fragment_particles: usize,
    pub settled_particles: usize,
    pub horizontal_span_m: f32,
}

#[derive(Clone)]
struct Bond {
    ends: [usize; 2],
    rest_m: f32,
    fracture_strain: f32,
    broken: bool,
}

struct ParticleBins {
    head: [u16; BIN_COUNT],
    next: [u16; PARTICLE_COUNT],
    keys: [IVec3; PARTICLE_COUNT],
}

impl ParticleBins {
    fn slot(key: IVec3) -> usize {
        let hash = key.x.wrapping_mul(73_856_093)
            ^ key.y.wrapping_mul(19_349_663)
            ^ key.z.wrapping_mul(83_492_791);
        hash as usize & (BIN_COUNT - 1)
    }

    fn rebuild(&mut self, particles: &[SnowImpactParticle]) {
        self.head.fill(NONE);
        for (i, particle) in particles.iter().enumerate() {
            let key = (particle.position / BIN_M).floor().as_ivec3();
            let slot = Self::slot(key);
            self.keys[i] = key;
            self.next[i] = self.head[slot];
            self.head[slot] = i as u16;
        }
    }

    /// Resolve hard sphere overlap using frozen bins for one solver pass.
    fn separate(&self, particles: &mut [SnowImpactParticle]) {
        for i in 0..particles.len() {
            for z in -1..=1 {
                for y in -1..=1 {
                    for x in -1..=1 {
                        let key = self.keys[i] + IVec3::new(x, y, z);
                        let mut cursor = self.head[Self::slot(key)];
                        while cursor != NONE {
                            let j = usize::from(cursor);
                            cursor = self.next[j];
                            if j >= i || self.keys[j] != key {
                                continue;
                            }
                            let separation = particles[i].position - particles[j].position;
                            let limit = particles[i].radius_m + particles[j].radius_m;
                            let squared = separation.length_squared();
                            if squared < limit * limit {
                                let distance = squared.sqrt();
                                let normal = if distance > 1.0e-5 {
                                    separation / distance
                                } else {
                                    Vec3::X
                                };
                                let offset = normal * ((limit - distance) * 0.5);
                                particles[i].position += offset;
                                particles[j].position -= offset;
                            }
                        }
                    }
                }
            }
        }
    }
}

pub struct SnowImpact {
    particles: Vec<SnowImpactParticle>,
    bonds: Vec<Bond>,
    bins: ParticleBins,
    previous: [Vec3; PARTICLE_COUNT],
    floor_contact: [bool; PARTICLE_COUNT],
    floor_y: [f32; PARTICLE_COUNT],
    pending_s: f32,
    ticks: u32,
    initial_mass_kg: f64,
    first_impact_s: Option<f32>,
    peak_impact_speed_mps: f32,
}

impl std::fmt::Debug for SnowImpact {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("SnowImpact").field(&self.receipt()).finish()
    }
}

impl SnowImpact {
    /// Drop a dry slab above a rounded asymmetric obstacle on a flat plane.
    pub fn demo() -> Self {
        let [width, height, depth] = SIZE;
        let mut particles = Vec::with_capacity(PARTICLE_COUNT);
        let mut bonds = Vec::new();
        let index = |x, y, z| x + width * (y + height * z);

        for z in 0..depth {
            for y in 0..height {
                for x in 0..width {
                    let i = index(x, y, z);
                    let ripple = (i as f32 * 1.731).sin() * 0.008;
                    let pos = Vec3::new(
                        (x as f32 - 3.0) * SPACING_M - 0.16 + ripple,
                        1.67 + y as f32 * SPACING_M + 0.026 * (x as f32 - 3.0),
                        (z as f32 - 2.5) * SPACING_M + 0.11 - ripple * 0.7,
                    );
                    particles.push(SnowImpactParticle {
                        position: pos,
                        velocity: Vec3::new(0.22, -0.18, -0.12),
                        mass_kg: 0.121,
                        radius_m: 0.038 + 0.007 * (i as f32 * 0.723).sin().abs(),
                    });
                }
            }
        }

        // Diagonal supports give the slab shear stiffness. Only forward
        // links are traversed, with deliberately weaker fracture seams.
        let links = [
            (1, 0, 0),
            (0, 1, 0),
            (0, 0, 1),
            (1, 1, 0),
            (0, 1, 1),
            (1, 0, 1),
        ];
        for z in 0..depth {
            for y in 0..height {
                for x in 0..width {
                    let i = index(x, y, z);
                    for (dx, dy, dz) in links {
                        let (nx, ny, nz) = (x + dx, y + dy, z + dz);
                        if nx >= width || ny >= height || nz >= depth {
                            continue;
                        }
                        let j = index(nx, ny, nz);
                        let weak = (x == 2 && dx != 0) || (z == 2 && dz != 0);
                        let variation = ((i * 17 + j * 29) % 11) as f32 / 10.0;
                        bonds.push(Bond {
                            ends: [i, j],
                            rest_m: particles[i].position.distance(particles[j].position),
                            fracture_strain: if weak {
                                0.020 + 0.010 * variation
                            } else {
                                0.084 + 0.042 * variation
                            },
                            broken: false,
                        });
                    }
                }
            }
        }

        let initial_mass_kg = particles.iter().map(|p| f64::from(p.mass_kg)).sum();
        Self {
            particles,
            bonds,
            bins: ParticleBins {
                head: [NONE; BIN_COUNT],
                next: [NONE; PARTICLE_COUNT],
                keys: [IVec3::ZERO; PARTICLE_COUNT],
            },
            previous: [Vec3::ZERO; PARTICLE_COUNT],
            floor_contact: [false; PARTICLE_COUNT],
            floor_y: [0.0; PARTICLE_COUNT],
            pending_s: 0.0,
            ticks: 0,
            initial_mass_kg,
            first_impact_s: None,
            peak_impact_speed_mps: 0.0,
        }
    }

    /// Advance at 240 Hz using at most 12 substeps per call. Time above 50 ms
    /// is discarded so a stalled host frame cannot trigger a catch-up spiral.
    pub fn step(&mut self, dt_s: f32) {
        self.step_on(dt_s, Self::ground_height_m);
    }

    /// Advance against a host heightfield in the same local coordinates as
    /// the particles. Supply a finite, repeatable height for each position.
    pub fn step_on(&mut self, dt_s: f32, height: impl Fn(Vec2) -> f32) {
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return;
        }
        self.pending_s += dt_s.min(DT * MAX_STEPS as f32);
        for _ in 0..MAX_STEPS {
            if self.pending_s + 1.0e-7 < DT {
                break;
            }
            self.pending_s = (self.pending_s - DT).max(0.0);
            self.substep(&height);
        }
    }

    pub fn particles(&self) -> &[SnowImpactParticle] {
        &self.particles
    }

    /// Height of the plane and its smooth raised obstacle in fixture space.
    pub fn ground_height_m(xz: Vec2) -> f32 {
        let x = (xz.x - 0.12) / 0.40;
        let z = (xz.y + 0.05) / 0.28;
        0.32 * (1.0 - x * x - z * z).max(0.0).powi(2)
    }

    fn project_ground(&mut self, height: &impl Fn(Vec2) -> f32, settling: bool) {
        for (i, p) in self.particles.iter_mut().enumerate() {
            let xz = Vec2::new(p.position.x, p.position.z);
            let surface_y = height(xz) + p.radius_m;
            self.floor_y[i] = surface_y;
            let penetration = surface_y - p.position.y;
            if penetration < 0.0 {
                continue;
            }

            if !self.floor_contact[i] {
                self.first_impact_s.get_or_insert(self.ticks as f32 * DT);
                self.peak_impact_speed_mps =
                    self.peak_impact_speed_mps.max((-p.velocity.y).max(0.0));
                self.floor_contact[i] = true;
            }

            let dx = Vec2::new(0.005, 0.0);
            let dz = Vec2::new(0.0, 0.005);
            let slope = Vec2::new(
                height(xz + dx) - height(xz - dx),
                height(xz + dz) - height(xz - dz),
            ) / 0.010;
            let horizontal_speed = Vec2::new(p.velocity.x, p.velocity.z).length_squared();
            if settling
                && slope.length_squared() <= STATIC_FRICTION_GRADE.powi(2)
                && horizontal_speed <= 0.22_f32.powi(2)
            {
                // Static friction supports a slow clump on a shallow grade.
                p.position.y = surface_y;
                continue;
            }
            p.position +=
                Vec3::new(-slope.x, 1.0, -slope.y) * (penetration / (1.0 + slope.length_squared()));
        }
    }

    fn solve_bonds(&mut self, break_bonds: bool) {
        for bond in &mut self.bonds {
            if bond.broken {
                continue;
            }
            let [a, b] = bond.ends;
            let delta = self.particles[b].position - self.particles[a].position;
            let length = delta.length();
            let error_m = length - bond.rest_m;
            if break_bonds && error_m.abs() > bond.rest_m * bond.fracture_strain {
                bond.broken = true;
                continue;
            }
            let offset = delta * (0.34 * error_m / length.max(1.0e-6));
            self.particles[a].position += offset;
            self.particles[b].position -= offset;
        }
    }

    fn substep(&mut self, height: &impl Fn(Vec2) -> f32) {
        self.ticks = self.ticks.saturating_add(1);
        let settling = self
            .first_impact_s
            .is_some_and(|first| self.ticks as f32 * DT - first > SETTLING_DELAY_S);
        self.floor_contact.fill(false);
        for (i, p) in self.particles.iter_mut().enumerate() {
            self.previous[i] = p.position;
            p.velocity.y -= 9.81 * DT;
            p.position += p.velocity * DT;
        }
        for i in 0..SOLVER_PASSES {
            self.project_ground(height, settling);
            self.solve_bonds(i == 0 && self.first_impact_s.is_some());
            if self.first_impact_s.is_none() {
                continue;
            }
            self.bins.rebuild(&self.particles);
            self.bins.separate(&mut self.particles);
        }
        self.project_ground(height, settling);
        if settling {
            self.finish_settling();
            return;
        }
        for (i, p) in self.particles.iter_mut().enumerate() {
            // No bounce impulse is added. Once on the bed, sliding loses
            // energy, and cohesive chunks settle from the same positions.
            let velocity = (p.position - self.previous[i]) / DT;
            let damping = if self.floor_contact[i] { 0.82 } else { 0.997 };
            p.velocity = (velocity * damping).clamp_length_max(8.5);
        }
    }

    fn finish_settling(&mut self) {
        let groups = self.fragment_groups();
        let mut supported = [false; PARTICLE_COUNT];
        let mut sum_motion = [Vec3::ZERO; PARTICLE_COUNT];
        let mut count = [0_u16; PARTICLE_COUNT];
        for (i, p) in self.particles.iter().enumerate() {
            let root = groups[i];
            supported[root] |= self.floor_contact[i];
            sum_motion[root] += p.position - self.previous[i];
            count[root] += 1;
        }
        for (i, p) in self.particles.iter_mut().enumerate() {
            let root = groups[i];
            let velocity = (p.position - self.previous[i]) / DT;
            p.velocity = if supported[root] {
                // A contact carries the connected fragment. Keep translation
                // but damp the internal correction velocities that otherwise
                // feed positional constraint error back into the next solve.
                let bulk = sum_motion[root] / (f32::from(count[root]) * DT);
                let damped = bulk * Vec3::new(0.66, 0.24, 0.66) + (velocity - bulk) * 0.09;
                if damped.length_squared() < 0.018_f32.powi(2) {
                    Vec3::ZERO
                } else {
                    damped
                }
            } else {
                velocity * 0.997
            }
            .clamp_length_max(8.5);
        }
    }

    pub fn receipt(&self) -> SnowImpactReceipt {
        let mut min = Vec2::splat(f32::INFINITY);
        let mut max = Vec2::splat(f32::NEG_INFINITY);
        let mut airborne_mass_kg = 0.0;
        let mut moving_grounded_mass_kg = 0.0;
        let mut settled_mass_kg = 0.0;
        let mut settled_particles = 0;
        let groups = self.fragment_groups();
        let mut supported = [false; PARTICLE_COUNT];
        let mut fastest_squared = [0.0_f32; PARTICLE_COUNT];
        let mut sizes = [0; PARTICLE_COUNT];
        for (i, p) in self.particles.iter().enumerate() {
            let root = groups[i];
            supported[root] |= self.floor_contact[i] || p.position.y - self.floor_y[i] <= 0.012;
            fastest_squared[root] = fastest_squared[root].max(p.velocity.length_squared());
            sizes[root] += 1;
        }
        for (i, p) in self.particles.iter().enumerate() {
            let xz = Vec2::new(p.position.x, p.position.z);
            min = min.min(xz);
            max = max.max(xz);
            let mass = f64::from(p.mass_kg);
            let speed = p.velocity.length_squared();
            let root = groups[i];
            if self.first_impact_s.is_some()
                && (supported[root] && fastest_squared[root] < 0.075_f32.powi(2)
                    || speed < 0.045_f32.powi(2)
                        && p.position.y - self.floor_y[i] <= 3.0 * p.radius_m)
            {
                settled_mass_kg += mass;
                settled_particles += 1;
            } else if !supported[root] {
                airborne_mass_kg += mass;
            } else {
                moving_grounded_mass_kg += mass;
            }
        }
        let fragment_count = sizes.iter().filter(|&&size| size > 0).count();
        let largest_fragment_particles = sizes.into_iter().max().unwrap_or_default();
        SnowImpactReceipt {
            elapsed_s: self.ticks as f32 * DT,
            initial_mass_kg: self.initial_mass_kg,
            total_mass_kg: airborne_mass_kg + moving_grounded_mass_kg + settled_mass_kg,
            airborne_mass_kg,
            moving_grounded_mass_kg,
            settled_mass_kg,
            first_impact_s: self.first_impact_s,
            peak_impact_speed_mps: self.peak_impact_speed_mps,
            initial_bonds: self.bonds.len(),
            broken_bonds: self.bonds.iter().filter(|bond| bond.broken).count(),
            fragment_count,
            largest_fragment_particles,
            settled_particles,
            horizontal_span_m: (max - min).length(),
        }
    }

    fn fragment_groups(&self) -> [usize; PARTICLE_COUNT] {
        fn root(groups: &mut [usize; PARTICLE_COUNT], mut i: usize) -> usize {
            while groups[i] != i {
                groups[i] = groups[groups[i]];
                i = groups[i];
            }
            i
        }
        let mut groups = std::array::from_fn(|i| i);
        for bond in self.bonds.iter().filter(|bond| !bond.broken) {
            let a = root(&mut groups, bond.ends[0]);
            let b = root(&mut groups, bond.ends[1]);
            groups[b] = a;
        }
        std::array::from_fn(|i| root(&mut groups, i))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn slab_falls_coherently_fractures_and_settles_without_losing_mass() {
        let mut shot = SnowImpact::demo();
        let initial = shot.receipt();
        for _ in 0..20 {
            shot.step(1.0 / 60.0);
        }
        let falling = shot.receipt();
        assert_eq!(falling.first_impact_s, None);
        assert_eq!(falling.broken_bonds, 0);
        assert_eq!(falling.fragment_count, 1);
        assert!((falling.horizontal_span_m - initial.horizontal_span_m).abs() < 0.03);
        assert!(shot.particles()[0].position.y < 1.3);

        let mut durations = Vec::new();
        for _ in 20..300 {
            let clock = Instant::now();
            shot.step(1.0 / 60.0);
            durations.push(clock.elapsed());
        }
        durations.sort_unstable();
        let final_state = shot.receipt();
        eprintln!(
            "{final_state:?}\n240 Hz solver, four substeps per 60 Hz call: median {:?}, p95 {:?}",
            durations[durations.len() / 2],
            durations[durations.len() * 95 / 100],
        );
        assert!(
            final_state
                .first_impact_s
                .is_some_and(|s| (0.35..0.65).contains(&s))
        );
        assert!(final_state.broken_bonds > 20);
        assert!(final_state.broken_bonds < final_state.initial_bonds);
        assert!(final_state.fragment_count >= 3);
        assert!(final_state.largest_fragment_particles < PARTICLE_COUNT / 2);
        assert!(final_state.horizontal_span_m > initial.horizontal_span_m * 1.2);
        assert!(final_state.settled_mass_kg > initial.initial_mass_kg * 0.70);
        assert_eq!(final_state.total_mass_kg, initial.initial_mass_kg);
        assert!(shot.particles().iter().all(|p| {
            let floor = SnowImpact::ground_height_m(Vec2::new(p.position.x, p.position.z));
            p.position.is_finite() && p.position.y + 0.004 >= floor + p.radius_m
        }));
    }

    #[test]
    fn custom_support_translates_the_collision_timing() {
        let mut regular = SnowImpact::demo();
        let mut raised = SnowImpact::demo();
        for _ in 0..60 {
            regular.step(1.0 / 60.0);
            raised.step_on(1.0 / 60.0, |p| SnowImpact::ground_height_m(p) + 0.31);
        }
        let regular = regular.receipt();
        let raised = raised.receipt();
        assert!(raised.first_impact_s.unwrap() + 0.04 < regular.first_impact_s.unwrap());
        assert!(raised.peak_impact_speed_mps < regular.peak_impact_speed_mps);
        assert_eq!(regular.total_mass_kg, raised.total_mass_kg);
    }

    #[test]
    fn bonded_fragments_settle_on_a_graded_corridor() {
        let ground = |p: Vec2| {
            0.23 * p.x - 0.17 * p.y
                + SnowImpact::ground_height_m(p) * 0.48
                + 0.013 * (p.x * 9.0 + p.y * 6.0).sin()
        };
        let mut shot = SnowImpact::demo();
        for _ in 0..540 {
            shot.step_on(1.0 / 120.0, ground);
        }
        let state = shot.receipt();
        eprintln!("Graded corridor: {state:?}");
        assert!(state.broken_bonds > 80);
        assert!(state.fragment_count > 1);
        assert!(state.settled_mass_kg > state.initial_mass_kg * 0.80);
        assert_eq!(state.total_mass_kg, state.initial_mass_kg);
    }

    #[test]
    fn replay_is_deterministic_and_stalled_frames_have_a_work_cap() {
        let mut a = SnowImpact::demo();
        let mut b = SnowImpact::demo();
        a.step(f32::NAN);
        a.step(-1.0);
        assert_eq!(a.receipt().elapsed_s, 0.0);
        a.step(80.0);
        for _ in 0..3 {
            b.step(1.0 / 60.0);
        }
        assert_eq!(a.ticks, MAX_STEPS as u32);
        for _ in 0..80 {
            a.step(1.0 / 60.0);
            b.step(1.0 / 60.0);
        }
        assert_eq!(a.particles(), b.particles());
        assert_eq!(a.receipt(), b.receipt());
    }
}
