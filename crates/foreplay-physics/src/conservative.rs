//! TMEM-Zero M-067. Opt-in conservative translation under uniform gravity
//! and undamped Hooke springs. This is a free-flight solver. It does not run
//! contacts, triggers, friction, angular dynamics or the world's ground plane.
//! Choose dt to resolve the fastest mode. Neither method is unconditionally stable.

use crate::{PhysicsBody3D, PhysicsWorldState};
use bevy_math::DVec3;
use foreplay_ir::NodeId;
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SymplecticMethod {
    VelocityVerlet,
    Yoshida4,
}

#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
pub enum ConservativeError {
    #[error("only free bodies with positive mass and undamped springs are supported")]
    UnsupportedConstraint,
    #[error("invalid body, gravity or spring parameters")]
    InvalidParameters,
    #[error("duplicate, missing or mismatched body identifier")]
    InvalidTopology,
    #[error("a stretched or compressed spring has no defined direction")]
    CoincidentEndpoints,
    #[error("non-finite timestep or motion outside the world's finite f32 range")]
    NonFinite,
}

#[derive(Clone, Copy, Debug)]
struct Particle {
    id: NodeId,
    mass: f64,
    position: DVec3,
    velocity: DVec3,
}

#[derive(Clone, Copy, Debug)]
struct Spring {
    a: usize,
    b: usize,
    rest: f64,
    stiffness: f64,
}

/// Compile a fixed topology once. Steps operate on preallocated double-precision
/// buffers so publishing f32 motion never feeds quantization back into the solver.
#[derive(Clone, Debug)]
pub struct ConservativeIsland3D {
    gravity: DVec3,
    particles: Vec<Particle>,
    scratch: Vec<Particle>,
    springs: Vec<Spring>,
}

impl ConservativeIsland3D {
    pub fn from_world(world: &PhysicsWorldState) -> Result<Self, ConservativeError> {
        use ConservativeError::*;
        if !world.gravity.is_finite() {
            return Err(InvalidParameters);
        }
        if !world.distance_joints.is_empty() || !world.hinge_joints.is_empty() {
            return Err(UnsupportedConstraint);
        }
        let mut indices = std::collections::HashMap::new();
        let mut particles = Vec::with_capacity(world.bodies.len());
        for body in &world.bodies {
            if body.grounded || body.mass <= 0.0 {
                return Err(UnsupportedConstraint);
            }
            if !body.mass.is_finite() || !body.velocity.is_finite() || !body.position.is_finite() {
                return Err(InvalidParameters);
            }
            if indices.insert(body.id, particles.len()).is_some() {
                return Err(InvalidTopology);
            }
            particles.push(Particle {
                id: body.id,
                mass: body.mass.into(),
                position: body.position.as_dvec3(),
                velocity: body.velocity.as_dvec3(),
            });
        }
        let mut springs = Vec::with_capacity(world.spring_joints.len());
        for joint in &world.spring_joints {
            if joint.damping != 0.0 {
                return Err(UnsupportedConstraint);
            }
            if !joint.rest_length.is_finite()
                || joint.rest_length < 0.0
                || !joint.stiffness.is_finite()
                || joint.stiffness < 0.0
            {
                return Err(InvalidParameters);
            }
            let a = *indices.get(&joint.body_a).ok_or(InvalidTopology)?;
            let b = *indices.get(&joint.body_b).ok_or(InvalidTopology)?;
            if a == b {
                return Err(InvalidTopology);
            }
            springs.push(Spring {
                a,
                b,
                rest: joint.rest_length.into(),
                stiffness: joint.stiffness.into(),
            });
        }
        Ok(Self {
            gravity: world.gravity.as_dvec3(),
            scratch: particles.clone(),
            particles,
            springs,
        })
    }

    /// Advance in seconds, allowing negative dt for reversibility checks.
    /// A step commits only if the resulting motion fits the world's finite f32
    /// range. Failure leaves the last accepted state untouched.
    pub fn step(&mut self, dt: f64, method: SymplecticMethod) -> Result<(), ConservativeError> {
        if !dt.is_finite() {
            return Err(ConservativeError::NonFinite);
        }
        if dt == 0.0 {
            return Ok(());
        }
        self.scratch.copy_from_slice(&self.particles);
        // w1 = 1/(2 - cbrt(2)), w0 = 1 - 2*w1. Merge adjacent
        // half-kicks, since positions do not change between them.
        const W1: f64 = 1.351_207_191_959_657_8;
        const W0: f64 = 1.0 - 2.0 * W1;
        let weights: &[f64] = match method {
            SymplecticMethod::VelocityVerlet => &[1.0],
            SymplecticMethod::Yoshida4 => &[W1, W0, W1],
        };
        let mut previous = 0.0;
        for &weight in weights {
            let drift = weight * dt;
            if !drift.is_finite() {
                return Err(ConservativeError::NonFinite);
            }
            self.kick(0.5 * (previous + weight) * dt)?;
            for p in &mut self.scratch {
                p.position += p.velocity * drift;
            }
            previous = weight;
        }
        self.kick(0.5 * previous * dt)?;
        if self
            .scratch
            .iter()
            .any(|p| !p.position.as_vec3().is_finite() || !p.velocity.as_vec3().is_finite())
        {
            return Err(ConservativeError::NonFinite);
        }
        std::mem::swap(&mut self.particles, &mut self.scratch);
        Ok(())
    }

    fn kick(&mut self, dt: f64) -> Result<(), ConservativeError> {
        for p in &mut self.scratch {
            p.velocity += self.gravity * dt;
        }
        for &Spring {
            a,
            b,
            rest,
            stiffness,
        } in &self.springs
        {
            let [a, b] = self
                .scratch
                .get_disjoint_mut([a, b])
                .expect("validated spring indices");
            let delta = b.position - a.position;
            let offset = if rest == 0.0 || stiffness == 0.0 {
                delta
            } else {
                let length = delta.length();
                if length == 0.0 {
                    return Err(ConservativeError::CoincidentEndpoints);
                }
                delta * ((length - rest) / length)
            };
            let impulse = offset * (stiffness * dt);
            a.velocity += impulse / a.mass;
            b.velocity -= impulse / b.mass;
        }
        Ok(())
    }

    /// Translational kinetic energy plus gravitational and elastic potential.
    #[must_use]
    pub fn energy(&self) -> f64 {
        let bodies = self
            .particles
            .iter()
            .map(|p| p.mass * (0.5 * p.velocity.length_squared() - self.gravity.dot(p.position)));
        let springs = self.springs.iter().map(|s| {
            let distance = self.particles[s.a]
                .position
                .distance(self.particles[s.b].position);
            0.5 * s.stiffness * (distance - s.rest).powi(2)
        });
        bodies.chain(springs).sum()
    }

    /// Publish only position and velocity to a snapshot with matching body order.
    /// The caller controls the world clock and any trigger updates.
    pub fn write_motion(&self, bodies: &mut [PhysicsBody3D]) -> Result<(), ConservativeError> {
        if bodies.len() != self.particles.len()
            || bodies
                .iter()
                .zip(&self.particles)
                .any(|(b, p)| b.id != p.id)
        {
            return Err(ConservativeError::InvalidTopology);
        }
        for (body, p) in bodies.iter_mut().zip(&self.particles) {
            body.position = p.position.as_vec3();
            body.velocity = p.velocity.as_vec3();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Collider3D, SpringJoint3D};
    use SymplecticMethod::*;
    use bevy_math::Vec3;

    fn pair() -> PhysicsWorldState {
        let mut world = PhysicsWorldState::new();
        world.gravity = Vec3::ZERO;
        for (i, x) in [(1, -1.0), (2, 0.5)] {
            let mut p = PhysicsBody3D::new(
                NodeId::new(i, 1).unwrap(),
                Vec3::X * x,
                Collider3D::Sphere { radius: 0.05 },
            );
            p.mass = i as f32;
            world.add_body(p);
        }
        world.add_spring_joint(SpringJoint3D {
            body_a: world.bodies[0].id,
            body_b: world.bodies[1].id,
            rest_length: 1.0,
            stiffness: 6.0,
            damping: 0.0,
        });
        world
    }

    #[test]
    fn yoshida_peak_drift_and_momenta_over_10000_ticks() {
        let mut world = pair();
        world.bodies[0].velocity = Vec3::Y * 0.5;
        world.bodies[1].velocity = Vec3::NEG_Y * 0.25;
        for hz in [20, 30] {
            let mut island = ConservativeIsland3D::from_world(&world).unwrap();
            let e0 = island.energy();
            assert_eq!(e0, 0.9375);
            let mut peak = 0.0_f64;
            for _ in 0..10000 {
                island.step(1.0 / hz as f64, Yoshida4).unwrap();
                peak = peak.max((island.energy() / e0 - 1.0).abs());
                let mut linear = DVec3::ZERO;
                let mut angular = DVec3::ZERO;
                for p in &island.particles {
                    linear += p.velocity * p.mass;
                    angular += p.position.cross(p.velocity) * p.mass;
                }
                assert!(linear.length() < 1e-11);
                assert!((angular + DVec3::Z * 0.75).length() < 1e-11);
            }
            eprintln!("{hz} Hz peak relative energy error = {peak:e}");
            assert!(peak <= 1e-4);
        }
    }

    #[test]
    fn harmonic_error_scales_with_order_and_steps_reverse() {
        // Reduced mass 2/3 gives frequency 3 rad/s, initial extension 0.5.
        let exact = 1.0 + 0.5 * 3.0_f64.cos();
        for (method, ratio) in [(VelocityVerlet, 4.0), (Yoshida4, 16.0)] {
            let error = |n| {
                let mut island = ConservativeIsland3D::from_world(&pair()).unwrap();
                let dt = 1.0 / n as f64;
                for _ in 0..n {
                    island.step(dt, method).unwrap();
                }
                let separation = island.particles[1].position.x - island.particles[0].position.x;
                for _ in 0..n {
                    island.step(-dt, method).unwrap();
                }
                for (p, b) in island.particles.iter().zip(pair().bodies) {
                    assert!(p.position.distance(b.position.as_dvec3()) < 1e-12);
                    assert!(p.velocity.length() < 1e-12);
                }
                (exact - separation).abs()
            };
            let measured = error(40) / error(80);
            assert!(
                (measured / ratio - 1.0).abs() < 0.02,
                "{method:?} ratio {measured}"
            );
        }
    }

    #[test]
    fn gravity_motion_publishes_atomically() {
        let mut world = pair();
        world.spring_joints.clear();
        world.gravity = Vec3::NEG_Y * 10.0;
        let mut island = ConservativeIsland3D::from_world(&world).unwrap();
        island.step(0.5, Yoshida4).unwrap();
        world.bodies.swap(0, 1);
        assert_eq!(
            island.write_motion(&mut world.bodies),
            Err(ConservativeError::InvalidTopology)
        );
        assert_eq!(world.bodies[0].velocity, Vec3::ZERO);
        world.bodies.swap(0, 1);
        island.write_motion(&mut world.bodies).unwrap();
        assert_eq!(world.bodies[0].position, Vec3::new(-1.0, -1.25, 0.0));
        assert_eq!(world.bodies[1].velocity, Vec3::NEG_Y * 5.0);
    }

    #[test]
    fn overflow_preserves_publishable_motion_and_subsequent_steps() {
        let mut world = pair();
        world.spring_joints.clear();
        world.bodies[1].velocity = Vec3::X;
        world.gravity = Vec3::Y;
        for method in [VelocityVerlet, Yoshida4] {
            let mut island = ConservativeIsland3D::from_world(&world).unwrap();
            let mut reference = island.clone();
            // The first timestep overflows only on publication to the f32 world.
            // The second overflows intermediate f64 increments as well.
            for dt in [1e20, f64::MAX] {
                assert_eq!(island.step(dt, method), Err(ConservativeError::NonFinite));
                let mut published = world.bodies.clone();
                island.write_motion(&mut published).unwrap();
                assert_eq!(published, world.bodies);
            }
            island.step(0.25, method).unwrap();
            reference.step(0.25, method).unwrap();
            let mut actual = world.bodies.clone();
            let mut expected = actual.clone();
            island.write_motion(&mut actual).unwrap();
            reference.write_motion(&mut expected).unwrap();
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn failed_kick_does_not_commit_partial_motion() {
        let mut world = pair();
        world.spring_joints[0].damping = 0.5;
        assert_eq!(
            ConservativeIsland3D::from_world(&world).unwrap_err(),
            ConservativeError::UnsupportedConstraint
        );
        world.spring_joints[0].damping = 0.0;
        world.spring_joints[0].rest_length = 1.5;
        world.bodies[0].velocity = 1.5 * Vec3::X;
        let mut island = ConservativeIsland3D::from_world(&world).unwrap();
        assert_eq!(
            island.step(1.0, VelocityVerlet),
            Err(ConservativeError::CoincidentEndpoints)
        );
        assert_eq!(
            island.step(f64::NAN, Yoshida4),
            Err(ConservativeError::NonFinite)
        );
        let before = world.bodies.clone();
        island.write_motion(&mut world.bodies).unwrap();
        assert_eq!(world.bodies, before);
        island.step(0.01, VelocityVerlet).unwrap();
    }
}
