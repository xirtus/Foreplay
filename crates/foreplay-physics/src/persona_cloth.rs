//! Physics-side wrapper for `foreplay-persona` XPBD garment cloth simulation,
//! body capsule collision, and quantized bake-cache capture.

use bevy_math::Vec3;
use foreplay_persona::garment_cloth::{GarmentBakeCache, GarmentDrapeSolver};
use serde::{Deserialize, Serialize};

/// Collision capsule representing a character limb or torso segment for garment draping.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PersonaBodyCapsule {
    /// Segment start endpoint in world/character space (meters).
    pub a: Vec3,
    /// Segment end endpoint in world/character space (meters).
    pub b: Vec3,
    /// Capsule radius (meters).
    pub radius: f32,
}

impl PersonaBodyCapsule {
    /// Creates a new body collision capsule.
    #[must_use]
    pub const fn new(a: Vec3, b: Vec3, radius: f32) -> Self {
        Self { a, b, radius }
    }

    /// Converts to the `(a, b, radius)` tuple expected by [`GarmentDrapeSolver::step_xpbd`].
    #[must_use]
    pub const fn as_tuple(self) -> (Vec3, Vec3, f32) {
        (self.a, self.b, self.radius)
    }
}

/// Garment cloth simulation rig combining a [`GarmentDrapeSolver`], body collision capsules,
/// and an optional [`GarmentBakeCache`] for quantized frame capture.
#[derive(Debug, Clone)]
pub struct PersonaClothRig {
    /// XPBD garment solver state.
    pub solver: GarmentDrapeSolver,
    /// Body collision capsules pushed against garment particles each substep.
    pub capsules: Vec<PersonaBodyCapsule>,
    /// Optional quantized `i16` frame-delta bake cache.
    pub bake_cache: Option<GarmentBakeCache>,
    /// Reusable scratch buffer avoiding per-step heap allocation of capsule tuples.
    capsule_tuples: Vec<(Vec3, Vec3, f32)>,
}

impl PartialEq for PersonaClothRig {
    fn eq(&self, other: &Self) -> bool {
        self.solver == other.solver
            && self.capsules == other.capsules
            && self.bake_cache == other.bake_cache
    }
}

impl PersonaClothRig {
    /// Creates a new [`PersonaClothRig`].
    #[must_use]
    pub fn new(
        solver: GarmentDrapeSolver,
        capsules: Vec<PersonaBodyCapsule>,
        bake_cache: Option<GarmentBakeCache>,
    ) -> Self {
        let capsule_tuples = Vec::with_capacity(capsules.len());
        Self {
            solver,
            capsules,
            bake_cache,
            capsule_tuples,
        }
    }

    /// Advances the garment simulation by a fixed timestep `dt` split into `substeps`
    /// XPBD iterations, resolving collisions against [`Self::capsules`].
    pub fn step_fixed(&mut self, dt: f32, substeps: u32, gravity: Vec3) {
        self.capsule_tuples.clear();
        self.capsule_tuples
            .extend(self.capsules.iter().copied().map(PersonaBodyCapsule::as_tuple));
        self.solver
            .step_xpbd(dt, substeps, &self.capsule_tuples, gravity);
    }

    /// Captures the current particle positions into [`Self::bake_cache`], initializing
    /// the cache from `base_positions` at 60 FPS if none is present yet, and returns
    /// the baked frame index.
    pub fn bake_current_frame(&mut self, base_positions: &[Vec3]) -> usize {
        let cache = self
            .bake_cache
            .get_or_insert_with(|| GarmentBakeCache::new(base_positions.to_vec(), 60.0));
        cache.encode_frame(&self.solver.particles)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::Vec2;
    use foreplay_persona::garment_cloth::PatternPanel2D;

    fn sample_panel() -> PatternPanel2D {
        PatternPanel2D {
            name: "test_cloth".to_string(),
            vertices_2d: vec![
                Vec2::new(-0.2, 0.4),
                Vec2::new(0.2, 0.4),
                Vec2::new(-0.2, 0.0),
                Vec2::new(0.2, 0.0),
            ],
            triangles: vec![[0, 2, 1], [1, 2, 3]],
            stretch_stiffness: 0.95,
            bend_stiffness: 0.4,
        }
    }

    fn point_to_segment_distance(p: Vec3, a: Vec3, b: Vec3) -> f32 {
        let ab = b - a;
        let len_sq = ab.length_squared();
        if len_sq <= 1e-8 {
            return p.distance(a);
        }
        let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
        p.distance(a + ab * t)
    }

    #[test]
    fn fixed_step_is_deterministic_and_respects_capsule_collision() {
        let panel = sample_panel();
        let mut solver_a = GarmentDrapeSolver::from_patterns(std::slice::from_ref(&panel), &[]);
        solver_a.pin_particle(0);
        solver_a.pin_particle(1);

        let solver_b = solver_a.clone();
        let capsules = vec![PersonaBodyCapsule::new(
            Vec3::new(0.0, 0.1, 0.0),
            Vec3::new(0.0, 0.3, 0.0),
            0.18,
        )];

        let mut rig_a = PersonaClothRig::new(solver_a, capsules.clone(), None);
        let mut rig_b = PersonaClothRig::new(solver_b, capsules, None);

        let gravity = Vec3::new(0.0, -9.81, 0.0);
        for _ in 0..30 {
            rig_a.step_fixed(1.0 / 60.0, 4, gravity);
            rig_b.step_fixed(1.0 / 60.0, 4, gravity);
        }

        assert_eq!(
            rig_a.solver.particles, rig_b.solver.particles,
            "identical fixed-timestep inputs must yield deterministic particle positions"
        );

        let cap = rig_a.capsules[0];
        for &pos in &rig_a.solver.particles[2..] {
            assert!(pos.is_finite());
            let dist = point_to_segment_distance(pos, cap.a, cap.b);
            assert!(
                dist >= cap.radius - 1e-4,
                "free cloth particle penetrated capsule: dist={dist} < radius={}",
                cap.radius
            );
        }
    }

    #[test]
    fn bake_current_frame_captures_and_decodes_within_i16_tolerance() {
        let panel = sample_panel();
        let mut solver = GarmentDrapeSolver::from_patterns(&[panel], &[]);
        solver.pin_particle(0);
        solver.pin_particle(1);

        let base_positions = solver.particles.clone();
        let capsules = vec![PersonaBodyCapsule::new(
            Vec3::new(0.0, 0.1, 0.0),
            Vec3::new(0.0, 0.3, 0.0),
            0.16,
        )];
        let mut rig = PersonaClothRig::new(solver, capsules, None);

        let gravity = Vec3::new(0.0, -9.81, 0.0);
        for _ in 0..10 {
            rig.step_fixed(1.0 / 60.0, 4, gravity);
        }
        let frame0 = rig.bake_current_frame(&base_positions);
        assert_eq!(frame0, 0);

        for _ in 0..10 {
            rig.step_fixed(1.0 / 60.0, 4, gravity);
        }
        let frame1 = rig.bake_current_frame(&base_positions);
        assert_eq!(frame1, 1);

        let cache = rig
            .bake_cache
            .as_ref()
            .expect("bake_current_frame should initialize bake_cache");
        assert_eq!(cache.frames.len(), 2);

        let mut decoded = vec![Vec3::ZERO; base_positions.len()];
        cache.sample_frame(frame1, &mut decoded);
        for (sim, dec) in rig.solver.particles.iter().zip(decoded.iter()) {
            assert!(
                sim.distance(*dec) < 1e-3,
                "decoded baked position {dec:?} drifted from simulated {sim:?}"
            );
        }
    }
}
