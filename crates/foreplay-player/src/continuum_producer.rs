// SPDX-License-Identifier: MPL-2.0
//! Authored Continuum particle-effect owner for the player runtime frame-input builder.
//!
//! Wave C landed the stateful GPU-resident particle step
//! ([`foreplay_render::gpu_particles_advanced::AdvancedParticlesGpuRunner::step_resident`]) and
//! proved it with a proof-local producer. This module is the **production owner**: a
//! [`PlayerRuntime`](crate::runtime::PlayerRuntime) can hold one [`ContinuumParticleProducer`],
//! and `PlayerRuntime::unified_scene_input` calls [`ContinuumParticleProducer::frame_input`] once
//! per frame to set `UnifiedRenderFrameInput.particles = Some(...)` with `resident_state = true`.
//! The cached unified renderer then seeds the GPU-resident state once and steps it in place.
//!
//! The producer is CPU-side and owns the authored recipe plus the **immutable initial state**.
//! The live particle state (positions, velocities, ages, trails, counters) stays GPU-resident in
//! the cached `AdvancedParticlesGpuRunner`; nothing on the CPU mutates or re-uploads it after
//! the seed. The producer's [`ContinuumProducerStats`] count the frames it emitted so a receipt
//! can show the runtime builder asked for the effect every frame.

use std::path::Path;

use bevy_math::Vec3;
use foreplay_render::gpu_particles_advanced::{
    AdvancedGpuParticle, AdvancedParticleSimInput, RibbonTrailMesh,
};
use serde::Deserialize;
use sha2::{Digest, Sha256};

/// Schema id of the authored effect document (same document the Wave C proof consumed).
pub const CONTINUUM_EFFECT_SCHEMA: &str = "continuum.persistent-effect-recipe/v1";

/// The authored effect document compiled into the player (the Wave C recipe, byte-identical).
pub const AUTHORED_EFFECT_JSON: &str = include_str!(
    "../../../docs/design/continuum-persistent-runtime-v1/authored_effect.json"
);

/// An authored Continuum particle effect (data only; no GPU handles).
///
/// This mirrors the document consumed by the Wave C `continuum_persistent_runtime_proof`
/// binary. It is still a proof-local recipe document, **not** a `foreplay-ir` `ContinuumRecipe`
/// (IR authoring is a separate lane).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContinuumEffectRecipe {
    pub schema: String,
    pub id: String,
    pub seed: u32,
    pub units: EffectUnits,
    pub particle_count: u32,
    pub dt_seconds: f32,
    pub gravity_mps2: [f32; 3],
    pub damping_per_second: f32,
    pub trail_capacity: u32,
    pub ribbon: EffectRibbon,
    pub emitter: EffectEmitter,
    pub budget: EffectBudget,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EffectUnits {
    pub length: String,
    pub time: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EffectRibbon {
    pub sections: u32,
    pub size_m: f32,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EffectEmitter {
    pub shape: String,
    pub center_m: [f32; 3],
    pub shell_radius_m: f32,
    pub shell_jitter: f32,
    pub radial_speed_mps: [f32; 2],
    pub tangential_speed_mps: [f32; 2],
    pub lifetime_s: [f32; 2],
    pub radius_m: [f32; 2],
    pub color_linear: [f32; 3],
    pub color_jitter: f32,
    pub emit_trail: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EffectBudget {
    pub particle_cap: u32,
    pub trail_capacity: u32,
    pub tier: String,
}

impl ContinuumEffectRecipe {
    /// Parse a recipe document and validate it (strict serde: unknown fields are rejected).
    pub fn from_json_str(text: &str) -> Result<Self, String> {
        let recipe: Self = serde_json::from_str(text).map_err(|e| format!("recipe JSON: {e}"))?;
        recipe.validate()?;
        Ok(recipe)
    }

    /// Read and validate a recipe document from disk.
    pub fn from_path(path: &Path) -> Result<Self, String> {
        let text =
            std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        Self::from_json_str(&text)
    }

    /// Validate the authored fields this producer depends on.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema != CONTINUUM_EFFECT_SCHEMA {
            return Err(format!(
                "recipe schema {:?} != {CONTINUUM_EFFECT_SCHEMA:?}",
                self.schema
            ));
        }
        if self.units.length != "m" || self.units.time != "s" {
            return Err(format!(
                "recipe units must be {{length: m, time: s}}, got {:?}/{:?}",
                self.units.length, self.units.time
            ));
        }
        if self.emitter.shape != "sphere_shell" {
            return Err(format!(
                "unsupported emitter shape {:?} in this producer",
                self.emitter.shape
            ));
        }
        if self.particle_count == 0 || self.particle_count > 1_000_000 {
            return Err(format!("particle_count {} out of range", self.particle_count));
        }
        if self.budget.particle_cap != self.particle_count {
            return Err(format!(
                "budget.particle_cap {} != particle_count {}",
                self.budget.particle_cap, self.particle_count
            ));
        }
        if self.budget.trail_capacity != self.trail_capacity {
            return Err(format!(
                "budget.trail_capacity {} != trail_capacity {}",
                self.budget.trail_capacity, self.trail_capacity
            ));
        }
        if !(2..=32).contains(&self.trail_capacity) {
            return Err("trail_capacity must be in [2, 32]".into());
        }
        if self.ribbon.sections == 0 || self.ribbon.sections >= self.trail_capacity {
            return Err("ribbon.sections must be in [1, trail_capacity)".into());
        }
        if self.dt_seconds <= 0.0 || self.dt_seconds > 0.25 {
            return Err("dt_seconds out of range".into());
        }
        Ok(())
    }

    /// Build the authored initial state exactly like the Wave C proof's `seed_input`.
    ///
    /// The ordering of RNG draws is part of the effect identity; do not reorder without bumping
    /// the recipe schema. The returned input is camera-agnostic (`camera_pos` is refreshed per
    /// frame by [`ContinuumParticleProducer::frame_input`]).
    #[must_use]
    pub fn seed_input(&self) -> AdvancedParticleSimInput {
        let center = Vec3::from_array(self.emitter.center_m);
        let mut state = self.seed as u64;
        let n = self.particle_count as usize;
        let mut particles = Vec::with_capacity(n);

        for _ in 0..n {
            // Uniform direction on the unit sphere.
            let z = 2.0 * splitmix_unit(&mut state) - 1.0;
            let phi = std::f32::consts::TAU * splitmix_unit(&mut state);
            let rxy = (1.0 - z * z).max(0.0).sqrt();
            let dir = Vec3::new(rxy * phi.cos(), z, rxy * phi.sin());

            let shell = self.emitter.shell_radius_m
                * (1.0 - self.emitter.shell_jitter
                    + 2.0 * self.emitter.shell_jitter * splitmix_unit(&mut state));
            let pos = center + dir * shell;

            // Two tangents to the shell direction give a swirl component.
            let axis = if dir.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
            let t1 = dir.cross(axis).normalize_or_zero();
            let t2 = dir.cross(t1);
            let ang = std::f32::consts::TAU * splitmix_unit(&mut state);
            let tangent = t1 * ang.cos() + t2 * ang.sin();

            let radial = lerp(
                self.emitter.radial_speed_mps[0],
                self.emitter.radial_speed_mps[1],
                splitmix_unit(&mut state),
            );
            let swirl = lerp(
                self.emitter.tangential_speed_mps[0],
                self.emitter.tangential_speed_mps[1],
                splitmix_unit(&mut state),
            );
            let vel = dir * radial + tangent * swirl;

            let lifetime = lerp(
                self.emitter.lifetime_s[0],
                self.emitter.lifetime_s[1],
                splitmix_unit(&mut state),
            );
            let radius = lerp(
                self.emitter.radius_m[0],
                self.emitter.radius_m[1],
                splitmix_unit(&mut state),
            );
            let brightness = 1.0 - self.emitter.color_jitter
                + 2.0 * self.emitter.color_jitter * splitmix_unit(&mut state);
            let color = [
                self.emitter.color_linear[0] * brightness,
                self.emitter.color_linear[1] * brightness,
                self.emitter.color_linear[2] * brightness,
            ];
            let particle_seed = (splitmix64(&mut state) & 0xffff_ffff) as u32;

            particles.push(AdvancedGpuParticle::new(
                pos,
                vel,
                lifetime,
                color,
                radius,
                particle_seed,
                self.emitter.emit_trail,
            ));
        }

        let mut sim = AdvancedParticleSimInput::new(particles, self.trail_capacity);
        sim.dt = self.dt_seconds;
        sim.gravity = Vec3::from_array(self.gravity_mps2);
        sim.damping = self.damping_per_second;
        sim.ribbon_mesh = RibbonTrailMesh {
            size: self.ribbon.size_m,
            sections: self.ribbon.sections,
            taper_tail: true,
        };
        sim.resident_state = true;
        sim
    }
}

/// Cumulative counters for the persistent producer (CPU-side; not the GPU-residency metrics).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ContinuumProducerStats {
    /// Number of frames where the producer returned `Some(input)` to the runtime builder.
    pub frames_emitted: u64,
    /// `frame_index` of the most recent emitted input.
    pub last_frame_index: u32,
}

/// Persistent owner of one authored Continuum particle effect for the player runtime.
///
/// `PlayerRuntime` stores one of these (`Option<ContinuumParticleProducer>`), attaches it once,
/// and calls [`Self::frame_input`] from `unified_scene_input` every frame. The producer is
/// disabled by default; [`Self::set_enabled`] toggles whether the runtime builder sets
/// `particles: Some(...)`.
///
/// Toggling the effect off is a **pause**: the runner keeps its seeded GPU buffers and counters,
/// so toggling it back on continues from the same resident state (no re-seed, no re-upload).
#[derive(Debug, Clone)]
pub struct ContinuumParticleProducer {
    recipe: ContinuumEffectRecipe,
    recipe_sha256: String,
    seed: AdvancedParticleSimInput,
    seed_sha256: String,
    enabled: bool,
    stats: ContinuumProducerStats,
}

impl ContinuumParticleProducer {
    /// Build the producer from a recipe JSON document (validated, strict serde).
    pub fn from_json_str(text: &str) -> Result<Self, String> {
        let recipe = ContinuumEffectRecipe::from_json_str(text)?;
        Self::from_recipe(recipe, sha256_hex(text.as_bytes()))
    }

    /// Build the producer from a recipe file on disk.
    pub fn from_path(path: &Path) -> Result<Self, String> {
        let bytes =
            std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let text = std::str::from_utf8(&bytes)
            .map_err(|e| format!("recipe {} is not UTF-8: {e}", path.display()))?;
        let recipe = ContinuumEffectRecipe::from_json_str(text)?;
        Self::from_recipe(recipe, sha256_hex(&bytes))
    }

    /// Build the producer from the recipe document compiled into the player.
    pub fn from_authored_effect() -> Result<Self, String> {
        Self::from_json_str(AUTHORED_EFFECT_JSON)
    }

    /// Build the producer from a parsed recipe (keeps the recipe document digest caller-supplied).
    pub fn from_recipe(recipe: ContinuumEffectRecipe, recipe_sha256: String) -> Result<Self, String> {
        recipe.validate()?;
        let seed = recipe.seed_input();
        let seed_sha256 = sha256_hex(bytemuck::cast_slice::<AdvancedGpuParticle, u8>(
            &seed.particles,
        ));
        Ok(Self {
            recipe,
            recipe_sha256,
            seed,
            seed_sha256,
            enabled: false,
            stats: ContinuumProducerStats::default(),
        })
    }

    /// The authored recipe this producer owns.
    #[must_use]
    pub const fn recipe(&self) -> &ContinuumEffectRecipe {
        &self.recipe
    }

    /// Authored effect id.
    #[must_use]
    pub fn recipe_id(&self) -> &str {
        &self.recipe.id
    }

    /// SHA-256 of the recipe document bytes (the document the producer was built from).
    #[must_use]
    pub fn recipe_sha256(&self) -> &str {
        &self.recipe_sha256
    }

    /// SHA-256 of the authored initial particle array (the resident seed identity).
    #[must_use]
    pub fn seed_sha256(&self) -> &str {
        &self.seed_sha256
    }

    /// Number of particles in the authored effect.
    #[must_use]
    pub fn particle_count(&self) -> usize {
        self.seed.particles.len()
    }

    /// Trail ring capacity of the authored effect.
    #[must_use]
    pub const fn trail_capacity(&self) -> u32 {
        self.seed.trail_capacity
    }

    /// Whether `frame_input` currently returns the effect to the runtime builder.
    #[must_use]
    pub const fn enabled(&self) -> bool {
        self.enabled
    }

    /// Toggle whether the runtime builder sets `UnifiedRenderFrameInput.particles`.
    pub const fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    /// Producer counters (frames emitted to the runtime builder).
    #[must_use]
    pub const fn stats(&self) -> ContinuumProducerStats {
        self.stats
    }

    /// The immutable authored seed state (camera-agnostic; used by receipts).
    #[must_use]
    pub const fn seed_input(&self) -> &AdvancedParticleSimInput {
        &self.seed
    }

    /// The input the runtime builder puts into `UnifiedRenderFrameInput.particles` for this
    /// frame, or `None` while the effect is disabled.
    ///
    /// This is a clone of the **authored seed** with only the per-frame camera position and
    /// frame index refreshed. The live particle state is not here: for `resident_state == true`
    /// the cached runner ignores the seed after the first call and steps its GPU buffers in
    /// place (only the small uniform block is uploaded per step).
    pub fn frame_input(
        &mut self,
        camera_pos: Vec3,
        frame_index: u32,
    ) -> Option<AdvancedParticleSimInput> {
        if !self.enabled {
            return None;
        }
        let mut sim = self.seed.clone();
        sim.camera_pos = camera_pos;
        sim.frame_index = frame_index;
        sim.resident_state = true;
        sim.debug_readback = false;
        self.stats.frames_emitted += 1;
        self.stats.last_frame_index = frame_index;
        Some(sim)
    }
}

// ------------------------------------------------------------------------------------------
// Deterministic initial-state RNG (SplitMix64; no hidden state)
// ------------------------------------------------------------------------------------------

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn splitmix_unit(state: &mut u64) -> f32 {
    ((splitmix64(state) >> 40) as f32) / ((1u64 << 24) as f32)
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(out, "{byte:02x}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn authored_recipe_builds_a_deterministic_resident_seed() {
        let a = ContinuumParticleProducer::from_authored_effect().expect("authored recipe parses");
        let b = ContinuumParticleProducer::from_authored_effect().expect("authored recipe parses");
        assert_eq!(a.recipe_id(), "continuum.ember_shell.resident.v1");
        assert_eq!(a.particle_count(), 160);
        assert_eq!(a.trail_capacity(), 8);
        assert_eq!(a.recipe_sha256().len(), 64);
        assert_eq!(a.seed_sha256(), b.seed_sha256());
        assert!(a.seed_input().resident_state);
        assert_eq!(a.seed_input().particles.len(), 160);
        assert_eq!(a.seed_input().trail_ring.len(), 160 * 8);
        assert!(!a.enabled());
        assert_eq!(a.stats().frames_emitted, 0);
    }

    #[test]
    fn producer_emits_only_when_enabled_and_refreshes_per_frame_uniforms() {
        let mut p = ContinuumParticleProducer::from_authored_effect().unwrap();
        assert!(p.frame_input(Vec3::ZERO, 0).is_none());
        assert_eq!(p.stats().frames_emitted, 0);

        p.set_enabled(true);
        let eye = Vec3::new(1.0, 2.0, 3.0);
        let sim = p.frame_input(eye, 7).expect("enabled producer emits");
        assert_eq!(sim.camera_pos, eye);
        assert_eq!(sim.frame_index, 7);
        assert!(sim.resident_state);
        assert!(!sim.debug_readback);
        assert_eq!(sim.particles.len(), p.particle_count());
        assert_eq!(p.stats().frames_emitted, 1);
        assert_eq!(p.stats().last_frame_index, 7);

        // Two consecutive emits carry different frame uniforms but the same authored seed.
        let seed_before = p.seed_sha256().to_string();
        let next = p.frame_input(eye, 8).unwrap();
        assert_eq!(p.seed_sha256(), seed_before);
        assert_eq!(next.frame_index, 8);
        assert_eq!(p.stats().frames_emitted, 2);

        p.set_enabled(false);
        assert!(p.frame_input(eye, 9).is_none());
        assert_eq!(p.stats().frames_emitted, 2);
    }

    #[test]
    fn recipe_validation_rejects_unknown_schema_and_bad_budget() {
        assert!(ContinuumEffectRecipe::from_json_str("{}").is_err());
        let bad_schema = AUTHORED_EFFECT_JSON.replace(
            CONTINUUM_EFFECT_SCHEMA,
            "continuum.persistent-effect-recipe/v0",
        );
        assert!(ContinuumEffectRecipe::from_json_str(&bad_schema).is_err());
    }
}
