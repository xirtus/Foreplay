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
//! The producer source is now the data-only [`foreplay_ir::ContinuumRecipe`] (IR recipe schema
//! `foreplay.ir.continuum-recipe/v1`), not the old proof-local `continuum.persistent-effect-recipe`
//! document. The IR crate owns the authored data and validation; this player module owns the
//! render-side conversion and deterministic seed generation. The legacy proof-local document is
//! still accepted by the explicit [`ContinuumParticleProducer::from_legacy_authored_effect_json_str`]
//! helper (hydrated through `ContinuumRecipe::from_authored_effect_slice`), but it is not a
//! second producer schema.
//!
//! The producer is CPU-side and owns the authored recipe plus the **immutable initial state**.
//! The live particle state (positions, velocities, ages, trails, counters) stays GPU-resident in
//! the cached `AdvancedParticlesGpuRunner`; nothing on the CPU mutates or re-uploads it after
//! the seed. The producer's [`ContinuumProducerStats`] count the frames it emitted so a receipt
//! can show the runtime builder asked for the effect every frame.

use std::path::Path;

use bevy_math::Vec3;
use foreplay_ir::{
    ContinuumCapability, ContinuumEmitterConfigValues, ContinuumRecipe, CONTINUUM_RECIPE_SCHEMA,
};
use foreplay_render::continuum_vfx::ContinuumEmitterConfig;
use foreplay_render::gpu_particles_advanced::{
    AdvancedGpuParticle, AdvancedParticleSimInput, ParticleBurst, RibbonTrailMesh,
    SubEmitterConfig, MAX_SUB_EMITTER_GENERATION,
};
use sha2::{Digest, Sha256};

/// Relative repository path of the compiled-in IR recipe document.
pub const CONTINUUM_IR_RECIPE_PATH: &str =
    "docs/design/continuum-ir-recipe-consumer-v1/continuum.ember_shell.resident.v1.json";

/// Schema identifier of the IR recipe documents expected by this producer.
pub const CONTINUUM_PRODUCER_RECIPE_SCHEMA: &str = CONTINUUM_RECIPE_SCHEMA;

/// The authored IR recipe document compiled into the player.
///
/// This is a validated `foreplay.ir.continuum-recipe/v1` document: a serialized
/// [`ContinuumRecipe`] (equal to [`ContinuumRecipe::ember`]), not the Wave C proof-local JSON.
pub const CONTINUUM_IR_RECIPE_JSON: &str = include_str!(
    "../../../docs/design/continuum-ir-recipe-consumer-v1/continuum.ember_shell.resident.v1.json"
);

/// Validate a [`ContinuumRecipe`] and the capabilities required by this resident GPU producer.
///
/// [`ContinuumRecipe::validate`] is the schema/range authority. This adds the runtime contract:
/// the `gpu_particles_advanced` resident path needs `compute_shader`,
/// `storage_buffer_read_write` and `resident_particles_v1`; an effect with `emit_trail` also
/// needs `trail_ribbon_meshes_v1` (already implied by the IR validation). The producer has no
/// CPU-reference or omit path, so a recipe that does not declare these capabilities is rejected
/// at load instead of being silently approximated.
pub fn validate_recipe_for_producer(recipe: &ContinuumRecipe) -> Result<(), String> {
    recipe
        .validate()
        .map_err(|error| format!("IR recipe `{}`: {error}", recipe.asset_id))?;
    for capability in [
        ContinuumCapability::ComputeShader,
        ContinuumCapability::StorageBufferReadWrite,
        ContinuumCapability::ResidentParticlesV1,
    ] {
        if !recipe.capabilities.contains(&capability) {
            return Err(format!(
                "IR recipe `{}` declares no `{}` capability required by the resident GPU producer",
                recipe.asset_id,
                capability.key()
            ));
        }
    }
    Ok(())
}

/// Convert the IR force/collision block into the renderer's `ContinuumEmitterConfig`.
///
/// This is a field-for-field, lossless mapping of all 13 [`foreplay_ir::ContinuumForces`] fields
/// through [`ContinuumEmitterConfigValues`]. The render crate cannot depend on the player bridge,
/// so the data conversion lives here in the player (the direction `player -> render` is allowed).
#[must_use]
pub fn continuum_recipe_emitter_config(recipe: &ContinuumRecipe) -> ContinuumEmitterConfig {
    let values = ContinuumEmitterConfigValues::from(&recipe.dynamics);
    ContinuumEmitterConfig {
        gravity: values.gravity,
        drag: values.drag,
        curl_amplitude: values.curl_amplitude,
        curl_frequency: values.curl_frequency,
        floor_y: values.floor_y,
        bounce_restitution: values.bounce_restitution,
        bounce_friction: values.bounce_friction,
        water_surface_y: values.water_surface_y,
        water_flow_xz: values.water_flow_xz,
        water_splash_boost: values.water_splash_boost,
        sdf_sphere_center: values.sdf_sphere_center,
        sdf_sphere_radius: values.sdf_sphere_radius,
        vertices_per_particle: values.vertices_per_particle,
    }
}

/// Convert a [`ContinuumRecipe`] into the immutable resident particle seed input.
///
/// The splitmix64 draw order is the effect identity and matches the Wave D producer
/// (`ContinuumRecipe::ember` produces the same seed sha256 `a4e89294…` on every platform). Only `gravity` and
/// `damping` are carried by [`AdvancedParticleSimInput`]; the full force/collision block is
/// available through [`continuum_recipe_emitter_config`]. The recipe is validated (including the
/// producer's capability requirements) before any particles are built.
pub fn continuum_recipe_seed_input(
    recipe: &ContinuumRecipe,
) -> Result<AdvancedParticleSimInput, String> {
    validate_recipe_for_producer(recipe)?;
    Ok(build_seed_input(recipe))
}

/// Player-side conversion methods for the data-only IR recipe.
///
/// Implemented in `foreplay-player` because `foreplay-ir` must not depend on `foreplay-render`.
pub trait ContinuumRecipePlayerBridge {
    /// Convert the IR force block into the renderer's emitter config.
    fn to_emitter_config(&self) -> ContinuumEmitterConfig;
    /// Convert the IR emitter/ribbon/dt fields into the resident particle seed input.
    fn to_particle_seed_input(&self) -> Result<AdvancedParticleSimInput, String>;
}

impl ContinuumRecipePlayerBridge for ContinuumRecipe {
    fn to_emitter_config(&self) -> ContinuumEmitterConfig {
        continuum_recipe_emitter_config(self)
    }

    fn to_particle_seed_input(&self) -> Result<AdvancedParticleSimInput, String> {
        continuum_recipe_seed_input(self)
    }
}

/// Build the authored initial state from a validated IR recipe.
///
/// The ordering of RNG draws is part of the effect identity; do not reorder without bumping
/// the recipe schema. The returned input is camera-agnostic (`camera_pos` is refreshed per
/// frame by [`ContinuumParticleProducer::frame_input`]).
fn build_seed_input(recipe: &ContinuumRecipe) -> AdvancedParticleSimInput {
    let emitter = &recipe.emitter;
    let center = Vec3::from_array(emitter.center_m);
    let mut state = recipe.seed as u64;
    let n = recipe.particle_count as usize;
    let mut particles = Vec::with_capacity(n);

    for _ in 0..n {
        // Uniform direction on the unit sphere.
        let z = 2.0 * splitmix_unit(&mut state) - 1.0;
        let phi = std::f32::consts::TAU * splitmix_unit(&mut state);
        let rxy = (1.0 - z * z).max(0.0).sqrt();
        let (phi_sin, phi_cos) = det_sin_cos(phi);
        let dir = Vec3::new(rxy * phi_cos, z, rxy * phi_sin);

        let shell = emitter.shell_radius_m
            * (1.0 - emitter.shell_jitter + 2.0 * emitter.shell_jitter * splitmix_unit(&mut state));
        let pos = center + dir * shell;

        // Two tangents to the shell direction give a swirl component.
        let axis = if dir.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
        let t1 = dir.cross(axis).normalize_or_zero();
        let t2 = dir.cross(t1);
        let ang = std::f32::consts::TAU * splitmix_unit(&mut state);
        let (ang_sin, ang_cos) = det_sin_cos(ang);
        let tangent = t1 * ang_cos + t2 * ang_sin;

        let radial = lerp(
            emitter.radial_speed_mps[0],
            emitter.radial_speed_mps[1],
            splitmix_unit(&mut state),
        );
        let swirl = lerp(
            emitter.tangential_speed_mps[0],
            emitter.tangential_speed_mps[1],
            splitmix_unit(&mut state),
        );
        let vel = dir * radial + tangent * swirl;

        let lifetime = lerp(
            emitter.lifetime_s[0],
            emitter.lifetime_s[1],
            splitmix_unit(&mut state),
        );
        let radius = lerp(
            emitter.radius_m[0],
            emitter.radius_m[1],
            splitmix_unit(&mut state),
        );
        let brightness =
            1.0 - emitter.color_jitter + 2.0 * emitter.color_jitter * splitmix_unit(&mut state);
        let color = [
            emitter.color_linear[0] * brightness,
            emitter.color_linear[1] * brightness,
            emitter.color_linear[2] * brightness,
        ];
        let particle_seed = (splitmix64(&mut state) & 0xffff_ffff) as u32;

        particles.push(AdvancedGpuParticle::new(
            pos,
            vel,
            lifetime,
            color,
            radius,
            particle_seed,
            emitter.emit_trail,
        ));
    }

    let mut sim = AdvancedParticleSimInput::new(particles, recipe.trail_capacity);
    sim.dt = recipe.dt_seconds;
    sim.gravity = Vec3::from_array(recipe.dynamics.gravity_mps2);
    sim.damping = recipe.dynamics.drag_per_second;
    sim.ribbon_mesh = RibbonTrailMesh {
        size: recipe.ribbon.size_m,
        sections: recipe.ribbon.sections,
        taper_tail: true,
    };
    sim.resident_state = true;
    sim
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
#[derive(Debug)]
pub struct ContinuumParticleProducer {
    recipe: ContinuumRecipe,
    recipe_sha256: String,
    seed: AdvancedParticleSimInput,
    seed_sha256: String,
    enabled: bool,
    debug_readback: bool,
    stats: ContinuumProducerStats,
    /// Whether the seed payload (`particles` + `trail_ring`) has already been emitted since this
    /// producer was created, cloned, or its resident layout last changed. After the seed frame
    /// the resident runner owns the seeded GPU state and ignores the seed payload; later
    /// `frame_input` calls send only the small per-frame header (`resident_capacity` keeps the
    /// layout key identical) instead of cloning the 19.2 MB seed every frame.
    seed_payload_emitted: bool,
    /// Optional sustained emission (see [`Self::enable_sustained_emission`]).
    sustain: Option<SustainedEmission>,
}

/// Steady-state emission for a resident effect: every frame after the seed, one recycling GPU
/// burst refills the fixed-capacity ring, so the live count settles at `target_alive` instead of
/// decaying to zero. Burst particles are generated on the GPU from one 80-byte descriptor.
///
/// The burst is a point emitter at the recipe's centre with the shell radius as position spread
/// and the radial speed range as speed spread; it is **not** the authored shell shape. Lifetime
/// uses the recipe's mean with a linear jitter that spans the recipe's `[min, max]` range.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SustainedEmission {
    /// Live count the emitter is sized for (`rate * mean lifetime`).
    pub target_alive: u32,
    /// Ring capacity: `target_alive * (1 + jitter)`, so a slot is only reused after the
    /// longest-lived particle written there has expired.
    pub ring_capacity: u32,
    /// Particles emitted per second (`ring_capacity / max lifetime`).
    pub rate_per_second: f32,
    template: ParticleBurst,
    accumulator: f32,
}

impl Clone for ContinuumParticleProducer {
    fn clone(&self) -> Self {
        // A clone is a fresh emission owner: it may be attached to a new runtime / renderer
        // whose cached runner has not been seeded yet, so it must be able to emit the authored
        // seed payload again. A runner that is already seeded with the same layout ignores the
        // seed payload (`seed == false`), so re-sending it is harmless.
        Self {
            recipe: self.recipe.clone(),
            recipe_sha256: self.recipe_sha256.clone(),
            seed: self.seed.clone(),
            seed_sha256: self.seed_sha256.clone(),
            enabled: self.enabled,
            debug_readback: self.debug_readback,
            stats: self.stats,
            seed_payload_emitted: false,
            sustain: self.sustain,
        }
    }
}

impl ContinuumParticleProducer {
    /// Parse and validate a `foreplay.ir.continuum-recipe/v1` JSON document.
    ///
    /// The stored recipe digest is the SHA-256 of the document bytes passed here. Validation
    /// (`ContinuumRecipe::validate` plus the producer capability contract) runs before any seed
    /// state is built.
    pub fn from_json_str(text: &str) -> Result<Self, String> {
        let recipe =
            ContinuumRecipe::from_json(text).map_err(|error| format!("IR recipe JSON: {error}"))?;
        Self::from_recipe_with_digest(recipe, sha256_hex(text.as_bytes()))
    }

    /// Build the producer from an IR recipe file on disk.
    pub fn from_path(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let text = std::str::from_utf8(&bytes)
            .map_err(|e| format!("recipe {} is not UTF-8: {e}", path.display()))?;
        let recipe =
            ContinuumRecipe::from_json(text).map_err(|error| format!("IR recipe JSON: {error}"))?;
        Self::from_recipe_with_digest(recipe, sha256_hex(&bytes))
    }

    /// Build the producer from the IR recipe document compiled into the player.
    pub fn from_embedded_recipe() -> Result<Self, String> {
        Self::from_json_str(CONTINUUM_IR_RECIPE_JSON)
    }

    /// Backward-compatible loader for the pre-IR proof-local authored effect document
    /// (`continuum.persistent-effect-recipe/v1`).
    ///
    /// The document is hydrated into a [`ContinuumRecipe`] through
    /// [`ContinuumRecipe::from_authored_effect_slice`] and then goes through the same validated
    /// IR path as every other producer. This is a compatibility import, not a second producer
    /// schema; the stored recipe digest is the SHA-256 of the legacy input bytes.
    pub fn from_legacy_authored_effect_json_str(text: &str) -> Result<Self, String> {
        let recipe = ContinuumRecipe::from_authored_effect_slice(text)
            .map_err(|error| format!("legacy authored effect JSON: {error}"))?;
        Self::from_recipe_with_digest(recipe, sha256_hex(text.as_bytes()))
    }

    /// Build the producer from a parsed IR recipe.
    ///
    /// The stored recipe digest is the SHA-256 of the recipe's canonical [`ContinuumRecipe::to_json`]
    /// document. Use [`Self::from_json_str`] when the digest must be of a specific source file.
    pub fn from_recipe(recipe: ContinuumRecipe) -> Result<Self, String> {
        validate_recipe_for_producer(&recipe)?;
        let json = recipe
            .to_json()
            .map_err(|error| format!("IR recipe `{}`: {error}", recipe.asset_id))?;
        Self::from_recipe_with_digest(recipe, sha256_hex(json.as_bytes()))
    }

    /// Build the producer from a parsed IR recipe and a caller-supplied recipe document digest.
    ///
    /// The recipe is validated here even if the caller already parsed it, so the seed cannot be
    /// built from an unvalidated recipe.
    pub fn from_recipe_with_digest(
        recipe: ContinuumRecipe,
        recipe_sha256: String,
    ) -> Result<Self, String> {
        validate_recipe_for_producer(&recipe)?;
        let seed = build_seed_input(&recipe);
        let seed_sha256 = sha256_hex(bytemuck::cast_slice::<AdvancedGpuParticle, u8>(
            &seed.particles,
        ));
        Ok(Self {
            recipe,
            recipe_sha256,
            seed,
            seed_sha256,
            enabled: false,
            debug_readback: false,
            stats: ContinuumProducerStats::default(),
            seed_payload_emitted: false,
            sustain: None,
        })
    }

    /// Keep about `target_alive` particles live for as long as the effect runs (see
    /// [`SustainedEmission`]). Enlarges the resident capacity to the ring size, which is a new
    /// layout: the next frame re-emits the seed payload. `target_alive == 0` turns it off.
    pub fn enable_sustained_emission(&mut self, target_alive: u32) -> Result<(), String> {
        if target_alive == 0 {
            self.sustain = None;
            return Ok(());
        }
        let e = &self.recipe.emitter;
        let [lo, hi] = e.lifetime_s;
        if !(lo > 0.0 && hi >= lo && hi.is_finite()) {
            return Err(format!(
                "sustained emission: bad lifetime range [{lo}, {hi}]"
            ));
        }
        let mean = 0.5 * (lo + hi);
        let jitter = (hi - lo) / (hi + lo);
        let ring = ((target_alive as f64) * (1.0 + f64::from(jitter))).ceil() as u32;
        let rate = ring as f32 / hi;
        let [s_lo, s_hi] = e.radial_speed_mps;
        let [r_lo, r_hi] = e.radius_m;
        let template = ParticleBurst::new(
            Vec3::from_array(e.center_m),
            Vec3::ZERO,
            mean,
            1,
            self.recipe.seed,
        )
        .with_color(e.color_linear, 0.5 * (r_lo + r_hi))
        .with_spread(e.shell_radius_m, 0.5 * (s_lo + s_hi), jitter)
        .with_emit_trail(e.emit_trail)
        .with_recycle(true);
        let required = ring.max(self.seed.particles.len() as u32);
        if self.seed.resident_capacity != required {
            self.seed.resident_capacity = required;
            self.seed_payload_emitted = false;
        }
        self.sustain = Some(SustainedEmission {
            target_alive,
            ring_capacity: ring,
            rate_per_second: rate,
            template,
            accumulator: 0.0,
        });
        Ok(())
    }

    /// The sustained-emission settings, if enabled.
    #[must_use]
    pub const fn sustained_emission(&self) -> Option<&SustainedEmission> {
        self.sustain.as_ref()
    }

    /// The authored IR recipe this producer owns.
    #[must_use]
    pub const fn recipe(&self) -> &ContinuumRecipe {
        &self.recipe
    }

    /// Authored effect id (`ContinuumRecipe::asset_id`).
    #[must_use]
    pub fn recipe_id(&self) -> &str {
        self.recipe.asset_id.as_str()
    }

    /// SHA-256 of the IR recipe document the producer was built from.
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

    /// Renderer-only billboard radius multiplier carried into every `frame_input`.
    ///
    /// This is the same visual knob as
    /// [`AdvancedParticleSimInput::with_render_radius_scale`]: it scales the unified billboard
    /// size only, is never uploaded into particle state and does not change
    /// [`Self::seed_sha256`]. Default `1.0` (the authored ember size). The 100k runtime proof
    /// opts into `0.16` for 100k billboards without forking the IR recipe schema.
    #[must_use]
    pub fn render_radius_scale(&self) -> f32 {
        self.seed.render_radius_scale
    }

    /// Set the renderer-only billboard radius multiplier (must be finite and positive).
    ///
    /// Additive runtime knob for large-count proofs: the IR recipe stays the source of the
    /// particle state, this only sizes the billboards the unified particle shader draws.
    pub fn set_render_radius_scale(&mut self, scale: f32) -> Result<(), String> {
        if !scale.is_finite() || scale <= 0.0 {
            return Err(format!(
                "render radius scale must be finite and positive, got {scale}"
            ));
        }
        self.seed.render_radius_scale = scale;
        Ok(())
    }

    /// The immutable authored seed state (camera-agnostic; used by receipts).
    #[must_use]
    pub const fn seed_input(&self) -> &AdvancedParticleSimInput {
        &self.seed
    }

    /// Opt-in synchronous GPU readback telemetry for this producer's emitted frame inputs.
    ///
    /// When enabled, `frame_input` sets [`AdvancedParticleSimInput::debug_readback`], and the
    /// cached unified renderer calls the resident step's readback variant so the frame's
    /// `particles_output` carries the post-step particle state (generation tags, colours,
    /// positions) and sub-emitter counters. Default `false` keeps the zero-readback frame path.
    #[must_use]
    pub const fn debug_readback_enabled(&self) -> bool {
        self.debug_readback
    }

    /// Toggle the producer's synchronous GPU readback telemetry (harness/diagnostics only).
    pub const fn set_debug_readback_enabled(&mut self, enabled: bool) {
        self.debug_readback = enabled;
    }

    /// Slot capacity reserved by the resident seed (`max(particle_count, pool end)`).
    #[must_use]
    pub fn resident_capacity(&self) -> u32 {
        self.seed
            .resident_capacity
            .max(self.seed.particles.len() as u32)
    }

    /// The renderer-side resident sub-emitter config currently carried by the seed, if any.
    #[must_use]
    pub fn sub_emitter(&self) -> Option<SubEmitterConfig> {
        self.seed.sub_emitter
    }

    /// Attach or clear the resident sub-emitter cascade config for this producer.
    ///
    /// The `foreplay.ir.continuum-recipe/v1` schema has no sub-emitter fields, so cascade wiring
    /// is an explicit runtime opt-in (the same style as [`Self::set_render_radius_scale`]): it
    /// never changes the authored particle seed (`seed_sha256`) or the IR recipe digest.
    ///
    /// With a `child_pool_len > 0` pool, the resident slot capacity is raised once to cover
    /// `child_pool_offset + child_pool_len` (and the authored particle count), so the GPU child
    /// ring has reserved slots to write. `max_generation = 1` is the legacy one-child-generation
    /// ring; `2` permits `generation 0 -> 1 -> 2` cascade children. Validation runs before any
    /// mutation: an empty pool, a generation cap outside `1..=MAX_SUB_EMITTER_GENERATION`, or a
    /// pool end that overflows `u32` returns an error and leaves the producer unchanged.
    pub fn set_sub_emitter(&mut self, sub_emitter: Option<SubEmitterConfig>) -> Result<(), String> {
        let Some(sub) = sub_emitter else {
            self.seed.sub_emitter = None;
            // A sub-emitter change may alter the resident layout key (`resident_capacity`);
            // make the next frame carry the full seed payload so a changed layout can re-seed.
            self.seed_payload_emitted = false;
            return Ok(());
        };
        if sub.child_pool_len == 0 {
            return Err("sub-emitter child_pool_len must be > 0".into());
        }
        if sub.max_generation == 0 || sub.max_generation > MAX_SUB_EMITTER_GENERATION {
            return Err(format!(
                "sub-emitter max_generation {} must be in 1..={MAX_SUB_EMITTER_GENERATION}",
                sub.max_generation
            ));
        }
        let pool_end = u64::from(sub.child_pool_offset) + u64::from(sub.child_pool_len);
        if pool_end > u64::from(u32::MAX) {
            return Err(format!(
                "sub-emitter child pool end {pool_end} overflows u32"
            ));
        }
        let required = (pool_end as u32).max(self.seed.particles.len() as u32);
        self.seed.resident_capacity = self.seed.resident_capacity.max(required);
        self.seed.sub_emitter = Some(sub);
        // Layout-affecting mutation: the next emitted frame must carry the full seed payload.
        self.seed_payload_emitted = false;
        Ok(())
    }

    /// The input the runtime builder puts into `UnifiedRenderFrameInput.particles` for this
    /// frame, or `None` while the effect is disabled.
    ///
    /// The **first** emitted frame (after construction, a clone, or an `set_sub_emitter` mutation)
    /// is a clone of the authored seed with the per-frame camera position and frame index
    /// refreshed. The live particle state is not here: for `resident_state == true` the cached
    /// runner ignores the seed after the first call and steps its GPU buffers in place (only the
    /// small uniform block is uploaded per step).
    ///
    /// Later frames carry only the small header: the same uniforms and the same layout key
    /// (`resident_capacity` = the seeded slot capacity) but empty `particles` / `trail_ring`
    /// payloads. The runner has already copied the seed to the GPU and never reads the seed
    /// payload again, so omitting it removes a 19.2 MB CPU clone per frame without changing any
    /// simulation state, GPU upload or output.
    pub fn frame_input(
        &mut self,
        camera_pos: Vec3,
        frame_index: u32,
    ) -> Option<AdvancedParticleSimInput> {
        if !self.enabled {
            return None;
        }
        let mut sim = if self.seed_payload_emitted {
            let mut header = self.frame_header_input();
            if let Some(sustain) = self.sustain.as_mut() {
                // One recycling burst per frame after the seed (bursts cannot ride the seed call).
                sustain.accumulator += sustain.rate_per_second * header.dt;
                let n = (sustain.accumulator.floor() as u32).min(sustain.ring_capacity);
                sustain.accumulator -= n as f32;
                if n > 0 {
                    let mut burst = sustain.template;
                    burst.count = n;
                    burst.seed = self
                        .recipe
                        .seed
                        .wrapping_add(frame_index.wrapping_mul(7_919));
                    header.resident_bursts.push(burst);
                }
            }
            header
        } else {
            self.seed_payload_emitted = true;
            self.seed.clone()
        };
        sim.camera_pos = camera_pos;
        sim.frame_index = frame_index;
        sim.resident_state = true;
        sim.debug_readback = self.debug_readback;
        self.stats.frames_emitted += 1;
        self.stats.last_frame_index = frame_index;
        Some(sim)
    }

    /// Small per-frame header for an already-seeded resident runner: all uniforms and the
    /// layout key are kept, the 19.2 MB authored seed payload is not cloned.
    fn frame_header_input(&self) -> AdvancedParticleSimInput {
        AdvancedParticleSimInput {
            dt: self.seed.dt,
            gravity: self.seed.gravity,
            damping: self.seed.damping,
            camera_pos: self.seed.camera_pos,
            trail_capacity: self.seed.trail_capacity,
            ribbon_mesh: self.seed.ribbon_mesh.clone(),
            particles: Vec::new(),
            trail_ring: Vec::new(),
            attractors: self.seed.attractors.clone(),
            colliders: self.seed.colliders.clone(),
            sub_emitter: self.seed.sub_emitter,
            child_cursor: self.seed.child_cursor,
            frame_index: self.seed.frame_index,
            debug_readback: self.seed.debug_readback,
            resident_state: self.seed.resident_state,
            render_radius_scale: self.seed.render_radius_scale,
            resident_capacity: self.resident_capacity(),
            resident_spawns: self.seed.resident_spawns.clone(),
            resident_bursts: self.seed.resident_bursts.clone(),
        }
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

/// Sine and cosine that give the same bits on every platform and build profile.
///
/// `f32::sin`/`cos` call the platform libm (Apple and glibc round differently, and debug and
/// release builds can differ too), which made the authored seed differ between the Mac and Linux.
/// This uses only `+ - * /` and `round` in `f64` (Rust never fuses or reorders them), reducing to
/// `|r| <= pi/4` and summing Taylor terms well past `f32` precision before rounding to `f32`.
fn det_sin_cos(x: f32) -> (f32, f32) {
    const HALF_PI: f64 = std::f64::consts::FRAC_PI_2;
    let xd = x as f64;
    let k = (xd / HALF_PI).round();
    let r = xd - k * HALF_PI;
    let r2 = r * r;
    // Horner forms of the Taylor series to r^17 / r^16 (error < 1e-17 for |r| <= pi/4).
    let s = r
        * (1.0
            + r2 * (-1.0 / 6.0
                + r2 * (1.0 / 120.0
                    + r2 * (-1.0 / 5040.0
                        + r2 * (1.0 / 362_880.0
                            + r2 * (-1.0 / 39_916_800.0
                                + r2 * (1.0 / 6_227_020_800.0
                                    + r2 * (-1.0 / 1_307_674_368_000.0
                                        + r2 * (1.0 / 355_687_428_096_000.0)))))))));
    let c = 1.0
        + r2 * (-1.0 / 2.0
            + r2 * (1.0 / 24.0
                + r2 * (-1.0 / 720.0
                    + r2 * (1.0 / 40_320.0
                        + r2 * (-1.0 / 3_628_800.0
                            + r2 * (1.0 / 479_001_600.0
                                + r2 * (-1.0 / 87_178_291_200.0
                                    + r2 * (1.0 / 20_922_789_888_000.0))))))));
    let (sin, cos) = match (k as i64).rem_euclid(4) {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    };
    (sin as f32, cos as f32)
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

    /// The Wave D proof-local ember document, kept only for the compatibility-import test.
    const LEGACY_AUTHORED_EFFECT_JSON: &str =
        include_str!("../../../docs/design/continuum-persistent-runtime-v1/authored_effect.json");
    /// Seed identity (must not change when the recipe source changes). Since 12-22 the seed uses
    /// `det_sin_cos`, so this is the same on every platform and profile; the older Mac-only
    /// value `b6095cfa…` came from Apple libm sin/cos and never matched Linux.
    const EMBER_SEED_SHA256: &str =
        "a4e89294e52682bf8a41c18be5fef56c38789a0fce18c4fa909e99f9aabce7b6";

    #[test]
    fn det_sin_cos_matches_libm_to_f32_precision_over_the_seed_range() {
        let mut worst = 0.0f32;
        for i in 0..=100_000u32 {
            let x = std::f32::consts::TAU * (i as f32 / 100_000.0);
            let (s, c) = det_sin_cos(x);
            worst = worst.max((s - x.sin()).abs()).max((c - x.cos()).abs());
        }
        assert!(worst <= 2.5e-7, "worst error {worst}");
        assert_eq!(det_sin_cos(0.0), (0.0, 1.0));
    }

    #[test]
    fn embedded_ir_recipe_builds_the_same_deterministic_resident_seed() {
        let a = ContinuumParticleProducer::from_embedded_recipe()
            .expect("embedded IR recipe parses and validates");
        let b = ContinuumParticleProducer::from_embedded_recipe()
            .expect("embedded IR recipe parses and validates");
        assert_eq!(a.recipe().format_version, 1);
        assert_eq!(a.recipe(), &ContinuumRecipe::ember());
        assert_eq!(a.recipe_id(), "continuum.ember_shell.resident.v1");
        assert_eq!(
            a.recipe().source_revision,
            "continuum-persistent-runtime-v1/authored_effect.json"
        );
        assert_eq!(a.particle_count(), 160);
        assert_eq!(a.trail_capacity(), 8);
        assert_eq!(
            a.recipe_sha256(),
            sha256_hex(CONTINUUM_IR_RECIPE_JSON.as_bytes())
        );
        assert_eq!(a.recipe_sha256().len(), 64);
        assert_eq!(a.seed_sha256(), b.seed_sha256());
        assert_eq!(a.seed_sha256(), EMBER_SEED_SHA256);
        assert!(a.seed_input().resident_state);
        assert_eq!(a.seed_input().particles.len(), 160);
        assert_eq!(a.seed_input().trail_ring.len(), 160 * 8);
        assert!(!a.enabled());
        assert_eq!(a.stats().frames_emitted, 0);
    }

    #[test]
    fn producer_emits_only_when_enabled_and_refreshes_per_frame_uniforms() {
        let mut p = ContinuumParticleProducer::from_embedded_recipe().unwrap();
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
    fn sustained_emission_sizes_the_ring_and_emits_one_recycling_burst_per_frame() {
        const RECIPE_100K: &str = include_str!(
            "../../../docs/design/continuum-100k-runtime-v1/continuum.ember_shell.runtime_100k.v1.json"
        );
        let mut p = ContinuumParticleProducer::from_json_str(RECIPE_100K).unwrap();
        p.set_enabled(true);
        let seed_sha = p.seed_sha256().to_string();
        p.enable_sustained_emission(100_000).unwrap();
        // Lifetime [0.12, 0.65] s: jitter 0.53/0.77, ring = ceil(100k * (1 + jitter)).
        let s = *p.sustained_emission().unwrap();
        assert_eq!(s.ring_capacity, 168_832);
        assert!((s.rate_per_second - 168_832.0 / 0.65).abs() < 1.0);
        assert_eq!(p.resident_capacity(), 168_832);
        assert_eq!(
            p.seed_sha256(),
            seed_sha,
            "the authored seed itself is unchanged"
        );

        let seed = p.frame_input(Vec3::ZERO, 0).unwrap();
        assert_eq!(seed.particles.len(), 100_000);
        assert!(
            seed.resident_bursts.is_empty(),
            "no burst rides the seed call"
        );
        assert_eq!(seed.resident_capacity, 168_832);
        let mut total = 0u64;
        for f in 1..=60u32 {
            let frame = p.frame_input(Vec3::ZERO, f).unwrap();
            assert!(frame.particles.is_empty());
            assert_eq!(frame.resident_capacity, 168_832, "layout key stays stable");
            assert_eq!(frame.resident_bursts.len(), 1);
            let b = frame.resident_bursts[0];
            assert!(b.recycle && b.emit_trail);
            assert_eq!(b.seed, 1337u32.wrapping_add(f * 7_919));
            total += u64::from(b.count);
        }
        // One second of emission at dt = 1/60 equals the rate (to within one particle).
        assert!(
            (total as f64 - f64::from(s.rate_per_second)).abs() <= 1.0,
            "{total}"
        );
        p.enable_sustained_emission(0).unwrap();
        assert!(p
            .frame_input(Vec3::ZERO, 61)
            .unwrap()
            .resident_bursts
            .is_empty());
    }

    #[test]
    fn ir_recipe_is_validated_at_load() {
        assert!(ContinuumParticleProducer::from_json_str("{}").is_err());

        let valid: serde_json::Value = serde_json::from_str(CONTINUUM_IR_RECIPE_JSON).unwrap();

        // Unknown fields are rejected by the IR schema (`deny_unknown_fields`).
        let mut unknown = valid.clone();
        unknown["proof_local_schema"] = serde_json::json!("continuum.persistent-effect-recipe/v1");
        assert!(ContinuumParticleProducer::from_json_str(&unknown.to_string()).is_err());

        // Out-of-range authored data is rejected before a seed is built.
        let mut bad_dt = valid.clone();
        bad_dt["dt_seconds"] = serde_json::json!(1.0);
        let error = ContinuumParticleProducer::from_json_str(&bad_dt.to_string()).unwrap_err();
        assert!(error.contains("dt_seconds"), "{error}");

        // Schema-valid recipe missing a capability the resident GPU producer needs.
        let mut missing_capability = valid.clone();
        missing_capability["capabilities"]
            .as_array_mut()
            .unwrap()
            .retain(|value| value != "resident_particles_v1");
        let recipe = ContinuumRecipe::from_json(&missing_capability.to_string()).unwrap();
        recipe.validate().unwrap();
        let error = validate_recipe_for_producer(&recipe).unwrap_err();
        assert!(error.contains("resident_particles_v1"), "{error}");
        assert!(ContinuumParticleProducer::from_json_str(&missing_capability.to_string()).is_err());
    }

    #[test]
    fn all_five_canonical_ir_recipes_convert_to_resident_seeds() {
        let recipes = ContinuumRecipe::canonical_effects();
        assert_eq!(recipes.len(), 5);
        let mut ids = std::collections::BTreeSet::new();
        let mut seed_hashes = std::collections::BTreeSet::new();

        for recipe in &recipes {
            let json = recipe.to_json().unwrap();
            assert_eq!(ContinuumRecipe::from_json(&json).unwrap(), *recipe);

            let from_struct = ContinuumParticleProducer::from_recipe(recipe.clone())
                .expect("canonical recipe builds a producer");
            let from_json = ContinuumParticleProducer::from_json_str(&json)
                .expect("canonical recipe JSON builds a producer");

            assert_eq!(from_struct.recipe(), recipe);
            assert_eq!(from_struct.recipe_sha256(), from_json.recipe_sha256());
            assert_eq!(from_struct.recipe_sha256(), sha256_hex(json.as_bytes()));
            assert_eq!(from_struct.seed_sha256(), from_json.seed_sha256());
            assert_eq!(from_struct.particle_count(), recipe.particle_count as usize);
            assert_eq!(from_struct.trail_capacity(), recipe.trail_capacity);
            assert_eq!(
                from_struct.seed_input().particles.len(),
                recipe.particle_count as usize
            );
            assert_eq!(
                from_struct.seed_input().trail_ring.len(),
                recipe.particle_count as usize * recipe.trail_capacity as usize
            );
            assert!(from_struct.seed_input().resident_state);
            assert!(!from_struct.enabled());

            // Particle-input conversion fields come from the IR recipe.
            let sim = from_struct.seed_input();
            assert_eq!(sim.dt, recipe.dt_seconds);
            assert_eq!(sim.gravity, Vec3::from_array(recipe.dynamics.gravity_mps2));
            assert_eq!(sim.damping, recipe.dynamics.drag_per_second);
            assert_eq!(sim.ribbon_mesh.size, recipe.ribbon.size_m);
            assert_eq!(sim.ribbon_mesh.sections, recipe.ribbon.sections);
            assert!(sim.ribbon_mesh.taper_tail);
            assert!(sim.attractors.is_empty());
            assert!(sim.colliders.is_empty());
            assert!(sim.sub_emitter.is_none());

            // Force conversion carries all 13 `ContinuumForces` fields.
            let config = continuum_recipe_emitter_config(recipe);
            assert_eq!(config, recipe.to_emitter_config());
            assert_eq!(config.gravity, recipe.dynamics.gravity_mps2);
            assert_eq!(config.drag, recipe.dynamics.drag_per_second);
            assert_eq!(config.curl_amplitude, recipe.dynamics.curl_amplitude_mps2);
            assert_eq!(
                config.curl_frequency,
                recipe.dynamics.curl_frequency_rad_per_m
            );
            assert_eq!(config.floor_y, recipe.dynamics.floor_y_m);
            assert_eq!(
                config.bounce_restitution,
                recipe.dynamics.bounce_restitution
            );
            assert_eq!(config.bounce_friction, recipe.dynamics.bounce_friction);
            assert_eq!(config.water_surface_y, recipe.dynamics.water_surface_y_m);
            assert_eq!(config.water_flow_xz, recipe.dynamics.water_flow_xz_mps);
            assert_eq!(
                config.water_splash_boost,
                recipe.dynamics.water_splash_boost_mps
            );
            assert_eq!(
                config.sdf_sphere_center,
                recipe.dynamics.sdf_sphere_center_m
            );
            assert_eq!(
                config.sdf_sphere_radius,
                recipe.dynamics.sdf_sphere_radius_m
            );
            assert_eq!(
                config.vertices_per_particle,
                recipe.dynamics.vertices_per_particle
            );

            ids.insert(recipe.asset_id.clone());
            seed_hashes.insert(from_struct.seed_sha256().to_string());
        }
        assert_eq!(ids.len(), 5);
        assert_eq!(seed_hashes.len(), 5);
    }

    #[test]
    fn legacy_authored_effect_imports_through_the_ir_recipe() {
        let producer = ContinuumParticleProducer::from_legacy_authored_effect_json_str(
            LEGACY_AUTHORED_EFFECT_JSON,
        )
        .expect("legacy authored effect still imports");
        assert_eq!(producer.recipe(), &ContinuumRecipe::ember());
        assert_eq!(
            producer.recipe_sha256(),
            sha256_hex(LEGACY_AUTHORED_EFFECT_JSON.as_bytes())
        );
        assert_eq!(producer.seed_sha256(), EMBER_SEED_SHA256);
        assert_eq!(producer.particle_count(), 160);
        assert_eq!(producer.trail_capacity(), 8);
    }

    /// The Wave I G4i 100k runtime recipe: an ember-derived IR document (no schema fork).
    const HUNDRED_K_IR_RECIPE_JSON: &str = include_str!(
        "../../../docs/design/continuum-100k-runtime-v1/continuum.ember_shell.runtime_100k.v1.json"
    );

    #[test]
    fn hundred_k_ir_recipe_builds_a_100k_resident_seed_without_schema_fork() {
        let recipe = ContinuumRecipe::from_json(HUNDRED_K_IR_RECIPE_JSON)
            .expect("100k IR recipe parses and validates");
        recipe.validate().unwrap();
        assert_eq!(recipe.format_version, 1);
        assert_eq!(recipe.asset_id, "continuum.ember_shell.runtime_100k.v1");
        assert_eq!(recipe.particle_count, 100_000);
        assert_eq!(recipe.budget.particle_cap, 100_000);
        assert_eq!(
            recipe.budget.tier,
            foreplay_ir::ContinuumBudgetTier::Target100k60hz
        );
        assert_eq!(recipe.trail_capacity, 8);
        assert_eq!(recipe.ribbon.sections, 6);

        let producer = ContinuumParticleProducer::from_json_str(HUNDRED_K_IR_RECIPE_JSON)
            .expect("100k recipe builds a production producer");
        assert_eq!(producer.particle_count(), 100_000);
        assert_eq!(producer.trail_capacity(), 8);
        assert_eq!(producer.seed_input().particles.len(), 100_000);
        assert_eq!(producer.seed_input().trail_ring.len(), 100_000 * 8);
        assert!(producer.seed_input().resident_state);
        assert_eq!(producer.recipe_sha256().len(), 64);
        assert_eq!(producer.seed_sha256().len(), 64);
        assert!(!producer.enabled());
        assert_eq!(producer.render_radius_scale(), 1.0);

        // The renderer radius knob scales only the billboard; the resident seed identity does
        // not change and the per-frame input carries the scale.
        let seed_before = producer.seed_sha256().to_string();
        let mut producer = producer;
        producer.set_render_radius_scale(0.16).unwrap();
        assert_eq!(producer.render_radius_scale(), 0.16);
        assert_eq!(producer.seed_sha256(), seed_before);
        producer.set_enabled(true);
        let frame = producer.frame_input(Vec3::ZERO, 7).unwrap();
        assert_eq!(frame.render_radius_scale, 0.16);
        assert_eq!(frame.particles.len(), 100_000);
        assert!(producer.set_render_radius_scale(0.0).is_err());
        assert!(producer.set_render_radius_scale(f32::NAN).is_err());
    }

    /// The Wave K G4l cascade-unified-pixels recipe: a tiny ember-derived IR document.
    const CASCADE_PIXELS_RECIPE_JSON: &str = include_str!(
        "../../../docs/design/continuum-cascade-unified-pixels-v1/continuum.cascade_pixels.v1.json"
    );

    #[test]
    fn cascade_sub_emitter_config_reserves_capacity_without_changing_the_seed() {
        use foreplay_render::gpu_particles_advanced::SubEmitterTrigger;

        let mut producer = ContinuumParticleProducer::from_json_str(CASCADE_PIXELS_RECIPE_JSON)
            .expect("cascade recipe builds a production producer");
        assert_eq!(producer.recipe_id(), "continuum.cascade_pixels.v1");
        assert_eq!(producer.particle_count(), 6);
        assert_eq!(producer.sub_emitter(), None);
        assert_eq!(producer.resident_capacity(), 6);
        assert!(!producer.debug_readback_enabled());
        let seed_before = producer.seed_sha256().to_string();
        let recipe_before = producer.recipe_sha256().to_string();

        let config = SubEmitterConfig {
            trigger: SubEmitterTrigger::OnDeath,
            spawn_count: 2,
            inherit_velocity: 0.35,
            speed_spread: 2.0,
            child_lifetime: 4.5 * 0.016_666_668,
            child_radius: 0.055,
            child_color: [0.18, 0.85, 0.35],
            child_pool_offset: 6,
            child_pool_len: 48,
            max_generation: 2,
        };
        producer.set_sub_emitter(Some(config)).unwrap();
        assert_eq!(producer.sub_emitter(), Some(config));
        assert_eq!(producer.resident_capacity(), 54);
        assert_eq!(producer.seed_sha256(), seed_before);
        assert_eq!(producer.recipe_sha256(), recipe_before);

        producer.set_debug_readback_enabled(true);
        producer.set_enabled(true);
        let frame = producer.frame_input(Vec3::ZERO, 9).unwrap();
        assert!(frame.debug_readback);
        assert_eq!(frame.sub_emitter, Some(config));
        assert_eq!(frame.resident_capacity, 54);
        assert!(frame.resident_state);
        assert!(frame.resident_spawns.is_empty());
        assert!(frame.resident_bursts.is_empty());
        assert_eq!(frame.particles.len(), 6);

        // Validation is atomic: bad configs error and leave the valid config in place.
        let mut bad_generation = config;
        bad_generation.max_generation = MAX_SUB_EMITTER_GENERATION + 1;
        assert!(producer.set_sub_emitter(Some(bad_generation)).is_err());
        let mut zero_generation = config;
        zero_generation.max_generation = 0;
        assert!(producer.set_sub_emitter(Some(zero_generation)).is_err());
        let mut empty_pool = config;
        empty_pool.child_pool_len = 0;
        assert!(producer.set_sub_emitter(Some(empty_pool)).is_err());
        let mut overflow_pool = config;
        overflow_pool.child_pool_offset = u32::MAX;
        overflow_pool.child_pool_len = 2;
        assert!(producer.set_sub_emitter(Some(overflow_pool)).is_err());
        assert_eq!(producer.sub_emitter(), Some(config));
        assert_eq!(producer.resident_capacity(), 54);

        producer.set_sub_emitter(None).unwrap();
        assert_eq!(producer.sub_emitter(), None);
    }
}
