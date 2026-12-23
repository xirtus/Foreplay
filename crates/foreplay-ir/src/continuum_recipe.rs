// SPDX-License-Identifier: MPL-2.0
//! Data-only authoring recipes for Continuum particle effects.
//!
//! This module is the IR-side, `serde`-capable description of an authored Continuum
//! effect. It deliberately contains no `wgpu`, renderer, or particle-buffer types.
//! Runtime code maps these values into its own configuration structs.
//!
//! The canonical effects live here as data constructors ([`ContinuumRecipe::rain`],
//! [`ContinuumRecipe::splash`], [`ContinuumRecipe::ember`],
//! [`ContinuumRecipe::waterfall`], and [`ContinuumRecipe::pollen`]). They are
//! authoring examples, not measured runtime claims.

use std::collections::{BTreeMap, BTreeSet};

use crate::{IrNode, IrValue, NodeId};
use serde::{Deserialize, Serialize};

/// Version of the serialized Continuum recipe document.
pub const FORMAT_VERSION: u32 = 1;
pub const CONTINUUM_RECIPE_FORMAT_VERSION: u32 = FORMAT_VERSION;
/// Stable schema identifier written next to versioned recipe documents.
pub const SCHEMA: &str = "foreplay.ir.continuum-recipe/v1";
pub const CONTINUUM_RECIPE_SCHEMA: &str = SCHEMA;
/// `NodeClassSpec`-style kind label for future catalog binding.
pub const KIND: &str = "ContinuumRecipe";
pub const CONTINUUM_RECIPE_KIND: &str = KIND;

/// The proof-local JSON schema accepted by [`ContinuumRecipe::from_authored_effect_slice`].
pub const AUTHORED_EFFECT_SCHEMA: &str = "continuum.persistent-effect-recipe/v1";
pub const CONTINUUM_PROOF_SOURCE_REVISION: &str =
    "continuum-persistent-runtime-v1/authored_effect.json";
pub const CONTINUUM_CANONICAL_SOURCE_REVISION: &str = "continuum-tessera-ir-recipes-v1";

pub const MAX_PARTICLES: u32 = 1_000_000;
pub const MIN_TRAIL_CAPACITY: u32 = 2;
pub const MAX_TRAIL_CAPACITY: u32 = 32;
pub const MIN_PARTICLE_COUNT: u32 = 1;
pub const MIN_DT_SECONDS: f32 = 0.0;
pub const MAX_DT_SECONDS: f32 = 0.25;
pub const MAX_RIBBON_SIZE_M: f32 = 100.0;
pub const MAX_RANGE_VALUE: f32 = 100.0;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContinuumRecipe {
    /// Must equal [`FORMAT_VERSION`].
    pub format_version: u32,
    /// Stable asset identifier (`[a-z0-9]` first, then `[a-z0-9._:-]`, at most 128 bytes).
    pub asset_id: String,
    /// Immutable revision label of the authored source this recipe was derived from.
    pub source_revision: String,
    pub seed: u32,
    pub units: ContinuumUnits,
    /// Authority that owns the authored effect and its interpretation.
    pub owner: String,
    /// Behaviour declared for runtimes that cannot satisfy `capabilities`.
    pub fallback: ContinuumFallback,
    /// Declarative requirements on the runtime; names are labels, not probes.
    pub capabilities: BTreeSet<ContinuumCapability>,
    pub particle_count: u32,
    pub dt_seconds: f32,
    pub trail_capacity: u32,
    pub ribbon: ContinuumRibbonRecipe,
    pub emitter: ContinuumEmitterRecipe,
    /// Global force/collision settings, a unit-suffixed projection of
    /// `foreplay_render::continuum_vfx::ContinuumEmitterConfig`.
    pub dynamics: ContinuumForces,
    pub budget: ContinuumBudget,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContinuumLengthUnit {
    #[default]
    #[serde(rename = "m")]
    Meters,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContinuumTimeUnit {
    #[default]
    #[serde(rename = "s")]
    Seconds,
}

/// Explicit units for every length/time field in a Continuum recipe.
///
/// Only the single canonical unit pair supported by the current proof/runtime is
/// representable; an unsupported unit fails deserialization or validation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContinuumUnits {
    pub length: ContinuumLengthUnit,
    pub time: ContinuumTimeUnit,
}

impl ContinuumUnits {
    pub const fn meters_seconds() -> Self {
        Self {
            length: ContinuumLengthUnit::Meters,
            time: ContinuumTimeUnit::Seconds,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ContinuumCapability {
    #[serde(rename = "compute_shader")]
    ComputeShader,
    #[serde(rename = "storage_buffer_read_write")]
    StorageBufferReadWrite,
    #[serde(rename = "resident_particles_v1")]
    ResidentParticlesV1,
    #[serde(rename = "trail_ribbon_meshes_v1")]
    TrailRibbonMeshesV1,
    #[serde(rename = "cpu_reference_simulation")]
    CpuReferenceSimulation,
}

impl ContinuumCapability {
    /// The stable serialized spelling of this capability.
    pub const fn key(self) -> &'static str {
        match self {
            Self::ComputeShader => "compute_shader",
            Self::StorageBufferReadWrite => "storage_buffer_read_write",
            Self::ResidentParticlesV1 => "resident_particles_v1",
            Self::TrailRibbonMeshesV1 => "trail_ribbon_meshes_v1",
            Self::CpuReferenceSimulation => "cpu_reference_simulation",
        }
    }
}

/// Declared result when required capabilities are unavailable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContinuumFallback {
    /// Omit the effect; do not synthesize substitute particles.
    Omit,
    /// Use the documented CPU reference simulation, not a different random effect.
    CpuReference,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ContinuumBudgetTier {
    /// Small deterministic proof count (explicitly not the 100k closure gate).
    #[serde(rename = "spike_not_100k")]
    SpikeNot100k,
    /// Interactive authoring budget below the 100k closure gate.
    #[serde(rename = "interactive")]
    Interactive,
    /// Declared target tier; declaring it does not measure the target.
    #[serde(rename = "target_100k_60hz")]
    Target100k60hz,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContinuumRibbonRecipe {
    pub sections: u32,
    pub size_m: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContinuumEmitterShape {
    /// The only shape consumed by the current persistent proof path.
    #[default]
    SphereShell,
}

/// Authored spawn distribution, matching the proof-local `authored_effect.json` emitter.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContinuumEmitterRecipe {
    pub shape: ContinuumEmitterShape,
    pub center_m: [f32; 3],
    pub shell_radius_m: f32,
    /// Fractional shell-radius jitter in `[0, 1]`.
    pub shell_jitter: f32,
    pub radial_speed_mps: [f32; 2],
    pub tangential_speed_mps: [f32; 2],
    pub lifetime_s: [f32; 2],
    pub radius_m: [f32; 2],
    /// Linear-light RGB, not sRGB.
    pub color_linear: [f32; 3],
    pub color_jitter: f32,
    pub emit_trail: bool,
}

/// Data-only mirror of the current `ContinuumEmitterConfig` field shape.
///
/// `foreplay-ir` cannot depend on `foreplay-render` (the render crate depends on
/// IR), so renderer code constructs this value with its field values and converts
/// it through [`ContinuumForces::try_from`]. It contains no GPU handle or resource.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContinuumEmitterConfigValues {
    pub gravity: [f32; 3],
    pub drag: f32,
    pub curl_amplitude: f32,
    pub curl_frequency: f32,
    pub floor_y: f32,
    pub bounce_restitution: f32,
    pub bounce_friction: f32,
    pub water_surface_y: f32,
    pub water_flow_xz: [f32; 2],
    pub water_splash_boost: f32,
    pub sdf_sphere_center: [f32; 3],
    pub sdf_sphere_radius: f32,
    pub vertices_per_particle: u32,
}

impl Default for ContinuumEmitterConfigValues {
    fn default() -> Self {
        Self {
            gravity: [0.0, -9.81, 0.0],
            drag: 0.35,
            curl_amplitude: 1.8,
            curl_frequency: 0.65,
            floor_y: 0.0,
            bounce_restitution: 0.45,
            bounce_friction: 0.25,
            water_surface_y: -1000.0,
            water_flow_xz: [0.0, 0.0],
            water_splash_boost: 0.55,
            sdf_sphere_center: [0.0, -1000.0, 0.0],
            sdf_sphere_radius: 0.0,
            vertices_per_particle: 6,
        }
    }
}

/// Global force/collision controls with explicit units.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContinuumForces {
    pub gravity_mps2: [f32; 3],
    pub drag_per_second: f32,
    pub curl_amplitude_mps2: f32,
    pub curl_frequency_rad_per_m: f32,
    pub floor_y_m: f32,
    pub bounce_restitution: f32,
    pub bounce_friction: f32,
    pub water_surface_y_m: f32,
    pub water_flow_xz_mps: [f32; 2],
    pub water_splash_boost_mps: f32,
    pub sdf_sphere_center_m: [f32; 3],
    pub sdf_sphere_radius_m: f32,
    pub vertices_per_particle: u32,
}

impl Default for ContinuumForces {
    fn default() -> Self {
        Self::from_values(ContinuumEmitterConfigValues::default())
    }
}

impl ContinuumForces {
    fn from_values(values: ContinuumEmitterConfigValues) -> Self {
        Self {
            gravity_mps2: values.gravity,
            drag_per_second: values.drag,
            curl_amplitude_mps2: values.curl_amplitude,
            curl_frequency_rad_per_m: values.curl_frequency,
            floor_y_m: values.floor_y,
            bounce_restitution: values.bounce_restitution,
            bounce_friction: values.bounce_friction,
            water_surface_y_m: values.water_surface_y,
            water_flow_xz_mps: values.water_flow_xz,
            water_splash_boost_mps: values.water_splash_boost,
            sdf_sphere_center_m: values.sdf_sphere_center,
            sdf_sphere_radius_m: values.sdf_sphere_radius,
            vertices_per_particle: values.vertices_per_particle,
        }
    }
}

impl TryFrom<ContinuumEmitterConfigValues> for ContinuumForces {
    type Error = ContinuumRecipeError;

    fn try_from(values: ContinuumEmitterConfigValues) -> Result<Self, Self::Error> {
        let forces = Self::from_values(values);
        forces.validate()?;
        Ok(forces)
    }
}

impl From<&ContinuumForces> for ContinuumEmitterConfigValues {
    fn from(forces: &ContinuumForces) -> Self {
        Self {
            gravity: forces.gravity_mps2,
            drag: forces.drag_per_second,
            curl_amplitude: forces.curl_amplitude_mps2,
            curl_frequency: forces.curl_frequency_rad_per_m,
            floor_y: forces.floor_y_m,
            bounce_restitution: forces.bounce_restitution,
            bounce_friction: forces.bounce_friction,
            water_surface_y: forces.water_surface_y_m,
            water_flow_xz: forces.water_flow_xz_mps,
            water_splash_boost: forces.water_splash_boost_mps,
            sdf_sphere_center: forces.sdf_sphere_center_m,
            sdf_sphere_radius: forces.sdf_sphere_radius_m,
            vertices_per_particle: forces.vertices_per_particle,
        }
    }
}

impl From<ContinuumForces> for ContinuumEmitterConfigValues {
    fn from(forces: ContinuumForces) -> Self {
        Self::from(&forces)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContinuumBudget {
    pub particle_cap: u32,
    pub trail_capacity: u32,
    pub tier: ContinuumBudgetTier,
    /// Optional authored ceiling for resident particle/trail state in bytes.
    #[serde(default)]
    pub max_state_bytes: Option<u64>,
    /// Optional authored CPU-frame-time goal, not a measured GPU time.
    #[serde(default)]
    pub target_frame_time_ms: Option<f32>,
}

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ContinuumRecipeError {
    #[error("continuum recipe JSON: {0}")]
    Json(String),
    #[error("continuum recipe field `{field}`: {message}")]
    Invalid { field: String, message: String },
}

impl ContinuumRecipeError {
    fn field(field: &str, message: impl Into<String>) -> Self {
        Self::Invalid {
            field: field.to_owned(),
            message: message.into(),
        }
    }
}

impl ContinuumForces {
    pub fn validate(&self) -> Result<(), ContinuumRecipeError> {
        check_vec3("dynamics.gravity_mps2", self.gravity_mps2, -1000.0, 1000.0)?;
        check_range(
            "dynamics.drag_per_second",
            self.drag_per_second,
            0.0,
            1000.0,
        )?;
        check_range(
            "dynamics.curl_amplitude_mps2",
            self.curl_amplitude_mps2,
            0.0,
            1000.0,
        )?;
        check_range(
            "dynamics.curl_frequency_rad_per_m",
            self.curl_frequency_rad_per_m,
            0.0,
            1000.0,
        )?;
        check_range(
            "dynamics.floor_y_m",
            self.floor_y_m,
            -1_000_000.0,
            1_000_000.0,
        )?;
        check_range(
            "dynamics.bounce_restitution",
            self.bounce_restitution,
            0.0,
            1.0,
        )?;
        check_range("dynamics.bounce_friction", self.bounce_friction, 0.0, 1.0)?;
        check_range(
            "dynamics.water_surface_y_m",
            self.water_surface_y_m,
            -1_000_000.0,
            1_000_000.0,
        )?;
        check_vec2(
            "dynamics.water_flow_xz_mps",
            self.water_flow_xz_mps,
            -1000.0,
            1000.0,
        )?;
        check_range(
            "dynamics.water_splash_boost_mps",
            self.water_splash_boost_mps,
            0.0,
            1000.0,
        )?;
        check_vec3(
            "dynamics.sdf_sphere_center_m",
            self.sdf_sphere_center_m,
            -1_000_000.0,
            1_000_000.0,
        )?;
        check_range(
            "dynamics.sdf_sphere_radius_m",
            self.sdf_sphere_radius_m,
            0.0,
            1_000_000.0,
        )?;
        if !(1..=24).contains(&self.vertices_per_particle) {
            return Err(ContinuumRecipeError::field(
                "dynamics.vertices_per_particle",
                "must be in 1..=24",
            ));
        }
        Ok(())
    }
}

impl ContinuumRecipe {
    /// The five canonical authoring examples: rain, splash, ember, waterfall, pollen.
    pub fn canonical_effects() -> [Self; 5] {
        [
            Self::rain(),
            Self::splash(),
            Self::ember(),
            Self::waterfall(),
            Self::pollen(),
        ]
    }

    pub fn rain() -> Self {
        Self::canonical(
            "continuum.effect.rain.v1",
            4_096,
            6,
            ContinuumRibbonRecipe {
                sections: 3,
                size_m: 0.018,
            },
            ContinuumEmitterRecipe {
                shape: ContinuumEmitterShape::SphereShell,
                center_m: [0.0, 18.0, 0.0],
                shell_radius_m: 24.0,
                shell_jitter: 0.15,
                radial_speed_mps: [0.0, 0.3],
                tangential_speed_mps: [0.0, 0.2],
                lifetime_s: [0.9, 1.8],
                radius_m: [0.004, 0.012],
                color_linear: [0.24, 0.34, 0.46],
                color_jitter: 0.18,
                emit_trail: true,
            },
            ContinuumForces {
                gravity_mps2: [0.0, -9.81, 0.0],
                drag_per_second: 0.08,
                curl_amplitude_mps2: 0.18,
                curl_frequency_rad_per_m: 0.4,
                bounce_restitution: 0.25,
                bounce_friction: 0.2,
                ..ContinuumForces::default()
            },
            ContinuumBudget {
                particle_cap: 4_096,
                trail_capacity: 6,
                tier: ContinuumBudgetTier::Interactive,
                max_state_bytes: Some(262_144),
                target_frame_time_ms: Some(16.666_668),
            },
        )
    }

    pub fn splash() -> Self {
        Self::canonical(
            "continuum.effect.splash.v1",
            512,
            6,
            ContinuumRibbonRecipe {
                sections: 4,
                size_m: 0.035,
            },
            ContinuumEmitterRecipe {
                shape: ContinuumEmitterShape::SphereShell,
                center_m: [0.0, 0.03, 0.0],
                shell_radius_m: 0.35,
                shell_jitter: 0.3,
                radial_speed_mps: [0.5, 2.4],
                tangential_speed_mps: [0.05, 0.7],
                lifetime_s: [0.35, 1.1],
                radius_m: [0.012, 0.03],
                color_linear: [0.42, 0.56, 0.68],
                color_jitter: 0.14,
                emit_trail: true,
            },
            ContinuumForces {
                gravity_mps2: [0.0, -9.81, 0.0],
                drag_per_second: 0.08,
                curl_amplitude_mps2: 0.3,
                curl_frequency_rad_per_m: 0.55,
                floor_y_m: 0.0,
                bounce_restitution: 0.32,
                bounce_friction: 0.3,
                water_surface_y_m: 0.0,
                water_flow_xz_mps: [0.3, 0.0],
                water_splash_boost_mps: 1.1,
                ..ContinuumForces::default()
            },
            ContinuumBudget {
                particle_cap: 512,
                trail_capacity: 6,
                tier: ContinuumBudgetTier::Interactive,
                max_state_bytes: Some(65_536),
                target_frame_time_ms: Some(16.666_668),
            },
        )
    }

    /// The proof-local authored ember shell, promoted to the typed IR shape.
    pub fn ember() -> Self {
        Self {
            format_version: FORMAT_VERSION,
            asset_id: "continuum.ember_shell.resident.v1".to_owned(),
            source_revision: CONTINUUM_PROOF_SOURCE_REVISION.to_owned(),
            seed: 1337,
            units: ContinuumUnits::meters_seconds(),
            owner: "continuum".to_owned(),
            fallback: ContinuumFallback::CpuReference,
            capabilities: canonical_capabilities(true),
            particle_count: 160,
            dt_seconds: 0.016_666_668,
            trail_capacity: 8,
            ribbon: ContinuumRibbonRecipe {
                sections: 6,
                size_m: 0.06,
            },
            emitter: ContinuumEmitterRecipe {
                shape: ContinuumEmitterShape::SphereShell,
                center_m: [0.0, 0.2, 0.0],
                shell_radius_m: 0.85,
                shell_jitter: 0.12,
                radial_speed_mps: [0.1, 0.55],
                tangential_speed_mps: [0.05, 0.4],
                lifetime_s: [2.5, 4.5],
                radius_m: [0.14, 0.22],
                color_linear: [0.11, 0.05, 0.012],
                color_jitter: 0.2,
                emit_trail: true,
            },
            dynamics: ContinuumForces {
                gravity_mps2: [0.0, -0.45, 0.0],
                drag_per_second: 0.12,
                curl_amplitude_mps2: 0.0,
                ..ContinuumForces::default()
            },
            budget: ContinuumBudget {
                particle_cap: 160,
                trail_capacity: 8,
                tier: ContinuumBudgetTier::SpikeNot100k,
                max_state_bytes: None,
                target_frame_time_ms: None,
            },
        }
    }

    pub fn waterfall() -> Self {
        Self::canonical(
            "continuum.effect.waterfall.v1",
            2_048,
            12,
            ContinuumRibbonRecipe {
                sections: 8,
                size_m: 0.05,
            },
            ContinuumEmitterRecipe {
                shape: ContinuumEmitterShape::SphereShell,
                center_m: [0.0, 18.0, 0.0],
                shell_radius_m: 1.4,
                shell_jitter: 0.2,
                radial_speed_mps: [0.15, 1.2],
                tangential_speed_mps: [0.05, 0.55],
                lifetime_s: [1.3, 2.1],
                radius_m: [0.018, 0.055],
                color_linear: [0.55, 0.68, 0.78],
                color_jitter: 0.1,
                emit_trail: true,
            },
            ContinuumForces {
                gravity_mps2: [0.0, -9.81, 0.0],
                drag_per_second: 0.025,
                curl_amplitude_mps2: 0.45,
                curl_frequency_rad_per_m: 0.35,
                bounce_restitution: 0.25,
                bounce_friction: 0.18,
                water_surface_y_m: 0.0,
                water_flow_xz_mps: [0.8, 0.0],
                water_splash_boost_mps: 0.9,
                ..ContinuumForces::default()
            },
            ContinuumBudget {
                particle_cap: 2_048,
                trail_capacity: 12,
                tier: ContinuumBudgetTier::Interactive,
                max_state_bytes: Some(262_144),
                target_frame_time_ms: Some(16.666_668),
            },
        )
    }

    pub fn pollen() -> Self {
        Self::canonical(
            "continuum.effect.pollen.v1",
            1_024,
            4,
            ContinuumRibbonRecipe {
                sections: 2,
                size_m: 0.012,
            },
            ContinuumEmitterRecipe {
                shape: ContinuumEmitterShape::SphereShell,
                center_m: [0.0, 1.8, 0.0],
                shell_radius_m: 8.0,
                shell_jitter: 0.25,
                radial_speed_mps: [0.02, 0.22],
                tangential_speed_mps: [0.08, 0.45],
                lifetime_s: [4.0, 9.0],
                radius_m: [0.006, 0.018],
                color_linear: [0.62, 0.46, 0.12],
                color_jitter: 0.28,
                emit_trail: false,
            },
            ContinuumForces {
                gravity_mps2: [0.0, -0.06, 0.0],
                drag_per_second: 0.75,
                curl_amplitude_mps2: 0.8,
                curl_frequency_rad_per_m: 0.22,
                bounce_restitution: 0.1,
                bounce_friction: 0.7,
                ..ContinuumForces::default()
            },
            ContinuumBudget {
                particle_cap: 1_024,
                trail_capacity: 4,
                tier: ContinuumBudgetTier::Interactive,
                max_state_bytes: Some(131_072),
                target_frame_time_ms: Some(16.666_668),
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn canonical(
        asset_id: &str,
        particle_count: u32,
        trail_capacity: u32,
        ribbon: ContinuumRibbonRecipe,
        emitter: ContinuumEmitterRecipe,
        dynamics: ContinuumForces,
        budget: ContinuumBudget,
    ) -> Self {
        Self {
            format_version: FORMAT_VERSION,
            asset_id: asset_id.to_owned(),
            source_revision: CONTINUUM_CANONICAL_SOURCE_REVISION.to_owned(),
            seed: 1337,
            units: ContinuumUnits::meters_seconds(),
            owner: "continuum".to_owned(),
            fallback: ContinuumFallback::CpuReference,
            capabilities: canonical_capabilities(emitter.emit_trail),
            particle_count,
            dt_seconds: 0.016_666_668,
            trail_capacity,
            ribbon,
            emitter,
            dynamics,
            budget,
        }
    }

    /// Import the proof-local `continuum.persistent-effect-recipe/v1` document.
    ///
    /// Fields that the proof document does not carry are hydrated explicitly:
    /// `format_version` becomes [`FORMAT_VERSION`], metadata is added, and
    /// `ContinuumForces` starts from [`ContinuumForces::default`] with
    /// `curl_amplitude_mps2 = 0.0` (the proof runner applies no curl force).
    pub fn from_authored_effect_slice(source: &str) -> Result<Self, ContinuumRecipeError> {
        let document: AuthoredEffectDocument = serde_json::from_str(source)
            .map_err(|error| ContinuumRecipeError::Json(error.to_string()))?;
        if document.schema != AUTHORED_EFFECT_SCHEMA {
            return Err(ContinuumRecipeError::field(
                "schema",
                format!(
                    "expected {AUTHORED_EFFECT_SCHEMA:?}, got {:?}",
                    document.schema
                ),
            ));
        }
        let capabilities = canonical_capabilities(document.emitter.emit_trail);
        let recipe = Self {
            format_version: FORMAT_VERSION,
            asset_id: document.id,
            source_revision: CONTINUUM_PROOF_SOURCE_REVISION.to_owned(),
            seed: document.seed,
            units: document.units,
            owner: "continuum".to_owned(),
            fallback: ContinuumFallback::CpuReference,
            capabilities,
            particle_count: document.particle_count,
            dt_seconds: document.dt_seconds,
            trail_capacity: document.trail_capacity,
            ribbon: document.ribbon,
            emitter: document.emitter,
            dynamics: ContinuumForces {
                gravity_mps2: document.gravity_mps2,
                drag_per_second: document.damping_per_second,
                curl_amplitude_mps2: 0.0,
                ..ContinuumForces::default()
            },
            budget: ContinuumBudget {
                particle_cap: document.budget.particle_cap,
                trail_capacity: document.budget.trail_capacity,
                tier: document.budget.tier,
                max_state_bytes: None,
                target_frame_time_ms: None,
            },
        };
        recipe.validate()?;
        Ok(recipe)
    }

    pub fn validate(&self) -> Result<(), ContinuumRecipeError> {
        if self.format_version != FORMAT_VERSION {
            return Err(ContinuumRecipeError::field(
                "format_version",
                format!("expected {FORMAT_VERSION}, got {}", self.format_version),
            ));
        }
        validate_asset_id(&self.asset_id)?;
        validate_text("source_revision", &self.source_revision, 256)?;
        validate_text("owner", &self.owner, 128)?;
        if self.capabilities.is_empty() {
            return Err(ContinuumRecipeError::field(
                "capabilities",
                "must declare at least one capability",
            ));
        }
        if self.emitter.emit_trail
            && !self
                .capabilities
                .contains(&ContinuumCapability::TrailRibbonMeshesV1)
        {
            return Err(ContinuumRecipeError::field(
                "capabilities",
                "emit_trail requires trail_ribbon_meshes_v1",
            ));
        }
        if self.fallback == ContinuumFallback::CpuReference
            && !self
                .capabilities
                .contains(&ContinuumCapability::CpuReferenceSimulation)
        {
            return Err(ContinuumRecipeError::field(
                "capabilities",
                "cpu_reference fallback requires cpu_reference_simulation",
            ));
        }
        if !(MIN_PARTICLE_COUNT..=MAX_PARTICLES).contains(&self.particle_count) {
            return Err(ContinuumRecipeError::field(
                "particle_count",
                format!("must be in {MIN_PARTICLE_COUNT}..={MAX_PARTICLES}"),
            ));
        }
        check_range(
            "dt_seconds",
            self.dt_seconds,
            f32::MIN_POSITIVE,
            MAX_DT_SECONDS,
        )?;
        if !(MIN_TRAIL_CAPACITY..=MAX_TRAIL_CAPACITY).contains(&self.trail_capacity) {
            return Err(ContinuumRecipeError::field(
                "trail_capacity",
                format!("must be in {MIN_TRAIL_CAPACITY}..={MAX_TRAIL_CAPACITY}"),
            ));
        }
        if self.ribbon.sections == 0 || self.ribbon.sections >= self.trail_capacity {
            return Err(ContinuumRecipeError::field(
                "ribbon.sections",
                "must be at least 1 and less than trail_capacity",
            ));
        }
        check_range(
            "ribbon.size_m",
            self.ribbon.size_m,
            f32::MIN_POSITIVE,
            MAX_RIBBON_SIZE_M,
        )?;
        self.emitter.validate()?;
        self.dynamics.validate()?;
        self.budget
            .validate(self.particle_count, self.trail_capacity)?;
        Ok(())
    }

    pub fn from_json(source: &str) -> Result<Self, ContinuumRecipeError> {
        let recipe: Self =
            serde_json::from_str(source).map_err(|e| ContinuumRecipeError::Json(e.to_string()))?;
        recipe.validate()?;
        Ok(recipe)
    }

    pub fn to_json(&self) -> Result<String, ContinuumRecipeError> {
        self.validate()?;
        serde_json::to_string_pretty(self).map_err(|e| ContinuumRecipeError::Json(e.to_string()))
    }
}

impl ContinuumEmitterRecipe {
    pub fn validate(&self) -> Result<(), ContinuumRecipeError> {
        check_vec3("emitter.center_m", self.center_m, -1_000_000.0, 1_000_000.0)?;
        check_range(
            "emitter.shell_radius_m",
            self.shell_radius_m,
            f32::MIN_POSITIVE,
            100_000.0,
        )?;
        check_range("emitter.shell_jitter", self.shell_jitter, 0.0, 1.0)?;
        check_ordered_range(
            "emitter.radial_speed_mps",
            self.radial_speed_mps,
            0.0,
            MAX_RANGE_VALUE,
            false,
        )?;
        check_ordered_range(
            "emitter.tangential_speed_mps",
            self.tangential_speed_mps,
            0.0,
            MAX_RANGE_VALUE,
            false,
        )?;
        check_ordered_range(
            "emitter.lifetime_s",
            self.lifetime_s,
            f32::MIN_POSITIVE,
            3600.0,
            true,
        )?;
        check_ordered_range(
            "emitter.radius_m",
            self.radius_m,
            f32::MIN_POSITIVE,
            1000.0,
            true,
        )?;
        check_vec3("emitter.color_linear", self.color_linear, 0.0, 1000.0)?;
        check_range("emitter.color_jitter", self.color_jitter, 0.0, 1.0)?;
        Ok(())
    }
}

impl ContinuumBudget {
    pub fn validate(
        &self,
        particle_count: u32,
        recipe_trail_capacity: u32,
    ) -> Result<(), ContinuumRecipeError> {
        if !(MIN_PARTICLE_COUNT..=MAX_PARTICLES).contains(&self.particle_cap) {
            return Err(ContinuumRecipeError::field(
                "budget.particle_cap",
                format!("must be in {MIN_PARTICLE_COUNT}..={MAX_PARTICLES}"),
            ));
        }
        if particle_count > self.particle_cap {
            return Err(ContinuumRecipeError::field(
                "budget.particle_cap",
                format!(
                    "cap {} is below authored particle_count {particle_count}",
                    self.particle_cap
                ),
            ));
        }
        if !(MIN_TRAIL_CAPACITY..=MAX_TRAIL_CAPACITY).contains(&self.trail_capacity) {
            return Err(ContinuumRecipeError::field(
                "budget.trail_capacity",
                format!("must be in {MIN_TRAIL_CAPACITY}..={MAX_TRAIL_CAPACITY}"),
            ));
        }
        if self.trail_capacity != recipe_trail_capacity {
            return Err(ContinuumRecipeError::field(
                "budget.trail_capacity",
                format!(
                    "must equal trail_capacity {recipe_trail_capacity}, got {}",
                    self.trail_capacity
                ),
            ));
        }
        match self.tier {
            ContinuumBudgetTier::SpikeNot100k if self.particle_cap >= 100_000 => {
                return Err(ContinuumRecipeError::field(
                    "budget.tier",
                    "spike_not_100k requires particle_cap below 100000",
                ));
            }
            ContinuumBudgetTier::Target100k60hz if self.particle_cap < 100_000 => {
                return Err(ContinuumRecipeError::field(
                    "budget.tier",
                    "target_100k_60hz requires particle_cap of at least 100000",
                ));
            }
            _ => {}
        }
        if let Some(bytes) = self.max_state_bytes
            && bytes == 0
        {
            return Err(ContinuumRecipeError::field(
                "budget.max_state_bytes",
                "must be positive when present",
            ));
        }
        if let Some(ms) = self.target_frame_time_ms {
            check_range("budget.target_frame_time_ms", ms, f32::MIN_POSITIVE, 1000.0)?;
        }
        Ok(())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AuthoredEffectDocument {
    schema: String,
    id: String,
    seed: u32,
    units: ContinuumUnits,
    particle_count: u32,
    dt_seconds: f32,
    gravity_mps2: [f32; 3],
    damping_per_second: f32,
    trail_capacity: u32,
    ribbon: ContinuumRibbonRecipe,
    emitter: ContinuumEmitterRecipe,
    budget: AuthoredBudgetDocument,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AuthoredBudgetDocument {
    particle_cap: u32,
    trail_capacity: u32,
    tier: ContinuumBudgetTier,
}

fn canonical_capabilities(emit_trail: bool) -> BTreeSet<ContinuumCapability> {
    let mut capabilities = BTreeSet::from([
        ContinuumCapability::ComputeShader,
        ContinuumCapability::StorageBufferReadWrite,
        ContinuumCapability::ResidentParticlesV1,
        ContinuumCapability::CpuReferenceSimulation,
    ]);
    if emit_trail {
        capabilities.insert(ContinuumCapability::TrailRibbonMeshesV1);
    }
    capabilities
}

fn validate_asset_id(asset_id: &str) -> Result<(), ContinuumRecipeError> {
    if asset_id.is_empty() || asset_id.len() > 128 {
        return Err(ContinuumRecipeError::field(
            "asset_id",
            "must be 1..=128 bytes",
        ));
    }
    let mut chars = asset_id.chars();
    let Some(first) = chars.next() else {
        unreachable!();
    };
    if !(first.is_ascii_lowercase() || first.is_ascii_digit()) {
        return Err(ContinuumRecipeError::field(
            "asset_id",
            "must start with a lowercase ASCII letter or digit",
        ));
    }
    if !chars
        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '.' | '_' | '-' | ':'))
    {
        return Err(ContinuumRecipeError::field(
            "asset_id",
            "may only contain lowercase ASCII letters, digits, and . _ - :",
        ));
    }
    Ok(())
}

fn validate_text(field: &str, value: &str, max_bytes: usize) -> Result<(), ContinuumRecipeError> {
    if value.is_empty() || value.len() > max_bytes {
        return Err(ContinuumRecipeError::field(
            field,
            format!("must be 1..={max_bytes} bytes"),
        ));
    }
    if value.trim() != value {
        return Err(ContinuumRecipeError::field(
            field,
            "must not have leading or trailing whitespace",
        ));
    }
    if value.chars().any(char::is_control) {
        return Err(ContinuumRecipeError::field(
            field,
            "must not contain control characters",
        ));
    }
    Ok(())
}

fn check_range(field: &str, value: f32, min: f32, max: f32) -> Result<(), ContinuumRecipeError> {
    if !value.is_finite() {
        return Err(ContinuumRecipeError::field(field, "must be finite"));
    }
    if value < min || value > max {
        return Err(ContinuumRecipeError::field(
            field,
            format!("must be in [{min}, {max}], got {value}"),
        ));
    }
    Ok(())
}

fn check_ordered_range(
    field: &str,
    pair: [f32; 2],
    min: f32,
    max: f32,
    strict_lower: bool,
) -> Result<(), ContinuumRecipeError> {
    let [low, high] = pair;
    check_range(&format!("{field}[0]"), low, min, max)?;
    check_range(&format!("{field}[1]"), high, min, max)?;
    if low > high {
        return Err(ContinuumRecipeError::field(
            field,
            format!("range must be ordered, got [{low}, {high}]"),
        ));
    }
    if strict_lower && low <= min {
        return Err(ContinuumRecipeError::field(
            field,
            format!("lower bound must be greater than {min}"),
        ));
    }
    Ok(())
}

fn check_vec2(
    field: &str,
    value: [f32; 2],
    min: f32,
    max: f32,
) -> Result<(), ContinuumRecipeError> {
    for (index, component) in value.into_iter().enumerate() {
        check_range(&format!("{field}[{index}]"), component, min, max)?;
    }
    Ok(())
}

fn check_vec3(
    field: &str,
    value: [f32; 3],
    min: f32,
    max: f32,
) -> Result<(), ContinuumRecipeError> {
    for (index, component) in value.into_iter().enumerate() {
        check_range(&format!("{field}[{index}]"), component, min, max)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Persistent scene-node binding: an `IrScene` node that carries a Continuum recipe asset
// ---------------------------------------------------------------------------------------------

/// Node class of a persistent, scene-authored Continuum effect.
///
/// Mirrors the `FloraTree3D` + `flora_recipe` idiom: one ordinary `IrNode` carries the
/// authored recipe reference in its properties, so it survives `.fscn` save/load, editor edits
/// through [`crate::EditorCommand`], and `PlayerRuntime` scene sync without any side-channel.
pub const CONTINUUM_EFFECT_NODE_CLASS: &str = "ContinuumEffect3D";
/// Node property holding the recipe source.
///
/// Use [`IrValue::ResourcePath`] for an asset reference (`res://` project-root-relative or an
/// absolute filesystem path) to a `foreplay.ir.continuum-recipe/v1` JSON document, or
/// [`IrValue::String`] for the inline recipe JSON document (the `FloraRecipe` idiom).
/// A plain `IrValue::String` whose first non-whitespace byte is not `{` is treated as a path too.
pub const CONTINUUM_EFFECT_RECIPE_PROPERTY: &str = "continuum_recipe";
/// Optional `IrValue::Bool`: load the scene-defined effect enabled. Defaults to `true`.
pub const CONTINUUM_EFFECT_ENABLED_PROPERTY: &str = "continuum_enabled";
/// Optional `IrValue::F64`: renderer-only billboard radius multiplier, finite and positive.
///
/// This is the same visual knob as `AdvancedParticleSimInput::with_render_radius_scale`; it is
/// **not** an IR recipe field and never changes the recipe digest or the particle seed.
pub const CONTINUUM_EFFECT_RENDER_RADIUS_SCALE_PROPERTY: &str = "continuum_render_radius_scale";
/// Default of [`CONTINUUM_EFFECT_ENABLED_PROPERTY`] when the property is absent.
pub const CONTINUUM_EFFECT_DEFAULT_ENABLED: bool = true;

/// Where a `ContinuumEffect3D` node's recipe comes from.
#[derive(Clone, Debug, PartialEq)]
pub enum ContinuumEffectRecipeSource {
    /// Project-root-relative (`res://...`), cwd-relative or absolute path to a recipe document.
    Path(String),
    /// Inline `foreplay.ir.continuum-recipe/v1` JSON document.
    Document(String),
}

impl ContinuumEffectRecipeSource {
    /// The authored reference exactly as stored (path text, or the inline document itself).
    #[must_use]
    pub fn authored(&self) -> &str {
        match self {
            Self::Path(path) => path,
            Self::Document(document) => document,
        }
    }
}

/// Decoded `ContinuumEffect3D` node properties: the persistent, authored effect binding.
#[derive(Clone, Debug, PartialEq)]
pub struct ContinuumEffectNode {
    pub recipe: ContinuumEffectRecipeSource,
    /// Whether the runtime loads the scene-defined producer enabled (default `true`).
    pub enabled: bool,
    /// Optional renderer-only billboard radius multiplier (default `None` = producer default 1.0).
    pub render_radius_scale: Option<f32>,
}

impl ContinuumEffectNode {
    /// Decode the binding from an `IrNode`.
    ///
    /// Returns `Ok(None)` for any other class (unless it wrongly carries the recipe property),
    /// and an `Err` for an effect node without a usable recipe, a non-bool `enabled` or a
    /// non-positive/non-finite radius scale. An inline document is parsed and validated here so
    /// a malformed inline recipe cannot reach a runtime producer.
    pub fn from_node(node: &IrNode) -> Result<Option<Self>, String> {
        let recipe_value = node.properties.get(CONTINUUM_EFFECT_RECIPE_PROPERTY);
        if !crate::is_iguazu_effect_class(&node.class_name) {
            if recipe_value.is_some() {
                return Err(format!(
                    "Continuum recipes are attached to {CONTINUUM_EFFECT_NODE_CLASS} nodes; \
                     `{}` is a {}",
                    node.name, node.class_name
                ));
            }
            return Ok(None);
        }
        let Some(value) = recipe_value else {
            return Err(format!(
                "{CONTINUUM_EFFECT_NODE_CLASS} `{}` has no `{CONTINUUM_EFFECT_RECIPE_PROPERTY}` \
                 property (a recipe resource path or inline recipe JSON)",
                node.name
            ));
        };
        let recipe = match value {
            IrValue::ResourcePath(path) => {
                let trimmed = path.trim();
                if trimmed.is_empty() {
                    return Err(format!(
                        "{CONTINUUM_EFFECT_NODE_CLASS} `{}`: empty `{CONTINUUM_EFFECT_RECIPE_PROPERTY}` \
                         resource path",
                        node.name
                    ));
                }
                ContinuumEffectRecipeSource::Path(trimmed.to_string())
            }
            IrValue::String(text) if text.trim_start().starts_with('{') => {
                // The inline document must be a valid continuum recipe before it is admitted to
                // the scene; the runtime then re-validates on load too.
                ContinuumRecipe::from_json(text).map_err(|error| {
                    format!(
                        "{CONTINUUM_EFFECT_NODE_CLASS} `{}` inline `{CONTINUUM_EFFECT_RECIPE_PROPERTY}`: \
                         {error}",
                        node.name
                    )
                })?;
                ContinuumEffectRecipeSource::Document(text.clone())
            }
            IrValue::String(path) => {
                let trimmed = path.trim();
                if trimmed.is_empty() {
                    return Err(format!(
                        "{CONTINUUM_EFFECT_NODE_CLASS} `{}`: empty `{CONTINUUM_EFFECT_RECIPE_PROPERTY}` \
                         path",
                        node.name
                    ));
                }
                ContinuumEffectRecipeSource::Path(trimmed.to_string())
            }
            other => {
                return Err(format!(
                    "{CONTINUUM_EFFECT_NODE_CLASS} `{}`: `{CONTINUUM_EFFECT_RECIPE_PROPERTY}` must be \
                     a ResourcePath or a recipe JSON String, got {other:?}",
                    node.name
                ));
            }
        };
        let enabled = match node.properties.get(CONTINUUM_EFFECT_ENABLED_PROPERTY) {
            None => CONTINUUM_EFFECT_DEFAULT_ENABLED,
            Some(IrValue::Bool(enabled)) => *enabled,
            Some(other) => {
                return Err(format!(
                    "{CONTINUUM_EFFECT_NODE_CLASS} `{}`: `{CONTINUUM_EFFECT_ENABLED_PROPERTY}` must be \
                     a Bool, got {other:?}",
                    node.name
                ));
            }
        };
        let render_radius_scale =
            match node.properties.get(CONTINUUM_EFFECT_RENDER_RADIUS_SCALE_PROPERTY) {
                None => None,
                Some(IrValue::F64(scale)) => {
                    Some(validated_radius_scale(*scale as f32, &node.name)?)
                }
                Some(IrValue::I64(scale)) => {
                    Some(validated_radius_scale(*scale as f32, &node.name)?)
                }
                Some(other) => {
                    return Err(format!(
                        "{CONTINUUM_EFFECT_NODE_CLASS} `{}`: \
                         `{CONTINUUM_EFFECT_RENDER_RADIUS_SCALE_PROPERTY}` must be a finite positive \
                         number, got {other:?}",
                        node.name
                    ));
                }
            };
        Ok(Some(Self {
            recipe,
            enabled,
            render_radius_scale,
        }))
    }

    /// Build the binding that embeds a recipe document inline (the `FloraRecipe` idiom).
    pub fn from_inline_recipe(recipe: &ContinuumRecipe) -> Result<Self, ContinuumRecipeError> {
        Ok(Self {
            recipe: ContinuumEffectRecipeSource::Document(recipe.to_json()?),
            enabled: CONTINUUM_EFFECT_DEFAULT_ENABLED,
            render_radius_scale: None,
        })
    }

    /// Build the persistent `IrNode` for this binding.
    #[must_use]
    pub fn to_ir_node(&self, id: NodeId, name: impl Into<String>) -> IrNode {
        let mut properties = BTreeMap::new();
        properties.insert(
            CONTINUUM_EFFECT_RECIPE_PROPERTY.to_string(),
            match &self.recipe {
                ContinuumEffectRecipeSource::Path(path) => IrValue::ResourcePath(path.clone()),
                ContinuumEffectRecipeSource::Document(document) => {
                    IrValue::String(document.clone())
                }
            },
        );
        properties.insert(
            CONTINUUM_EFFECT_ENABLED_PROPERTY.to_string(),
            IrValue::Bool(self.enabled),
        );
        if let Some(scale) = self.render_radius_scale {
            properties.insert(
                CONTINUUM_EFFECT_RENDER_RADIUS_SCALE_PROPERTY.to_string(),
                IrValue::F64(f64::from(scale)),
            );
        }
        IrNode {
            id,
            name: name.into(),
            class_name: CONTINUUM_EFFECT_NODE_CLASS.to_string(),
            parent: None,
            instance_scene: None,
            properties,
            groups: Vec::new(),
        }
    }

    /// The reversible editor command that inserts this node (the same `EditorCommand::InsertNode`
    /// path every editor/harness scene mutation uses). Its inverse is `RemoveNode`.
    #[must_use]
    pub fn insert_command(&self, id: NodeId, name: impl Into<String>) -> crate::EditorCommand {
        crate::EditorCommand::InsertNode {
            node: self.to_ir_node(id, name),
        }
    }
}

fn validated_radius_scale(scale: f32, node_name: &str) -> Result<f32, String> {
    if !scale.is_finite() || scale <= 0.0 {
        return Err(format!(
            "{CONTINUUM_EFFECT_NODE_CLASS} `{node_name}`: \
             `{CONTINUUM_EFFECT_RENDER_RADIUS_SCALE_PROPERTY}` must be finite and positive, got {scale}"
        ));
    }
    Ok(scale)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::IrScene;

    const PROOF_AUTHORED_EFFECT: &str =
        include_str!("../../../docs/design/continuum-persistent-runtime-v1/authored_effect.json");

    #[test]
    fn canonical_effects_roundtrip_and_validate() {
        let recipes = ContinuumRecipe::canonical_effects();
        assert_eq!(recipes.len(), 5);
        let ids: BTreeSet<&str> = recipes
            .iter()
            .map(|recipe| recipe.asset_id.as_str())
            .collect();
        assert_eq!(ids.len(), 5);
        for recipe in &recipes {
            recipe.validate().unwrap();
            assert_eq!(recipe.format_version, FORMAT_VERSION);
            assert_eq!(recipe.units, ContinuumUnits::meters_seconds());
            let json = recipe.to_json().unwrap();
            let parsed: ContinuumRecipe = serde_json::from_str(&json).unwrap();
            assert_eq!(&parsed, recipe);
            assert_eq!(ContinuumRecipe::from_json(&json).unwrap(), *recipe);
            assert_eq!(parsed.to_json().unwrap(), json);
        }
        let names: Vec<&str> = recipes
            .iter()
            .map(|recipe| recipe.asset_id.as_str())
            .collect();
        assert_eq!(
            names,
            [
                "continuum.effect.rain.v1",
                "continuum.effect.splash.v1",
                "continuum.ember_shell.resident.v1",
                "continuum.effect.waterfall.v1",
                "continuum.effect.pollen.v1",
            ]
        );
    }

    #[test]
    fn proof_local_authored_effect_imports_as_canonical_ember() {
        let imported = ContinuumRecipe::from_authored_effect_slice(PROOF_AUTHORED_EFFECT).unwrap();
        let ember = ContinuumRecipe::ember();
        assert_eq!(imported, ember);
        imported.validate().unwrap();
        assert_eq!(imported.asset_id, "continuum.ember_shell.resident.v1");
        assert_eq!(imported.seed, 1337);
        assert_eq!(imported.particle_count, 160);
        assert!(imported.emitter.emit_trail);
        assert_eq!(imported.budget.tier, ContinuumBudgetTier::SpikeNot100k);
        assert_eq!(imported.dynamics.gravity_mps2, [0.0, -0.45, 0.0]);
        assert_eq!(imported.dynamics.drag_per_second, 0.12);
        assert_eq!(imported.dynamics.curl_amplitude_mps2, 0.0);
        let json = imported.to_json().unwrap();
        assert_eq!(ContinuumRecipe::from_json(&json).unwrap(), imported);
    }

    #[test]
    fn proof_local_import_rejects_wrong_schema() {
        let wrong = PROOF_AUTHORED_EFFECT.replacen(
            "continuum.persistent-effect-recipe/v1",
            "continuum.persistent-effect-recipe/v2",
            1,
        );
        let error = ContinuumRecipe::from_authored_effect_slice(&wrong).unwrap_err();
        assert!(error.to_string().contains("schema"), "{error}");
    }

    #[test]
    fn unknown_fields_and_enum_values_are_rejected() {
        let mut value = serde_json::to_value(ContinuumRecipe::rain()).unwrap();
        value
            .as_object_mut()
            .unwrap()
            .insert("unexpected".into(), serde_json::json!(true));
        let error = ContinuumRecipe::from_json(&value.to_string()).unwrap_err();
        assert!(error.to_string().contains("unknown field"), "{error}");

        let mut shape = serde_json::to_value(ContinuumRecipe::rain()).unwrap();
        shape["emitter"]["shape"] = serde_json::json!("box_volume");
        let error = ContinuumRecipe::from_json(&shape.to_string()).unwrap_err();
        assert!(error.to_string().contains("unknown variant"), "{error}");

        let mut tier = serde_json::to_value(ContinuumRecipe::rain()).unwrap();
        tier["budget"]["tier"] = serde_json::json!("unbounded");
        let error = ContinuumRecipe::from_json(&tier.to_string()).unwrap_err();
        assert!(error.to_string().contains("unknown variant"), "{error}");

        let mut capability = serde_json::to_value(ContinuumRecipe::rain()).unwrap();
        capability["capabilities"] = serde_json::json!(["gpu_magic_v9"]);
        let error = ContinuumRecipe::from_json(&capability.to_string()).unwrap_err();
        assert!(error.to_string().contains("unknown variant"), "{error}");

        let mut unit = serde_json::to_value(ContinuumRecipe::rain()).unwrap();
        unit["units"]["length"] = serde_json::json!("cm");
        let error = ContinuumRecipe::from_json(&unit.to_string()).unwrap_err();
        assert!(error.to_string().contains("unknown variant"), "{error}");
    }

    #[test]
    fn non_finite_and_out_of_range_values_are_rejected() {
        let mut recipe = ContinuumRecipe::ember();
        recipe.dt_seconds = f32::NAN;
        assert!(
            recipe
                .validate()
                .unwrap_err()
                .to_string()
                .contains("dt_seconds")
        );

        let mut recipe = ContinuumRecipe::ember();
        recipe.particle_count = 0;
        assert!(
            recipe
                .validate()
                .unwrap_err()
                .to_string()
                .contains("particle_count")
        );

        let mut recipe = ContinuumRecipe::ember();
        recipe.trail_capacity = 1;
        assert!(
            recipe
                .validate()
                .unwrap_err()
                .to_string()
                .contains("trail_capacity")
        );

        let mut recipe = ContinuumRecipe::ember();
        recipe.ribbon.sections = recipe.trail_capacity;
        assert!(
            recipe
                .validate()
                .unwrap_err()
                .to_string()
                .contains("ribbon.sections")
        );

        let mut recipe = ContinuumRecipe::ember();
        recipe.ribbon.size_m = 0.0;
        assert!(
            recipe
                .validate()
                .unwrap_err()
                .to_string()
                .contains("ribbon.size_m")
        );

        let mut recipe = ContinuumRecipe::ember();
        recipe.emitter.shell_radius_m = 0.0;
        assert!(
            recipe
                .validate()
                .unwrap_err()
                .to_string()
                .contains("emitter.shell_radius_m")
        );

        let mut recipe = ContinuumRecipe::ember();
        recipe.emitter.radius_m = [0.0, 0.2];
        assert!(
            recipe
                .validate()
                .unwrap_err()
                .to_string()
                .contains("emitter.radius_m[0]")
        );

        let mut recipe = ContinuumRecipe::ember();
        recipe.emitter.lifetime_s = [2.0, 1.0];
        assert!(
            recipe
                .validate()
                .unwrap_err()
                .to_string()
                .contains("ordered")
        );

        let mut recipe = ContinuumRecipe::ember();
        recipe.emitter.color_jitter = 1.01;
        assert!(
            recipe
                .validate()
                .unwrap_err()
                .to_string()
                .contains("emitter.color_jitter")
        );

        let mut recipe = ContinuumRecipe::ember();
        recipe.dynamics.gravity_mps2[1] = f32::INFINITY;
        assert!(
            recipe
                .validate()
                .unwrap_err()
                .to_string()
                .contains("dynamics.gravity_mps2[1]")
        );

        let mut recipe = ContinuumRecipe::ember();
        recipe.dynamics.vertices_per_particle = 0;
        assert!(
            recipe
                .validate()
                .unwrap_err()
                .to_string()
                .contains("dynamics.vertices_per_particle")
        );
    }

    #[test]
    fn budget_and_capability_consistency_is_enforced() {
        let mut recipe = ContinuumRecipe::ember();
        recipe.budget.particle_cap = recipe.particle_count - 1;
        assert!(
            recipe
                .validate()
                .unwrap_err()
                .to_string()
                .contains("budget.particle_cap")
        );

        let mut recipe = ContinuumRecipe::ember();
        recipe.budget.trail_capacity = 4;
        assert!(
            recipe
                .validate()
                .unwrap_err()
                .to_string()
                .contains("budget.trail_capacity")
        );

        let mut recipe = ContinuumRecipe::ember();
        recipe.budget.particle_cap = 100_000;
        assert!(
            recipe
                .validate()
                .unwrap_err()
                .to_string()
                .contains("budget.tier")
        );

        let mut recipe = ContinuumRecipe::ember();
        recipe.budget.tier = ContinuumBudgetTier::Target100k60hz;
        assert!(
            recipe
                .validate()
                .unwrap_err()
                .to_string()
                .contains("budget.tier")
        );

        let mut recipe = ContinuumRecipe::ember();
        recipe.budget.max_state_bytes = Some(0);
        assert!(
            recipe
                .validate()
                .unwrap_err()
                .to_string()
                .contains("budget.max_state_bytes")
        );

        let mut recipe = ContinuumRecipe::ember();
        recipe.budget.target_frame_time_ms = Some(f32::NAN);
        assert!(
            recipe
                .validate()
                .unwrap_err()
                .to_string()
                .contains("budget.target_frame_time_ms")
        );

        let mut recipe = ContinuumRecipe::ember();
        recipe
            .capabilities
            .remove(&ContinuumCapability::TrailRibbonMeshesV1);
        assert!(
            recipe
                .validate()
                .unwrap_err()
                .to_string()
                .contains("trail_ribbon_meshes_v1")
        );

        let mut recipe = ContinuumRecipe::ember();
        recipe
            .capabilities
            .remove(&ContinuumCapability::CpuReferenceSimulation);
        assert!(
            recipe
                .validate()
                .unwrap_err()
                .to_string()
                .contains("cpu_reference_simulation")
        );

        let mut recipe = ContinuumRecipe::ember();
        recipe.format_version = FORMAT_VERSION + 1;
        assert!(
            recipe
                .validate()
                .unwrap_err()
                .to_string()
                .contains("format_version")
        );

        let mut recipe = ContinuumRecipe::ember();
        recipe.asset_id = "Continuum.Upper".into();
        assert!(
            recipe
                .validate()
                .unwrap_err()
                .to_string()
                .contains("asset_id")
        );
    }

    #[test]
    fn emitter_config_shape_conversion_is_validated_and_lossless() {
        let values = ContinuumEmitterConfigValues::default();
        let forces = ContinuumForces::try_from(values).unwrap();
        assert_eq!(forces, ContinuumForces::default());
        assert_eq!(ContinuumEmitterConfigValues::from(forces), values);

        let mut bad = values;
        bad.gravity[1] = f32::NAN;
        let error = ContinuumForces::try_from(bad).unwrap_err();
        assert!(
            error.to_string().contains("dynamics.gravity_mps2[1]"),
            "{error}"
        );

        let mut bad = values;
        bad.vertices_per_particle = 0;
        assert!(ContinuumForces::try_from(bad).is_err());

        let capabilities = canonical_capabilities(false);
        assert!(!capabilities.contains(&ContinuumCapability::TrailRibbonMeshesV1));
        assert!(capabilities.contains(&ContinuumCapability::ResidentParticlesV1));
    }

    #[test]
    fn continuum_effect_node_is_a_persistent_editor_command_scene_property() {
        use crate::EditorCommand;

        let id = NodeId::new(7, 1).unwrap();
        let binding = ContinuumEffectNode {
            recipe: ContinuumEffectRecipeSource::Path(
                "res://docs/design/continuum-100k-runtime-v1/\
                 continuum.ember_shell.runtime_100k.v1.json"
                    .into(),
            ),
            enabled: false,
            render_radius_scale: Some(0.16),
        };
        let mut scene = IrScene::new("ContinuumSceneNode");
        let insert = binding.insert_command(id, "EmberShell");
        assert!(matches!(insert, EditorCommand::InsertNode { .. }));
        insert.apply(&mut scene).unwrap();

        let node = &scene.nodes[&id];
        assert_eq!(node.class_name, CONTINUUM_EFFECT_NODE_CLASS);
        assert_eq!(
            node.properties.get(CONTINUUM_EFFECT_RECIPE_PROPERTY),
            Some(&IrValue::ResourcePath(
                "res://docs/design/continuum-100k-runtime-v1/\
                 continuum.ember_shell.runtime_100k.v1.json"
                    .into()
            ))
        );
        assert_eq!(
            node.properties.get(CONTINUUM_EFFECT_ENABLED_PROPERTY),
            Some(&IrValue::Bool(false))
        );
        assert_eq!(
            node.properties.get(CONTINUUM_EFFECT_RENDER_RADIUS_SCALE_PROPERTY),
            Some(&IrValue::F64(f64::from(0.16_f32)))
        );

        // The whole binding survives `.fscn` text round-trip; nothing is side-channel state.
        let text = scene.to_fscn_string();
        assert!(text.contains("type=\"ContinuumEffect3D\""));
        assert!(text.contains("continuum_recipe = ResourcePath(\"res://docs/design/"));
        let loaded = IrScene::from_fscn_str(&text).unwrap();
        assert_eq!(
            ContinuumEffectNode::from_node(&loaded.nodes[&id]).unwrap(),
            Some(binding.clone())
        );

        // Reversible through the shared command bus.
        insert.inverse().apply(&mut scene).unwrap();
        assert!(!scene.nodes.contains_key(&id));
    }

    #[test]
    fn continuum_effect_node_accepts_inline_recipe_and_rejects_bad_properties() {
        let id = NodeId::new(1, 1).unwrap();
        let recipe = ContinuumRecipe::ember();
        let inline = ContinuumEffectNode::from_inline_recipe(&recipe).unwrap();
        let node = inline.to_ir_node(id, "InlineEmber");
        let parsed = ContinuumEffectNode::from_node(&node).unwrap().unwrap();
        assert_eq!(parsed.recipe, ContinuumEffectRecipeSource::Document(recipe.to_json().unwrap()));
        assert!(parsed.enabled, "a scene effect node is enabled by default");
        assert_eq!(parsed.render_radius_scale, None);
        let scene = IrScene {
            name: "Inline".into(),
            nodes: BTreeMap::from([(id, node.clone())]),
            ..IrScene::default()
        };
        let loaded = IrScene::from_fscn_str(&scene.to_fscn_string()).unwrap();
        assert_eq!(
            ContinuumEffectNode::from_node(&loaded.nodes[&id]).unwrap(),
            Some(parsed)
        );

        // A missing recipe or a misplaced recipe property is an error, not a silent skip.
        let mut missing = node.clone();
        missing.properties.remove(CONTINUUM_EFFECT_RECIPE_PROPERTY);
        assert!(ContinuumEffectNode::from_node(&missing).unwrap_err().contains("continuum_recipe"));

        let mut misplaced = node.clone();
        misplaced.class_name = "Node3D".into();
        assert!(
            ContinuumEffectNode::from_node(&misplaced)
                .unwrap_err()
                .contains("ContinuumEffect3D")
        );
        let mut plain = node.clone();
        plain.class_name = "Node3D".into();
        plain.properties.remove(CONTINUUM_EFFECT_RECIPE_PROPERTY);
        assert_eq!(ContinuumEffectNode::from_node(&plain).unwrap(), None);

        let mut bad_enabled = node.clone();
        bad_enabled
            .properties
            .insert(CONTINUUM_EFFECT_ENABLED_PROPERTY.into(), IrValue::F64(1.0));
        assert!(ContinuumEffectNode::from_node(&bad_enabled).is_err());

        for bad_scale in [0.0_f64, -0.16, f64::NAN] {
            let mut bad_radius = node.clone();
            bad_radius.properties.insert(
                CONTINUUM_EFFECT_RENDER_RADIUS_SCALE_PROPERTY.into(),
                IrValue::F64(bad_scale),
            );
            assert!(
                ContinuumEffectNode::from_node(&bad_radius).is_err(),
                "scale {bad_scale} must be rejected"
            );
        }

        let mut bad_doc = node;
        bad_doc.properties.insert(
            CONTINUUM_EFFECT_RECIPE_PROPERTY.into(),
            IrValue::String("{\"format_version\": 999}".into()),
        );
        assert!(ContinuumEffectNode::from_node(&bad_doc).is_err());
    }
}
