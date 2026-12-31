// SPDX-License-Identifier: MPL-2.0
//! Unified Arbor, Flora, Electric Dreams Nested PCG & Niagara-2 Showcase Bridge (`MPL-2.0`, zero `unsafe`).
//!
//! Connects:
//! - Clean-room Electric Dreams nested PCG override execution (`ElectricDreamsNestedPcgRunner`
//!   over `PCGDemo_Forest`, `PCGDemo_Ditch`, `SG_CopyPointsWithHierarchy` semantics)
//! - `MF_SimpleWind` -> unified `TreeWindVertexAttrib` + `LbmWindCascadeGpu` mapping
//! - `NS_Leaves_Falling_Frustum_01` -> `continuum_vfx` / `gpu_particles_advanced` falling-leaf emitter
//! - [`ArborShowcaseBridge`] unifying:
//!   - [`foreplay_core::arbor`] (`ArborGenerator`, `StandCrownEnvelope`, `KoopmanFloraModes64`)
//!   - [`foreplay_terrain::genesis_ecology`] (`simulate_genesis_epoch`)
//!   - [`foreplay_render::arbor_nanite_gpu`] (`WorkGraph-WGSL`, `Software-OMM`, `TR-CTSA`, `LightFieldKan2KiB`)
//!   - [`foreplay_audio::klank_canopy`] (`CanopyCwbvh8`, `trace_canopy_rays`, `KlankCanopySynth`)
//!   - [`foreplay_ai::pollinator_ecology`] (`FloraSmartObjectRegistry`, `ArborZoneGraphBuilder`, `PollinatorEcologySystem`)
//!
//! Supports both `electric_dreams_forest_ravine.fscn` (`hydration/ravine.rs`) and
//! `fernbank_island` (strictly preserving Track F disjoint IDs `>= 900_001` and brand isolation).

use std::collections::BTreeMap;

use bevy_math::{Quat, Vec2, Vec3};
use foreplay_ai::blackboard::EntityId;
use foreplay_ai::pollinator_ecology::{
    ArborZoneGraphBuilder, EcologySeason, FloraSmartObjectKind, FloraSmartObjectRegistry,
    PollinatorAgent, PollinatorEcologyConfig, PollinatorEcologySystem, PollinatorSpecies,
    ScentWindSample,
};
use foreplay_ai::statetree_smartobjects::ZoneGraphTopology;
use foreplay_audio::klank_canopy::{
    AcousticCanopyProxy, CanopyAcousticFieldReport, CanopyCwbvh8, CanopyWindDrive,
    KLANK_SAMPLE_RATE_HZ, KlankCanopySynth, trace_canopy_rays, trace_canopy_rays_causal,
};
use foreplay_core::arbor::{
    ArborGenerator, ArborMeshOutput, FloraGenome, KoopmanFloraModes64, PlanetEnvelope,
    StandCompetitionConfig, StandCrownEnvelope, StandTreeInput, solve_stand_crown_shyness,
};
use foreplay_core::causal_field::WorldField;
use foreplay_core::pcg_biome_assemblies::ExpandedAssemblyBatch;
use foreplay_core::pcg_botanical_tree::{BranchOrder, TreeSpeciesPreset, TreeWindVertexAttrib};
use foreplay_core::pcg_graph::{BiomeScatterOutput, PcgPoint};
use foreplay_ir::{IrNode, IrScene, IrValue};
use foreplay_render::arbor_nanite_gpu::{
    ARBOR_MAX_SPECIES, ArborWorkGraphCpuResult, ArborWorkGraphUniforms, LIGHT_FIELD_KAN_BYTES,
    LightFieldKanTableGpu, SeedToStandInstance, SoftwareOmm64, SpeciesParamPool,
    StandCrownEnvelopeGpu, TrCtsaManager, bake_software_omm_64, expand_arbor_workgraph_cpu,
};
use foreplay_render::continuum_vfx::{
    ContinuumEmitterConfig, ContinuumStepOutput, GpuContinuumParticle, LbmWindCascadeGpu,
    step_continuum_particles_cpu,
};
use foreplay_render::gpu_particles_advanced::{
    AdvancedGpuParticle, GPUParticlesAttractorVectorField3D,
};
use foreplay_terrain::field::HeightField;
use foreplay_terrain::genesis_ecology::{
    GenesisEpochConfig, GenesisEpochOutput, simulate_genesis_epoch,
};
use foreplay_terrain::hydrology::SRiverConfig;

use crate::fernbank_brand::audit_fernbank_surface_strings;
use crate::hydration::FIXED_DT_120HZ;

mod canopy_attenuation;

pub use canopy_attenuation::{
    AuthoredCanopyTree, CanopyAttenuation, CanopyCoverageProxy, CanopyProjectedCoverage,
    CanopySolarDrying, CanopySolarExposureReceipt, CanopySolarFrame, CanopySolarReceiver,
    GaussianCanopyField, fine_projected_leaf_area_m2,
};

/// Track F (Fernbank Island) strictly disjoint base ID (`>= 900_001`).
pub const FERNBANK_ARBOR_ID_BASE: u64 = 900_001;

/// Track selection for [`ArborShowcaseBridge`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ArborShowcaseTrack {
    /// Clean-room Electric Dreams Forest Ravine (`electric_dreams_forest_ravine.fscn`).
    ElectricDreamsRavine,
    /// Fernbank Island Track F showcase (disjoint IDs `>= 900_001` + brand isolation).
    FernbankIsland,
}

// ============================================================================
// 1. Clean-Room Electric Dreams PCG Nested Override Execution
// ============================================================================

/// Nested override parameters extracted from `IrScene` (`[feel_spec]` + `PCGDemo_Forest` /
/// `PCGDemo_Ditch` / `SG_CopyPointsWithHierarchy` semantics).
#[derive(Clone, Debug, PartialEq)]
pub struct NestedPcgOverrideSet {
    pub forest_hero_trees_density: f32,
    pub forest_clutter_density: f32,
    pub ditch_clutter_density: f32,
    pub ditch_cull_z_height_m: f32,
    pub ground_puddle_coverage: f32,
    pub fog_cards_density: f32,
    pub max_hierarchy_depth: usize,
    pub seed: u64,
}

impl Default for NestedPcgOverrideSet {
    fn default() -> Self {
        Self {
            forest_hero_trees_density: 0.85,
            forest_clutter_density: 1.0,
            ditch_clutter_density: 1.0,
            ditch_cull_z_height_m: 1.5,
            ground_puddle_coverage: 0.35,
            fog_cards_density: 0.65,
            max_hierarchy_depth: 4,
            seed: 42059,
        }
    }
}

/// Hierarchy-preserving point record emitted by `SG_CopyPointsWithHierarchy` / `ApplyHierarchy`.
#[derive(Clone, Debug, PartialEq)]
pub struct HierarchyPointNode {
    pub actor_index: u32,
    pub parent_index: Option<u32>,
    pub hierarchy_depth: u8,
    pub relative_transform: [f32; 3],
    pub world_position: Vec3,
    pub scale: Vec3,
    pub seed: u64,
    pub source_graph: &'static str,
    pub biome_tag: String,
    pub bounds_radius: f32,
}

/// Output of [`ElectricDreamsNestedPcgRunner::execute`].
#[derive(Clone, Debug, PartialEq)]
pub struct NestedPcgExecutionResult {
    pub overrides: NestedPcgOverrideSet,
    pub forest_points: Vec<HierarchyPointNode>,
    pub ditch_points: Vec<HierarchyPointNode>,
    pub assembly_hierarchy_points: Vec<HierarchyPointNode>,
    pub total_points: usize,
    pub max_depth_observed: u8,
    pub deterministic_digest: u64,
}

/// Clean-room Electric Dreams PCG nested override runner matching `PCGDemo_Forest`,
/// `PCGDemo_Ditch`, and `SG_CopyPointsWithHierarchy` semantics.
#[derive(Clone, Debug, Default)]
pub struct ElectricDreamsNestedPcgRunner {
    pub overrides: NestedPcgOverrideSet,
}

impl ElectricDreamsNestedPcgRunner {
    /// Extracts nested `[feel_spec]` and graph overrides from an [`IrScene`].
    #[must_use]
    pub fn from_ir_scene(scene: &IrScene) -> Self {
        let knob = |k: &str, default: f32| -> f32 {
            scene
                .feel_overrides
                .get(k)
                .map(|v| *v as f32)
                .filter(|v| v.is_finite())
                .unwrap_or(default)
        };
        let find_group = |group: &str| -> Option<&IrNode> {
            scene
                .nodes
                .values()
                .find(|n| n.groups.iter().any(|g| g == group))
        };
        let seed = find_group("electric_dreams")
            .and_then(|n| match n.properties.get("deterministic_seed") {
                Some(IrValue::I64(v)) => Some(*v as u64),
                _ => None,
            })
            .unwrap_or(42059);
        let max_depth = find_group("assembly")
            .and_then(|n| match n.properties.get("max_hierarchy_depth") {
                Some(IrValue::I64(v)) => Some((*v).clamp(1, 8) as usize),
                Some(IrValue::F64(v)) => Some((*v).clamp(1.0, 8.0) as usize),
                _ => None,
            })
            .unwrap_or(4);

        Self {
            overrides: NestedPcgOverrideSet {
                forest_hero_trees_density: knob("ed.pcg.forest.hero_trees_density", 0.85),
                forest_clutter_density: knob("ed.pcg.forest.clutter_density", 1.0),
                ditch_clutter_density: knob("ed.pcg.ditch.clutter_density", 1.0),
                ditch_cull_z_height_m: knob("ed.pcg.ditch.cull_z_height_m", 1.5),
                ground_puddle_coverage: knob("ed.pcg.ground.puddle_coverage", 0.35),
                fog_cards_density: knob("ed.pcg.fog_cards.density", 0.65),
                max_hierarchy_depth: max_depth,
                seed,
            },
        }
    }

    /// Executes nested override resolution over `PCGDemo_Forest`, `PCGDemo_Ditch`, and
    /// `SG_CopyPointsWithHierarchy` assembly expansion outputs.
    #[must_use]
    pub fn execute(
        &self,
        biome: &BiomeScatterOutput,
        cliffs: &ExpandedAssemblyBatch,
    ) -> NestedPcgExecutionResult {
        let mut next_actor = 1_u32;
        let mut forest_points = Vec::new();
        let mut ditch_points = Vec::new();
        let mut assembly_hierarchy_points = Vec::new();
        let mut max_depth_observed = 0_u8;

        for layer_id in &biome.layer_order {
            let pts = biome.layer_points(layer_id);
            let is_ditch = layer_id == "bank_reeds";
            let source_graph = if is_ditch {
                "PCGDemo_Ditch"
            } else {
                "PCGDemo_Forest"
            };
            let density_gate = if is_ditch {
                self.overrides.ditch_clutter_density
            } else if layer_id == "canopy_trees" {
                self.overrides.forest_hero_trees_density
            } else {
                self.overrides.forest_clutter_density
            }
            .clamp(0.0, 2.0);

            for pt in pts {
                let u = ((pt.seed >> 40) as f32) / 16_777_216.0;
                if density_gate < 1.0 && u > density_gate {
                    continue;
                }
                let node = HierarchyPointNode {
                    actor_index: next_actor,
                    parent_index: None,
                    hierarchy_depth: 0,
                    relative_transform: pt.position.to_array(),
                    world_position: pt.position,
                    scale: pt.scale,
                    seed: pt.seed ^ self.overrides.seed,
                    source_graph,
                    biome_tag: pt.biome_tag.clone(),
                    bounds_radius: pt.bounds_radius,
                };
                next_actor = next_actor.saturating_add(1);
                if is_ditch {
                    ditch_points.push(node);
                } else {
                    forest_points.push(node);
                }
            }
        }

        // Apply SG_CopyPointsWithHierarchy / PostCopyPoints-OffsetIndices semantics on assemblies.
        for bucket in cliffs.buckets.values() {
            for (local_idx, inst) in bucket.instances.iter().enumerate() {
                let depth = ((local_idx % self.overrides.max_hierarchy_depth.max(1)) as u8)
                    .min(self.overrides.max_hierarchy_depth as u8);
                max_depth_observed = max_depth_observed.max(depth);
                let actor_index = next_actor;
                next_actor = next_actor.saturating_add(1);
                let parent_index = if depth > 0 {
                    assembly_hierarchy_points
                        .last()
                        .map(|p: &HierarchyPointNode| p.actor_index)
                } else {
                    None
                };
                assembly_hierarchy_points.push(HierarchyPointNode {
                    actor_index,
                    parent_index,
                    hierarchy_depth: depth,
                    relative_transform: inst.local_transform.translation.to_array(),
                    world_position: inst.world_transform.translation,
                    scale: inst.world_transform.scale,
                    seed: inst.part_seed ^ self.overrides.seed ^ u64::from(actor_index),
                    source_graph: "SG_CopyPointsWithHierarchy",
                    biome_tag: format!("AssemblyGroup.{}", bucket.meshlet_group_id),
                    bounds_radius: inst.world_transform.scale.max_element().max(0.5),
                });
            }
        }

        let total_points =
            forest_points.len() + ditch_points.len() + assembly_hierarchy_points.len();
        let mut digest = 0xcbf2_9ce4_8422_2325_u64;
        for pt in forest_points
            .iter()
            .chain(&ditch_points)
            .chain(&assembly_hierarchy_points)
        {
            mix_u64(&mut digest, u64::from(pt.actor_index));
            mix_u64(&mut digest, pt.seed);
            mix_f32(&mut digest, pt.world_position.x);
            mix_f32(&mut digest, pt.world_position.y);
            mix_f32(&mut digest, pt.world_position.z);
        }

        NestedPcgExecutionResult {
            overrides: self.overrides.clone(),
            forest_points,
            ditch_points,
            assembly_hierarchy_points,
            total_points,
            max_depth_observed,
            deterministic_digest: digest,
        }
    }
}

// ============================================================================
// 2. MF_SimpleWind -> Unified TreeWindVertexAttrib + LbmWindCascadeGpu
// ============================================================================

/// Clean-room bridge mapping `MF_SimpleWind` material parameters (`Wind Speed`,
/// `Wind Speed Scale`, `Wind Turbulence Frequency`, `Wind Turbulence Scale`) onto
/// [`TreeWindVertexAttrib`] and a 3-tier [`LbmWindCascadeGpu`] porosity wind field.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SimpleWindSettings {
    pub wind_speed_mps: f32,
    pub wind_speed_scale: f32,
    pub turbulence_frequency: f32,
    pub turbulence_scale: f32,
    pub ambient_wind_dir: Vec3,
    pub leaf_flutter_weight: f32,
}

impl Default for SimpleWindSettings {
    fn default() -> Self {
        Self {
            wind_speed_mps: 4.5,
            wind_speed_scale: 1.0,
            turbulence_frequency: 1.25,
            turbulence_scale: 0.45,
            ambient_wind_dir: Vec3::new(0.85, 0.05, 0.52).normalize(),
            leaf_flutter_weight: 0.65,
        }
    }
}

impl SimpleWindSettings {
    /// Extracts wind settings from an Electric Dreams IR scene if present.
    #[must_use]
    pub fn from_ir_scene(scene: &IrScene) -> Self {
        let mut settings = Self::default();
        if let Some(foliage) = scene
            .nodes
            .values()
            .find(|n| n.groups.iter().any(|g| g == "foliage"))
            && matches!(
                foliage.properties.get("simple_wind_enabled"),
                Some(IrValue::Bool(false))
            )
        {
            settings.wind_speed_mps = 0.0;
            settings.leaf_flutter_weight = 0.0;
        }
        settings
    }

    /// Maps `MF_SimpleWind` vertex weighting onto Foreplay's unified [`TreeWindVertexAttrib`].
    #[must_use]
    pub fn to_tree_wind_vertex_attrib(
        &self,
        vertex_pos: Vec3,
        trunk_base: Vec3,
        branch_pivot: Vec3,
        hierarchy_order: BranchOrder,
        canopy_height_m: f32,
    ) -> TreeWindVertexAttrib {
        let h_norm = ((vertex_pos.y - trunk_base.y) / canopy_height_m.max(0.5)).clamp(0.0, 1.0);
        let order_u8 = hierarchy_order.as_u8();
        let stiffness = match hierarchy_order {
            BranchOrder::Trunk => (0.95 - 0.15 * h_norm).clamp(0.6, 1.0),
            BranchOrder::Bough => (0.72 - 0.20 * h_norm).clamp(0.3, 0.85),
            BranchOrder::Limb => (0.48 - 0.18 * h_norm).clamp(0.15, 0.6),
            BranchOrder::Twig => (0.22 - 0.10 * h_norm).clamp(0.05, 0.35),
        };
        let phase = (vertex_pos.x * 0.37 + vertex_pos.z * 0.29) * self.turbulence_frequency;
        let leaf_weight = if hierarchy_order == BranchOrder::Twig {
            (self.leaf_flutter_weight * (0.4 + 0.6 * h_norm)).clamp(0.0, 1.0)
        } else {
            (self.leaf_flutter_weight * 0.25 * h_norm).clamp(0.0, 1.0)
        };
        TreeWindVertexAttrib {
            branch_pivot_pos: branch_pivot.to_array(),
            hierarchy_order: order_u8,
            stiffness,
            phase_offset: phase,
            leaf_flutter: leaf_weight,
        }
    }

    /// Builds a 3-tier [`LbmWindCascadeGpu`] populated with canopy PAD spheres and floral scent.
    #[must_use]
    pub fn build_lbm_cascade(&self, canopies: &[(Vec3, f32, f32)]) -> LbmWindCascadeGpu {
        let wind = self.ambient_wind_dir * (self.wind_speed_mps * self.wind_speed_scale);
        let mut lbm = LbmWindCascadeGpu::new(2.0, wind.to_array());
        for &(center, radius, pad) in canopies.iter().take(24) {
            lbm.inject_pad_sphere(0, center.to_array(), radius.max(1.0), pad.clamp(0.2, 4.0));
            lbm.inject_floral_scent(0, center.to_array(), (radius * 1.25).max(1.5), 0.35);
        }
        lbm
    }
}

// ============================================================================
// 3. NS_Leaves_Falling_Frustum_01 -> continuum_vfx / gpu_particles_advanced
// ============================================================================

/// Falling-leaf particle emitter mapping `NS_Leaves_Falling_Frustum_01` semantics onto
/// [`continuum_vfx::GpuContinuumParticle`] + [`gpu_particles_advanced`] curl vector fields.
#[derive(Clone, Debug)]
pub struct FallingLeavesVfxEmitter {
    pub continuum_config: ContinuumEmitterConfig,
    pub particles: Vec<GpuContinuumParticle>,
    pub advanced_particles: Vec<AdvancedGpuParticle>,
    pub vector_field: GPUParticlesAttractorVectorField3D,
    pub last_alive_count: u32,
    pub elapsed_s: f32,
}

impl FallingLeavesVfxEmitter {
    /// Spawns falling leaves beneath `canopy_centers` using deterministic seeding.
    #[must_use]
    pub fn from_canopies(
        canopy_centers: &[Vec3],
        wind_settings: &SimpleWindSettings,
        seed: u64,
        leaf_tint_rgb: [f32; 3],
    ) -> Self {
        let vector_field = GPUParticlesAttractorVectorField3D::curl_flow(
            Vec3::new(32.0, 16.0, 32.0),
            [8, 4, 8],
            wind_settings.turbulence_frequency.max(0.25),
            wind_settings.turbulence_scale.max(0.1) * 4.0,
        );
        let continuum_config = ContinuumEmitterConfig {
            gravity: [0.0, -1.65, 0.0], // Gentle leaf terminal descent
            drag: 1.45,
            curl_amplitude: 1.2 + wind_settings.turbulence_scale * 2.5,
            curl_frequency: wind_settings.turbulence_frequency.max(0.2),
            floor_y: 0.0,
            bounce_restitution: 0.12,
            bounce_friction: 0.78,
            ..ContinuumEmitterConfig::default()
        };

        let mut particles = Vec::new();
        let mut advanced_particles = Vec::new();
        let base_wind = wind_settings.ambient_wind_dir * (wind_settings.wind_speed_mps * 0.45);
        let mut rng = seed ^ 0x4C45_4146_0001;

        for (c_idx, &center) in canopy_centers.iter().take(16).enumerate() {
            for k in 0..4u32 {
                rng = splitmix64(rng.wrapping_add((c_idx as u64) * 31 + u64::from(k)));
                let jx = ((rng & 0xFFFF) as f32 / 65535.0 - 0.5) * 4.5;
                let jy = (((rng >> 16) & 0xFFFF) as f32 / 65535.0) * 3.0;
                let jz = (((rng >> 32) & 0xFFFF) as f32 / 65535.0 - 0.5) * 4.5;
                let pos = center + Vec3::new(jx, jy, jz);
                let vel = base_wind + Vec3::new(0.15 * jx, -0.45, 0.15 * jz);
                let life = 8.0 + ((rng >> 48) & 0xFF) as f32 * 0.02;
                particles.push(GpuContinuumParticle::new(
                    pos.to_array(),
                    vel.to_array(),
                    life,
                    leaf_tint_rgb,
                    0.09,
                ));
                advanced_particles.push(AdvancedGpuParticle::new(
                    pos,
                    vel,
                    life,
                    leaf_tint_rgb,
                    0.09,
                    (rng as u32) | 1,
                    true,
                ));
            }
        }

        let last_alive_count = particles.len() as u32;
        Self {
            continuum_config,
            particles,
            advanced_particles,
            vector_field,
            last_alive_count,
            elapsed_s: 0.0,
        }
    }

    /// Steps the continuum falling-leaf particles deterministically by `dt`.
    pub fn step(&mut self, dt: f32) -> ContinuumStepOutput {
        self.elapsed_s += dt;
        let out = step_continuum_particles_cpu(
            &self.particles,
            &self.continuum_config,
            dt,
            self.elapsed_s,
        );
        self.particles = out.particles.clone();
        self.last_alive_count = out.alive_count;
        for (adv, cont) in self.advanced_particles.iter_mut().zip(&self.particles) {
            adv.pos_age = cont.pos_age;
            adv.vel_life = cont.vel_life;
        }
        out
    }
}

// ============================================================================
// 4. Unified ArborShowcaseBridge (Electric Dreams Ravine + Fernbank Island)
// ============================================================================

/// Summary telemetry emitted by [`ArborShowcaseBridge`].
#[derive(Clone, Debug, PartialEq)]
pub struct ArborShowcaseTelemetry {
    pub track: ArborShowcaseTrack,
    pub brand_label: String,
    pub stand_tree_count: usize,
    pub crown_envelopes_solved: usize,
    pub workgraph_surviving_stands: u32,
    pub workgraph_emitted_segments: usize,
    pub workgraph_emitted_leaves: usize,
    pub software_omm_alpha_kept_bits: u32,
    pub tr_ctsa_vram_bytes: usize,
    pub lightfield_kan_bytes: usize,
    pub genesis_live_trees: usize,
    pub genesis_felled_dams: usize,
    pub genesis_riparian_anchors: usize,
    pub nested_pcg_total_points: usize,
    pub falling_leaves_alive: u32,
    pub klank_canopy_rays: usize,
    pub klank_open_sky_ratio: f32,
    pub pollinator_agents: usize,
    pub zone_graph_lanes: usize,
    pub placement_digest: u64,
}

/// Complete unified showcase bridge connecting `arbor`, `genesis_ecology`, `arbor_nanite_gpu`,
/// `klank_canopy`, `pollinator_ecology`, `MF_SimpleWind`, `LbmWindCascadeGpu`, and
/// `NS_Leaves_Falling_Frustum_01` for Electric Dreams Ravine and Fernbank Island.
#[derive(Clone, Debug)]
pub struct ArborShowcaseBridge {
    pub track: ArborShowcaseTrack,
    pub brand_label: String,
    pub id_base: u64,
    pub planet_envelope: PlanetEnvelope,
    pub wind_settings: SimpleWindSettings,
    pub nested_pcg: Option<NestedPcgExecutionResult>,
    pub hero_tree_outputs: Vec<ArborMeshOutput>,
    pub sample_wind_attribs: Vec<TreeWindVertexAttrib>,
    pub crown_envelopes: Vec<StandCrownEnvelope>,
    pub koopman_modes: Vec<KoopmanFloraModes64>,
    pub genesis_epoch: Option<GenesisEpochOutput>,
    pub workgraph_result: ArborWorkGraphCpuResult,
    pub software_omm: SoftwareOmm64,
    pub tr_ctsa: TrCtsaManager,
    pub lightfield_kan: LightFieldKanTableGpu,
    pub lbm_wind: LbmWindCascadeGpu,
    pub falling_leaves: FallingLeavesVfxEmitter,
    pub canopy_bvh: CanopyCwbvh8,
    pub canopy_acoustics: CanopyAcousticFieldReport,
    pub klank_synth: KlankCanopySynth,
    pub last_audio_rms: f32,
    pub flora_registry: FloraSmartObjectRegistry,
    pub zone_graph: ZoneGraphTopology,
    pub pollinators: PollinatorEcologySystem,
    pub placement_digest: u64,
}

impl ArborShowcaseBridge {
    /// Hydrates [`ArborShowcaseBridge`] from Electric Dreams Ravine (`electric_dreams_forest_ravine.fscn`)
    /// PCG outputs (`BiomeScatterOutput` + `ExpandedAssemblyBatch`).
    #[must_use]
    pub fn from_ravine(
        scene: &IrScene,
        biome: &BiomeScatterOutput,
        cliffs: &ExpandedAssemblyBatch,
    ) -> Self {
        let runner = ElectricDreamsNestedPcgRunner::from_ir_scene(scene);
        let nested = runner.execute(biome, cliffs);
        let wind_settings = SimpleWindSettings::from_ir_scene(scene);

        let canopy_pts = biome.layer_points("canopy_trees");
        let stand_inputs: Vec<StandTreeInput> = canopy_pts
            .iter()
            .take(24)
            .enumerate()
            .map(|(i, p)| StandTreeInput {
                position: p.position,
                crown_radius_m: (p.bounds_radius * 1.4).max(3.2),
                height_m: 13.0 * p.scale.y.max(0.6),
                species: if i % 3 == 0 {
                    TreeSpeciesPreset::AlpinePine
                } else {
                    TreeSpeciesPreset::UrbanStreetOak
                },
            })
            .collect();

        let fallback_pts = vec![
            PcgPoint {
                position: Vec3::new(-16.0, 4.0, 12.0),
                scale: Vec3::ONE,
                seed: nested.overrides.seed,
                biome_tag: "Biome.Forest.Canopy".into(),
                bounds_radius: 3.5,
                ..PcgPoint::default()
            },
            PcgPoint {
                position: Vec3::new(14.0, 3.0, 22.0),
                scale: Vec3::ONE,
                seed: nested.overrides.seed ^ 7,
                biome_tag: "Biome.Forest.Canopy".into(),
                bounds_radius: 3.5,
                ..PcgPoint::default()
            },
        ];
        let tree_anchor_pts: Vec<Vec3> = if canopy_pts.is_empty() {
            fallback_pts.iter().map(|p| p.position).collect()
        } else {
            canopy_pts.iter().take(24).map(|p| p.position).collect()
        };

        Self::assemble(
            ArborShowcaseTrack::ElectricDreamsRavine,
            "Electric Dreams Forest Ravine",
            1,
            nested.overrides.seed,
            PlanetEnvelope::earth_temperate(),
            wind_settings,
            Some(nested),
            &stand_inputs,
            &tree_anchor_pts,
            [0.32, 0.48, 0.16],
        )
    }

    /// Constructs the Fernbank Island Track F [`ArborShowcaseBridge`] with strictly disjoint
    /// IDs (`>= 900_001`) and enforced brand isolation (`fernbank_brand`).
    #[must_use]
    pub fn for_fernbank_island(seed: u64) -> Self {
        let stand_inputs = vec![
            StandTreeInput {
                position: Vec3::new(-18.0, 14.0, 36.0),
                crown_radius_m: 4.8,
                height_m: 14.0,
                species: TreeSpeciesPreset::AlpinePine,
            },
            StandTreeInput {
                position: Vec3::new(-12.0, 12.0, -48.0),
                crown_radius_m: 4.2,
                height_m: 11.5,
                species: TreeSpeciesPreset::CoastalPalm,
            },
            StandTreeInput {
                position: Vec3::new(16.0, 15.0, 28.0),
                crown_radius_m: 5.0,
                height_m: 13.0,
                species: TreeSpeciesPreset::UrbanStreetOak,
            },
            StandTreeInput {
                position: Vec3::new(8.0, 6.0, -64.0),
                crown_radius_m: 4.6,
                height_m: 10.5,
                species: TreeSpeciesPreset::WeepingWillow,
            },
        ];
        let anchors: Vec<Vec3> = stand_inputs.iter().map(|t| t.position).collect();
        let brand_label = "Fernbank Island Coastal Arboretum";
        let _ = audit_fernbank_surface_strings(&[brand_label]);

        Self::assemble(
            ArborShowcaseTrack::FernbankIsland,
            brand_label,
            FERNBANK_ARBOR_ID_BASE,
            seed,
            PlanetEnvelope::tropical_coastal(),
            SimpleWindSettings {
                wind_speed_mps: 6.2,
                wind_speed_scale: 1.0,
                turbulence_frequency: 1.35,
                turbulence_scale: 0.55,
                ambient_wind_dir: Vec3::new(0.78, 0.08, -0.62).normalize(),
                leaf_flutter_weight: 0.72,
            },
            None,
            &stand_inputs,
            &anchors,
            [0.24, 0.56, 0.22],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble(
        track: ArborShowcaseTrack,
        brand_label: &str,
        id_base: u64,
        seed: u64,
        planet_envelope: PlanetEnvelope,
        wind_settings: SimpleWindSettings,
        nested_pcg: Option<NestedPcgExecutionResult>,
        stand_inputs: &[StandTreeInput],
        tree_anchors: &[Vec3],
        leaf_tint: [f32; 3],
    ) -> Self {
        let crown_envelopes =
            solve_stand_crown_shyness(stand_inputs, &StandCompetitionConfig::default());

        // Generate representative ArborGenerator meshes + Koopman64 wind modes + MF_SimpleWind attribs.
        let sample_species = match track {
            ArborShowcaseTrack::ElectricDreamsRavine => [
                TreeSpeciesPreset::UrbanStreetOak,
                TreeSpeciesPreset::AlpinePine,
            ],
            ArborShowcaseTrack::FernbankIsland => [
                TreeSpeciesPreset::CoastalPalm,
                TreeSpeciesPreset::AlpinePine,
            ],
        };
        let mut hero_tree_outputs = Vec::with_capacity(sample_species.len());
        let mut koopman_modes = Vec::with_capacity(sample_species.len());
        let mut sample_wind_attribs = Vec::new();
        for (idx, species) in sample_species.into_iter().enumerate() {
            let genome = FloraGenome::from_species(species);
            let env_crown = crown_envelopes
                .get(idx)
                .copied()
                .unwrap_or_else(|| StandCrownEnvelope::open(5.2));
            let mesh_out = ArborGenerator::generate(
                &genome,
                &planet_envelope,
                0.92,
                Some(&env_crown),
                seed.wrapping_add(idx as u64 + 1),
            );
            for (v_idx, pos) in mesh_out.canopy_mesh.positions.iter().take(16).enumerate() {
                let order = if v_idx % 2 == 0 {
                    BranchOrder::Twig
                } else {
                    BranchOrder::Limb
                };
                sample_wind_attribs.push(wind_settings.to_tree_wind_vertex_attrib(
                    Vec3::from_array(*pos),
                    Vec3::ZERO,
                    Vec3::new(0.0, 4.0, 0.0),
                    order,
                    12.0,
                ));
            }
            koopman_modes.push(mesh_out.koopman_modes);
            hero_tree_outputs.push(mesh_out);
        }

        // Genesis Epoch watershed simulation (20-year compact run for fast hydration).
        let genesis_epoch = run_compact_genesis_epoch(seed, planet_envelope);

        // WorkGraph-WGSL CPU parity expansion + Software-OMM + TR-CTSA + LightFieldKan2KiB.
        let species_pool = SpeciesParamPool::default();
        let mut stands = Vec::with_capacity(stand_inputs.len().max(1));
        let mut gpu_envelopes = Vec::with_capacity(stand_inputs.len().max(1));
        for (i, t) in stand_inputs.iter().enumerate() {
            stands.push(SeedToStandInstance {
                pos_scale: [t.position.x, t.position.y, t.position.z, 1.0],
                species_seed_yaw_flags: [
                    (i % ARBOR_MAX_SPECIES) as u32,
                    (seed as u32).wrapping_add(i as u32),
                    0,
                    1,
                ],
            });
            gpu_envelopes.push(StandCrownEnvelopeGpu {
                center_radius: [
                    t.position.x,
                    t.position.y + t.height_m * 0.55,
                    t.position.z,
                    t.crown_radius_m.max(2.0),
                ],
                axis_density: [0.0, 1.0, 0.0, 0.85],
            });
        }
        if stands.is_empty() {
            stands.push(SeedToStandInstance {
                pos_scale: [0.0, 0.0, 0.0, 1.0],
                species_seed_yaw_flags: [0, seed as u32, 0, 1],
            });
            gpu_envelopes.push(StandCrownEnvelopeGpu {
                center_radius: [0.0, 6.0, 0.0, 5.0],
                axis_density: [0.0, 1.0, 0.0, 0.85],
            });
        }

        let focus_pos = tree_anchors.first().copied().unwrap_or(Vec3::ZERO);
        let uniforms = ArborWorkGraphUniforms {
            frustum_planes: [
                [1.0, 0.0, 0.0, 500.0],
                [-1.0, 0.0, 0.0, 500.0],
                [0.0, 1.0, 0.0, 500.0],
                [0.0, -1.0, 0.0, 500.0],
                [0.0, 0.0, 1.0, 500.0],
                [0.0, 0.0, -1.0, 500.0],
            ],
            cam_pos_max_dist: [focus_pos.x, focus_pos.y + 8.0, focus_pos.z + 24.0, 350.0],
            counts_depth_ring: [stands.len() as u32, 0, 65_536, 16_384],
            wind_time: [
                0.0,
                wind_settings.wind_speed_mps,
                wind_settings.ambient_wind_dir.x,
                wind_settings.ambient_wind_dir.z,
            ],
        };
        let workgraph_result =
            expand_arbor_workgraph_cpu(&stands, &gpu_envelopes, &species_pool, &uniforms);

        let software_omm = bake_software_omm_64(0.5, |bary| {
            let cx = bary[0] - 0.33;
            let cy = bary[1] - 0.33;
            let r = (cx * cx + cy * cy).sqrt();
            (1.0 - r * 1.65).clamp(0.0, 1.0)
        });
        let tr_ctsa = TrCtsaManager::new(sample_species.len().max(1));
        let lightfield_kan = LightFieldKanTableGpu::foliage_preset(leaf_tint, 0.85);

        // LBM Wind Cascade + NS_Leaves_Falling_Frustum_01 continuum VFX.
        let canopy_spheres: Vec<(Vec3, f32, f32)> = stand_inputs
            .iter()
            .map(|t| {
                (
                    t.position + Vec3::Y * (t.height_m * 0.65),
                    t.crown_radius_m,
                    1.2,
                )
            })
            .collect();
        let lbm_wind = wind_settings.build_lbm_cascade(&canopy_spheres);
        let falling_leaves =
            FallingLeavesVfxEmitter::from_canopies(tree_anchors, &wind_settings, seed, leaf_tint);

        // KlankCanopy Cwbvh8 acoustic proxies & ray-traced canopy synth.
        let mut proxies = Vec::new();
        for (i, t) in stand_inputs.iter().take(16).enumerate() {
            let pid = (id_base as u32).saturating_add(i as u32 * 2);
            proxies.push(AcousticCanopyProxy::leaf_canopy(
                pid,
                t.position + Vec3::Y * (t.height_m * 0.65),
                Vec3::splat(t.crown_radius_m.max(1.5)),
                0.45,
                0.35,
            ));
            proxies.push(AcousticCanopyProxy::bark_segment(
                pid + 1,
                t.position,
                t.position + Vec3::Y * (t.height_m * 0.5),
                0.28,
            ));
        }
        proxies.push(AcousticCanopyProxy::wet_cliff(
            (id_base as u32).saturating_add(500),
            focus_pos + Vec3::new(-18.0, 0.0, -16.0),
            focus_pos + Vec3::new(-12.0, 12.0, 16.0),
            0.75,
            0.82,
        ));
        let canopy_bvh = CanopyCwbvh8::build(&proxies);
        let canopy_acoustics =
            trace_canopy_rays(&canopy_bvh, focus_pos + Vec3::Y * 2.0, Vec3::X, 64, 64.0);
        let mut klank_synth = KlankCanopySynth::new(KLANK_SAMPLE_RATE_HZ, seed ^ 0xA1A4);
        let mut pcm = [[0.0_f32; 2]; 64];
        klank_synth.render_stereo_block(
            &CanopyWindDrive {
                wind_speed_mps: wind_settings.wind_speed_mps,
                ..CanopyWindDrive::default()
            },
            &canopy_acoustics,
            &mut pcm,
        );
        let last_audio_rms = block_rms(&pcm);

        // Pollinator Ecology + ArborZoneGraphBuilder lanes.
        let mut flora_registry = FloraSmartObjectRegistry::new(EcologySeason::Spring);
        let mut zone_graph = ZoneGraphTopology::new();
        let mut zg_builder = ArborZoneGraphBuilder::new((id_base as u32).max(1));
        for (i, t) in stand_inputs.iter().take(6).enumerate() {
            let kind = match i % 4 {
                0 => FloraSmartObjectKind::NectarBloom,
                1 => FloraSmartObjectKind::CanopyPerch,
                2 => FloraSmartObjectKind::ForageFruit,
                _ => FloraSmartObjectKind::ShadeRest,
            };
            flora_registry.spawn_flora(
                kind,
                t.position + Vec3::Y * (t.height_m * 0.6),
                Quat::IDENTITY,
                0.9,
            );
            zg_builder.add_climbable_bough_lane(
                &mut zone_graph,
                (id_base as u32).saturating_add(i as u32),
                vec![
                    t.position + Vec3::Y * 2.0,
                    t.position + Vec3::new(1.5, 4.5, 0.8),
                    t.position + Vec3::new(2.8, 6.2, 1.4),
                ],
                0.22,
                2.5,
            );
        }
        if let Some(ref ep) = genesis_epoch {
            for (i, dam) in ep.felled_dams.iter().take(2).enumerate() {
                zg_builder.add_fallen_bridge_lane(
                    &mut zone_graph,
                    (id_base as u32).saturating_add(200 + i as u32),
                    Vec3::new(dam.trunk_base_xz.x, dam.dam_crest_y, dam.trunk_base_xz.y),
                    Vec3::new(dam.trunk_tip_xz.x, dam.dam_crest_y, dam.trunk_tip_xz.y),
                    dam.log_radius_m,
                    1.8,
                );
            }
        }
        let mut pollinators = PollinatorEcologySystem::new(PollinatorEcologyConfig::default());
        for i in 0..4u64 {
            let agent_id = EntityId(id_base.saturating_add(i));
            let pos = focus_pos + Vec3::new((i as f32 - 1.5) * 3.0, 2.5, 1.5);
            let species = match i % 4 {
                0 => PollinatorSpecies::HoneyBee,
                1 => PollinatorSpecies::Butterfly,
                2 => PollinatorSpecies::Hummingbird,
                _ => PollinatorSpecies::Bumblebee,
            };
            pollinators.spawn_agent(PollinatorAgent::new(
                agent_id,
                species,
                pos,
                wind_settings.ambient_wind_dir * 1.5,
            ));
        }

        let mut digest = 0xcbf2_9ce4_8422_2325_u64;
        mix_u64(&mut digest, id_base);
        mix_u64(&mut digest, seed);
        mix_u64(&mut digest, crown_envelopes.len() as u64);
        mix_u64(&mut digest, workgraph_result.emitted_segments.len() as u64);
        if let Some(ref n) = nested_pcg {
            mix_u64(&mut digest, n.deterministic_digest);
        }

        Self {
            track,
            brand_label: brand_label.to_string(),
            id_base,
            planet_envelope,
            wind_settings,
            nested_pcg,
            hero_tree_outputs,
            sample_wind_attribs,
            crown_envelopes,
            koopman_modes,
            genesis_epoch,
            workgraph_result,
            software_omm,
            tr_ctsa,
            lightfield_kan,
            lbm_wind,
            falling_leaves,
            canopy_bvh,
            canopy_acoustics,
            klank_synth,
            last_audio_rms,
            flora_registry,
            zone_graph,
            pollinators,
            placement_digest: digest,
        }
    }

    /// Deterministically steps the live showcase runtime (`TR-CTSA`, `NS_Leaves_Falling_Frustum_01`,
    /// `KlankCanopySynth`, `PollinatorEcologySystem`, and periodic LBM cascade).
    pub fn step(&mut self, tick: u64) {
        self.tr_ctsa.advance_frame();
        if tick % 8 == 0 {
            self.lbm_wind.step_cpu_tier(0, FIXED_DT_120HZ);
        }
        let _ = self.falling_leaves.step(FIXED_DT_120HZ);
        let mut pcm = [[0.0_f32; 2]; 32];
        self.klank_synth.render_stereo_block(
            &CanopyWindDrive {
                wind_speed_mps: self.wind_settings.wind_speed_mps,
                ..CanopyWindDrive::default()
            },
            &self.canopy_acoustics,
            &mut pcm,
        );
        self.last_audio_rms = block_rms(&pcm);

        let wind_vec = self.wind_settings.ambient_wind_dir * self.wind_settings.wind_speed_mps;
        let bloom_pos = self
            .flora_registry
            .flora_meta
            .values()
            .find(|m| m.kind == FloraSmartObjectKind::NectarBloom)
            .map(|m| m.position);
        self.pollinators
            .step(FIXED_DT_120HZ, &mut self.flora_registry, |agent| {
                let to_bloom = bloom_pos
                    .map(|b| (b - agent.position).normalize_or_zero())
                    .unwrap_or(Vec3::ZERO);
                ScentWindSample {
                    wind_velocity: wind_vec,
                    scent_concentration: 0.45,
                    scent_gradient: to_bloom * 0.35,
                    visible_bloom_pos: bloom_pos,
                    acoustic_impulse: None,
                }
            });
    }

    /// Synchronizes canopy acoustics & zero-WAV `KlankCanopySynth` directly with a live
    /// [`WorldField`] (`moisture`, `temperature_c`, `carbonization`) and wind speed.
    pub fn sync_from_world_field(
        &mut self,
        field: &WorldField,
        listener_pos: Vec3,
        wind_speed_mps: f32,
    ) {
        self.wind_settings.wind_speed_mps = wind_speed_mps.max(0.0);
        self.canopy_acoustics =
            trace_canopy_rays_causal(&self.canopy_bvh, field, listener_pos, Vec3::X, 64, 48.0);
        let mut pcm = [[0.0_f32; 2]; 32];
        self.klank_synth.render_stereo_block(
            &CanopyWindDrive {
                wind_speed_mps: self.wind_settings.wind_speed_mps,
                ..CanopyWindDrive::default()
            },
            &self.canopy_acoustics,
            &mut pcm,
        );
        self.last_audio_rms = block_rms(&pcm);
    }

    /// Evaluates a cyclic Koopman wind displacement at `tick` (wrapping modulo `1440` ticks)
    /// so seekable scene hashes can fold wind displacement without breaking periodic wraparound.
    #[must_use]
    pub fn evaluate_cyclic_wind_sway(&self, tick: u64) -> Vec3 {
        let Some(mode) = self.koopman_modes.first() else {
            return Vec3::ZERO;
        };
        let phase_t = (tick % 1440) as f32 * FIXED_DT_120HZ;
        mode.evaluate_displacement(1.0, 10.0, phase_t, self.wind_settings.wind_speed_mps)
    }

    /// Builds a structured telemetry snapshot across all integrated Arbor/Flora/Niagara-2 subsystems.
    #[must_use]
    pub fn telemetry(&self) -> ArborShowcaseTelemetry {
        let (genesis_live_trees, genesis_felled_dams, genesis_riparian_anchors) =
            match &self.genesis_epoch {
                Some(ep) => (
                    ep.trees.iter().filter(|t| t.alive).count(),
                    ep.felled_dams.len(),
                    ep.riparian_flora.len(),
                ),
                None => (0, 0, 0),
            };
        ArborShowcaseTelemetry {
            track: self.track,
            brand_label: self.brand_label.clone(),
            stand_tree_count: self.crown_envelopes.len(),
            crown_envelopes_solved: self.crown_envelopes.len(),
            workgraph_surviving_stands: self.workgraph_result.surviving_stands,
            workgraph_emitted_segments: self.workgraph_result.emitted_segments.len(),
            workgraph_emitted_leaves: self.workgraph_result.emitted_leaves.len(),
            software_omm_alpha_kept_bits: self.software_omm.words[0].count_ones()
                + self.software_omm.words[1].count_ones(),
            tr_ctsa_vram_bytes: self.tr_ctsa.total_vram_bytes(),
            lightfield_kan_bytes: LIGHT_FIELD_KAN_BYTES,
            genesis_live_trees,
            genesis_felled_dams,
            genesis_riparian_anchors,
            nested_pcg_total_points: self.nested_pcg.as_ref().map_or(0, |n| n.total_points),
            falling_leaves_alive: self.falling_leaves.last_alive_count,
            klank_canopy_rays: self.canopy_acoustics.rays_traced,
            klank_open_sky_ratio: self.canopy_acoustics.open_sky_ratio,
            pollinator_agents: self.pollinators.agents.len(),
            zone_graph_lanes: self.zone_graph.lanes().len(),
            placement_digest: self.placement_digest,
        }
    }

    /// Exports an immutable IR metadata summary map for editor/player telemetry inspection.
    #[must_use]
    pub fn to_metadata_properties(&self) -> BTreeMap<String, IrValue> {
        let t = self.telemetry();
        let mut props = BTreeMap::new();
        props.insert(
            "arbor_track_id_base".into(),
            IrValue::I64(self.id_base as i64),
        );
        props.insert("arbor_brand_label".into(), IrValue::String(t.brand_label));
        props.insert(
            "arbor_workgraph_segments".into(),
            IrValue::I64(t.workgraph_emitted_segments as i64),
        );
        props.insert(
            "arbor_tr_ctsa_vram_bytes".into(),
            IrValue::I64(t.tr_ctsa_vram_bytes as i64),
        );
        props.insert(
            "arbor_lightfield_kan_bytes".into(),
            IrValue::I64(t.lightfield_kan_bytes as i64),
        );
        props.insert(
            "arbor_pollinator_agents".into(),
            IrValue::I64(t.pollinator_agents as i64),
        );
        props
    }
}

fn run_compact_genesis_epoch(seed: u64, env: PlanetEnvelope) -> Option<GenesisEpochOutput> {
    let dim = 18_u32;
    let cell_size = 4.0_f32;
    let half = (dim as f32 - 1.0) * cell_size * 0.5;
    let bounds_min = Vec2::new(-half, -half);
    let mut hf = HeightField::new(dim, dim, bounds_min, cell_size).ok()?;
    for z in 0..dim {
        for x in 0..dim {
            let wx = bounds_min.x + x as f32 * cell_size;
            let wz = bounds_min.y + z as f32 * cell_size;
            hf.data[(z * dim + x) as usize] = 6.0 + 0.08 * wz.abs() + 0.02 * wx;
        }
    }
    let river_cfg = SRiverConfig {
        guide_spline: vec![
            Vec2::new(-half + 4.0, -3.0),
            Vec2::new(0.0, 3.0),
            Vec2::new(half - 4.0, -2.0),
        ],
        meander_steps: 3,
        ..SRiverConfig::default()
    };
    let mut cfg = GenesisEpochConfig::default();
    cfg.total_years = 20;
    cfg.step_years = 10;
    cfg.seed = seed ^ 0x6E4E_515E;
    cfg.planet_envelope = env;
    cfg.max_trees = 16;
    cfg.hydraulic_erosion.iterations = 2;
    cfg.thermal_erosion.iterations = 1;
    simulate_genesis_epoch(&hf, &river_cfg, &cfg).ok()
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn block_rms(pcm: &[[f32; 2]]) -> f32 {
    if pcm.is_empty() {
        return 0.0;
    }
    let sum: f32 = pcm.iter().map(|s| 0.5 * (s[0] * s[0] + s[1] * s[1])).sum();
    (sum / pcm.len() as f32).sqrt()
}

#[inline]
fn mix_u64(hash: &mut u64, val: u64) {
    for b in val.to_le_bytes() {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(0x0100_0000_01B3);
    }
}

#[inline]
fn mix_f32(hash: &mut u64, val: f32) {
    mix_u64(hash, u64::from(val.to_bits()));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hydration::HydratedGameSession;

    #[test]
    fn electric_dreams_nested_pcg_and_arbor_bridge_hydrate_and_step_deterministically() {
        let ir = IrScene::from_fscn_str(include_str!(
            "../../../templates/electric-dreams-pcg/electric_dreams_forest_ravine.fscn"
        ))
        .expect("parse electric_dreams_forest_ravine.fscn");
        let mut session = HydratedGameSession::try_from_ir_scene(ir.clone())
            .expect("hydrate electric dreams session");
        let ravine = session.ravine.as_ref().expect("ravine hydrated");
        let mut bridge = ArborShowcaseBridge::from_ravine(&ir, ravine.biome(), ravine.cliffs());

        let t0 = bridge.telemetry();
        assert_eq!(t0.track, ArborShowcaseTrack::ElectricDreamsRavine);
        assert!(t0.nested_pcg_total_points > 0);
        assert!(t0.crown_envelopes_solved > 0);
        assert!(t0.workgraph_surviving_stands > 0);
        assert!(t0.workgraph_emitted_segments > 0);
        assert!(t0.software_omm_alpha_kept_bits > 0);
        assert!(t0.tr_ctsa_vram_bytes > 0);
        assert_eq!(t0.lightfield_kan_bytes, 2048);
        assert!(t0.genesis_live_trees > 0);
        assert!(t0.klank_canopy_rays >= 64);
        assert!(t0.pollinator_agents > 0);
        assert!(t0.zone_graph_lanes > 0);
        assert!(!bridge.sample_wind_attribs.is_empty());
        assert!(t0.falling_leaves_alive > 0);

        bridge.step(1);
        let _ = session.run_headless_ticks(1);
        let t1 = bridge.telemetry();
        assert!(t1.falling_leaves_alive > 0);
        assert!(bridge.last_audio_rms.is_finite());

        let ravine_ref = session.ravine.as_ref().expect("ravine still hydrated");
        let mut bridge_b =
            ArborShowcaseBridge::from_ravine(&ir, ravine_ref.biome(), ravine_ref.cliffs());
        bridge_b.step(1);
        assert_eq!(bridge.placement_digest, bridge_b.placement_digest);
        assert_eq!(
            bridge.falling_leaves.particles,
            bridge_b.falling_leaves.particles
        );
    }

    #[test]
    fn fernbank_island_arbor_bridge_preserves_disjoint_ids_and_brand_isolation() {
        let mut bridge = ArborShowcaseBridge::for_fernbank_island(0x4645_524E_4241_4E4B);
        let t = bridge.telemetry();
        assert_eq!(t.track, ArborShowcaseTrack::FernbankIsland);
        assert_eq!(bridge.id_base, FERNBANK_ARBOR_ID_BASE);
        assert!(bridge.id_base >= 900_001);
        for agent in &bridge.pollinators.agents {
            assert!(agent.id.0 >= FERNBANK_ARBOR_ID_BASE);
        }
        for lane in bridge.zone_graph.lanes().values() {
            assert!(u64::from(lane.id.0) >= FERNBANK_ARBOR_ID_BASE);
        }
        audit_fernbank_surface_strings(&[&t.brand_label])
            .expect("Fernbank Arbor showcase brand label must be 100% isolated");

        assert!(t.workgraph_emitted_segments > 0);
        assert!(t.genesis_live_trees > 0);
        assert!(t.falling_leaves_alive > 0);
        bridge.step(1);
        assert!(bridge.last_audio_rms.is_finite());
    }
}
