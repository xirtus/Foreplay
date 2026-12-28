// SPDX-License-Identifier: GPL-3.0-only
//! WorldForge Studio Dock — Nanite, City Sample Metropolis, Botanical PCG Trees & Houdini Fluids (`foreplay-editor`).
//!
//! Exposes Foreplay's procedural world-building and GPU physics systems directly inside
//! `foreplay-editor` with a "Studio Obsidian & Chroma" UI, **strictly mutating `IrScene`
//! through [`foreplay_ir::EditorCommand`]** so every spawn supports full Undo / Redo and
//! deterministic `.fscn` serialization.

use std::collections::BTreeMap;

use bevy_math::Vec2;
use egui::{
    CornerRadius, DragValue, Frame, Margin, ProgressBar, RichText, ScrollArea, Slider, Stroke, Ui,
};
use foreplay_core::arbor::{
    ArborGenerator, FloraGenome, KoopmanFloraModes64, PlanetEnvelope, StandCrownEnvelope,
};
use foreplay_core::city_sample_benchmark::{
    CitySampleSuperiorityReceipt, MetropolisConfig, run_city_sample_superiority_benchmark,
};
use foreplay_core::pcg_botanical_tree::{BotanicalTreeStats, TreeSpeciesPreset};
use foreplay_ir::{EditorCommand, IrNode, IrValue, NodeId};
use foreplay_render::fluid_houdini_upgrade::{
    DualRestAdvectConfig, NarrowBandReseedConfig, ViscosityPreset, ViscosityTensionConfig,
};
use foreplay_terrain::field::HeightField;
use foreplay_terrain::genesis_ecology::{GenesisEpochConfig, simulate_genesis_epoch};
use foreplay_terrain::hydrology::SRiverConfig;
use serde::{Deserialize, Serialize};

use crate::ForeplayEditorApp;
use crate::theme::{
    CHROMA_CYAN_2D, CHROMA_EMERALD_THREEJS, CHROMA_GOLD_POLYAMOUR, CHROMA_MINT_UI,
    CHROMA_VIOLET_ANIM, COLOR_SUCCESS_GREEN, STUDIO_OBSIDIAN_BORDER, STUDIO_OBSIDIAN_CARD,
    STUDIO_OBSIDIAN_PANEL, STUDIO_OBSIDIAN_TEXT_MUTED, STUDIO_OBSIDIAN_TEXT_NORMAL,
};

/// Base `NodeId` index for WorldForge procedural tree & metropolis spawns.
const WORLD_FORGE_NODE_BASE_INDEX: u32 = 10_000;
/// Disjoint `NodeId` offset for immutable-state Houdini fluid spawns so they never collide with
/// tree or metropolis node IDs even when called sequentially in headless tests.
const HOUDINI_FLUID_NODE_OFFSET: u32 = 1_000_000;

/// Ordered Houdini rheology presets exposed in the WorldForge Fluid authoring card.
pub const HOUDINI_FLUID_PRESETS: [ViscosityPreset; 4] = [
    ViscosityPreset::Water,
    ViscosityPreset::Honey,
    ViscosityPreset::MoltenLava,
    ViscosityPreset::WetMud,
];

/// Display label for a [`ViscosityPreset`].
#[must_use]
pub const fn fluid_preset_label(preset: ViscosityPreset) -> &'static str {
    match preset {
        ViscosityPreset::Water => "Water",
        ViscosityPreset::Honey => "Honey",
        ViscosityPreset::MoltenLava => "Molten Lava",
        ViscosityPreset::WetMud => "Wet Mud",
    }
}

/// Canonical snake_case identifier for a [`ViscosityPreset`].
#[must_use]
pub const fn fluid_preset_slug(preset: ViscosityPreset) -> &'static str {
    match preset {
        ViscosityPreset::Water => "water",
        ViscosityPreset::Honey => "honey",
        ViscosityPreset::MoltenLava => "molten_lava",
        ViscosityPreset::WetMud => "wet_mud",
    }
}

/// Human-readable display label for a [`TreeSpeciesPreset`].
#[must_use]
pub const fn tree_species_label(species: TreeSpeciesPreset) -> &'static str {
    match species {
        TreeSpeciesPreset::UrbanStreetOak => "Urban Street Oak",
        TreeSpeciesPreset::CoastalPalm => "Coastal Palm",
        TreeSpeciesPreset::AlpinePine => "Alpine Pine",
        TreeSpeciesPreset::WeepingWillow => "Weeping Willow",
        TreeSpeciesPreset::JapaneseMaple => "Japanese Maple",
    }
}

// ============================================================================
// 1. WorldForge Telemetry & Dock State
// ============================================================================

/// Live snapshot of Nanite cluster pool, packed-primitive expansion, and VSM cache telemetry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NaniteFrameTelemetrySnapshot {
    /// Total compressed geometry + packed instance + VisBuffer/Hi-Z VRAM footprint in MiB.
    pub compressed_vram_mb: f64,
    /// Total virtual triangles represented across all packed roots after GPU expansion.
    pub virtual_triangles: u64,
    /// Total 64-byte Houdini-style packed root instances resident in the scene.
    pub packed_roots: usize,
    /// Virtual Shadow Map (VSM) physical page cache hit rate in `[0.0, 1.0]`.
    pub vsm_cache_hit_rate: f32,
}

impl Default for NaniteFrameTelemetrySnapshot {
    fn default() -> Self {
        Self {
            compressed_vram_mb: 0.0,
            virtual_triangles: 0,
            packed_roots: 0,
            vsm_cache_hit_rate: 0.965,
        }
    }
}

mod option_viscosity_preset_serde {
    use super::{HOUDINI_FLUID_PRESETS, ViscosityPreset, fluid_preset_slug};
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(
        value: &Option<ViscosityPreset>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        match value {
            Some(preset) => serializer.serialize_some(fluid_preset_slug(*preset)),
            None => serializer.serialize_none(),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<ViscosityPreset>, D::Error> {
        let opt = Option::<String>::deserialize(deserializer)?;
        Ok(opt.and_then(|slug| {
            HOUDINI_FLUID_PRESETS
                .iter()
                .copied()
                .find(|p| fluid_preset_slug(*p) == slug)
        }))
    }
}

/// Receipt returned by [`build_prompt_world_mutation_commands`] summarizing the parsed
/// natural-language world-authoring intent, emitted `EditorCommand`s, and `< 20 ms` cook time.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PromptWorldMutationReceipt {
    pub prompt: String,
    pub cook_time_ms: f64,
    pub commands_emitted: usize,
    pub matched_species: Option<TreeSpeciesPreset>,
    pub matched_season: Option<String>,
    pub matched_maturity: Option<String>,
    #[serde(with = "option_viscosity_preset_serde")]
    pub matched_fluid_preset: Option<ViscosityPreset>,
    pub city_extent_m: Option<f32>,
    pub wet_asphalt_rain: bool,
    pub waterfront_plaza: bool,
    pub boulevard: bool,
    pub summary: String,
}

/// Planetary microclimate envelope presets exposed for `ArborGenerator` & `GenesisEpoch`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ArborPlanetPreset {
    #[default]
    EarthTemperate,
    AlpineWindswept,
    TropicalCoastal,
    AridDesert,
}

impl ArborPlanetPreset {
    pub const ALL: [Self; 4] = [
        Self::EarthTemperate,
        Self::AlpineWindswept,
        Self::TropicalCoastal,
        Self::AridDesert,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::EarthTemperate => "Temperate",
            Self::AlpineWindswept => "Alpine Wind",
            Self::TropicalCoastal => "Tropical",
            Self::AridDesert => "Arid Desert",
        }
    }

    #[must_use]
    pub const fn envelope(self) -> PlanetEnvelope {
        match self {
            Self::EarthTemperate => PlanetEnvelope::earth_temperate(),
            Self::AlpineWindswept => PlanetEnvelope::alpine_windswept(),
            Self::TropicalCoastal => PlanetEnvelope::tropical_coastal(),
            Self::AridDesert => PlanetEnvelope::arid_desert(),
        }
    }
}

fn default_arbor_maturity() -> f32 {
    1.0
}

fn default_arbor_crown_radius() -> f32 {
    6.5
}

fn default_genesis_epoch_years() -> u32 {
    100
}

/// Serializable UI & telemetry state for the WorldForge Studio Dock.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorldForgeDockState {
    // --- Live-Prompt World Authoring (< 20 ms) ---
    #[serde(default)]
    pub prompt_buffer: String,
    #[serde(default)]
    pub last_prompt_receipt: Option<PromptWorldMutationReceipt>,

    // --- Botanical PCG Tree & ArborGenerator Authoring ---
    pub selected_species: TreeSpeciesPreset,
    pub tree_seed: u64,
    pub tree_scale: f32,
    pub spawn_position: [f32; 3],
    pub last_tree_stats: Option<BotanicalTreeStats>,
    #[serde(default)]
    pub arbor_planet_preset: ArborPlanetPreset,
    #[serde(default = "default_arbor_maturity")]
    pub arbor_maturity: f32,
    #[serde(default = "default_arbor_crown_radius")]
    pub arbor_crown_radius_m: f32,
    #[serde(default = "default_genesis_epoch_years")]
    pub genesis_epoch_years: u32,
    #[serde(default)]
    pub last_koopman_modes: Option<KoopmanFloraModes64>,
    #[serde(default)]
    pub last_genesis_summary: Option<String>,
    #[serde(default)]
    pub(crate) hornbeam: super::hornbeam::HornbeamEditorState,

    // --- City Sample Metropolis Authoring ---
    pub city_seed: u64,
    /// Square metropolis extent in meters (default `500.0` for instant preview, up to `4000.0`).
    pub city_extent_m: f32,
    #[serde(skip)]
    pub last_city_receipt: Option<CitySampleSuperiorityReceipt>,

    // --- Houdini Fluid Volume Authoring ---
    /// Index into [`HOUDINI_FLUID_PRESETS`] (`0=Water`, `1=Honey`, `2=MoltenLava`, `3=WetMud`).
    pub fluid_preset_idx: usize,
    pub narrow_band_cells: f32,
    pub surface_tension_sigma: f32,
    pub dual_rest_cycle_sec: f32,

    // --- Nanite Frame Telemetry Snapshot ---
    pub nanite_telemetry: NaniteFrameTelemetrySnapshot,

    // --- Internal Deterministic Node Allocator & Status ---
    pub next_node_index: u32,
    pub status_message: Option<String>,
}

impl Default for WorldForgeDockState {
    fn default() -> Self {
        let default_fluid = ViscosityTensionConfig::from_preset(
            ViscosityPreset::Water,
            [32, 32, 32],
            0.25,
            1.0 / 60.0,
        );
        let default_reseed = NarrowBandReseedConfig::default();
        let default_dual_rest = DualRestAdvectConfig::default();

        Self {
            prompt_buffer: String::new(),
            last_prompt_receipt: None,

            selected_species: TreeSpeciesPreset::UrbanStreetOak,
            tree_seed: 42,
            tree_scale: 1.0,
            spawn_position: [0.0, 0.0, 0.0],
            last_tree_stats: None,
            arbor_planet_preset: ArborPlanetPreset::EarthTemperate,
            arbor_maturity: default_arbor_maturity(),
            arbor_crown_radius_m: default_arbor_crown_radius(),
            genesis_epoch_years: default_genesis_epoch_years(),
            last_koopman_modes: None,
            last_genesis_summary: None,
            hornbeam: Default::default(),

            city_seed: 0xC177_5A49_2026_0001,
            city_extent_m: 500.0,
            last_city_receipt: None,

            fluid_preset_idx: 0,
            narrow_band_cells: default_reseed.narrow_band_width_cells,
            surface_tension_sigma: default_fluid.surface_tension_sigma,
            dual_rest_cycle_sec: default_dual_rest.cycle_period,

            nanite_telemetry: NaniteFrameTelemetrySnapshot::default(),

            next_node_index: WORLD_FORGE_NODE_BASE_INDEX,
            status_message: None,
        }
    }
}

impl WorldForgeDockState {
    /// Returns the currently selected [`ViscosityPreset`] (clamped safely to valid bounds).
    #[must_use]
    pub fn selected_fluid_preset(&self) -> ViscosityPreset {
        HOUDINI_FLUID_PRESETS
            .get(self.fluid_preset_idx)
            .copied()
            .unwrap_or(ViscosityPreset::Water)
    }

    /// Selects a Houdini fluid preset by index and loads its calibrated default surface tension.
    pub fn select_fluid_preset(&mut self, idx: usize) {
        let clamped = idx.min(HOUDINI_FLUID_PRESETS.len() - 1);
        self.fluid_preset_idx = clamped;
        let preset = self.selected_fluid_preset();
        let cfg = ViscosityTensionConfig::from_preset(preset, [32, 32, 32], 0.25, 1.0 / 60.0);
        self.surface_tension_sigma = cfg.surface_tension_sigma;
    }

    /// Allocates the next deterministic [`NodeId`] for WorldForge mutations.
    fn allocate_node_id(&mut self) -> NodeId {
        let idx = self.next_node_index.max(1);
        self.next_node_index = idx.saturating_add(1);
        NodeId::new(idx, 1).expect("generation 1 is non-zero")
    }

    /// Ensures `next_node_index` sits strictly above all existing node indices in the active scene.
    fn sync_allocator_with_scene(&mut self, app: &ForeplayEditorApp) {
        let max_existing = app
            .session
            .tree
            .active_scene
            .nodes
            .keys()
            .map(|id| id.index)
            .max()
            .unwrap_or(0);
        let floor = max_existing
            .saturating_add(1)
            .max(WORLD_FORGE_NODE_BASE_INDEX);
        if self.next_node_index < floor {
            self.next_node_index = floor;
        }
    }
}

// ============================================================================
// 2. Pure EditorCommand Scene Mutation Helpers (Headless-Testable)
// ============================================================================

/// Builds a deterministic [`MetropolisConfig`] scaled cleanly from `extent_m` and `seed`.
#[must_use]
pub fn build_metropolis_config(extent_m: f32, seed: u64) -> MetropolisConfig {
    let clamped_extent = extent_m.clamp(250.0, 4_000.0);
    let blocks = ((clamped_extent / 125.0).round() as u32).clamp(2, 32);
    let arterial_stride = blocks.clamp(2, 4);
    MetropolisConfig {
        span_x_m: clamped_extent,
        span_z_m: clamped_extent,
        blocks_x: blocks,
        blocks_z: blocks,
        arterial_stride,
        seed,
        include_freeway: true,
        include_alleys: true,
        tree_pit_spacing_m: 18.0,
    }
}

/// Generates a real deterministic botanical tree via [`ArborGenerator`] (`PlanetEnvelope`,
/// `FloraGenome`, `StandCrownEnvelope`, `KoopmanFloraModes64`), caches its
/// [`BotanicalTreeStats`] and Koopman eigenmodes in `state`, updates Nanite telemetry, and
/// returns an invertible [`EditorCommand::InsertNode`] carrying full mesh/VRAM/wind metadata.
#[must_use]
pub fn build_spawn_botanical_tree_command(
    state: &mut WorldForgeDockState,
    parent_id: Option<NodeId>,
) -> EditorCommand {
    let env = state.arbor_planet_preset.envelope();
    let genome = FloraGenome::from_species(state.selected_species);
    let stand_env = StandCrownEnvelope::open(state.arbor_crown_radius_m.clamp(1.2, 24.0));
    let maturity = state.arbor_maturity.clamp(0.1, 1.0);
    let output =
        ArborGenerator::generate(&genome, &env, maturity, Some(&stand_env), state.tree_seed);
    let stats = output.stats;
    let node_id = state.allocate_node_id();
    let scale = state.tree_scale.clamp(0.05, 100.0);

    let mut properties = BTreeMap::new();
    properties.insert("position".into(), IrValue::Vec3(state.spawn_position));
    properties.insert("scale".into(), IrValue::Vec3([scale, scale, scale]));
    properties.insert(
        "species".into(),
        IrValue::String(state.selected_species.id().into()),
    );
    properties.insert(
        "arbor_archetype".into(),
        IrValue::String(genome.archetype.id().into()),
    );
    properties.insert(
        "planet_envelope".into(),
        IrValue::String(state.arbor_planet_preset.label().into()),
    );
    properties.insert("arbor_maturity".into(), IrValue::F64(f64::from(maturity)));
    properties.insert(
        "planet_aridity".into(),
        IrValue::F64(f64::from(env.aridity)),
    );
    properties.insert(
        "hermite_segment_count".into(),
        IrValue::I64(output.hermite_segments.len() as i64),
    );
    properties.insert(
        "koopman_omega0".into(),
        IrValue::F64(f64::from(output.koopman_modes.mode_omega[0])),
    );
    properties.insert(
        "koopman_snow_droop".into(),
        IrValue::F64(f64::from(output.koopman_modes.snow_droop)),
    );
    properties.insert(
        "stand_crown_hash".into(),
        IrValue::I64(i64::from(stand_env.compact_hash())),
    );
    properties.insert("seed".into(), IrValue::I64(state.tree_seed as i64));
    properties.insert(
        "bark_tris".into(),
        IrValue::I64(stats.bark_triangle_count as i64),
    );
    properties.insert(
        "canopy_tris".into(),
        IrValue::I64(stats.canopy_triangle_count as i64),
    );
    properties.insert(
        "total_tris".into(),
        IrValue::I64(stats.total_triangle_count as i64),
    );
    properties.insert(
        "branch_count".into(),
        IrValue::I64(stats.branch_count as i64),
    );
    properties.insert(
        "leaf_card_count".into(),
        IrValue::I64(stats.leaf_card_count as i64),
    );
    properties.insert(
        "vram_full12b_bytes".into(),
        IrValue::I64(stats.estimated_nanite_full12b_bytes as i64),
    );
    properties.insert(
        "vram_depth_only8b_bytes".into(),
        IrValue::I64(stats.estimated_nanite_depth_only8b_bytes as i64),
    );
    properties.insert(
        "deterministic_hash".into(),
        IrValue::String(format!("0x{:016x}", stats.deterministic_hash)),
    );
    properties.insert("wind_hierarchy_baked".into(), IrValue::Bool(true));

    // Update live Nanite telemetry snapshot.
    state.nanite_telemetry.compressed_vram_mb +=
        stats.estimated_nanite_full12b_bytes as f64 / (1024.0 * 1024.0);
    state.nanite_telemetry.virtual_triangles = state
        .nanite_telemetry
        .virtual_triangles
        .saturating_add(stats.total_triangle_count as u64);
    state.nanite_telemetry.packed_roots = state.nanite_telemetry.packed_roots.saturating_add(1);

    state.last_tree_stats = Some(stats);
    state.last_koopman_modes = Some(output.koopman_modes);

    let node = IrNode {
        id: node_id,
        name: format!(
            "BotanicalTree_{}_{}",
            state.selected_species.id(),
            state.tree_seed
        ),
        class_name: "BotanicalTree3D".into(),
        parent: parent_id,
        instance_scene: None,
        properties,
        groups: vec![
            "world_forge".into(),
            "botanical_pcg".into(),
            "nanite_foliage".into(),
            "arbor_flora".into(),
        ],
    };

    EditorCommand::InsertNode { node }
}

/// Simulates a deterministic `GenesisEpoch` watershed & stand competition time-lapse
/// (`simulate_genesis_epoch`) and emits an invertible [`EditorCommand::Batch`] inserting the
/// root watershed stand plus representative `StandCrownEnvelope`-solved trees and felled log dams.
#[must_use]
pub fn build_genesis_epoch_preview_command(
    state: &mut WorldForgeDockState,
    parent_id: Option<NodeId>,
) -> EditorCommand {
    let years = state.genesis_epoch_years.clamp(10, 200);
    let step_years = (years / 4).max(5);
    let env = state.arbor_planet_preset.envelope();
    let grid_dim = 24u32;
    let cell_size = 3.0_f32;
    let half_span = (grid_dim as f32 - 1.0) * cell_size * 0.5;
    let bounds_min = Vec2::new(-half_span, -half_span);
    let mut hf = HeightField::new(grid_dim, grid_dim, bounds_min, cell_size)
        .expect("24x24 Genesis preview heightfield must allocate");
    for z in 0..grid_dim {
        for x in 0..grid_dim {
            let wx = bounds_min.x + x as f32 * cell_size;
            let wz = bounds_min.y + z as f32 * cell_size;
            let idx = (z * grid_dim + x) as usize;
            hf.data[idx] = 6.0 + 0.08 * wz.abs() + 0.03 * (wx * 0.12).sin();
        }
    }
    let river_cfg = SRiverConfig {
        guide_spline: vec![
            Vec2::new(-half_span + 4.0, -4.0),
            Vec2::new(0.0, 4.0),
            Vec2::new(half_span - 4.0, -2.0),
        ],
        meander_steps: 4,
        ..SRiverConfig::default()
    };
    let mut epoch_cfg = GenesisEpochConfig::default();
    epoch_cfg.total_years = years;
    epoch_cfg.step_years = step_years;
    epoch_cfg.seed = state.tree_seed ^ 0x6E4E_515E;
    epoch_cfg.planet_envelope = env;
    epoch_cfg.max_trees = 24;
    epoch_cfg.hydraulic_erosion.iterations = 3;
    epoch_cfg.thermal_erosion.iterations = 1;

    let epoch_out = simulate_genesis_epoch(&hf, &river_cfg, &epoch_cfg);
    let mut commands = Vec::new();
    let root_id = state.allocate_node_id();
    let origin = state.spawn_position;

    let mut root_props = BTreeMap::new();
    root_props.insert("position".into(), IrValue::Vec3(origin));
    root_props.insert("epoch_years".into(), IrValue::I64(i64::from(years)));
    root_props.insert(
        "planet_envelope".into(),
        IrValue::String(state.arbor_planet_preset.label().into()),
    );

    match epoch_out {
        Ok(out) => {
            let live_trees = out.trees.iter().filter(|t| t.alive).count();
            let last_snap = out.snapshots.last().copied().unwrap_or_default();
            root_props.insert("live_tree_count".into(), IrValue::I64(live_trees as i64));
            root_props.insert(
                "felled_dam_count".into(),
                IrValue::I64(out.felled_dams.len() as i64),
            );
            root_props.insert(
                "wetland_pond_area_m2".into(),
                IrValue::F64(f64::from(last_snap.wetland_pond_area_m2)),
            );
            root_props.insert(
                "riparian_flora_count".into(),
                IrValue::I64(out.riparian_flora.len() as i64),
            );

            state.last_genesis_summary = Some(format!(
                "Epoch {}y: {} live trees | {} log dams | {:.1} m² pond | {} riparian anchors",
                years,
                live_trees,
                out.felled_dams.len(),
                last_snap.wetland_pond_area_m2,
                out.riparian_flora.len()
            ));

            commands.push(EditorCommand::InsertNode {
                node: IrNode {
                    id: root_id,
                    name: format!("GenesisEpochStand_{years}y_{}", state.tree_seed),
                    class_name: "GenesisEpochStand3D".into(),
                    parent: parent_id,
                    instance_scene: None,
                    properties: root_props,
                    groups: vec![
                        "world_forge".into(),
                        "genesis_epoch".into(),
                        "arbor_stand".into(),
                    ],
                },
            });

            for tree in out.trees.iter().filter(|t| t.alive).take(8) {
                let child_id = state.allocate_node_id();
                let mut props = BTreeMap::new();
                props.insert(
                    "position".into(),
                    IrValue::Vec3([
                        origin[0] + tree.position.x,
                        origin[1] + tree.position.y,
                        origin[2] + tree.position.z,
                    ]),
                );
                props.insert("species".into(), IrValue::String(tree.species.id().into()));
                props.insert("age_years".into(), IrValue::I64(i64::from(tree.age_years)));
                props.insert("height_m".into(), IrValue::F64(f64::from(tree.height_m)));
                props.insert(
                    "crown_radius_m".into(),
                    IrValue::F64(f64::from(tree.crown_radius_m)),
                );
                props.insert("is_riparian".into(), IrValue::Bool(tree.is_riparian));
                props.insert(
                    "stand_crown_hash".into(),
                    IrValue::I64(i64::from(tree.stand_envelope.compact_hash())),
                );
                commands.push(EditorCommand::InsertNode {
                    node: IrNode {
                        id: child_id,
                        name: format!("GenesisTree_{}_{}", tree.species.id(), tree.id),
                        class_name: "ArborStandTree3D".into(),
                        parent: Some(root_id),
                        instance_scene: None,
                        properties: props,
                        groups: vec![
                            "world_forge".into(),
                            "genesis_epoch".into(),
                            "arbor_flora".into(),
                        ],
                    },
                });
            }
            state.nanite_telemetry.packed_roots = state
                .nanite_telemetry
                .packed_roots
                .saturating_add(commands.len());
        }
        Err(err) => {
            root_props.insert("error".into(), IrValue::String(err.to_string()));
            state.last_genesis_summary = Some(format!("Epoch fallback: {err}"));
            commands.push(EditorCommand::InsertNode {
                node: IrNode {
                    id: root_id,
                    name: format!("GenesisEpochStand_{years}y_{}", state.tree_seed),
                    class_name: "GenesisEpochStand3D".into(),
                    parent: parent_id,
                    instance_scene: None,
                    properties: root_props,
                    groups: vec!["world_forge".into(), "genesis_epoch".into()],
                },
            });
        }
    }

    EditorCommand::Batch {
        label: format!("Genesis Epoch Preview ({years}y)"),
        commands,
    }
}

/// Generates a real procedural metropolis via [`run_city_sample_superiority_benchmark`], caches
/// the [`CitySampleSuperiorityReceipt`] in `state`, refreshes Nanite telemetry, and returns an
/// invertible [`EditorCommand::InsertNode`] creating the packed city root node.
#[must_use]
pub fn build_spawn_metropolis_command(
    state: &mut WorldForgeDockState,
    parent_id: Option<NodeId>,
) -> EditorCommand {
    let config = build_metropolis_config(state.city_extent_m, state.city_seed);
    let (_world, receipt) = run_city_sample_superiority_benchmark(config);
    let node_id = state.allocate_node_id();
    let vram_mb = receipt.vram.total_compressed_vram_bytes as f64 / (1024.0 * 1024.0);

    let mut properties = BTreeMap::new();
    properties.insert("position".into(), IrValue::Vec3(state.spawn_position));
    properties.insert("city_seed".into(), IrValue::I64(state.city_seed as i64));
    properties.insert(
        "city_extent_m".into(),
        IrValue::F64(f64::from(config.span_x_m)),
    );
    properties.insert("area_km2".into(), IrValue::F64(receipt.area_km2));
    properties.insert(
        "buildings".into(),
        IrValue::I64(i64::from(receipt.total_buildings)),
    );
    properties.insert("road_km".into(), IrValue::F64(receipt.total_road_km));
    properties.insert(
        "sidewalk_km".into(),
        IrValue::F64(receipt.total_sidewalk_km),
    );
    properties.insert(
        "intersections".into(),
        IrValue::I64(i64::from(receipt.total_intersections)),
    );
    properties.insert(
        "street_trees".into(),
        IrValue::I64(i64::from(receipt.total_street_trees)),
    );
    properties.insert(
        "packed_roots".into(),
        IrValue::I64(receipt.total_packed_root_instances as i64),
    );
    properties.insert(
        "virtual_expanded_parts".into(),
        IrValue::I64(receipt.total_virtual_expanded_parts as i64),
    );
    properties.insert(
        "virtual_triangles".into(),
        IrValue::I64(receipt.total_virtual_triangles as i64),
    );
    properties.insert(
        "compressed_vram_bytes".into(),
        IrValue::I64(receipt.vram.total_compressed_vram_bytes as i64),
    );
    properties.insert("compressed_vram_mb".into(), IrValue::F64(vram_mb));
    properties.insert("cook_time_ms".into(), IrValue::F64(receipt.cook_time_ms));
    properties.insert(
        "determinism_digest".into(),
        IrValue::String(format!("0x{:016x}", receipt.determinism_digest)),
    );
    properties.insert(
        "graph_connected".into(),
        IrValue::Bool(receipt.graph_connected),
    );
    properties.insert(
        "zero_road_lot_overlap".into(),
        IrValue::Bool(receipt.zero_road_lot_overlap),
    );

    // Refresh Nanite frame telemetry snapshot with the generated metropolis metrics.
    state.nanite_telemetry.compressed_vram_mb = vram_mb;
    state.nanite_telemetry.virtual_triangles = receipt.total_virtual_triangles;
    state.nanite_telemetry.packed_roots = receipt.total_packed_root_instances;

    state.last_city_receipt = Some(receipt);

    let node = IrNode {
        id: node_id,
        name: format!(
            "Metropolis_{}m_{:08x}",
            config.span_x_m.round() as u32,
            state.city_seed as u32
        ),
        class_name: "CitySampleMetropolis3D".into(),
        parent: parent_id,
        instance_scene: None,
        properties,
        groups: vec![
            "world_forge".into(),
            "city_sample".into(),
            "nanite_packed".into(),
        ],
    };

    EditorCommand::InsertNode { node }
}

/// Builds an invertible [`EditorCommand::InsertNode`] creating a Houdini narrow-band FLIP fluid
/// volume node configured with rheology, CSF surface tension, and dual-rest UV advection metadata.
#[must_use]
pub fn build_spawn_houdini_fluid_command(
    state: &WorldForgeDockState,
    parent_id: Option<NodeId>,
) -> EditorCommand {
    let preset = state.selected_fluid_preset();
    let slug = fluid_preset_slug(preset);
    let mut visc_cfg = ViscosityTensionConfig::from_preset(preset, [32, 32, 32], 0.25, 1.0 / 60.0);
    visc_cfg.surface_tension_sigma = state.surface_tension_sigma.max(0.0);

    let reseed_cfg = NarrowBandReseedConfig {
        narrow_band_width_cells: state.narrow_band_cells.clamp(0.5, 8.0),
        ..NarrowBandReseedConfig::default()
    };

    let dual_rest_cfg = DualRestAdvectConfig {
        cycle_period: state.dual_rest_cycle_sec.clamp(0.25, 10.0),
        ..DualRestAdvectConfig::default()
    };

    let node_idx = HOUDINI_FLUID_NODE_OFFSET
        .saturating_add(state.next_node_index)
        .saturating_add(state.fluid_preset_idx as u32);
    let node_id = NodeId::new(node_idx, 1).expect("generation 1 is non-zero");

    let mut properties = BTreeMap::new();
    properties.insert("position".into(), IrValue::Vec3(state.spawn_position));
    properties.insert("fluid_preset".into(), IrValue::String(slug.into()));
    properties.insert(
        "narrow_band_cells".into(),
        IrValue::F64(f64::from(reseed_cfg.narrow_band_width_cells)),
    );
    properties.insert(
        "narrow_band_width_m".into(),
        IrValue::F64(f64::from(reseed_cfg.narrow_band_width_m())),
    );
    properties.insert(
        "surface_tension_sigma".into(),
        IrValue::F64(f64::from(visc_cfg.surface_tension_sigma)),
    );
    properties.insert(
        "density_rho".into(),
        IrValue::F64(f64::from(visc_cfg.density_rho)),
    );
    properties.insert("mu_0".into(), IrValue::F64(f64::from(visc_cfg.mu_0)));
    properties.insert("mu_inf".into(), IrValue::F64(f64::from(visc_cfg.mu_inf)));
    properties.insert(
        "carreau_yasuda_n".into(),
        IrValue::F64(f64::from(visc_cfg.n_cy)),
    );
    properties.insert(
        "reference_temp_k".into(),
        IrValue::F64(f64::from(visc_cfg.t_ref)),
    );
    properties.insert(
        "dual_rest_cycle_sec".into(),
        IrValue::F64(f64::from(dual_rest_cfg.cycle_period)),
    );
    properties.insert(
        "curl_noise_strength".into(),
        IrValue::F64(f64::from(dual_rest_cfg.curl_strength)),
    );

    let node = IrNode {
        id: node_id,
        name: format!("HoudiniFluid_{slug}_{node_idx}"),
        class_name: "HoudiniFluidVolume3D".into(),
        parent: parent_id,
        instance_scene: None,
        properties,
        groups: vec![
            "world_forge".into(),
            "houdini_fluid".into(),
            "flip_narrow_band".into(),
        ],
    };

    EditorCommand::InsertNode { node }
}

/// Parses a natural-language world-authoring prompt deterministically in `< 20 ms`, updates
/// [`WorldForgeDockState`] parameters, and emits a clean batch of invertible [`EditorCommand`]s
/// along with a [`PromptWorldMutationReceipt`].
#[must_use]
pub fn build_prompt_world_mutation_commands(
    state: &mut WorldForgeDockState,
    prompt: &str,
    parent_id: Option<NodeId>,
) -> (Vec<EditorCommand>, PromptWorldMutationReceipt) {
    let t0 = std::time::Instant::now();
    let trimmed = prompt.trim();
    state.prompt_buffer = prompt.to_string();

    if trimmed.is_empty() {
        let receipt = PromptWorldMutationReceipt {
            prompt: prompt.to_string(),
            cook_time_ms: t0.elapsed().as_secs_f64() * 1_000.0,
            commands_emitted: 0,
            matched_species: None,
            matched_season: None,
            matched_maturity: None,
            matched_fluid_preset: None,
            city_extent_m: None,
            wet_asphalt_rain: false,
            waterfront_plaza: false,
            boulevard: false,
            summary: "Empty prompt — no EditorCommands emitted.".to_string(),
        };
        state.last_prompt_receipt = Some(receipt.clone());
        return (Vec::new(), receipt);
    }

    let lower = trimmed.to_ascii_lowercase();

    // 1. City / plaza / boulevard / waterfront parameters
    let wet_asphalt_rain = contains_any(
        &lower,
        &[
            "rain",
            "rain-slicked",
            "wet asphalt",
            "wet",
            "puddle",
            "storm",
            "drizzle",
            "slick",
        ],
    );
    let waterfront_plaza = contains_any(&lower, &["waterfront", "plaza", "promenade", "harbor"]);
    let boulevard = contains_any(&lower, &["boulevard", "avenue", "street", "road"]);
    let city_extent_m = if contains_any(&lower, &["4 km", "4km", "city sample", "metropolis"]) {
        Some(4_000.0)
    } else if contains_any(&lower, &["1 km", "1km", "downtown", "district"]) {
        Some(1_000.0)
    } else if waterfront_plaza
        || boulevard
        || wet_asphalt_rain
        || contains_any(&lower, &["block", "city", "urban"])
    {
        Some(500.0)
    } else {
        None
    };

    if let Some(extent_m) = city_extent_m {
        state.city_extent_m = extent_m;
    }

    // 2. Botanical tree species + seasonal / maturity hints
    let matched_species = if contains_any(&lower, &["willow"]) {
        Some(TreeSpeciesPreset::WeepingWillow)
    } else if contains_any(&lower, &["maple", "japanese"]) {
        Some(TreeSpeciesPreset::JapaneseMaple)
    } else if contains_any(&lower, &["palm", "coastal"]) {
        Some(TreeSpeciesPreset::CoastalPalm)
    } else if contains_any(&lower, &["pine", "alpine", "conifer", "spruce"]) {
        Some(TreeSpeciesPreset::AlpinePine)
    } else if contains_any(&lower, &["oak", "grove", "tree", "forest"]) {
        Some(TreeSpeciesPreset::UrbanStreetOak)
    } else {
        None
    };

    let matched_season = if contains_any(&lower, &["autumn", "fall"]) {
        Some("autumn".to_string())
    } else if contains_any(&lower, &["spring", "blossom"]) {
        Some("spring".to_string())
    } else if contains_any(&lower, &["winter", "snow", "frost"]) {
        Some("winter".to_string())
    } else if contains_any(&lower, &["summer"]) {
        Some("summer".to_string())
    } else {
        None
    };

    let (matched_maturity, maturity_scale) = if contains_any(&lower, &["sapling", "young"]) {
        (Some("sapling".to_string()), Some(0.55_f32))
    } else if contains_any(&lower, &["ancient", "old", "giant"]) {
        (Some("ancient".to_string()), Some(1.65_f32))
    } else if contains_any(&lower, &["mature", "grove"]) {
        (Some("mature".to_string()), Some(1.20_f32))
    } else {
        (None, None)
    };

    if let Some(species) = matched_species {
        state.selected_species = species;
    }
    if let Some(scale) = maturity_scale {
        state.tree_scale = scale;
    }

    // 3. Houdini fluid preset (check viscous/lava/mud before generic water/stream keywords)
    let matched_fluid = if contains_any(&lower, &["lava", "molten", "magma", "volcanic"]) {
        Some((2usize, ViscosityPreset::MoltenLava))
    } else if contains_any(&lower, &["honey", "syrup", "amber"]) {
        Some((1usize, ViscosityPreset::Honey))
    } else if contains_any(&lower, &["mud", "slurry", "swamp", "bog"]) {
        Some((3usize, ViscosityPreset::WetMud))
    } else if contains_any(
        &lower,
        &[
            "water",
            "waterfront",
            "river",
            "stream",
            "fountain",
            "canal",
            "rain",
            "puddle",
        ],
    ) {
        Some((0usize, ViscosityPreset::Water))
    } else {
        None
    };

    if let Some((idx, _)) = matched_fluid {
        state.select_fluid_preset(idx);
    }

    // 4. Emit deterministic EditorCommands in < 20 ms
    let mut commands = Vec::new();
    let mut summary_parts = Vec::new();

    if let Some(extent_m) = city_extent_m {
        let config = build_metropolis_config(extent_m, state.city_seed);
        let node_id = state.allocate_node_id();
        let mut properties = BTreeMap::new();
        properties.insert("position".into(), IrValue::Vec3(state.spawn_position));
        properties.insert("city_seed".into(), IrValue::I64(state.city_seed as i64));
        properties.insert(
            "city_extent_m".into(),
            IrValue::F64(f64::from(config.span_x_m)),
        );
        properties.insert("blocks_x".into(), IrValue::I64(i64::from(config.blocks_x)));
        properties.insert("blocks_z".into(), IrValue::I64(i64::from(config.blocks_z)));
        properties.insert("wet_asphalt".into(), IrValue::Bool(wet_asphalt_rain));
        properties.insert("rain_enabled".into(), IrValue::Bool(wet_asphalt_rain));
        properties.insert("waterfront_plaza".into(), IrValue::Bool(waterfront_plaza));
        properties.insert("boulevard".into(), IrValue::Bool(boulevard));
        properties.insert("prompt_authored".into(), IrValue::Bool(true));
        properties.insert("prompt_source".into(), IrValue::String(trimmed.to_string()));

        let node = IrNode {
            id: node_id,
            name: format!(
                "PromptCityBlock_{}m_{}",
                config.span_x_m.round() as u32,
                node_id.index
            ),
            class_name: "CitySampleMetropolis3D".into(),
            parent: parent_id,
            instance_scene: None,
            properties,
            groups: vec![
                "world_forge".into(),
                "city_sample".into(),
                "prompt_authored".into(),
            ],
        };
        commands.push(EditorCommand::InsertNode { node });
        summary_parts.push(format!(
            "City({:.0}m{}{}{})",
            extent_m,
            if waterfront_plaza {
                ", waterfront plaza"
            } else {
                ""
            },
            if boulevard { ", boulevard" } else { "" },
            if wet_asphalt_rain {
                ", wet asphalt/rain"
            } else {
                ""
            }
        ));
    }

    if let Some(species) = matched_species {
        let mut cmd = build_spawn_botanical_tree_command(state, parent_id);
        if let EditorCommand::InsertNode { ref mut node } = cmd {
            if let Some(ref season) = matched_season {
                node.properties
                    .insert("season".into(), IrValue::String(season.clone()));
            }
            if let Some(ref maturity) = matched_maturity {
                node.properties
                    .insert("maturity".into(), IrValue::String(maturity.clone()));
            }
            node.properties
                .insert("prompt_authored".into(), IrValue::Bool(true));
            node.groups.push("prompt_authored".into());
        }
        commands.push(cmd);
        summary_parts.push(format!(
            "Tree({}{}{})",
            tree_species_label(species),
            matched_season
                .as_deref()
                .map(|s| format!(", {s}"))
                .unwrap_or_default(),
            matched_maturity
                .as_deref()
                .map(|m| format!(", {m}"))
                .unwrap_or_default(),
        ));
    }

    if let Some((_, preset)) = matched_fluid {
        let mut cmd = build_spawn_houdini_fluid_command(state, parent_id);
        state.next_node_index = state.next_node_index.saturating_add(1);
        if let EditorCommand::InsertNode { ref mut node } = cmd {
            node.properties
                .insert("prompt_authored".into(), IrValue::Bool(true));
            node.groups.push("prompt_authored".into());
        }
        commands.push(cmd);
        summary_parts.push(format!("Fluid({})", fluid_preset_label(preset)));
    }

    // Fallback: if a non-empty prompt had no recognized keywords, spawn the active botanical preset
    // with the prompt attached so the user always gets an immediate Undo/Redo-capable mutation.
    if commands.is_empty() {
        let mut cmd = build_spawn_botanical_tree_command(state, parent_id);
        if let EditorCommand::InsertNode { ref mut node } = cmd {
            node.properties
                .insert("prompt_authored".into(), IrValue::Bool(true));
            node.properties
                .insert("prompt_source".into(), IrValue::String(trimmed.to_string()));
            node.groups.push("prompt_authored".into());
        }
        commands.push(cmd);
        summary_parts.push(format!(
            "FallbackTree({})",
            tree_species_label(state.selected_species)
        ));
    }

    let cook_time_ms = t0.elapsed().as_secs_f64() * 1_000.0;
    let receipt = PromptWorldMutationReceipt {
        prompt: trimmed.to_string(),
        cook_time_ms,
        commands_emitted: commands.len(),
        matched_species,
        matched_season,
        matched_maturity,
        matched_fluid_preset: matched_fluid.map(|(_, preset)| preset),
        city_extent_m,
        wet_asphalt_rain,
        waterfront_plaza,
        boulevard,
        summary: summary_parts.join(" + "),
    };
    state.last_prompt_receipt = Some(receipt.clone());
    (commands, receipt)
}

fn contains_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|needle| haystack.contains(needle))
}

// ============================================================================
// 3. Interactive egui Studio Dock Renderer ("Studio Obsidian & Chroma")
// ============================================================================

/// Renders the interactive WorldForge Studio Dock inside `ui`, dispatching all scene mutations
/// strictly through [`ForeplayEditorApp::execute_command`].
pub fn show_world_forge_dock(
    ui: &mut Ui,
    app: &mut ForeplayEditorApp,
    state: &mut WorldForgeDockState,
) {
    state.sync_allocator_with_scene(app);

    // Header strip with Undo/Redo & Scene Node Count
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new("WorldForge Studio")
                .strong()
                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
        );
        ui.colored_label(
            STUDIO_OBSIDIAN_TEXT_MUTED,
            "| Nanite • City Sample Metropolis • Botanical PCG • Houdini FLIP",
        );

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.small_button("Redo").clicked() {
                app.redo();
            }
            if ui.small_button("Undo").clicked() {
                app.undo();
            }
            ui.colored_label(
                CHROMA_MINT_UI,
                format!("Scene Nodes: {}", app.session.tree.active_scene.nodes.len()),
            );
        });
    });

    if let Some(msg) = state.status_message.clone() {
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(RichText::new(msg).small().color(COLOR_SUCCESS_GREEN));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("Dismiss").clicked() {
                    state.status_message = None;
                }
            });
        });
    }

    ui.add_space(6.0);
    draw_nanite_telemetry_strip(ui, &state.nanite_telemetry);
    ui.add_space(6.0);
    ui.separator();

    let parent_id = app.selected_node;

    ScrollArea::vertical()
        .id_salt("world_forge_dock_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            if let Some(recipe) = super::hornbeam::show(ui, app, &mut state.hornbeam) {
                let parent = parent_id.and_then(|id| {
                    let node = app.session.tree.active_scene.nodes.get(&id)?;
                    if node.class_name == foreplay_ir::flora_recipe::FLORA_TREE_CLASS {
                        node.parent
                    } else {
                        Some(id)
                    }
                });
                let id = state.allocate_node_id();
                match super::hornbeam::insert_command(
                    &recipe,
                    id,
                    parent,
                    state.spawn_position,
                    state.tree_scale.clamp(0.05, 100.0),
                ) {
                    Ok(command) => {
                        app.execute_command(command);
                        app.selected_node = Some(id);
                    }
                    Err(error) => state.status_message = Some(error),
                }
            }
            ui.add_space(8.0);
            super::hornbeam::show_patch(ui, app, &mut state.hornbeam);
            draw_live_prompt_section(ui, app, state, parent_id);
            ui.add_space(8.0);
            draw_botanical_tree_section(ui, app, state, parent_id);
            ui.add_space(8.0);
            draw_metropolis_section(ui, app, state, parent_id);
            ui.add_space(8.0);
            draw_houdini_fluid_section(ui, app, state, parent_id);
        });
}

fn draw_live_prompt_section(
    ui: &mut Ui,
    app: &mut ForeplayEditorApp,
    state: &mut WorldForgeDockState,
    parent_id: Option<NodeId>,
) {
    Frame::new()
        .fill(STUDIO_OBSIDIAN_CARD)
        .stroke(Stroke::new(1.0, STUDIO_OBSIDIAN_BORDER))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("Live Prompt World Mutator (< 20 ms)")
                        .strong()
                        .color(CHROMA_MINT_UI),
                );
                ui.colored_label(
                    STUDIO_OBSIDIAN_TEXT_MUTED,
                    "Deterministic NL-to-EditorCommand • Full Undo/Redo",
                );
            });

            ui.add_space(4.0);
            let mut apply_requested = false;
            ui.horizontal(|ui| {
                let response = ui.add_sized(
                    [ui.available_width() - 104.0, 22.0],
                    egui::TextEdit::singleline(&mut state.prompt_buffer).hint_text(
                        "e.g. replace this block with a waterfront plaza, weeping willows, and a rain-slicked boulevard",
                    ),
                );
                if response.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                    apply_requested = true;
                }
                if ui.button("Apply Prompt").clicked() {
                    apply_requested = true;
                }
            });

            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                ui.colored_label(STUDIO_OBSIDIAN_TEXT_MUTED, "Presets:");
                if ui.small_button("Waterfront Plaza + Willows").clicked() {
                    state.prompt_buffer = "replace this block with a waterfront plaza, weeping willows, and a rain-slicked boulevard".to_string();
                }
                if ui.small_button("Autumn Maple + Lava").clicked() {
                    state.prompt_buffer =
                        "autumn japanese maple grove with molten lava stream".to_string();
                }
                if ui.small_button("Downtown + Coastal Palms").clicked() {
                    state.prompt_buffer = "downtown city sample with coastal palms".to_string();
                }
            });

            if apply_requested {
                let prompt = state.prompt_buffer.clone();
                let (commands, receipt) =
                    build_prompt_world_mutation_commands(state, &prompt, parent_id);
                let mut last_id = None;
                for cmd in commands {
                    if let EditorCommand::InsertNode { ref node } = cmd {
                        last_id = Some(node.id);
                    }
                    app.execute_command(cmd);
                }
                if let Some(id) = last_id {
                    app.selected_node = Some(id);
                }
                state.status_message = Some(format!(
                    "Prompt applied in {:.2} ms ({} cmds): {}",
                    receipt.cook_time_ms, receipt.commands_emitted, receipt.summary
                ));
            }

            if let Some(receipt) = &state.last_prompt_receipt {
                ui.add_space(4.0);
                ui.separator();
                ui.horizontal_wrapped(|ui| {
                    ui.colored_label(
                        COLOR_SUCCESS_GREEN,
                        format!(
                            "Cook: {:.2} ms | Commands: {}",
                            receipt.cook_time_ms, receipt.commands_emitted
                        ),
                    );
                    ui.separator();
                    ui.colored_label(STUDIO_OBSIDIAN_TEXT_NORMAL, &receipt.summary);
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("Redo").clicked() {
                            app.redo();
                        }
                        if ui.small_button("Undo").clicked() {
                            app.undo();
                        }
                    });
                });
            }
        });
}

fn draw_nanite_telemetry_strip(ui: &mut Ui, telemetry: &NaniteFrameTelemetrySnapshot) {
    Frame::new()
        .fill(STUDIO_OBSIDIAN_PANEL)
        .stroke(Stroke::new(1.0, STUDIO_OBSIDIAN_BORDER))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("Nanite Frame Telemetry")
                        .strong()
                        .color(CHROMA_VIOLET_ANIM),
                );
                ui.separator();
                ui.colored_label(
                    CHROMA_CYAN_2D,
                    format!("Compressed VRAM: {:.2} MB", telemetry.compressed_vram_mb),
                );
                ui.separator();
                ui.colored_label(
                    CHROMA_GOLD_POLYAMOUR,
                    format!(
                        "Virtual Tris: {:.2}M ({})",
                        telemetry.virtual_triangles as f64 / 1_000_000.0,
                        telemetry.virtual_triangles
                    ),
                );
                ui.separator();
                ui.colored_label(
                    CHROMA_MINT_UI,
                    format!("Packed Roots: {}", telemetry.packed_roots),
                );
            });

            ui.add_space(4.0);
            let hit_rate = telemetry.vsm_cache_hit_rate.clamp(0.0, 1.0);
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("VSM Cache Hit Rate")
                        .small()
                        .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                );
                ui.add(
                    ProgressBar::new(hit_rate)
                        .desired_width(180.0)
                        .text(format!("{:.1}%", hit_rate * 100.0)),
                );
            });
        });
}

fn draw_botanical_tree_section(
    ui: &mut Ui,
    app: &mut ForeplayEditorApp,
    state: &mut WorldForgeDockState,
    parent_id: Option<NodeId>,
) {
    Frame::new()
        .fill(STUDIO_OBSIDIAN_CARD)
        .stroke(Stroke::new(1.0, STUDIO_OBSIDIAN_BORDER))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("Botanical PCG Trees")
                        .strong()
                        .color(CHROMA_EMERALD_THREEJS),
                );
                ui.colored_label(
                    STUDIO_OBSIDIAN_TEXT_MUTED,
                    "da Vinci Pipe Model • Dual-Surface Nanite • Baked GPU Wind",
                );
            });

            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                for species in TreeSpeciesPreset::ALL {
                    let selected = state.selected_species == species;
                    if ui
                        .selectable_label(selected, tree_species_label(species))
                        .clicked()
                    {
                        state.selected_species = species;
                    }
                }
            });

            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                ui.label("Planet:");
                for preset in ArborPlanetPreset::ALL {
                    let selected = state.arbor_planet_preset == preset;
                    if ui.selectable_label(selected, preset.label()).clicked() {
                        state.arbor_planet_preset = preset;
                    }
                }
                ui.separator();
                ui.label("Maturity:");
                ui.add(Slider::new(&mut state.arbor_maturity, 0.15..=1.0));
                ui.label("Shyness R:");
                ui.add(Slider::new(&mut state.arbor_crown_radius_m, 2.0..=14.0).suffix(" m"));
            });

            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                ui.label("Seed:");
                ui.add(DragValue::new(&mut state.tree_seed).speed(1));
                if ui.small_button("Next Seed").clicked() {
                    state.tree_seed = state.tree_seed.wrapping_add(1);
                }
                ui.separator();
                ui.label("Scale:");
                ui.add(Slider::new(&mut state.tree_scale, 0.25..=3.0).suffix("x"));
            });

            ui.horizontal_wrapped(|ui| {
                ui.label("Spawn Position (m):");
                ui.add(
                    DragValue::new(&mut state.spawn_position[0])
                        .speed(0.5)
                        .prefix("X: "),
                );
                ui.add(
                    DragValue::new(&mut state.spawn_position[1])
                        .speed(0.5)
                        .prefix("Y: "),
                );
                ui.add(
                    DragValue::new(&mut state.spawn_position[2])
                        .speed(0.5)
                        .prefix("Z: "),
                );

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("Spawn Botanical Tree").clicked() {
                        let cmd = build_spawn_botanical_tree_command(state, parent_id);
                        if let EditorCommand::InsertNode { ref node } = cmd {
                            app.selected_node = Some(node.id);
                            state.status_message = Some(format!(
                                "Spawned {} via EditorCommand",
                                node.name
                            ));
                        }
                        app.execute_command(cmd);
                    }
                    if ui
                        .button("Genesis 100y")
                        .on_hover_text("Simulate 100-year Genesis Epoch & emit EditorCommand::Batch")
                        .clicked()
                    {
                        state.genesis_epoch_years = 100;
                        let cmd = build_genesis_epoch_preview_command(state, parent_id);
                        if let EditorCommand::Batch {
                            ref commands, ..
                        } = cmd
                            && let Some(EditorCommand::InsertNode { node }) = commands.first()
                        {
                            app.selected_node = Some(node.id);
                        }
                        state.status_message = state.last_genesis_summary.clone();
                        app.execute_command(cmd);
                    }
                    if ui
                        .button("Genesis 25y")
                        .on_hover_text("Simulate 25-year Genesis Epoch & emit EditorCommand::Batch")
                        .clicked()
                    {
                        state.genesis_epoch_years = 25;
                        let cmd = build_genesis_epoch_preview_command(state, parent_id);
                        if let EditorCommand::Batch {
                            ref commands, ..
                        } = cmd
                            && let Some(EditorCommand::InsertNode { node }) = commands.first()
                        {
                            app.selected_node = Some(node.id);
                        }
                        state.status_message = state.last_genesis_summary.clone();
                        app.execute_command(cmd);
                    }
                });
            });

            if let Some(modes) = &state.last_koopman_modes {
                ui.colored_label(
                    CHROMA_MINT_UI,
                    format!(
                        "Koopman64: ω0={:.2} rad/s | wind=[{:.2}, {:.2}] | hue={:+.0}° | snow_droop={:.2}",
                        modes.mode_omega[0],
                        modes.wind_dir_xz[0],
                        modes.wind_dir_xz[1],
                        modes.seasonal_hue_shift_deg,
                        modes.snow_droop
                    ),
                );
            }
            if let Some(genesis_summary) = &state.last_genesis_summary {
                ui.colored_label(CHROMA_GOLD_POLYAMOUR, genesis_summary);
            }

            if let Some(stats) = &state.last_tree_stats {
                ui.add_space(4.0);
                ui.separator();
                ui.horizontal_wrapped(|ui| {
                    ui.colored_label(
                        STUDIO_OBSIDIAN_TEXT_NORMAL,
                        format!(
                            "Bark: {} tris | Canopy: {} tris | Branches: {} | Cards: {}",
                            stats.bark_triangle_count,
                            stats.canopy_triangle_count,
                            stats.branch_count,
                            stats.leaf_card_count
                        ),
                    );
                    ui.separator();
                    ui.colored_label(
                        CHROMA_CYAN_2D,
                        format!(
                            "Full12B: {:.1} KB | Hash: 0x{:016x}",
                            stats.estimated_nanite_full12b_bytes as f64 / 1024.0,
                            stats.deterministic_hash
                        ),
                    );
                });
            }
        });
}

fn draw_metropolis_section(
    ui: &mut Ui,
    app: &mut ForeplayEditorApp,
    state: &mut WorldForgeDockState,
    parent_id: Option<NodeId>,
) {
    Frame::new()
        .fill(STUDIO_OBSIDIAN_CARD)
        .stroke(Stroke::new(1.0, STUDIO_OBSIDIAN_BORDER))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("City Sample Metropolis")
                        .strong()
                        .color(CHROMA_GOLD_POLYAMOUR),
                );
                ui.colored_label(
                    STUDIO_OBSIDIAN_TEXT_MUTED,
                    "64B Packed Primitives • 4-Tier Roads • Procedural Skyscrapers",
                );
            });

            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                ui.label("City Seed:");
                ui.add(DragValue::new(&mut state.city_seed).speed(1));
                ui.separator();
                ui.label("Extent:");
                ui.add(Slider::new(&mut state.city_extent_m, 250.0..=4_000.0).suffix(" m"));
            });

            ui.horizontal_wrapped(|ui| {
                if ui.small_button("500 m Preview").clicked() {
                    state.city_extent_m = 500.0;
                }
                if ui.small_button("1 km District").clicked() {
                    state.city_extent_m = 1_000.0;
                }
                if ui.small_button("4 km City Sample").clicked() {
                    state.city_extent_m = 4_000.0;
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("Spawn Metropolis").clicked() {
                        let cmd = build_spawn_metropolis_command(state, parent_id);
                        if let EditorCommand::InsertNode { ref node } = cmd {
                            app.selected_node = Some(node.id);
                            state.status_message = Some(format!(
                                "Spawned {} via EditorCommand",
                                node.name
                            ));
                        }
                        app.execute_command(cmd);
                    }
                });
            });

            if let Some(receipt) = &state.last_city_receipt {
                ui.add_space(4.0);
                ui.separator();
                ui.horizontal_wrapped(|ui| {
                    ui.colored_label(
                        STUDIO_OBSIDIAN_TEXT_NORMAL,
                        format!(
                            "Buildings: {} | Roads: {:.1} km | Street Trees: {} | Packed Roots: {}",
                            receipt.total_buildings,
                            receipt.total_road_km,
                            receipt.total_street_trees,
                            receipt.total_packed_root_instances
                        ),
                    );
                });
                ui.horizontal_wrapped(|ui| {
                    ui.colored_label(
                        CHROMA_CYAN_2D,
                        format!(
                            "4K VRAM: {:.2} MB | Virtual Tris: {:.2}M | Cook: {:.1} ms | Digest: 0x{:016x}",
                            receipt.vram.total_compressed_vram_bytes as f64 / (1024.0 * 1024.0),
                            receipt.total_virtual_triangles as f64 / 1_000_000.0,
                            receipt.cook_time_ms,
                            receipt.determinism_digest
                        ),
                    );
                });
            }
        });
}

fn draw_houdini_fluid_section(
    ui: &mut Ui,
    app: &mut ForeplayEditorApp,
    state: &mut WorldForgeDockState,
    parent_id: Option<NodeId>,
) {
    Frame::new()
        .fill(STUDIO_OBSIDIAN_CARD)
        .stroke(Stroke::new(1.0, STUDIO_OBSIDIAN_BORDER))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("Houdini FLIP Fluids")
                        .strong()
                        .color(CHROMA_CYAN_2D),
                );
                ui.colored_label(
                    STUDIO_OBSIDIAN_TEXT_MUTED,
                    "Narrow-Band Reseeding • Carreau-Yasuda Viscosity • Dual-Rest UVs",
                );
            });

            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                for (idx, preset) in HOUDINI_FLUID_PRESETS.iter().copied().enumerate() {
                    let selected = state.fluid_preset_idx == idx;
                    if ui
                        .selectable_label(selected, fluid_preset_label(preset))
                        .clicked()
                    {
                        state.select_fluid_preset(idx);
                    }
                }
            });

            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                ui.label("Narrow Band:");
                ui.add(Slider::new(&mut state.narrow_band_cells, 0.5..=6.0).suffix(" cells"));
                ui.separator();
                ui.label("Surface Tension σ:");
                ui.add(
                    DragValue::new(&mut state.surface_tension_sigma)
                        .speed(0.005)
                        .range(0.0..=2.0)
                        .suffix(" N/m"),
                );
            });

            ui.horizontal_wrapped(|ui| {
                ui.label("Dual-Rest Cycle:");
                ui.add(Slider::new(&mut state.dual_rest_cycle_sec, 0.5..=8.0).suffix(" s"));

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("Spawn Houdini Fluid Volume").clicked() {
                        let cmd = build_spawn_houdini_fluid_command(state, parent_id);
                        state.next_node_index = state.next_node_index.saturating_add(1);
                        if let EditorCommand::InsertNode { ref node } = cmd {
                            app.selected_node = Some(node.id);
                            state.status_message = Some(format!(
                                "Spawned {} via EditorCommand",
                                node.name
                            ));
                        }
                        app.execute_command(cmd);
                    }
                });
            });

            let preset_cfg = ViscosityTensionConfig::from_preset(
                state.selected_fluid_preset(),
                [32, 32, 32],
                0.25,
                1.0 / 60.0,
            );
            ui.add_space(2.0);
            ui.colored_label(
                STUDIO_OBSIDIAN_TEXT_MUTED,
                format!(
                    "Rheology: ρ = {:.0} kg/m³ | μ₀ = {:.3} Pa·s | μ_∞ = {:.3} Pa·s | n = {:.2} | T₀ = {:.1} K",
                    preset_cfg.density_rho,
                    preset_cfg.mu_0,
                    preset_cfg.mu_inf,
                    preset_cfg.n_cy,
                    preset_cfg.t_ref
                ),
            );
        });
}

// ============================================================================
// 4. Unit Tests (Pure EditorCommand Mutation, Undo/Redo & Deterministic Stats)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_harness::HarnessSession;
    use foreplay_ir::IrScene;

    #[test]
    fn spawn_botanical_tree_via_editor_command_supports_undo_redo_and_deterministic_stats() {
        let mut session = HarnessSession::new(IrScene::new("WorldForgeTreeTest"));
        let mut state = WorldForgeDockState {
            selected_species: TreeSpeciesPreset::JapaneseMaple,
            tree_seed: 1337,
            tree_scale: 1.5,
            spawn_position: [12.0, 0.0, -8.5],
            ..WorldForgeDockState::default()
        };

        let initial_nodes = session.tree.active_scene.nodes.len();
        let cmd = build_spawn_botanical_tree_command(&mut state, None);
        let node_id = match &cmd {
            EditorCommand::InsertNode { node } => node.id,
            other => panic!("expected InsertNode, got {other:?}"),
        };

        let stats = state
            .last_tree_stats
            .clone()
            .expect("tree stats must be cached");
        assert!(stats.bark_triangle_count > 0);
        assert!(stats.canopy_triangle_count > 0);
        assert!(stats.estimated_nanite_full12b_bytes > 0);
        assert_ne!(stats.deterministic_hash, 0);

        // Execute via HarnessSession (strict EditorCommand path).
        session.execute(cmd).expect("insert botanical tree");
        assert_eq!(session.tree.active_scene.nodes.len(), initial_nodes + 1);

        let inserted = session
            .tree
            .active_scene
            .nodes
            .get(&node_id)
            .expect("tree node present");
        assert_eq!(inserted.class_name, "BotanicalTree3D");
        assert_eq!(
            inserted.properties.get("species"),
            Some(&IrValue::String("japanese_maple".into()))
        );
        assert_eq!(inserted.properties.get("seed"), Some(&IrValue::I64(1337)));
        assert_eq!(
            inserted.properties.get("bark_tris"),
            Some(&IrValue::I64(stats.bark_triangle_count as i64))
        );
        assert_eq!(
            inserted.properties.get("canopy_tris"),
            Some(&IrValue::I64(stats.canopy_triangle_count as i64))
        );
        assert_eq!(
            inserted.properties.get("vram_full12b_bytes"),
            Some(&IrValue::I64(stats.estimated_nanite_full12b_bytes as i64))
        );
        assert_eq!(
            inserted.properties.get("deterministic_hash"),
            Some(&IrValue::String(format!(
                "0x{:016x}",
                stats.deterministic_hash
            )))
        );
        assert_eq!(
            inserted.properties.get("wind_hierarchy_baked"),
            Some(&IrValue::Bool(true))
        );

        // Verify exact determinism on a second independent state with the same seed/species.
        let mut state_b = WorldForgeDockState {
            selected_species: TreeSpeciesPreset::JapaneseMaple,
            tree_seed: 1337,
            tree_scale: 1.5,
            spawn_position: [12.0, 0.0, -8.5],
            ..WorldForgeDockState::default()
        };
        let _cmd_b = build_spawn_botanical_tree_command(&mut state_b, None);
        assert_eq!(state_b.last_tree_stats, Some(stats));

        // Full Undo / Redo round-trip.
        assert_eq!(session.undo().expect("undo tree"), true);
        assert_eq!(session.tree.active_scene.nodes.len(), initial_nodes);
        assert!(!session.tree.active_scene.nodes.contains_key(&node_id));

        assert_eq!(session.redo().expect("redo tree"), true);
        assert_eq!(session.tree.active_scene.nodes.len(), initial_nodes + 1);
        assert!(session.tree.active_scene.nodes.contains_key(&node_id));
    }

    #[test]
    fn spawn_metropolis_via_editor_command_supports_undo_redo_and_populates_receipt() {
        let mut session = HarnessSession::new(IrScene::new("WorldForgeMetropolisTest"));
        let mut state = WorldForgeDockState {
            city_seed: 0xBEEF_CAFE_0001,
            city_extent_m: 500.0,
            ..WorldForgeDockState::default()
        };

        let initial_nodes = session.tree.active_scene.nodes.len();
        let cmd = build_spawn_metropolis_command(&mut state, None);
        let node_id = match &cmd {
            EditorCommand::InsertNode { node } => node.id,
            other => panic!("expected InsertNode, got {other:?}"),
        };

        let receipt = state
            .last_city_receipt
            .clone()
            .expect("city receipt must be cached");
        assert!(receipt.total_buildings > 0);
        assert!(receipt.total_road_km > 0.0);
        assert!(receipt.total_packed_root_instances > 0);
        assert!(receipt.total_virtual_triangles > 0);
        assert!(receipt.graph_connected);
        assert!(receipt.zero_road_lot_overlap);
        assert_eq!(
            state.nanite_telemetry.packed_roots,
            receipt.total_packed_root_instances
        );
        assert_eq!(
            state.nanite_telemetry.virtual_triangles,
            receipt.total_virtual_triangles
        );
        assert!(state.nanite_telemetry.compressed_vram_mb > 0.0);

        session.execute(cmd).expect("insert metropolis");
        assert_eq!(session.tree.active_scene.nodes.len(), initial_nodes + 1);

        let inserted = session
            .tree
            .active_scene
            .nodes
            .get(&node_id)
            .expect("metropolis node present");
        assert_eq!(inserted.class_name, "CitySampleMetropolis3D");
        assert_eq!(
            inserted.properties.get("buildings"),
            Some(&IrValue::I64(i64::from(receipt.total_buildings)))
        );
        assert_eq!(
            inserted.properties.get("packed_roots"),
            Some(&IrValue::I64(receipt.total_packed_root_instances as i64))
        );
        assert_eq!(
            inserted.properties.get("street_trees"),
            Some(&IrValue::I64(i64::from(receipt.total_street_trees)))
        );
        assert_eq!(
            inserted.properties.get("determinism_digest"),
            Some(&IrValue::String(format!(
                "0x{:016x}",
                receipt.determinism_digest
            )))
        );

        // Deterministic digest check with identical seed & extent.
        let mut state_b = WorldForgeDockState {
            city_seed: 0xBEEF_CAFE_0001,
            city_extent_m: 500.0,
            ..WorldForgeDockState::default()
        };
        let _cmd_b = build_spawn_metropolis_command(&mut state_b, None);
        let receipt_b = state_b.last_city_receipt.expect("second receipt");
        assert_eq!(receipt_b.determinism_digest, receipt.determinism_digest);
        assert_eq!(receipt_b.total_buildings, receipt.total_buildings);
        assert_eq!(
            receipt_b.total_packed_root_instances,
            receipt.total_packed_root_instances
        );

        // Full Undo / Redo round-trip.
        assert_eq!(session.undo().expect("undo metropolis"), true);
        assert_eq!(session.tree.active_scene.nodes.len(), initial_nodes);

        assert_eq!(session.redo().expect("redo metropolis"), true);
        assert_eq!(session.tree.active_scene.nodes.len(), initial_nodes + 1);
        assert!(session.tree.active_scene.nodes.contains_key(&node_id));
    }

    #[test]
    fn spawn_houdini_fluid_via_editor_command_supports_undo_redo_and_presets() {
        let mut session = HarnessSession::new(IrScene::new("WorldForgeFluidTest"));
        let mut state = WorldForgeDockState::default();
        state.select_fluid_preset(2); // MoltenLava
        state.narrow_band_cells = 3.5;
        state.dual_rest_cycle_sec = 4.0;
        state.spawn_position = [0.0, 2.5, 4.0];

        let initial_nodes = session.tree.active_scene.nodes.len();
        let cmd = build_spawn_houdini_fluid_command(&state, None);
        let node_id = match &cmd {
            EditorCommand::InsertNode { node } => node.id,
            other => panic!("expected InsertNode, got {other:?}"),
        };

        session.execute(cmd).expect("insert houdini fluid");
        assert_eq!(session.tree.active_scene.nodes.len(), initial_nodes + 1);

        let inserted = session
            .tree
            .active_scene
            .nodes
            .get(&node_id)
            .expect("fluid node present");
        assert_eq!(inserted.class_name, "HoudiniFluidVolume3D");
        assert_eq!(
            inserted.properties.get("fluid_preset"),
            Some(&IrValue::String("molten_lava".into()))
        );
        assert_eq!(
            inserted.properties.get("narrow_band_cells"),
            Some(&IrValue::F64(3.5))
        );
        assert_eq!(
            inserted.properties.get("dual_rest_cycle_sec"),
            Some(&IrValue::F64(4.0))
        );
        assert_eq!(
            inserted.properties.get("surface_tension_sigma"),
            Some(&IrValue::F64(f64::from(0.35_f32)))
        );
        assert_eq!(inserted.properties.get("mu_0"), Some(&IrValue::F64(120.0)));

        // Full Undo / Redo round-trip.
        assert_eq!(session.undo().expect("undo fluid"), true);
        assert_eq!(session.tree.active_scene.nodes.len(), initial_nodes);

        assert_eq!(session.redo().expect("redo fluid"), true);
        assert_eq!(session.tree.active_scene.nodes.len(), initial_nodes + 1);
        assert!(session.tree.active_scene.nodes.contains_key(&node_id));
    }

    #[test]
    fn world_forge_all_three_spawns_coexist_and_serialize_cleanly() {
        let mut session = HarnessSession::new(IrScene::new("WorldForgeCombinedTest"));
        let mut state = WorldForgeDockState::default();

        let tree_cmd = build_spawn_botanical_tree_command(&mut state, None);
        let city_cmd = build_spawn_metropolis_command(&mut state, None);
        let fluid_cmd = build_spawn_houdini_fluid_command(&state, None);

        session.execute(tree_cmd).expect("tree");
        session.execute(city_cmd).expect("city");
        session.execute(fluid_cmd).expect("fluid");
        assert_eq!(session.tree.active_scene.nodes.len(), 3);

        // Ensure state round-trips via serde_json cleanly.
        let json = serde_json::to_string(&state).expect("serialize dock state");
        let restored: WorldForgeDockState =
            serde_json::from_str(&json).expect("deserialize dock state");
        assert_eq!(restored.selected_species, state.selected_species);
        assert_eq!(restored.tree_seed, state.tree_seed);
        assert_eq!(restored.city_extent_m, state.city_extent_m);
        assert_eq!(restored.last_tree_stats, state.last_tree_stats);
        assert!(restored.last_city_receipt.is_none());

        // Undo all 3 in reverse order.
        assert_eq!(session.undo().expect("undo 3"), true);
        assert_eq!(session.undo().expect("undo 2"), true);
        assert_eq!(session.undo().expect("undo 1"), true);
        assert_eq!(session.tree.active_scene.nodes.len(), 0);

        // Redo all 3.
        assert_eq!(session.redo().expect("redo 1"), true);
        assert_eq!(session.redo().expect("redo 2"), true);
        assert_eq!(session.redo().expect("redo 3"), true);
        assert_eq!(session.tree.active_scene.nodes.len(), 3);
    }

    #[test]
    fn live_prompt_waterfront_plaza_willows_rain_boulevard_under_20ms_and_undoable() {
        let mut session = HarnessSession::new(IrScene::new("WorldForgePromptWaterfront"));
        let mut state = WorldForgeDockState::default();

        let prompt = "replace this block with a waterfront plaza, weeping willows, and a rain-slicked boulevard";
        let (cmds, receipt) = build_prompt_world_mutation_commands(&mut state, prompt, None);

        if !cfg!(debug_assertions) {
            assert!(
                receipt.cook_time_ms < 20.0,
                "expected < 20 ms cook time, got {:.3} ms",
                receipt.cook_time_ms
            );
        }
        assert_eq!(receipt.commands_emitted, 3);
        assert_eq!(cmds.len(), 3);
        assert_eq!(
            receipt.matched_species,
            Some(TreeSpeciesPreset::WeepingWillow)
        );
        assert_eq!(receipt.matched_fluid_preset, Some(ViscosityPreset::Water));
        assert_eq!(receipt.city_extent_m, Some(500.0));
        assert!(receipt.wet_asphalt_rain);
        assert!(receipt.waterfront_plaza);
        assert!(receipt.boulevard);

        for cmd in cmds {
            session.execute(cmd).expect("execute prompt command");
        }
        assert_eq!(session.tree.active_scene.nodes.len(), 3);

        // Undo all 3 commands, then Redo all 3.
        for _ in 0..3 {
            assert_eq!(session.undo().expect("undo prompt cmd"), true);
        }
        assert_eq!(session.tree.active_scene.nodes.len(), 0);
        for _ in 0..3 {
            assert_eq!(session.redo().expect("redo prompt cmd"), true);
        }
        assert_eq!(session.tree.active_scene.nodes.len(), 3);
    }

    #[test]
    fn live_prompt_autumn_maple_molten_lava_and_downtown_palms_parse_deterministically() {
        let mut session = HarnessSession::new(IrScene::new("WorldForgePromptVariants"));
        let mut state = WorldForgeDockState::default();

        let (cmds_a, receipt_a) = build_prompt_world_mutation_commands(
            &mut state,
            "autumn japanese maple grove with molten lava stream",
            None,
        );
        assert!(receipt_a.cook_time_ms < 20.0);
        assert_eq!(
            receipt_a.matched_species,
            Some(TreeSpeciesPreset::JapaneseMaple)
        );
        assert_eq!(receipt_a.matched_season.as_deref(), Some("autumn"));
        assert_eq!(receipt_a.matched_maturity.as_deref(), Some("mature"));
        assert_eq!(
            receipt_a.matched_fluid_preset,
            Some(ViscosityPreset::MoltenLava)
        );
        assert_eq!(receipt_a.commands_emitted, 2);
        for cmd in cmds_a {
            session.execute(cmd).expect("execute maple+lava");
        }
        assert_eq!(session.tree.active_scene.nodes.len(), 2);

        let (cmds_b, receipt_b) = build_prompt_world_mutation_commands(
            &mut state,
            "downtown city sample with coastal palms",
            None,
        );
        assert!(receipt_b.cook_time_ms < 20.0);
        assert_eq!(
            receipt_b.matched_species,
            Some(TreeSpeciesPreset::CoastalPalm)
        );
        assert_eq!(receipt_b.city_extent_m, Some(4_000.0));
        assert_eq!(receipt_b.commands_emitted, 2);
        for cmd in cmds_b {
            session.execute(cmd).expect("execute downtown+palms");
        }
        assert_eq!(session.tree.active_scene.nodes.len(), 4);

        // Serde roundtrip with last_prompt_receipt populated, plus backward-compatible
        // deserialization when prompt_buffer / last_prompt_receipt are omitted.
        let json = serde_json::to_string(&state).expect("serialize with prompt receipt");
        let restored: WorldForgeDockState =
            serde_json::from_str(&json).expect("deserialize with prompt receipt");
        assert_eq!(restored.prompt_buffer, state.prompt_buffer);
        assert_eq!(restored.last_prompt_receipt, state.last_prompt_receipt);

        let legacy_json = r#"{"selected_species":"AlpinePine","tree_seed":7,"tree_scale":1.0,"spawn_position":[0.0,0.0,0.0],"last_tree_stats":null,"city_seed":1,"city_extent_m":500.0,"fluid_preset_idx":0,"narrow_band_cells":2.0,"surface_tension_sigma":0.0728,"dual_rest_cycle_sec":2.0,"nanite_telemetry":{"compressed_vram_mb":0.0,"virtual_triangles":0,"packed_roots":0,"vsm_cache_hit_rate":0.965},"next_node_index":10000,"status_message":null}"#;
        let legacy_restored: WorldForgeDockState =
            serde_json::from_str(legacy_json).expect("deserialize legacy dock state");
        assert!(legacy_restored.prompt_buffer.is_empty());
        assert!(legacy_restored.last_prompt_receipt.is_none());
    }

    #[test]
    fn arbor_generator_and_genesis_epoch_preview_emit_undoable_editor_commands() {
        let mut session = HarnessSession::new(IrScene::new("WorldForgeArborGenesisTest"));
        let mut state = WorldForgeDockState {
            arbor_planet_preset: ArborPlanetPreset::AlpineWindswept,
            arbor_maturity: 0.85,
            arbor_crown_radius_m: 5.5,
            genesis_epoch_years: 25,
            ..WorldForgeDockState::default()
        };

        let tree_cmd = build_spawn_botanical_tree_command(&mut state, None);
        session.execute(tree_cmd).expect("execute arbor tree");
        assert!(state.last_koopman_modes.is_some());

        let batch_cmd = build_genesis_epoch_preview_command(&mut state, None);
        let batch_count = match &batch_cmd {
            EditorCommand::Batch { commands, .. } => commands.len(),
            other => panic!("expected Batch, got {other:?}"),
        };
        assert!(batch_count >= 1);
        session.execute(batch_cmd).expect("execute genesis batch");
        assert!(state.last_genesis_summary.is_some());
        assert_eq!(session.tree.active_scene.nodes.len(), 1 + batch_count);

        assert!(session.undo().expect("undo genesis batch"));
        assert_eq!(session.tree.active_scene.nodes.len(), 1);
        assert!(session.redo().expect("redo genesis batch"));
        assert_eq!(session.tree.active_scene.nodes.len(), 1 + batch_count);
    }
}
