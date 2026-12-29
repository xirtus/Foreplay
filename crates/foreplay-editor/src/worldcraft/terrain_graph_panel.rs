// SPDX-License-Identifier: GPL-3.0-only
//! Gaea-class Procedural Terrain DAG Panel & Live 1P Walkthrough / Drive & Sculpt Integration
//! (`foreplay-editor` Worldcraft Wave 4B).
//!
//! Styled in **SexOS Dark Borderless Glass** (`Stroke::NONE`, translucent obsidian glass cards,
//! horizontal `feelspec_scrub_bar` sliders, and Chroma semantic badges) over the `MPL-2.0`
//! [`foreplay_terrain`] DAG compute crate.

use std::time::Instant;

use bevy_math::Vec2 as BevyVec2;
use egui::{
    Color32, CornerRadius, DragValue, Frame, Margin, RichText, ScrollArea, Sense, Slider, Stroke,
    Ui, Vec2,
};
use foreplay_terrain::graph::{ColorizePreset, default_ridged_noise};
use foreplay_terrain::landform::{
    CarveConfig, DistortConfig, FeatureMaskConfig, GroundConfig, GroundLook, JumpLine, LandRoute,
    MapConfig, MapPlace, PathNetwork, RouteCarveConfig, TerraceConfig,
};
use foreplay_terrain::roads::corridor::{RoadCorridorStyle, RoadEdge, RoadMaterial};
use foreplay_terrain::{
    AeolianDunesConfig, Cliff27DConfig, ColorizeConfig, CombineConfig, CombineOp,
    CpuParallelBackend, EvalReport, GlaciationConfig, GpuComputePool, GraphCache,
    HydraulicErosionConfig, LivingWeatheringConfig, MerkleHash, MountainConfig, MountainMode,
    NodeId, NoiseBasis, NoiseFbmConfig, NoiseMode, OutputConfig, ResolutionTier, RoadNetworkConfig,
    SRiverConfig, StochasticTransportConfig, TerrainComputeBackend, TerrainGraph, TerrainNodeKind,
    ThermalErosionConfig, VectorReshapeConfig,
};
use serde::{Deserialize, Serialize};

use crate::theme::{
    CHROMA_AMBER_AUDIO, CHROMA_CORAL_3D, CHROMA_CYAN_2D, CHROMA_EMERALD_THREEJS,
    CHROMA_GOLD_POLYAMOUR, CHROMA_MAGENTA_AI, CHROMA_MINT_UI, CHROMA_VIOLET_ANIM,
    SEXOS_GLASS_ACTIVE, SEXOS_GLASS_BG, SEXOS_GLASS_CARD, STUDIO_OBSIDIAN_TEXT_MUTED,
    STUDIO_OBSIDIAN_TEXT_NORMAL,
};
use crate::worldcraft::icon;
use crate::worldcraft::symbolic_widgets::{FieldLabel, feelspec_scrub_bar, toggle_pill};

/// Maximum compact seed payload budget (`10 KB` = 10,240 bytes) for Wild Bet 1 runtime streaming.
pub const MAX_COMPACT_SEED_BYTES: usize = 10_240;

const ALL_RESOLUTION_TIERS: [ResolutionTier; 7] = [
    ResolutionTier::Inherit,
    ResolutionTier::Res256,
    ResolutionTier::Res512,
    ResolutionTier::Res1K,
    ResolutionTier::Res2K,
    ResolutionTier::Res4K,
    ResolutionTier::Res8K,
];

const EXPLICIT_PREVIEW_TIERS: [ResolutionTier; 6] = [
    ResolutionTier::Res256,
    ResolutionTier::Res512,
    ResolutionTier::Res1K,
    ResolutionTier::Res2K,
    ResolutionTier::Res4K,
    ResolutionTier::Res8K,
];

const ALL_COLORIZE_PRESETS: [ColorizePreset; 5] = [
    ColorizePreset::FernbankTemperate,
    ColorizePreset::RealisticAlpine,
    ColorizePreset::AthenaionMediterranean,
    ColorizePreset::AridDesert,
    ColorizePreset::Volcanic,
];

/// Compact serializable seed bundle emitted by **Export 10KB Seed**.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TerrainSeedBundle {
    pub format: String,
    pub root_merkle_hash: MerkleHash,
    pub graph: TerrainGraph,
}

/// Result returned by [`TerrainGraphPanelState::export_10kb_seed`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TerrainSeedExport {
    pub json: String,
    pub byte_len: usize,
    pub within_10kb: bool,
    pub root_hash: MerkleHash,
}

/// Staged 8K GPU/CPU bake specification returned by [`TerrainGraphPanelState::stage_bake_8k`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bake8kPlan {
    pub output_node: NodeId,
    pub resolution_px: u32,
    pub target_hash: MerkleHash,
    pub estimated_vram_bytes: u64,
}

/// Interactive state for the Foreplay Terrain Graph DAG panel & Walkthrough/Drive-Sculpt bridge.
#[derive(Clone, Debug)]
pub struct TerrainGraphPanelState {
    pub graph: TerrainGraph,
    pub cache: GraphCache,
    pub selected_node: Option<NodeId>,
    pub preview_resolution: ResolutionTier,
    pub last_eval_report: Option<EvalReport>,
    pub last_eval_ms: f32,
    pub walkthrough_requested: bool,
    pub drive_sculpt_live: bool,
    pub status_message: String,
    /// Place, seed and size that the "New Map" button uses.
    pub new_map: MapConfig,
}

impl Default for TerrainGraphPanelState {
    /// Every map starts as land with dirt roads, bike trails and climbing ledges.
    fn default() -> Self {
        Self::map_preset(&starting_map())
    }
}

/// The map that the panel opens with.
fn starting_map() -> MapConfig {
    let mut map = MapConfig {
        size_m: 512.0,
        cells: 256,
        ..MapConfig::new(MapPlace::Highland)
    };
    map.paths.spacing_m = 75.0;
    map
}

impl TerrainGraphPanelState {
    /// A new map as an editable graph: `Noise -> [Mountain] -> land with roads
    /// and trails -> ground, ecology and debris -> Output`, from [`MapConfig::nodes`].
    #[must_use]
    pub fn map_preset(map: &MapConfig) -> Self {
        let nodes = match map.nodes() {
            Ok(nodes) => nodes,
            Err(err) => {
                return Self {
                    status_message: format!("New map failed: {err}"),
                    ..Self::starter_preset()
                };
            }
        };
        let preview_resolution = ResolutionTier::Res256;
        let mut graph = TerrainGraph::new(map.origin, map.size_m, preview_resolution);
        let mut last = None;
        let mut land = None;
        let output = TerrainNodeKind::Output(OutputConfig {
            emit_analytical_masks: true,
            emit_scatter: true,
            scatter_spacing_m: 16.0,
        });
        for (n, kind) in nodes.into_iter().chain([output]).enumerate() {
            let label = match &kind {
                TerrainNodeKind::NoiseFbm(_) => "Hills",
                TerrainNodeKind::Mountain(_) => "Mountain",
                TerrainNodeKind::CarveWithRoutes(_) => "Rock, Roads & Trails",
                TerrainNodeKind::PaintGround(_) => "Ground & Ecology",
                _ => "World Chunk Output",
            };
            let is_land = matches!(kind, TerrainNodeKind::CarveWithRoutes(_));
            let id = graph.add_node(kind);
            if let Ok(node) = graph.get_node_mut(id) {
                node.label = format!("{:02} · {label}", n + 1);
            }
            if let Some(last) = last {
                // A chain of new nodes has no cycle.
                let _ = graph.connect(last, id, 0);
            }
            last = Some(id);
            if is_land {
                land = Some(id);
            }
        }
        Self {
            graph,
            cache: GraphCache::new(),
            selected_node: land,
            preview_resolution,
            last_eval_report: None,
            last_eval_ms: 0.0,
            walkthrough_requested: false,
            drive_sculpt_live: false,
            status_message: format!(
                "New {:?} map with roads, trails and ledges — click Evaluate Dirty Nodes",
                map.place
            ),
            new_map: map.clone(),
        }
    }

    /// Construct the rich starter Gaea-class preset DAG:
    /// `NoiseFbm -> Mountain(Imposing) -> HydraulicErosion -> RoadNetwork -> SRiver -> Colorize -> Output`.
    #[must_use]
    pub fn starter_preset() -> Self {
        let preview_resolution = ResolutionTier::Res256;
        let mut graph = TerrainGraph::new(BevyVec2::ZERO, 512.0, preview_resolution);

        let mut noise_cfg = default_ridged_noise(1337);
        noise_cfg.noise.mode = NoiseMode::Fbm;
        noise_cfg.noise.frequency = 0.0045;
        noise_cfg.noise.octaves = 5;
        noise_cfg.noise.lacunarity = 2.05;
        noise_cfg.noise.gain = 0.5;
        noise_cfg.noise.amplitude = 85.0;
        noise_cfg.noise.warp_strength = 45.0;
        noise_cfg.base_height_m = 18.0;

        let noise_id = graph.add_node(TerrainNodeKind::NoiseFbm(noise_cfg));
        let mountain_id = graph.add_node(TerrainNodeKind::Mountain(MountainConfig {
            mode: MountainMode::Imposing,
            seed: 404,
            center: BevyVec2::new(256.0, 256.0),
            radius_m: 210.0,
            peak_height_m: 290.0,
            ridge_sharpness: 1.65,
            uplift_iterations: 12,
        }));
        let erosion_id =
            graph.add_node(TerrainNodeKind::HydraulicErosion(HydraulicErosionConfig {
                iterations: 16,
                rain_rate: 0.018,
                evaporation: 0.14,
                sediment_capacity: 1.6,
                erode_rate: 0.25,
                deposit_rate: 0.35,
            }));
        let road_id = graph.add_node(TerrainNodeKind::RoadNetwork(RoadNetworkConfig {
            waypoints: vec![
                BevyVec2::new(40.0, 390.0),
                BevyVec2::new(165.0, 330.0),
                BevyVec2::new(285.0, 265.0),
                BevyVec2::new(445.0, 170.0),
            ],
            road_half_width_m: 4.5,
            shoulder_width_m: 2.0,
            ditch_width_m: 2.0,
            ditch_depth_m: 0.45,
            cut_angle_deg: 56.0,
            fill_angle_deg: 32.0,
            noise_fray: 1.35,
            seed: 707,
            corridor_style: None,
        }));
        let river_id = graph.add_node(TerrainNodeKind::SRiver(SRiverConfig {
            waypoints: vec![
                BevyVec2::new(96.0, 48.0),
                BevyVec2::new(240.0, 192.0),
                BevyVec2::new(360.0, 336.0),
                BevyVec2::new(464.0, 472.0),
            ],
            channel_width_m: 14.0,
            channel_depth_m: 4.5,
            meander_amplitude_m: 28.0,
            meander_wavelength_m: 160.0,
            bank_shoulder_m: 12.0,
            flow_speed_mps: 2.4,
            seed: 909,
        }));
        let colorize_id = graph.add_node(TerrainNodeKind::Colorize(ColorizeConfig {
            preset: ColorizePreset::FernbankTemperate,
            snow_altitude_m: 240.0,
            rock_slope_deg: 38.0,
            moisture_weight: 0.65,
        }));
        let output_id = graph.add_node(TerrainNodeKind::Output(OutputConfig {
            emit_analytical_masks: true,
            emit_scatter: true,
            scatter_spacing_m: 16.0,
        }));

        let labeled = [
            (noise_id, "01 · Macro Noise fBm"),
            (mountain_id, "02 · Mountain (Imposing)"),
            (erosion_id, "03 · Hydraulic Erosion"),
            (road_id, "04 · Road Network Cut/Fill"),
            (river_id, "05 · S-River Meander"),
            (colorize_id, "06 · Colorize Biome LUT"),
            (output_id, "07 · World Chunk Output"),
        ];
        for (id, label) in labeled {
            if let Ok(node) = graph.get_node_mut(id) {
                node.label = label.to_owned();
            }
        }

        // Starter chain connections are guaranteed acyclic by construction.
        let _ = graph.connect(noise_id, mountain_id, 0);
        let _ = graph.connect(mountain_id, erosion_id, 0);
        let _ = graph.connect(erosion_id, road_id, 0);
        let _ = graph.connect(road_id, river_id, 0);
        let _ = graph.connect(river_id, colorize_id, 0);
        let _ = graph.connect(colorize_id, output_id, 0);

        Self {
            graph,
            cache: GraphCache::new(),
            selected_node: Some(mountain_id),
            preview_resolution,
            last_eval_report: None,
            last_eval_ms: 0.0,
            walkthrough_requested: false,
            drive_sculpt_live: false,
            status_message:
                "Starter 7-node Gaea DAG ready (256px preview) — click Evaluate Dirty Nodes"
                    .to_owned(),
            new_map: starting_map(),
        }
    }

    /// Evaluate dirty nodes in `self.graph` through [`CpuParallelBackend`] and [`GraphCache`].
    pub fn evaluate_dirty(&mut self) -> Result<&EvalReport, String> {
        let backend = CpuParallelBackend::default();
        self.evaluate_dirty_with_backend(&backend)
    }

    /// Evaluate dirty nodes using an explicit [`TerrainComputeBackend`].
    pub fn evaluate_dirty_with_backend(
        &mut self,
        backend: &dyn TerrainComputeBackend,
    ) -> Result<&EvalReport, String> {
        let t0 = Instant::now();
        match self.graph.evaluate(&mut self.cache, backend) {
            Ok(report) => {
                let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
                let res = report.output.heightfield.width;
                let hits = report.hits;
                let misses = report.misses;
                let short_hash = short_hex(report.target_hash);
                self.last_eval_ms = elapsed_ms;
                self.last_eval_report = Some(report);
                self.status_message = format!(
                    "Evaluated {} dirty / {} cached nodes at {}px in {:.2} ms · Merkle #{short_hash}",
                    misses, hits, res, elapsed_ms
                );
                Ok(self
                    .last_eval_report
                    .as_ref()
                    .expect("last_eval_report just assigned"))
            }
            Err(err) => {
                let msg = format!("Evaluation error: {err}");
                self.status_message = msg.clone();
                Err(msg)
            }
        }
    }

    /// Update the graph's fallback preview resolution (`Inherit` is rejected for root fallback).
    pub fn set_preview_resolution(&mut self, tier: ResolutionTier) -> Result<(), String> {
        if tier == ResolutionTier::Inherit {
            return Err("preview_resolution cannot be ResolutionTier::Inherit".to_owned());
        }
        self.graph
            .set_default_resolution(tier)
            .map_err(|e| e.to_string())?;
        self.preview_resolution = tier;
        self.status_message = format!(
            "Preview resolution set to {}px (dirty nodes marked)",
            resolution_tier_label(tier)
        );
        Ok(())
    }

    /// Update a specific node's [`ResolutionTier`].
    pub fn set_node_resolution(&mut self, id: NodeId, tier: ResolutionTier) -> Result<(), String> {
        self.graph
            .set_node_resolution(id, tier)
            .map_err(|e| e.to_string())?;
        let eff = self
            .graph
            .effective_resolution(id)
            .map_err(|e| e.to_string())?;
        self.status_message = format!(
            "{id} resolution -> {} (effective {eff}px)",
            resolution_tier_label(tier)
        );
        Ok(())
    }

    /// Returns `Some(true)` when `id` is uncached or its current Merkle digest differs from cache.
    #[must_use]
    pub fn is_node_dirty(&self, id: NodeId) -> Option<bool> {
        let current = self.graph.node_merkle_hash(id).ok()?;
        Some(self.cache.get_hash(id) != Some(current))
    }

    /// Target the `Output` node at `ResolutionTier::Res8K` (`8192x8192`) and size a
    /// [`GpuComputePool`] ping-pong bake allocation without stalling the UI thread.
    pub fn stage_bake_8k(&mut self) -> Result<Bake8kPlan, String> {
        let out_id = self.graph.find_output_node().map_err(|e| e.to_string())?;
        self.graph
            .set_node_resolution(out_id, ResolutionTier::Res8K)
            .map_err(|e| e.to_string())?;
        self.preview_resolution = ResolutionTier::Res8K;

        let res = ResolutionTier::Res8K.pixels().unwrap_or(8192);
        let mut pool = GpuComputePool::new(res).map_err(|e| e.to_string())?;
        pool.allocate_height_pair("height", res, res)
            .map_err(|e| e.to_string())?;
        pool.allocate_roadside_pair("roadside", res, res)
            .map_err(|e| e.to_string())?;
        pool.allocate_storage_pair("flow", 8, u64::from(res) * u64::from(res))
            .map_err(|e| e.to_string())?;

        let estimated_vram_bytes = pool.total_estimated_vram_bytes();
        let target_hash = self
            .graph
            .node_merkle_hash(out_id)
            .map_err(|e| e.to_string())?;

        let vram_mib = estimated_vram_bytes as f64 / (1024.0 * 1024.0);
        self.status_message = format!(
            "Staged 8K Bake ({res}x{res}) on Output · Merkle #{} · GPU ping-pong pool {:.1} MiB",
            short_hex(target_hash),
            vram_mib
        );
        Ok(Bake8kPlan {
            output_node: out_id,
            resolution_px: res,
            target_hash,
            estimated_vram_bytes,
        })
    }

    /// Serialize the entire procedural [`TerrainGraph`] + root [`MerkleHash`] into a compact
    /// JSON seed payload targeting `< 10 KB` (`10,240` bytes).
    pub fn export_10kb_seed(&mut self) -> Result<TerrainSeedExport, String> {
        let out_id = self.graph.find_output_node().map_err(|e| e.to_string())?;
        let root_hash = self
            .graph
            .node_merkle_hash(out_id)
            .map_err(|e| e.to_string())?;
        let bundle = TerrainSeedBundle {
            format: "foreplay-terrain-seed/v1".to_owned(),
            root_merkle_hash: root_hash,
            graph: self.graph.clone(),
        };
        let json = serde_json::to_string(&bundle).map_err(|e| e.to_string())?;
        let byte_len = json.len();
        let within_10kb = byte_len <= MAX_COMPACT_SEED_BYTES;
        let kb = byte_len as f32 / 1024.0;
        self.status_message = if within_10kb {
            format!(
                "Exported 10KB Seed: {byte_len} B ({kb:.2} KB <= 10 KB) · Merkle #{}",
                short_hex(root_hash)
            )
        } else {
            format!(
                "Exported Seed: {byte_len} B ({kb:.2} KB exceeds 10 KB budget) · Merkle #{}",
                short_hex(root_hash)
            )
        };
        Ok(TerrainSeedExport {
            json,
            byte_len,
            within_10kb,
            root_hash,
        })
    }

    /// Arm a 1P player walkthrough drop onto the synthesized terrain at world center.
    pub fn trigger_walkthrough(&mut self) {
        self.walkthrough_requested = true;
        let center = self.graph.bounds_min + BevyVec2::splat(self.graph.world_size_m * 0.5);
        let spawn_y = self.last_eval_report.as_ref().map_or(0.0, |rep| {
            rep.output.heightfield.sample_bilinear(center) + 1.8
        });
        self.status_message = format!(
            "1P Walkthrough requested at ({:.1}, {:.1}, {:.1})m{}",
            center.x,
            spawn_y,
            center.y,
            if self.drive_sculpt_live {
                " [Drive & Sculpt LIVE]"
            } else {
                ""
            }
        );
    }

    /// Clear any pending 1P walkthrough drop request once consumed by the viewport session.
    pub fn clear_walkthrough_request(&mut self) {
        self.walkthrough_requested = false;
    }

    /// Deterministically toggle live Drive & Sculpt co-authoring mode and return the new state.
    pub fn toggle_drive_sculpt(&mut self) -> bool {
        self.drive_sculpt_live = !self.drive_sculpt_live;
        self.status_message = if self.drive_sculpt_live {
            "Drive & Sculpt LIVE armed — spline edits hot-regrade dirty terrain tiles".to_owned()
        } else {
            "Drive & Sculpt LIVE paused".to_owned()
        };
        self.drive_sculpt_live
    }

    /// Splice a unary terrain operator node directly upstream of the unique `Output` node.
    pub fn insert_node_before_output(
        &mut self,
        kind: TerrainNodeKind,
        label: &str,
    ) -> Result<NodeId, String> {
        let out_id = self.graph.find_output_node().map_err(|e| e.to_string())?;
        let prev_upstream = self
            .graph
            .disconnect(out_id, 0)
            .map_err(|e| e.to_string())?;
        let new_id = self.graph.add_node(kind);
        if let Ok(node) = self.graph.get_node_mut(new_id) {
            node.label = label.to_owned();
        }
        if let Some(up_id) = prev_upstream {
            self.graph
                .connect(up_id, new_id, 0)
                .map_err(|e| e.to_string())?;
        }
        self.graph
            .connect(new_id, out_id, 0)
            .map_err(|e| e.to_string())?;
        self.selected_node = Some(new_id);
        self.status_message = format!("Inserted `{label}` upstream of Output");
        Ok(new_id)
    }
}

#[derive(Clone)]
struct NodeRowSnapshot {
    id: NodeId,
    label: String,
    kind_badge: String,
    resolution: ResolutionTier,
    effective_px: u32,
    merkle: MerkleHash,
    dirty: bool,
    accent: Color32,
    upstream_summary: String,
}

/// Render the SexOS Dark Borderless Glass Gaea-class Terrain Graph Panel into `ui`.
pub fn draw_terrain_graph_panel(ui: &mut Ui, state: &mut TerrainGraphPanelState) {
    Frame::NONE
        .fill(SEXOS_GLASS_BG)
        .stroke(Stroke::NONE)
        .corner_radius(CornerRadius::same(12))
        .inner_margin(Margin::same(10))
        .show(ui, |ui| {
            draw_header_and_actions(ui, state);
            ui.add_space(6.0);
            draw_node_list_section(ui, state);
            ui.add_space(6.0);
            draw_selected_node_inspector(ui, state);
            ui.add_space(6.0);
            draw_telemetry_and_status(ui, state);
        });
}

fn draw_header_and_actions(ui: &mut Ui, state: &mut TerrainGraphPanelState) {
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new(format!("{}  Terrain Graph DAG", icon("mountain")))
                .size(13.5)
                .strong()
                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
        );
        ui.add_space(6.0);

        let mut next_preview = state.preview_resolution;
        egui::ComboBox::from_id_salt("terrain_preview_res_combo")
            .selected_text(format!(
                "Preview: {}",
                resolution_tier_label(state.preview_resolution)
            ))
            .width(118.0)
            .show_ui(ui, |ui| {
                for tier in EXPLICIT_PREVIEW_TIERS {
                    ui.selectable_value(&mut next_preview, tier, resolution_tier_label(tier));
                }
            });
        if next_preview != state.preview_resolution {
            if next_preview == ResolutionTier::Res8K {
                let _ = state.stage_bake_8k();
            } else {
                let _ = state.set_preview_resolution(next_preview);
            }
        }

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let node_count = state.graph.node_count();
            glass_badge(
                ui,
                &format!("{node_count} nodes · {}m", state.graph.world_size_m as u32),
                CHROMA_CYAN_2D,
            );
        });
    });

    ui.add_space(6.0);
    draw_new_map(ui, state);
    ui.add_space(6.0);

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(6.0, 5.0);

        if action_pill_button(
            ui,
            &format!("{} Evaluate Dirty Nodes", icon("refresh-cw")),
            CHROMA_EMERALD_THREEJS,
        )
        .on_hover_text("Evaluate dirty DAG nodes via CpuParallelBackend + GraphCache")
        .clicked()
        {
            let _ = state.evaluate_dirty();
        }

        if action_pill_button(ui, &format!("{} Bake 8K", icon("zap")), CHROMA_AMBER_AUDIO)
            .on_hover_text("Set Output node to 8192x8192 and stage GpuComputePool VRAM plan")
            .clicked()
        {
            let _ = state.stage_bake_8k();
        }

        if action_pill_button(
            ui,
            &format!("{} Export 10KB Seed", icon("file-json")),
            CHROMA_MINT_UI,
        )
        .on_hover_text("Serialize procedural TerrainGraph + Merkle root into <10KB JSON seed")
        .clicked()
            && let Ok(seed) = state.export_10kb_seed()
        {
            ui.ctx().copy_text(seed.json);
        }

        if action_pill_button(
            ui,
            &format!("{} Drop Player (1P Walkthrough)", icon("person-standing")),
            CHROMA_CORAL_3D,
        )
        .on_hover_text("Drop first-person player onto the synthesized terrain at world center")
        .clicked()
        {
            state.trigger_walkthrough();
        }

        let mut drive_live = state.drive_sculpt_live;
        if toggle_pill(
            ui,
            &format!("{} Drive & Sculpt", icon("car")),
            &mut drive_live,
            CHROMA_GOLD_POLYAMOUR,
        ) {
            state.toggle_drive_sculpt();
        }
    });
}

/// Place, seed and size of a new map, and the button that starts it.
fn draw_new_map(ui: &mut Ui, state: &mut TerrainGraphPanelState) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(6.0, 5.0);
        let map = &mut state.new_map;
        egui::ComboBox::from_id_salt("terrain_new_map_place")
            .selected_text(format!("{:?}", map.place))
            .width(92.0)
            .show_ui(ui, |ui| {
                for place in MapPlace::ALL {
                    ui.selectable_value(&mut map.place, place, format!("{place:?}"));
                }
            });
        ui.add(egui::DragValue::new(&mut map.seed).prefix("Seed "));
        ui.add(
            egui::DragValue::new(&mut map.size_m)
                .range(100.0..=4000.0)
                .speed(8.0)
                .suffix(" m"),
        );
        let label = format!("{} New Map", icon("mountain"));
        if action_pill_button(ui, &label, CHROMA_EMERALD_THREEJS)
            .on_hover_text("Replace the graph with new land: dirt roads, bike trails, ledges")
            .clicked()
        {
            *state = TerrainGraphPanelState::map_preset(&state.new_map);
        }
    });
}

fn draw_node_list_section(ui: &mut Ui, state: &mut TerrainGraphPanelState) {
    let snapshots = collect_node_snapshots(&state.graph, &state.cache);

    Frame::NONE
        .fill(SEXOS_GLASS_CARD)
        .stroke(Stroke::NONE)
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::same(8))
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(format!("{}  DAG PIPELINE", icon("workflow")))
                        .size(10.5)
                        .strong()
                        .color(CHROMA_CYAN_2D),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if quick_mini_pill(ui, "+ Ground", CHROMA_EMERALD_THREEJS).clicked() {
                        let _ = state.insert_node_before_output(
                            TerrainNodeKind::PaintGround(GroundConfig::default()),
                            "Ground & Ecology",
                        );
                    }
                    if quick_mini_pill(ui, "+ Terrace", CHROMA_GOLD_POLYAMOUR).clicked() {
                        let _ = state.insert_node_before_output(
                            TerrainNodeKind::Terrace(TerraceConfig::default()),
                            "Terraces",
                        );
                    }
                    if quick_mini_pill(ui, "+ Canyon", CHROMA_CORAL_3D).clicked() {
                        let _ = state.insert_node_before_output(
                            TerrainNodeKind::CarveBedrock(CarveConfig::default()),
                            "Rock Layers",
                        );
                    }
                    for (label, trail, rough) in [
                        ("+ Road", false, 0.2),
                        ("+ Rough Road", false, 0.9),
                        ("+ BMX Trail", true, 0.0),
                    ] {
                        if quick_mini_pill(ui, label, CHROMA_AMBER_AUDIO).clicked() {
                            let mut route = route_across(
                                state.graph.bounds_min,
                                state.graph.world_size_m,
                                trail,
                            );
                            route.rough = rough;
                            let _ = state.insert_node_before_output(
                                TerrainNodeKind::CarveWithRoutes(RouteCarveConfig {
                                    routes: vec![route],
                                    paths: Some(PathNetwork::default()),
                                    ..Default::default()
                                }),
                                &label[2..],
                            );
                        }
                    }
                    if quick_mini_pill(ui, "+ Paths", CHROMA_AMBER_AUDIO).clicked() {
                        let _ = state.insert_node_before_output(
                            TerrainNodeKind::CarveWithRoutes(RouteCarveConfig {
                                paths: Some(PathNetwork::default()),
                                ..Default::default()
                            }),
                            "Paths",
                        );
                    }
                    if quick_mini_pill(ui, "+ Cliff 2.7D", CHROMA_CORAL_3D).clicked() {
                        let _ = state.insert_node_before_output(
                            TerrainNodeKind::Cliff27D(Cliff27DConfig::default()),
                            "Cliff 2.7D Strata",
                        );
                    }
                    if quick_mini_pill(ui, "+ Weathering", CHROMA_GOLD_POLYAMOUR).clicked() {
                        let _ = state.insert_node_before_output(
                            TerrainNodeKind::LivingWeathering(LivingWeatheringConfig::default()),
                            "Living Weathering",
                        );
                    }
                    if quick_mini_pill(ui, "+ Thermal", CHROMA_VIOLET_ANIM).clicked() {
                        let _ = state.insert_node_before_output(
                            TerrainNodeKind::ThermalErosion(ThermalErosionConfig::default()),
                            "Thermal Talus",
                        );
                    }
                });
            });

            ui.add_space(4.0);

            ScrollArea::vertical()
                .id_salt("terrain_dag_nodes_scroll")
                .max_height(210.0)
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    for snap in &snapshots {
                        let is_selected = state.selected_node == Some(snap.id);
                        let row_bg = if is_selected {
                            SEXOS_GLASS_ACTIVE
                        } else {
                            Color32::from_rgba_unmultiplied(16, 20, 30, 175)
                        };

                        Frame::NONE
                            .fill(row_bg)
                            .stroke(Stroke::NONE)
                            .corner_radius(CornerRadius::same(8))
                            .inner_margin(Margin::symmetric(8, 5))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    // Status dot (cached vs dirty)
                                    let status_color = if snap.dirty {
                                        CHROMA_AMBER_AUDIO
                                    } else {
                                        CHROMA_MINT_UI
                                    };
                                    let (dot_rect, _) =
                                        ui.allocate_exact_size(Vec2::splat(9.0), Sense::hover());
                                    ui.painter().circle_filled(
                                        dot_rect.center(),
                                        3.2,
                                        status_color,
                                    );

                                    // Selectable node title & kind
                                    let label_resp = ui.selectable_label(
                                        is_selected,
                                        RichText::new(&snap.label).size(12.0).strong().color(
                                            if is_selected {
                                                Color32::WHITE
                                            } else {
                                                STUDIO_OBSIDIAN_TEXT_NORMAL
                                            },
                                        ),
                                    );
                                    if label_resp.clicked() {
                                        state.selected_node = Some(snap.id);
                                    }

                                    glass_badge(ui, &snap.kind_badge, snap.accent);

                                    ui.label(
                                        RichText::new(&snap.upstream_summary)
                                            .size(10.0)
                                            .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                                    );

                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            // Per-node ResolutionTier dropdown
                                            let mut tier = snap.resolution;
                                            let combo_label = match tier {
                                                ResolutionTier::Inherit => {
                                                    format!("Inherit ({}px)", snap.effective_px)
                                                }
                                                other => {
                                                    format!("{}px", resolution_tier_label(other))
                                                }
                                            };
                                            egui::ComboBox::from_id_salt((
                                                "terrain_node_res",
                                                snap.id.index,
                                                snap.id.generation.get(),
                                            ))
                                            .selected_text(combo_label)
                                            .width(98.0)
                                            .show_ui(
                                                ui,
                                                |ui| {
                                                    for option in ALL_RESOLUTION_TIERS {
                                                        let text = match option {
                                                            ResolutionTier::Inherit => {
                                                                "Inherit".to_owned()
                                                            }
                                                            other => format!(
                                                                "{} ({}px)",
                                                                resolution_tier_label(other),
                                                                other.pixels().unwrap_or(0)
                                                            ),
                                                        };
                                                        ui.selectable_value(
                                                            &mut tier, option, text,
                                                        );
                                                    }
                                                },
                                            );
                                            if tier != snap.resolution {
                                                let _ = state.set_node_resolution(snap.id, tier);
                                            }

                                            // Merkle hash badge
                                            let short = short_hex(snap.merkle);
                                            let full_hex = snap.merkle.to_hex();
                                            let tag_text = if snap.dirty {
                                                format!("* #{short}")
                                            } else {
                                                format!("#{short}")
                                            };
                                            ui.label(
                                                RichText::new(tag_text)
                                                    .monospace()
                                                    .size(10.5)
                                                    .color(status_color),
                                            )
                                            .on_hover_text(format!(
                                                "Merkle-256: {full_hex}\nStatus: {}",
                                                if snap.dirty { "Dirty" } else { "Cached" }
                                            ));
                                        },
                                    );
                                });
                            });
                        ui.add_space(3.0);
                    }
                });
        });
}

fn draw_selected_node_inspector(ui: &mut Ui, state: &mut TerrainGraphPanelState) {
    let Some(selected_id) = state.selected_node else {
        return;
    };

    let Ok(eff_px) = state.graph.effective_resolution(selected_id) else {
        return;
    };
    let Ok(node_hash) = state.graph.node_merkle_hash(selected_id) else {
        return;
    };
    let dirty = state.cache.get_hash(selected_id) != Some(node_hash);

    let Ok(node) = state.graph.get_node_mut(selected_id) else {
        return;
    };

    let accent = kind_accent(&node.kind);
    let kind_name = kind_display_name(&node.kind);

    Frame::NONE
        .fill(SEXOS_GLASS_CARD)
        .stroke(Stroke::NONE)
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::same(10))
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(format!(
                        "{}  {} — Parameters",
                        icon("sliders-horizontal"),
                        node.label
                    ))
                    .size(12.5)
                    .strong()
                    .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
                );
                glass_badge(ui, kind_name, accent);
                glass_badge(ui, &format!("{eff_px}px"), CHROMA_CYAN_2D);
                glass_badge(
                    ui,
                    if dirty { "DIRTY" } else { "CACHED" },
                    if dirty {
                        CHROMA_AMBER_AUDIO
                    } else {
                        CHROMA_MINT_UI
                    },
                );
            });

            ui.add_space(6.0);

            match &mut node.kind {
                TerrainNodeKind::NoiseFbm(cfg) => draw_noise_params(ui, cfg),
                TerrainNodeKind::Mountain(cfg) => draw_mountain_params(ui, cfg),
                TerrainNodeKind::HydraulicErosion(cfg) => draw_hydraulic_params(ui, cfg),
                TerrainNodeKind::LayeredErosion(cfg) => draw_layered_erosion_params(ui, cfg),
                TerrainNodeKind::ThermalErosion(cfg) => draw_thermal_params(ui, cfg),
                TerrainNodeKind::StochasticTransport(cfg) => draw_stochastic_params(ui, cfg),
                TerrainNodeKind::LivingWeathering(cfg) => draw_living_weathering_params(ui, cfg),
                TerrainNodeKind::RoadNetwork(cfg) => draw_road_params(ui, cfg),
                TerrainNodeKind::SRiver(cfg) => draw_river_params(ui, cfg),
                TerrainNodeKind::AeolianDunes(cfg) => draw_aeolian_params(ui, cfg),
                TerrainNodeKind::Glaciation(cfg) => draw_glaciation_params(ui, cfg),
                TerrainNodeKind::VectorReshape(cfg) => draw_vector_params(ui, cfg),
                TerrainNodeKind::Cliff27D(cfg) => draw_cliff_params(ui, cfg),
                TerrainNodeKind::Colorize(cfg) => draw_colorize_params(ui, cfg),
                TerrainNodeKind::Combine(cfg) => draw_combine_params(ui, cfg),
                TerrainNodeKind::Output(cfg) => draw_output_params(ui, cfg),
                TerrainNodeKind::CarveBedrock(cfg) => draw_carve_params(ui, cfg),
                TerrainNodeKind::CarveWithRoutes(cfg) => draw_route_params(ui, cfg),
                TerrainNodeKind::Terrace(cfg) => draw_terrace_params(ui, cfg),
                TerrainNodeKind::Distort(cfg) => draw_distort_params(ui, cfg),
                TerrainNodeKind::FeatureMask(cfg) => draw_feature_mask_params(ui, cfg),
                TerrainNodeKind::PaintGround(cfg) => draw_ground_params(ui, cfg),
            }
        });
}

fn draw_noise_params(ui: &mut Ui, cfg: &mut NoiseFbmConfig) {
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new("Basis")
                .size(11.0)
                .color(STUDIO_OBSIDIAN_TEXT_MUTED),
        );
        egui::ComboBox::from_id_salt("terrain_noise_basis")
            .selected_text(format!("{:?}", cfg.noise.basis))
            .width(96.0)
            .show_ui(ui, |ui| {
                for b in [
                    NoiseBasis::Value,
                    NoiseBasis::Gradient,
                    NoiseBasis::Simplex,
                    NoiseBasis::Voronoi,
                ] {
                    ui.selectable_value(&mut cfg.noise.basis, b, format!("{b:?}"));
                }
            });

        ui.label(
            RichText::new("Mode")
                .size(11.0)
                .color(STUDIO_OBSIDIAN_TEXT_MUTED),
        );
        egui::ComboBox::from_id_salt("terrain_noise_mode")
            .selected_text(format!("{:?}", cfg.noise.mode))
            .width(108.0)
            .show_ui(ui, |ui| {
                for m in [NoiseMode::Fbm, NoiseMode::Ridged, NoiseMode::DomainWarp] {
                    ui.selectable_value(&mut cfg.noise.mode, m, format!("{m:?}"));
                }
            });

        ui.label(
            RichText::new("Seed")
                .size(11.0)
                .color(STUDIO_OBSIDIAN_TEXT_MUTED),
        );
        ui.add(DragValue::new(&mut cfg.noise.seed).speed(1));
    });

    ui.add_space(4.0);
    scrub_f32(
        ui,
        "Amplitude",
        &mut cfg.noise.amplitude,
        1.0..=400.0,
        85.0,
        " m",
        CHROMA_CYAN_2D,
    );
    scrub_f32(
        ui,
        "Base Elevation",
        &mut cfg.base_height_m,
        -100.0..=200.0,
        18.0,
        " m",
        CHROMA_CYAN_2D,
    );
    scrub_f32(
        ui,
        "Frequency",
        &mut cfg.noise.frequency,
        0.0005..=0.05,
        0.0045,
        "",
        CHROMA_MINT_UI,
    );
    scrub_f32(
        ui,
        "Warp Strength",
        &mut cfg.noise.warp_strength,
        0.0..=200.0,
        45.0,
        " m",
        CHROMA_VIOLET_ANIM,
    );
    ui.add(Slider::new(&mut cfg.noise.octaves, 1..=10).text("Octaves"));
}

fn draw_mountain_params(ui: &mut Ui, cfg: &mut MountainConfig) {
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new("Mountain Mode")
                .size(11.0)
                .color(STUDIO_OBSIDIAN_TEXT_MUTED),
        );
        ui.selectable_value(
            &mut cfg.mode,
            MountainMode::Imposing,
            "Imposing (Hero Peak)",
        );
        ui.selectable_value(&mut cfg.mode, MountainMode::Expansive, "Expansive (Range)");
        ui.label(
            RichText::new("Seed")
                .size(11.0)
                .color(STUDIO_OBSIDIAN_TEXT_MUTED),
        );
        ui.add(DragValue::new(&mut cfg.seed).speed(1));
    });

    ui.add_space(4.0);
    scrub_f32(
        ui,
        "Peak Height",
        &mut cfg.peak_height_m,
        10.0..=1200.0,
        290.0,
        " m",
        CHROMA_CORAL_3D,
    );
    scrub_f32(
        ui,
        "Footprint Radius",
        &mut cfg.radius_m,
        25.0..=900.0,
        210.0,
        " m",
        CHROMA_CORAL_3D,
    );
    scrub_f32(
        ui,
        "Ridge Sharpness",
        &mut cfg.ridge_sharpness,
        0.25..=4.0,
        1.65,
        "",
        CHROMA_GOLD_POLYAMOUR,
    );
    ui.horizontal(|ui| {
        ui.label(
            RichText::new("Summit Center XZ (m)")
                .size(11.0)
                .color(STUDIO_OBSIDIAN_TEXT_MUTED),
        );
        ui.add(DragValue::new(&mut cfg.center.x).speed(1.0).prefix("X: "));
        ui.add(DragValue::new(&mut cfg.center.y).speed(1.0).prefix("Z: "));
        ui.add(Slider::new(&mut cfg.uplift_iterations, 1..=48).text("Uplift Steps"));
    });
}

fn draw_hydraulic_params(ui: &mut Ui, cfg: &mut HydraulicErosionConfig) {
    ui.add(Slider::new(&mut cfg.iterations, 1..=64).text("Iterations"));
    scrub_f32(
        ui,
        "Rain Rate",
        &mut cfg.rain_rate,
        0.0..=0.2,
        0.018,
        "",
        CHROMA_CYAN_2D,
    );
    scrub_f32(
        ui,
        "Sediment Capacity",
        &mut cfg.sediment_capacity,
        0.1..=6.0,
        1.6,
        "",
        CHROMA_VIOLET_ANIM,
    );
    scrub_f32(
        ui,
        "Erode Rate",
        &mut cfg.erode_rate,
        0.0..=0.5,
        0.25,
        "",
        CHROMA_CORAL_3D,
    );
    scrub_f32(
        ui,
        "Deposit Rate",
        &mut cfg.deposit_rate,
        0.0..=0.5,
        0.35,
        "",
        CHROMA_GOLD_POLYAMOUR,
    );
}

fn draw_layered_erosion_params(
    ui: &mut Ui,
    cfg: &mut foreplay_terrain::layered_erosion::LayeredErosionConfig,
) {
    use foreplay_terrain::layered_erosion::{ErosionPreset, LayeredErosionConfig};
    ui.horizontal(|ui| {
        for p in ErosionPreset::ALL {
            if ui.button(p.label()).clicked() {
                let seed = cfg.seed;
                *cfg = LayeredErosionConfig {
                    seed,
                    ..LayeredErosionConfig::preset(p)
                };
            }
        }
    });
    ui.add(Slider::new(&mut cfg.iterations, 1..=20).text("Iterations"));
    ui.add(Slider::new(&mut cfg.feature_size_m, 2.0..=50.0).text("Feature size (m)"));
    ui.add(Slider::new(&mut cfg.flow_force, 0.0..=4.0).text("Flow force"));
    ui.add(Slider::new(&mut cfg.weathering, 0.0..=1.0).text("Weathering"));
    ui.add(Slider::new(&mut cfg.bank_angle_deg, 5.0..=90.0).text("Bank angle"));
    ui.add(Slider::new(&mut cfg.cut_angle_deg, 5.0..=90.0).text("Cut angle"));
    ui.add(Slider::new(&mut cfg.repose_angle_deg, 5.0..=60.0).text("Repose angle"));
    ui.add(Slider::new(&mut cfg.strata_thickness_m, 0.0..=100.0).text("Rock band height (m)"));
    ui.add(Slider::new(&mut cfg.strata_hardness, 0.0..=0.95).text("Rock band hardness"));
}

fn draw_thermal_params(ui: &mut Ui, cfg: &mut ThermalErosionConfig) {
    ui.add(Slider::new(&mut cfg.iterations, 1..=64).text("Iterations"));
    scrub_f32(
        ui,
        "Talus Repose Angle",
        &mut cfg.talus_angle_deg,
        5.0..=80.0,
        36.0,
        "°",
        CHROMA_VIOLET_ANIM,
    );
    scrub_f32(
        ui,
        "Transfer Rate",
        &mut cfg.transfer_rate,
        0.0..=0.5,
        0.45,
        "",
        CHROMA_AMBER_AUDIO,
    );
}

fn draw_stochastic_params(ui: &mut Ui, cfg: &mut StochasticTransportConfig) {
    ui.horizontal(|ui| {
        ui.add(Slider::new(&mut cfg.iterations, 1..=48).text("Iterations"));
        ui.label("Seed");
        ui.add(DragValue::new(&mut cfg.seed).speed(1));
    });
    scrub_f32(
        ui,
        "Momentum Retention",
        &mut cfg.momentum_retention,
        0.0..=0.99,
        0.72,
        "",
        CHROMA_CYAN_2D,
    );
    scrub_f32(
        ui,
        "Entrainment",
        &mut cfg.entrainment,
        0.0..=0.5,
        0.2,
        "",
        CHROMA_CORAL_3D,
    );
    scrub_f32(
        ui,
        "Deposition",
        &mut cfg.deposition,
        0.0..=0.5,
        0.28,
        "",
        CHROMA_GOLD_POLYAMOUR,
    );
}

fn draw_living_weathering_params(ui: &mut Ui, cfg: &mut LivingWeatheringConfig) {
    ui.add(Slider::new(&mut cfg.iterations, 1..=32).text("Weathering Iterations"));
    scrub_f32(
        ui,
        "Road Erodibility",
        &mut cfg.road_erodibility,
        0.0..=0.1,
        0.001,
        "",
        CHROMA_MINT_UI,
    );
    scrub_f32(
        ui,
        "Shoulder Erodibility",
        &mut cfg.shoulder_erodibility,
        0.0..=1.0,
        0.15,
        "",
        CHROMA_GOLD_POLYAMOUR,
    );
    scrub_f32(
        ui,
        "Cut Face Erodibility",
        &mut cfg.cut_erodibility,
        0.0..=1.0,
        0.5,
        "",
        CHROMA_CORAL_3D,
    );
    scrub_f32(
        ui,
        "Rain Intensity",
        &mut cfg.rain_intensity,
        0.0..=1.0,
        0.2,
        "",
        CHROMA_CYAN_2D,
    );
}

fn draw_road_params(ui: &mut Ui, cfg: &mut RoadNetworkConfig) {
    let carriageway_m = cfg.road_half_width_m * 2.0;
    let cut_grade_pct = cfg.cut_angle_deg.to_radians().tan() * 100.0;
    let fill_grade_pct = cfg.fill_angle_deg.to_radians().tan() * 100.0;
    ui.horizontal_wrapped(|ui| {
        glass_badge(
            ui,
            &format!("Carriageway {carriageway_m:.1}m"),
            CHROMA_GOLD_POLYAMOUR,
        );
        glass_badge(
            ui,
            &format!("Cut {cut_grade_pct:.0}% / Fill {fill_grade_pct:.0}%"),
            CHROMA_CORAL_3D,
        );
        ui.label(
            RichText::new(format!("{} waypoints · Seed", cfg.waypoints.len()))
                .size(11.0)
                .color(STUDIO_OBSIDIAN_TEXT_MUTED),
        );
        ui.add(DragValue::new(&mut cfg.seed).speed(1));
    });

    ui.add_space(4.0);
    scrub_f32(
        ui,
        "Road Half-Width",
        &mut cfg.road_half_width_m,
        1.0..=24.0,
        4.5,
        " m",
        CHROMA_GOLD_POLYAMOUR,
    );
    let presets = [
        ("Dirt trail", RoadCorridorStyle::FOREST_TRAIL),
        ("Gravel road", RoadCorridorStyle::LOGGING_ROAD),
        ("Cobblestone", RoadCorridorStyle::COBBLE_LANE),
        ("Weathered concrete", RoadCorridorStyle::WEATHERED_CONCRETE),
        ("Asphalt", RoadCorridorStyle::ASPHALT_ROAD),
    ];
    let selected = cfg.corridor_style.map(|style| style.material);
    let label = presets
        .iter()
        .find(|(_, style)| Some(style.material) == selected)
        .map_or("Custom grading", |(label, _)| *label);
    egui::ComboBox::from_label("Road preset")
        .selected_text(label)
        .show_ui(ui, |ui| {
            if ui
                .selectable_label(selected.is_none(), "Custom grading")
                .clicked()
            {
                cfg.corridor_style = None;
            }
            for (label, style) in presets {
                if ui
                    .selectable_label(selected == Some(style.material), label)
                    .clicked()
                {
                    cfg.corridor_style = Some(style);
                    cfg.road_half_width_m = if style.material == RoadMaterial::Dirt {
                        1.0
                    } else {
                        2.65
                    };
                }
            }
        });
    if let Some(style) = &mut cfg.corridor_style {
        ui.horizontal_wrapped(|ui| {
            for (label, side) in ["Negative spline side", "Positive spline side"]
                .into_iter()
                .zip(&mut style.edges)
            {
                let edges = [
                    ("Soft verge", RoadEdge::SoftVerge),
                    ("Raised bank", RoadEdge::RaisedBank),
                    ("Angled ditch", RoadEdge::AngledDitch),
                    ("Raised divider", RoadEdge::Divider),
                ];
                let current = edges
                    .iter()
                    .find(|(_, edge)| *edge == *side)
                    .map_or("", |(label, _)| *label);
                egui::ComboBox::from_label(label)
                    .selected_text(current)
                    .show_ui(ui, |ui| {
                        for (label, edge) in edges {
                            ui.selectable_value(side, edge, label);
                        }
                    });
            }
        });
        scrub_f32(
            ui,
            "Shoulder width",
            &mut style.shoulder_m,
            0.0..=6.0,
            0.75,
            " m",
            CHROMA_GOLD_POLYAMOUR,
        );
        scrub_f32(
            ui,
            "Terrain transition",
            &mut style.transition_m,
            1.0..=12.0,
            5.5,
            " m",
            CHROMA_MINT_UI,
        );
        return;
    }
    scrub_f32(
        ui,
        "Shoulder Width",
        &mut cfg.shoulder_width_m,
        0.0..=12.0,
        2.0,
        " m",
        CHROMA_GOLD_POLYAMOUR,
    );
    scrub_f32(
        ui,
        "Ditch Width",
        &mut cfg.ditch_width_m,
        0.0..=10.0,
        2.0,
        " m",
        CHROMA_CYAN_2D,
    );
    scrub_f32(
        ui,
        "Ditch Depth",
        &mut cfg.ditch_depth_m,
        0.0..=3.0,
        0.45,
        " m",
        CHROMA_CYAN_2D,
    );
    scrub_f32(
        ui,
        "Cut Slope Angle",
        &mut cfg.cut_angle_deg,
        15.0..=85.0,
        56.0,
        "°",
        CHROMA_CORAL_3D,
    );
    scrub_f32(
        ui,
        "Fill Slope Angle",
        &mut cfg.fill_angle_deg,
        10.0..=75.0,
        32.0,
        "°",
        CHROMA_AMBER_AUDIO,
    );
    scrub_f32(
        ui,
        "Corridor Noise Fray",
        &mut cfg.noise_fray,
        0.0..=10.0,
        1.35,
        " m",
        CHROMA_MINT_UI,
    );
}

fn draw_river_params(ui: &mut Ui, cfg: &mut SRiverConfig) {
    let meander_cycles = 512.0 / cfg.meander_wavelength_m.max(10.0);
    ui.horizontal_wrapped(|ui| {
        glass_badge(
            ui,
            &format!("~{meander_cycles:.1} meander cycles"),
            CHROMA_CYAN_2D,
        );
        ui.label(
            RichText::new(format!("{} guide pts · Seed", cfg.waypoints.len()))
                .size(11.0)
                .color(STUDIO_OBSIDIAN_TEXT_MUTED),
        );
        ui.add(DragValue::new(&mut cfg.seed).speed(1));
    });

    ui.add_space(4.0);
    scrub_f32(
        ui,
        "Meander Amplitude",
        &mut cfg.meander_amplitude_m,
        0.0..=120.0,
        28.0,
        " m",
        CHROMA_CYAN_2D,
    );
    scrub_f32(
        ui,
        "Meander Wavelength",
        &mut cfg.meander_wavelength_m,
        20.0..=400.0,
        160.0,
        " m",
        CHROMA_CYAN_2D,
    );
    scrub_f32(
        ui,
        "Channel Width",
        &mut cfg.channel_width_m,
        2.0..=60.0,
        14.0,
        " m",
        CHROMA_MINT_UI,
    );
    scrub_f32(
        ui,
        "Channel Depth",
        &mut cfg.channel_depth_m,
        0.5..=20.0,
        4.5,
        " m",
        CHROMA_VIOLET_ANIM,
    );
    scrub_f32(
        ui,
        "Bank Shoulder",
        &mut cfg.bank_shoulder_m,
        1.0..=40.0,
        12.0,
        " m",
        CHROMA_GOLD_POLYAMOUR,
    );
    scrub_f32(
        ui,
        "Flow Speed",
        &mut cfg.flow_speed_mps,
        0.1..=12.0,
        2.4,
        " m/s",
        CHROMA_EMERALD_THREEJS,
    );
}

fn draw_aeolian_params(ui: &mut Ui, cfg: &mut AeolianDunesConfig) {
    ui.horizontal(|ui| {
        ui.add(Slider::new(&mut cfg.iterations, 1..=48).text("Saltation Steps"));
        ui.label("Seed");
        ui.add(DragValue::new(&mut cfg.seed).speed(1));
    });
    scrub_f32(
        ui,
        "Wind Speed",
        &mut cfg.wind_speed,
        0.1..=5.0,
        1.0,
        "",
        CHROMA_GOLD_POLYAMOUR,
    );
    scrub_f32(
        ui,
        "Sand Supply",
        &mut cfg.sand_supply,
        0.1..=20.0,
        4.0,
        " m",
        CHROMA_AMBER_AUDIO,
    );
    scrub_f32(
        ui,
        "Repose Angle",
        &mut cfg.repose_angle_deg,
        15.0..=45.0,
        33.0,
        "°",
        CHROMA_CORAL_3D,
    );
}

fn draw_glaciation_params(ui: &mut Ui, cfg: &mut GlaciationConfig) {
    ui.add(Slider::new(&mut cfg.iterations, 1..=48).text("SIA Steps"));
    scrub_f32(
        ui,
        "Snowline Altitude",
        &mut cfg.snowline_m,
        0.0..=600.0,
        120.0,
        " m",
        CHROMA_CYAN_2D,
    );
    scrub_f32(
        ui,
        "Ice Flow Rate",
        &mut cfg.ice_flow_rate,
        0.0..=1.0,
        0.35,
        "",
        CHROMA_CYAN_2D,
    );
    scrub_f32(
        ui,
        "Abrasion Rate",
        &mut cfg.abrasion_rate,
        0.0..=1.0,
        0.25,
        "",
        CHROMA_VIOLET_ANIM,
    );
    scrub_f32(
        ui,
        "Moraine Deposit",
        &mut cfg.moraine_deposit,
        0.0..=1.0,
        0.18,
        "",
        CHROMA_GOLD_POLYAMOUR,
    );
}

fn draw_vector_params(ui: &mut Ui, cfg: &mut VectorReshapeConfig) {
    scrub_f32(
        ui,
        "Target Delta",
        &mut cfg.target_delta_m,
        -150.0..=150.0,
        24.0,
        " m",
        CHROMA_MAGENTA_AI,
    );
    scrub_f32(
        ui,
        "Influence Radius",
        &mut cfg.influence_radius_m,
        4.0..=300.0,
        64.0,
        " m",
        CHROMA_CYAN_2D,
    );
    ui.add(Slider::new(&mut cfg.poisson_iterations, 1..=64).text("Poisson Iterations"));
}

fn draw_cliff_params(ui: &mut Ui, cfg: &mut Cliff27DConfig) {
    scrub_f32(
        ui,
        "Strata Frequency",
        &mut cfg.strata_frequency,
        0.01..=1.0,
        0.12,
        "",
        CHROMA_CORAL_3D,
    );
    scrub_f32(
        ui,
        "Hardness Contrast",
        &mut cfg.strata_hardness_contrast,
        0.0..=2.0,
        0.45,
        "",
        CHROMA_GOLD_POLYAMOUR,
    );
    scrub_f32(
        ui,
        "Fracture Slope",
        &mut cfg.fracture_slope_deg,
        25.0..=85.0,
        55.0,
        "°",
        CHROMA_AMBER_AUDIO,
    );
    scrub_f32(
        ui,
        "Overhang Depth",
        &mut cfg.overhang_depth_m,
        0.0..=20.0,
        3.5,
        " m",
        CHROMA_CORAL_3D,
    );
    ui.horizontal(|ui| {
        ui.label("Seed");
        ui.add(DragValue::new(&mut cfg.seed).speed(1));
    });
}

/// A first route from one side of the tile to the other; its pins can be moved.
fn route_across(origin: BevyVec2, size_m: f32, trail: bool) -> LandRoute {
    let pin = |x: f32, z: f32| [origin.x + x * size_m, 0.0, origin.y + z * size_m];
    let mut route = LandRoute::default();
    route.spec.points_m = vec![pin(0.05, 0.4), pin(0.95, 0.6)];
    if trail {
        route.max_grade = 0.18;
        route.spec.material = foreplay_ir::road::RoadMaterial::Dirt;
        route.spec.half_width_m = 0.9;
        route.spec.bmx = Some(foreplay_ir::road::BmxTrailProfile::default());
        route.jumps = Some(JumpLine::default());
    }
    route
}

fn draw_route_params(ui: &mut Ui, cfg: &mut RouteCarveConfig) {
    let normal = LandRoute::default();
    for (i, route) in cfg.routes.iter_mut().enumerate() {
        let widest = if route.spec.bmx.is_some() { 2.0 } else { 8.0 };
        ui.push_id(i, |ui| {
            scrub_f32(
                ui,
                "Half Width",
                &mut route.spec.half_width_m,
                0.5..=widest,
                f64::from(normal.spec.half_width_m),
                " m",
                CHROMA_AMBER_AUDIO,
            );
            scrub_f32(
                ui,
                "Steepest Climb",
                &mut route.max_grade,
                0.03..=0.3,
                f64::from(normal.max_grade),
                "",
                CHROMA_AMBER_AUDIO,
            );
            ui.checkbox(&mut route.follow_land, "Follow the land between pins");
            if route.spec.bmx.is_some() {
                draw_jump_params(ui, &mut route.jumps);
            } else {
                scrub_f32(
                    ui,
                    "Roughness",
                    &mut route.rough,
                    0.0..=1.0,
                    f64::from(normal.rough),
                    "",
                    CHROMA_AMBER_AUDIO,
                );
            }
            for (k, pin) in route.spec.points_m.iter_mut().enumerate() {
                ui.horizontal(|ui| {
                    ui.label(format!("Pin {}", k + 1));
                    ui.add(egui::DragValue::new(&mut pin[0]).suffix(" m x"));
                    ui.add(egui::DragValue::new(&mut pin[2]).suffix(" m z"));
                });
            }
        });
    }
    let mut on = cfg.paths.is_some();
    if ui.checkbox(&mut on, "Trails and animal paths").changed() {
        cfg.paths = on.then(PathNetwork::default);
    }
    if let Some(paths) = &mut cfg.paths {
        let normal = PathNetwork::default();
        ui.push_id("paths", |ui| draw_path_params(ui, paths, &normal));
    }
    let shaping = foreplay_terrain::landform::RouteShaping::default();
    scrub_f32(
        ui,
        "Ditch Depth",
        &mut cfg.shaping.ditch_depth_m,
        0.0..=2.0,
        f64::from(shaping.ditch_depth_m),
        " m",
        CHROMA_CYAN_2D,
    );
    scrub_f32(
        ui,
        "Culvert Spacing",
        &mut cfg.shaping.culvert_spacing_m,
        20.0..=400.0,
        f64::from(shaping.culvert_spacing_m),
        " m",
        CHROMA_CYAN_2D,
    );
    scrub_f32(
        ui,
        "Washouts",
        &mut cfg.shaping.washout,
        0.0..=3.0,
        f64::from(shaping.washout),
        "",
        CHROMA_CYAN_2D,
    );
    draw_carve_params(ui, &mut cfg.carve);
}

fn draw_jump_params(ui: &mut Ui, jumps: &mut Option<JumpLine>) {
    let mut on = jumps.is_some();
    if ui.checkbox(&mut on, "Dirt jumps").changed() {
        *jumps = on.then(JumpLine::default);
    }
    let Some(line) = jumps else { return };
    let normal = JumpLine::default();
    ui.horizontal(|ui| {
        ui.label("Jumps");
        ui.add(DragValue::new(&mut line.count).range(1..=40));
        ui.checkbox(&mut line.gaps, "Gaps");
    });
    for (label, value, range, normal, unit) in [
        (
            "Lip Height",
            &mut line.lip_height_m,
            0.3..=5.0,
            normal.lip_height_m,
            " m",
        ),
        (
            "Takeoff",
            &mut line.takeoff_deg,
            12.0..=60.0,
            normal.takeoff_deg,
            "°",
        ),
        (
            "Rider Speed",
            &mut line.speed_mps,
            3.0..=20.0,
            normal.speed_mps,
            " m/s",
        ),
    ] {
        scrub_f32(
            ui,
            label,
            value,
            range,
            f64::from(normal),
            unit,
            CHROMA_CORAL_3D,
        );
    }
}

fn draw_path_params(ui: &mut Ui, paths: &mut PathNetwork, normal: &PathNetwork) {
    for (label, value, range, normal, unit) in [
        (
            "Spacing",
            &mut paths.spacing_m,
            20.0..=400.0,
            normal.spacing_m,
            " m",
        ),
        (
            "Rough Tracks",
            &mut paths.tracks,
            0.0..=4.0,
            normal.tracks,
            "",
        ),
        ("Bike Trails", &mut paths.bikes, 0.0..=4.0, normal.bikes, ""),
        (
            "Animal Trails",
            &mut paths.animals,
            0.0..=4.0,
            normal.animals,
            "",
        ),
        (
            "Goat Climbs",
            &mut paths.climbs,
            0.0..=4.0,
            normal.climbs,
            "",
        ),
        (
            "Wall Shelves",
            &mut paths.shelves,
            0.0..=1.0,
            normal.shelves,
            "",
        ),
        ("Path Width", &mut paths.width, 0.3..=4.0, normal.width, ""),
    ] {
        scrub_f32(
            ui,
            label,
            value,
            range,
            f64::from(normal),
            unit,
            CHROMA_AMBER_AUDIO,
        );
    }
}

fn draw_carve_params(ui: &mut Ui, cfg: &mut CarveConfig) {
    let normal = CarveConfig::default();
    scrub_f32(
        ui,
        "Soil",
        &mut cfg.soil_m,
        0.0..=8.0,
        f64::from(normal.soil_m),
        " m",
        CHROMA_AMBER_AUDIO,
    );
    scrub_f32(
        ui,
        "Outlet Drop",
        &mut cfg.outlet_drop_m,
        0.0..=600.0,
        f64::from(normal.outlet_drop_m),
        " m",
        CHROMA_CORAL_3D,
    );
    scrub_f32(
        ui,
        "Channel Area",
        &mut cfg.channel_area_m2,
        200.0..=200000.0,
        f64::from(normal.channel_area_m2),
        " m²",
        CHROMA_AMBER_AUDIO,
    );
    scrub_f32(
        ui,
        "Cut Back",
        &mut cfg.headward_reach_m,
        0.0..=16000.0,
        f64::from(normal.headward_reach_m),
        " m",
        CHROMA_CORAL_3D,
    );
    scrub_f32(
        ui,
        "Bed Half Width",
        &mut cfg.channel_half_width_m,
        0.0..=60.0,
        f64::from(normal.channel_half_width_m),
        " m",
        CHROMA_AMBER_AUDIO,
    );
    scrub_f32(
        ui,
        "Wall Variation",
        &mut cfg.wall_variation,
        0.0..=1.0,
        f64::from(normal.wall_variation),
        "",
        CHROMA_VIOLET_ANIM,
    );
    scrub_f32(
        ui,
        "Scree",
        &mut cfg.scree,
        0.0..=1.0,
        f64::from(normal.scree),
        "",
        CHROMA_GOLD_POLYAMOUR,
    );
    scrub_f32(
        ui,
        "Repose",
        &mut cfg.repose_deg,
        20.0..=45.0,
        f64::from(normal.repose_deg),
        "°",
        CHROMA_GOLD_POLYAMOUR,
    );
    scrub_f32(
        ui,
        "Bed Thickness",
        &mut cfg.bedrock.formation_m,
        2.0..=150.0,
        f64::from(normal.bedrock.formation_m),
        " m",
        CHROMA_CORAL_3D,
    );
    scrub_f32(
        ui,
        "Bed Unevenness",
        &mut cfg.bedrock.variation,
        0.0..=1.0,
        f64::from(normal.bedrock.variation),
        "",
        CHROMA_VIOLET_ANIM,
    );
    scrub_f32(
        ui,
        "Dip",
        &mut cfg.bedrock.dip_deg,
        0.0..=60.0,
        f64::from(normal.bedrock.dip_deg),
        "°",
        CHROMA_AMBER_AUDIO,
    );
    scrub_f32(
        ui,
        "Dip Direction",
        &mut cfg.bedrock.dip_azimuth_deg,
        0.0..=360.0,
        f64::from(normal.bedrock.dip_azimuth_deg),
        "°",
        CHROMA_AMBER_AUDIO,
    );
    scrub_f32(
        ui,
        "Fold Height",
        &mut cfg.bedrock.fold_amplitude_m,
        0.0..=120.0,
        f64::from(normal.bedrock.fold_amplitude_m),
        " m",
        CHROMA_VIOLET_ANIM,
    );
    scrub_f32(
        ui,
        "Strong Bed Angle",
        &mut cfg.bedrock.hard_angle_deg,
        35.0..=85.0,
        f64::from(normal.bedrock.hard_angle_deg),
        "°",
        CHROMA_CORAL_3D,
    );
    scrub_f32(
        ui,
        "Weak Bed Angle",
        &mut cfg.bedrock.soft_angle_deg,
        10.0..=60.0,
        f64::from(normal.bedrock.soft_angle_deg),
        "°",
        CHROMA_GOLD_POLYAMOUR,
    );
    ui.horizontal(|ui| {
        ui.label("Seed");
        ui.add(DragValue::new(&mut cfg.bedrock.seed).speed(1));
    });
}

fn draw_terrace_params(ui: &mut Ui, cfg: &mut TerraceConfig) {
    scrub_f32(
        ui,
        "Step",
        &mut cfg.step_m,
        0.5..=80.0,
        20.0,
        " m",
        CHROMA_CORAL_3D,
    );
    scrub_f32(
        ui,
        "Unevenness",
        &mut cfg.variation,
        0.0..=1.0,
        0.3,
        "",
        CHROMA_VIOLET_ANIM,
    );
    scrub_f32(
        ui,
        "Edge",
        &mut cfg.edge,
        0.01..=0.5,
        0.12,
        "",
        CHROMA_AMBER_AUDIO,
    );
    scrub_f32(
        ui,
        "Bench Fall",
        &mut cfg.bench_fall,
        0.0..=0.5,
        0.04,
        "",
        CHROMA_GOLD_POLYAMOUR,
    );
}

fn draw_distort_params(ui: &mut Ui, cfg: &mut DistortConfig) {
    scrub_f32(
        ui,
        "Amount",
        &mut cfg.amount_m,
        0.0..=80.0,
        14.0,
        " m",
        CHROMA_VIOLET_ANIM,
    );
    scrub_f32(
        ui,
        "Size",
        &mut cfg.size_m,
        10.0..=600.0,
        110.0,
        " m",
        CHROMA_AMBER_AUDIO,
    );
    ui.horizontal(|ui| {
        ui.label("Seed");
        ui.add(DragValue::new(&mut cfg.seed).speed(1));
    });
}

fn draw_feature_mask_params(ui: &mut Ui, cfg: &mut FeatureMaskConfig) {
    ui.horizontal(|ui| {
        ui.label("Name");
        ui.text_edit_singleline(&mut cfg.name);
    });
    let mut range = |label: &str, value: &mut Option<[f32; 2]>, start: [f32; 2], speed: f32| {
        ui.horizontal(|ui| {
            let mut on = value.is_some();
            if ui.checkbox(&mut on, label).changed() {
                *value = on.then_some(start);
            }
            if let Some([low, high]) = value {
                ui.add(DragValue::new(low).speed(speed));
                ui.add(DragValue::new(high).speed(speed));
            }
        });
    };
    range("Slope °", &mut cfg.slope_deg, [20.0, 70.0], 0.5);
    range("Height m", &mut cfg.height_m, [0.0, 100.0], 1.0);
    range("Facing ° / spread", &mut cfg.facing_deg, [90.0, 60.0], 1.0);
    range("Openness", &mut cfg.openness, [0.0, 0.6], 0.01);
    range("Hollows", &mut cfg.concavity, [0.55, 1.0], 0.01);
    ui.checkbox(&mut cfg.invert, "Invert");
}

fn draw_ground_params(ui: &mut Ui, cfg: &mut GroundConfig) {
    ui.label("Root depth, drainage and light guide tree and grass cover. Traffic clears paths and exposes debris.");
    ui.horizontal_wrapped(|ui| {
        for (look, name) in [
            (GroundLook::RedCanyon, "Red canyon"),
            (GroundLook::Alpine, "Alpine"),
            (GroundLook::Badlands, "Badlands"),
            (GroundLook::Highland, "Highland"),
        ] {
            ui.selectable_value(&mut cfg.look, look, name);
        }
    });
    scrub_f32(
        ui,
        "Plants",
        &mut cfg.plants,
        0.0..=2.0,
        1.0,
        "",
        CHROMA_EMERALD_THREEJS,
    );
    let mut snow = cfg.snow_line_m.is_some();
    if ui.checkbox(&mut snow, "Snow").changed() {
        cfg.snow_line_m = snow.then_some(400.0);
    }
    if let Some(line) = &mut cfg.snow_line_m {
        scrub_f32(
            ui,
            "Snow Line",
            line,
            0.0..=2000.0,
            400.0,
            " m",
            CHROMA_CYAN_2D,
        );
    }
}

fn draw_colorize_params(ui: &mut Ui, cfg: &mut ColorizeConfig) {
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new("Colorize Style")
                .size(11.0)
                .color(STUDIO_OBSIDIAN_TEXT_MUTED),
        );
        egui::ComboBox::from_id_salt("terrain_colorize_preset")
            .selected_text(colorize_preset_label(cfg.preset))
            .width(180.0)
            .show_ui(ui, |ui| {
                for preset in ALL_COLORIZE_PRESETS {
                    ui.selectable_value(&mut cfg.preset, preset, colorize_preset_label(preset));
                }
            });
    });

    ui.add_space(4.0);
    scrub_f32(
        ui,
        "Snow Altitude",
        &mut cfg.snow_altitude_m,
        0.0..=800.0,
        240.0,
        " m",
        CHROMA_CYAN_2D,
    );
    scrub_f32(
        ui,
        "Rock Slope Threshold",
        &mut cfg.rock_slope_deg,
        5.0..=85.0,
        38.0,
        "°",
        CHROMA_AMBER_AUDIO,
    );
    scrub_f32(
        ui,
        "Moisture Weight",
        &mut cfg.moisture_weight,
        0.0..=2.0,
        0.65,
        "",
        CHROMA_EMERALD_THREEJS,
    );
}

fn draw_combine_params(ui: &mut Ui, cfg: &mut CombineConfig) {
    ui.horizontal_wrapped(|ui| {
        ui.label("Combine Op");
        egui::ComboBox::from_id_salt("terrain_combine_op")
            .selected_text(format!("{:?}", cfg.op))
            .width(110.0)
            .show_ui(ui, |ui| {
                for op in [
                    CombineOp::Add,
                    CombineOp::Subtract,
                    CombineOp::Multiply,
                    CombineOp::Min,
                    CombineOp::Max,
                    CombineOp::Lerp,
                ] {
                    ui.selectable_value(&mut cfg.op, op, format!("{op:?}"));
                }
            });
    });
    scrub_f32(
        ui,
        "Blend Weight",
        &mut cfg.weight,
        0.0..=2.0,
        0.5,
        "",
        CHROMA_VIOLET_ANIM,
    );
}

fn draw_output_params(ui: &mut Ui, cfg: &mut OutputConfig) {
    ui.horizontal_wrapped(|ui| {
        toggle_pill(
            ui,
            "Analytical Masks",
            &mut cfg.emit_analytical_masks,
            CHROMA_MINT_UI,
        );
        toggle_pill(
            ui,
            "PCG Scatter Points",
            &mut cfg.emit_scatter,
            CHROMA_EMERALD_THREEJS,
        );
    });
    ui.add_space(4.0);
    scrub_f32(
        ui,
        "Scatter Spacing",
        &mut cfg.scatter_spacing_m,
        2.0..=64.0,
        16.0,
        " m",
        CHROMA_MINT_UI,
    );
}

fn draw_telemetry_and_status(ui: &mut Ui, state: &TerrainGraphPanelState) {
    Frame::NONE
        .fill(SEXOS_GLASS_CARD)
        .stroke(Stroke::NONE)
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(9, 6))
        .show(ui, |ui| {
            if let Some(rep) = &state.last_eval_report {
                let (min_h, max_h) = rep.output.heightfield.min_max();
                let mask_count = rep.output.masks.len();
                let scatter_count = rep.output.scatter_points.len();
                ui.horizontal_wrapped(|ui| {
                    glass_badge(
                        ui,
                        &format!(
                            "{}x{}px",
                            rep.output.heightfield.width, rep.output.heightfield.height
                        ),
                        CHROMA_CYAN_2D,
                    );
                    glass_badge(
                        ui,
                        &format!("H [{min_h:.1}..{max_h:.1}m]"),
                        CHROMA_EMERALD_THREEJS,
                    );
                    glass_badge(
                        ui,
                        &format!("{mask_count} masks · {scatter_count} scatter"),
                        CHROMA_MINT_UI,
                    );
                    glass_badge(
                        ui,
                        &format!(
                            "{} cached / {} eval ({:.2} ms)",
                            rep.hits, rep.misses, state.last_eval_ms
                        ),
                        CHROMA_GOLD_POLYAMOUR,
                    );
                });
                ui.add_space(4.0);
            }

            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(&state.status_message)
                        .size(11.0)
                        .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                );
                if state.walkthrough_requested {
                    glass_badge(ui, "1P WALKTHROUGH ARMED", CHROMA_CORAL_3D);
                }
                if state.drive_sculpt_live {
                    glass_badge(ui, "DRIVE & SCULPT LIVE", CHROMA_GOLD_POLYAMOUR);
                }
            });
        });
}

fn collect_node_snapshots(graph: &TerrainGraph, cache: &GraphCache) -> Vec<NodeRowSnapshot> {
    let ids = graph
        .topological_order()
        .unwrap_or_else(|_| graph.node_ids().collect());
    let mut out = Vec::with_capacity(ids.len());
    for id in ids {
        let Ok(node) = graph.get_node(id) else {
            continue;
        };
        let effective_px = graph.effective_resolution(id).unwrap_or(256);
        let merkle = graph.node_merkle_hash(id).unwrap_or_default();
        let dirty = cache.get_hash(id) != Some(merkle);
        let upstream_list: Vec<String> = node
            .inputs
            .iter()
            .flatten()
            .map(|up| format!("#{}", up.index))
            .collect();
        let upstream_summary = if upstream_list.is_empty() {
            "root".to_owned()
        } else {
            format!("<- {}", upstream_list.join(", "))
        };
        out.push(NodeRowSnapshot {
            id,
            label: node.label.clone(),
            kind_badge: kind_display_name(&node.kind).to_owned(),
            resolution: node.resolution,
            effective_px,
            merkle,
            dirty,
            accent: kind_accent(&node.kind),
            upstream_summary,
        });
    }
    out
}

fn scrub_f32(
    ui: &mut Ui,
    label: &str,
    value: &mut f32,
    range: std::ops::RangeInclusive<f64>,
    default_val: f64,
    unit: &str,
    accent: Color32,
) {
    let mut v = f64::from(*value);
    if feelspec_scrub_bar(
        ui,
        FieldLabel::from(label),
        &mut v,
        *range.start(),
        *range.end(),
        default_val,
        unit,
        accent,
    ) {
        *value = v as f32;
    }
    ui.add_space(2.0);
}

fn action_pill_button(ui: &mut Ui, label: &str, accent: Color32) -> egui::Response {
    let btn = egui::Button::new(
        RichText::new(label)
            .size(11.5)
            .strong()
            .color(Color32::WHITE),
    )
    .fill(Color32::from_rgba_unmultiplied(
        accent.r(),
        accent.g(),
        accent.b(),
        52,
    ))
    .stroke(Stroke::NONE)
    .corner_radius(CornerRadius::same(9));
    ui.add(btn)
}

fn quick_mini_pill(ui: &mut Ui, label: &str, accent: Color32) -> egui::Response {
    let btn = egui::Button::new(RichText::new(label).size(10.0).strong().color(accent))
        .fill(Color32::from_rgba_unmultiplied(
            accent.r(),
            accent.g(),
            accent.b(),
            28,
        ))
        .stroke(Stroke::NONE)
        .corner_radius(CornerRadius::same(7));
    ui.add(btn)
}

fn glass_badge(ui: &mut Ui, text: &str, accent: Color32) {
    Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(
            accent.r(),
            accent.g(),
            accent.b(),
            34,
        ))
        .stroke(Stroke::NONE)
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::symmetric(6, 2))
        .show(ui, |ui| {
            ui.label(RichText::new(text).size(10.0).strong().color(accent));
        });
}

fn short_hex(hash: MerkleHash) -> String {
    format!("{:08x}", hash.0[0] >> 32)
}

fn resolution_tier_label(tier: ResolutionTier) -> &'static str {
    match tier {
        ResolutionTier::Res256 => "256",
        ResolutionTier::Res512 => "512",
        ResolutionTier::Res1K => "1K",
        ResolutionTier::Res2K => "2K",
        ResolutionTier::Res4K => "4K",
        ResolutionTier::Res8K => "8K",
        ResolutionTier::Inherit => "Inherit",
    }
}

fn colorize_preset_label(preset: ColorizePreset) -> &'static str {
    match preset {
        ColorizePreset::FernbankTemperate => "Fernbank Temperate",
        ColorizePreset::RealisticAlpine => "Realistic Alpine",
        ColorizePreset::AthenaionMediterranean => "Athenaion Mediterranean",
        ColorizePreset::AridDesert => "Arid Desert",
        ColorizePreset::Volcanic => "Volcanic",
    }
}

fn kind_display_name(kind: &TerrainNodeKind) -> &'static str {
    match kind {
        TerrainNodeKind::NoiseFbm(_) => "NoiseFbm",
        TerrainNodeKind::Mountain(c) => match c.mode {
            MountainMode::Imposing => "Mountain(Imposing)",
            MountainMode::Expansive => "Mountain(Expansive)",
        },
        TerrainNodeKind::RoadNetwork(_) => "RoadNetwork",
        TerrainNodeKind::SRiver(_) => "SRiver",
        TerrainNodeKind::HydraulicErosion(_) => "HydraulicErosion",
        TerrainNodeKind::LayeredErosion(_) => "LayeredErosion",
        TerrainNodeKind::ThermalErosion(_) => "ThermalErosion",
        TerrainNodeKind::StochasticTransport(_) => "StochasticTransport",
        TerrainNodeKind::LivingWeathering(_) => "LivingWeathering",
        TerrainNodeKind::AeolianDunes(_) => "AeolianDunes",
        TerrainNodeKind::Glaciation(_) => "Glaciation",
        TerrainNodeKind::VectorReshape(_) => "VectorReshape",
        TerrainNodeKind::Cliff27D(_) => "Cliff27D",
        TerrainNodeKind::Colorize(_) => "Colorize",
        TerrainNodeKind::Combine(_) => "Combine",
        TerrainNodeKind::Output(_) => "Output",
        TerrainNodeKind::CarveBedrock(_) => "Rock Layers",
        TerrainNodeKind::CarveWithRoutes(_) => "Rock Layers + Routes",
        TerrainNodeKind::Terrace(_) => "Terrace",
        TerrainNodeKind::Distort(_) => "Distort",
        TerrainNodeKind::FeatureMask(_) => "Feature Mask",
        TerrainNodeKind::PaintGround(_) => "Ground & Ecology",
    }
}

fn kind_accent(kind: &TerrainNodeKind) -> Color32 {
    match kind {
        TerrainNodeKind::NoiseFbm(_)
        | TerrainNodeKind::SRiver(_)
        | TerrainNodeKind::Glaciation(_) => CHROMA_CYAN_2D,
        TerrainNodeKind::Mountain(_) | TerrainNodeKind::Cliff27D(_) => CHROMA_CORAL_3D,
        TerrainNodeKind::RoadNetwork(_)
        | TerrainNodeKind::LivingWeathering(_)
        | TerrainNodeKind::AeolianDunes(_) => CHROMA_GOLD_POLYAMOUR,
        TerrainNodeKind::HydraulicErosion(_)
        | TerrainNodeKind::LayeredErosion(_)
        | TerrainNodeKind::ThermalErosion(_)
        | TerrainNodeKind::StochasticTransport(_)
        | TerrainNodeKind::Combine(_) => CHROMA_VIOLET_ANIM,
        TerrainNodeKind::CarveBedrock(_)
        | TerrainNodeKind::CarveWithRoutes(_)
        | TerrainNodeKind::Terrace(_) => CHROMA_CORAL_3D,
        TerrainNodeKind::Distort(_) | TerrainNodeKind::FeatureMask(_) => CHROMA_VIOLET_ANIM,
        TerrainNodeKind::PaintGround(_) => CHROMA_EMERALD_THREEJS,
        TerrainNodeKind::VectorReshape(_) => CHROMA_MAGENTA_AI,
        TerrainNodeKind::Colorize(_) => CHROMA_EMERALD_THREEJS,
        TerrainNodeKind::Output(_) => CHROMA_MINT_UI,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn starter_preset_is_acyclic_and_evaluates_cleanly_via_cpu_parallel() {
        let mut state = TerrainGraphPanelState::starter_preset();
        assert_eq!(state.graph.node_count(), 7);
        assert_eq!(state.preview_resolution, ResolutionTier::Res256);

        let order = state
            .graph
            .topological_order()
            .expect("starter preset graph must be a valid acyclic DAG");
        assert_eq!(order.len(), 7);

        let backend = CpuParallelBackend::new(2);
        let report = state
            .evaluate_dirty_with_backend(&backend)
            .expect("starter preset must evaluate cleanly");

        assert_eq!(report.misses, 7);
        assert_eq!(report.hits, 0);
        assert_eq!(report.output.heightfield.width, 256);
        assert_eq!(report.output.heightfield.height, 256);
        assert!(report.output.masks.contains_key("erosion_mask"));
        assert!(report.output.masks.contains_key("river_mask"));
        assert!(report.output.masks.contains_key("biome_snow"));
        assert!(report.output.masks.contains_key("slope_radians"));
        assert!(!report.output.scatter_points.is_empty());

        let (min_h, max_h) = report.output.heightfield.min_max();
        assert!(min_h.is_finite() && max_h.is_finite() && max_h > min_h);

        // Second evaluation with zero edits hits 100% cache.
        let report_cached = state
            .evaluate_dirty_with_backend(&backend)
            .expect("cached re-evaluation must succeed");
        assert_eq!(report_cached.hits, 7);
        assert_eq!(report_cached.misses, 0);
    }

    #[test]
    fn downstream_resolution_and_param_edits_preserve_upstream_cache() {
        let mut state = TerrainGraphPanelState::starter_preset();
        let backend = CpuParallelBackend::new(2);

        let order = state.graph.topological_order().unwrap();
        assert_eq!(order.len(), 7);
        let noise_id = order[0];
        let mountain_id = order[1];
        let erosion_id = order[2];
        let road_id = order[3];
        let river_id = order[4];
        let colorize_id = order[5];
        let output_id = order[6];

        // Warm full cache at 256px.
        let first = state.evaluate_dirty_with_backend(&backend).unwrap();
        assert_eq!(first.misses, 7);
        assert_eq!(first.hits, 0);

        // 1. Change downstream Colorize preset + snow altitude: Noise..SRiver stay cached!
        if let TerrainNodeKind::Colorize(cfg) =
            &mut state.graph.get_node_mut(colorize_id).unwrap().kind
        {
            cfg.preset = ColorizePreset::RealisticAlpine;
            cfg.snow_altitude_m = 185.0;
        }
        assert_eq!(state.is_node_dirty(noise_id), Some(false));
        assert_eq!(state.is_node_dirty(river_id), Some(false));
        assert_eq!(state.is_node_dirty(colorize_id), Some(true));
        assert_eq!(state.is_node_dirty(output_id), Some(true));

        let rep_param = state.evaluate_dirty_with_backend(&backend).unwrap();
        assert_eq!(
            rep_param.cached_nodes,
            vec![noise_id, mountain_id, erosion_id, road_id, river_id]
        );
        assert_eq!(rep_param.evaluated_nodes, vec![colorize_id, output_id]);
        assert_eq!(rep_param.hits, 5);
        assert_eq!(rep_param.misses, 2);

        // 2. Change downstream SRiver ResolutionTier to Res512: Noise..RoadNetwork MUST remain cached!
        state
            .set_node_resolution(river_id, ResolutionTier::Res512)
            .unwrap();
        assert_eq!(state.graph.effective_resolution(road_id).unwrap(), 256);
        assert_eq!(state.graph.effective_resolution(river_id).unwrap(), 512);
        assert_eq!(state.graph.effective_resolution(output_id).unwrap(), 512);

        let rep_res = state.evaluate_dirty_with_backend(&backend).unwrap();
        assert_eq!(
            rep_res.cached_nodes,
            vec![noise_id, mountain_id, erosion_id, road_id]
        );
        assert_eq!(
            rep_res.evaluated_nodes,
            vec![river_id, colorize_id, output_id]
        );
        assert_eq!(rep_res.output.heightfield.width, 512);
        assert_eq!(rep_res.output.heightfield.height, 512);
    }

    #[test]
    fn a_new_map_starts_with_roads_and_trails() {
        let default = TerrainGraphPanelState::default();
        for place in [MapPlace::Highland, MapPlace::Alpine] {
            let map = MapConfig {
                place,
                seed: 5,
                ..default.new_map.clone()
            };
            let mut state = TerrainGraphPanelState::map_preset(&map);
            let nodes = if place == MapPlace::Alpine { 5 } else { 4 };
            assert_eq!(state.graph.node_count(), nodes, "{place:?}");
            let output = &state.evaluate_dirty().expect("a new map evaluates").output;
            for mask in ["soil_m", "ground_moisture", "ground_nutrients", "ground_sunlight", "ground_debris", "ground_weathering"] {
                assert!(output.masks.contains_key(mask), "{place:?} missing {mask}");
            }
            for mask in ["path_trodden", "road_footprint"] {
                let mask = output.masks.get(mask).expect(mask);
                let worn = (0..mask.width * mask.height)
                    .filter(|k| mask.get_f32(k % mask.width, k / mask.width) > 0.3)
                    .count();
                assert!(worn > 100, "{place:?}: {worn} worn cells");
            }
        }
    }

    #[test]
    fn walkthrough_and_drive_sculpt_transitions_are_deterministic() {
        let mut state = TerrainGraphPanelState::default();
        assert!(!state.walkthrough_requested);
        assert!(!state.drive_sculpt_live);

        // Toggle Drive & Sculpt deterministically off -> on -> off
        assert!(state.toggle_drive_sculpt());
        assert!(state.drive_sculpt_live);
        assert!(!state.toggle_drive_sculpt());
        assert!(!state.drive_sculpt_live);

        // Trigger 1P Walkthrough deterministically
        state.trigger_walkthrough();
        assert!(state.walkthrough_requested);
        assert!(state.status_message.contains("1P Walkthrough requested"));

        state.clear_walkthrough_request();
        assert!(!state.walkthrough_requested);
    }

    #[test]
    fn compact_seed_export_stays_under_10kb_and_roundtrips_merkle_hash() {
        let mut state = TerrainGraphPanelState::default();
        let export = state
            .export_10kb_seed()
            .expect("starter preset seed export must succeed");
        assert!(
            export.within_10kb,
            "seed payload {} bytes exceeded 10KB budget",
            export.byte_len
        );
        assert!(export.byte_len < MAX_COMPACT_SEED_BYTES);

        let bundle: TerrainSeedBundle =
            serde_json::from_str(&export.json).expect("seed bundle must roundtrip");
        let restored_out = bundle.graph.find_output_node().unwrap();
        assert_eq!(
            bundle.graph.node_merkle_hash(restored_out).unwrap(),
            export.root_hash
        );
    }

    #[test]
    fn bake_8k_stages_output_resolution_and_gpu_pool_vram() {
        let mut state = TerrainGraphPanelState::default();
        let plan = state.stage_bake_8k().expect("8K bake staging must succeed");
        assert_eq!(plan.resolution_px, 8192);
        assert_eq!(state.preview_resolution, ResolutionTier::Res8K);
        assert_eq!(
            state.graph.effective_resolution(plan.output_node).unwrap(),
            8192
        );
        assert!(plan.estimated_vram_bytes > 0);
    }

    #[test]
    fn preview_resolution_and_insert_before_output_guards() {
        let mut state = TerrainGraphPanelState::default();
        assert!(
            state
                .set_preview_resolution(ResolutionTier::Inherit)
                .is_err()
        );
        state
            .set_preview_resolution(ResolutionTier::Res512)
            .expect("explicit preview resolution must succeed");
        assert_eq!(state.preview_resolution, ResolutionTier::Res512);

        let before = state.graph.node_count();
        let inserted = state
            .insert_node_before_output(
                TerrainNodeKind::Cliff27D(Cliff27DConfig::default()),
                "Cliff 2.7D",
            )
            .expect("inserting unary node before Output must succeed");
        assert_eq!(state.graph.node_count(), before + 1);
        assert_eq!(state.selected_node, Some(inserted));

        let out_id = state.graph.find_output_node().unwrap();
        let out_node = state.graph.get_node(out_id).unwrap();
        assert_eq!(out_node.inputs.first().copied().flatten(), Some(inserted));
        assert!(state.graph.topological_order().is_ok());
    }

    #[test]
    fn headless_egui_renders_panel_cleanly_across_starter_nodes() {
        let mut state = TerrainGraphPanelState::default();
        let order = state.graph.topological_order().unwrap();
        let ctx = egui::Context::default();

        for node_id in order {
            state.selected_node = Some(node_id);
            let output = crate::worldcraft::run_test_ui(&ctx, egui::RawInput::default(), |ui| {
                draw_terrain_graph_panel(ui, &mut state);
            });
            assert!(
                !output.shapes.is_empty(),
                "rendering node {node_id} produced zero paint shapes"
            );
        }
    }
}
