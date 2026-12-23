//! Universal Studio Toolkit Inspector Panels (`foreplay-editor`, GPL-3.0-only).
//!
//! Provides [`UniversalToolkitPanel`], a Logic Pro / Studio Obsidian dockable
//! 5-tab studio inspector strictly emitting invertible [`EditorCommand`]s:
//! 1. **Skate & Worlds**: Switch between the 4 historical-mythic worlds (`1960s Havana`,
//!    `Ancient Mid-Erupting Krakatoa`, `Ancient Aliens Atlantis-Egypt`,
//!    `Ancient Athens Hills`), hero rigs (`Andreas`, `Ian Crossland`, `Suprasurfer`),
//!    and Flick-It / pop / grind `FeelSpec` sliders.
//! 2. **Water & Celestial**: Live controls for wind speed, swell height, Jerlov
//!    turbidity, foam threshold, solar hour (`0..24`), and atmospheric haze.
//! 3. **GAS, Duel & FPS**: Rollback frame scrubber preview, ATB/Posture tuning,
//!    and weapon sway/recoil/ADS knobs.
//! 4. **AI & World Director**: 4-Tier LOD radius bands (`Tier0..Tier3` hysteresis
//!    visualizer) and Utility/GOAP/ORCA crowd tuning knobs.
//! 5. **Mannequins & Locomotion**: Standard engine mannequin & cross-rig switcher,
//!    procedural wardrobe customizer, interactive 2D BlendSpace XY pad, Bollo
//!    quintic inertialization, per-bone feather masks, and Clip Crafter gait knobs.

use std::collections::BTreeMap;

use egui::{
    Align2, Color32, FontId, Pos2, Rect, RichText, ScrollArea, Sense, Stroke, StrokeKind, Ui, Vec2,
};
use foreplay_core::world_director::{DirectorTier, TierHysteresisBand, WorldDirectorConfig};
use foreplay_ir::{EditorCommand, FeelSpecKnob, IrNode, IrScene, IrValue};
use foreplay_physics::skate::SkateTuning;
use foreplay_render::{
    CelestialFeelSpec, DayPhase, JerlovWaterOptics, WaterFeelSpec, evaluate_sky_palette,
};

use crate::locomotion_studio::LocomotionStudioState;
use crate::theme::{
    CHROMA_AMBER_AUDIO, CHROMA_CORAL_3D, CHROMA_CYAN_2D, CHROMA_EMERALD_THREEJS,
    CHROMA_GOLD_POLYAMOUR, CHROMA_MAGENTA_AI, CHROMA_MINT_UI, CHROMA_VIOLET_ANIM,
    STUDIO_OBSIDIAN_ACCENT, STUDIO_OBSIDIAN_BORDER, STUDIO_OBSIDIAN_CANVAS, STUDIO_OBSIDIAN_CARD,
    STUDIO_OBSIDIAN_PANEL, STUDIO_OBSIDIAN_TEXT_MUTED, STUDIO_OBSIDIAN_TEXT_NORMAL,
};
use crate::widgets::rotary_arc_knob_f64;

/// Top-level studio tabs hosted by [`UniversalToolkitPanel`].
#[derive(
    Clone, Copy, PartialEq, Eq, Hash, Debug, Default, serde::Serialize, serde::Deserialize,
)]
pub enum ToolkitTab {
    #[default]
    SkateAndWorlds,
    WaterAndCelestial,
    GasDuelAndFps,
    AiAndWorldDirector,
    MannequinsAndLocomotion,
}

impl ToolkitTab {
    /// Ordered list of all 5 toolkit tabs.
    pub const ALL: [Self; 5] = [
        Self::SkateAndWorlds,
        Self::WaterAndCelestial,
        Self::GasDuelAndFps,
        Self::AiAndWorldDirector,
        Self::MannequinsAndLocomotion,
    ];

    /// Human-readable tab label.
    #[must_use]
    pub const fn title(self) -> &'static str {
        match self {
            Self::SkateAndWorlds => "Skate & Worlds",
            Self::WaterAndCelestial => "Water & Celestial",
            Self::GasDuelAndFps => "GAS, Duel & FPS",
            Self::AiAndWorldDirector => "AI & World Director",
            Self::MannequinsAndLocomotion => "Mannequins & Locomotion",
        }
    }

    /// Stable widget telemetry identifier for this tab button.
    #[must_use]
    pub const fn widget_key(self) -> &'static str {
        match self {
            Self::SkateAndWorlds => "tab:skate_worlds",
            Self::WaterAndCelestial => "tab:water_celestial",
            Self::GasDuelAndFps => "tab:gas_duel_fps",
            Self::AiAndWorldDirector => "tab:ai_world_director",
            Self::MannequinsAndLocomotion => "tab:mannequins_locomotion",
        }
    }

    /// Semantic track chroma accent color for this tab.
    #[must_use]
    pub const fn accent_color(self) -> Color32 {
        match self {
            Self::SkateAndWorlds => CHROMA_CYAN_2D,
            Self::WaterAndCelestial => CHROMA_EMERALD_THREEJS,
            Self::GasDuelAndFps => CHROMA_CORAL_3D,
            Self::AiAndWorldDirector => CHROMA_MAGENTA_AI,
            Self::MannequinsAndLocomotion => CHROMA_VIOLET_ANIM,
        }
    }
}

/// Historical-mythic skate & action worlds selectable from the Skate & Worlds tab.
#[derive(
    Clone, Copy, PartialEq, Eq, Hash, Debug, Default, serde::Serialize, serde::Deserialize,
)]
pub enum HistoricalMythicWorld {
    #[default]
    Havana1960s,
    AncientKrakatoa,
    AtlantisAliensEgypt,
    AncientAthensHills,
}

impl HistoricalMythicWorld {
    /// All 4 supported historical-mythic world presets.
    pub const ALL: [Self; 4] = [
        Self::Havana1960s,
        Self::AncientKrakatoa,
        Self::AtlantisAliensEgypt,
        Self::AncientAthensHills,
    ];

    /// Canonical world identifier matching `city_themes.json`.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Havana1960s => "havana_1960s",
            Self::AncientKrakatoa => "ancient_krakatoa",
            Self::AtlantisAliensEgypt => "atlantis_aliens_egypt",
            Self::AncientAthensHills => "ancient_athens_hills",
        }
    }

    /// Display title shown in the Studio UI.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Havana1960s => "1960s Havana",
            Self::AncientKrakatoa => "Ancient Mid-Erupting Krakatoa",
            Self::AtlantisAliensEgypt => "Ancient Aliens Atlantis-Egypt",
            Self::AncientAthensHills => "Ancient Athens Hills",
        }
    }

    /// District layout archetype identifier.
    #[must_use]
    pub const fn archetype(self) -> &'static str {
        match self {
            Self::Havana1960s => "street_plaza_downtown",
            Self::AncientKrakatoa => "waterfront_volcanic_coast",
            Self::AtlantisAliensEgypt => "modern_architectural_sky_gardens",
            Self::AncientAthensHills => "hillbomb_acropolis_bowls",
        }
    }

    /// Characteristic solar hour (`0..24`).
    #[must_use]
    pub const fn solar_hour(self) -> f64 {
        match self {
            Self::Havana1960s => 16.8,
            Self::AncientKrakatoa => 18.2,
            Self::AtlantisAliensEgypt => 14.5,
            Self::AncientAthensHills => 11.5,
        }
    }

    /// Normalized haze (`0..1`) from `city_themes.json`.
    #[must_use]
    pub const fn haze(self) -> f64 {
        match self {
            Self::Havana1960s => 0.22,
            Self::AncientKrakatoa => 0.58,
            Self::AtlantisAliensEgypt => 0.18,
            Self::AncientAthensHills => 0.14,
        }
    }

    /// Atmospheric turbidity (`1..10`) corresponding to this world's haze.
    #[must_use]
    pub fn turbidity(self) -> f64 {
        (1.0 + self.haze() * 8.0).clamp(1.0, 10.0)
    }

    /// Coastal water Jerlov turbidity (`0..1`).
    #[must_use]
    pub const fn jerlov_turbidity(self) -> f64 {
        match self {
            Self::Havana1960s => 0.33,
            Self::AncientKrakatoa => 0.68,
            Self::AtlantisAliensEgypt => 0.22,
            Self::AncientAthensHills => 0.18,
        }
    }

    /// Preset vertical gravity (`m/s^2`).
    #[must_use]
    pub const fn gravity(self) -> f64 {
        match self {
            Self::Havana1960s => -9.8,
            Self::AncientKrakatoa => -9.8,
            Self::AtlantisAliensEgypt => -8.4,
            Self::AncientAthensHills => -10.4,
        }
    }

    /// Short description of signature terrain and atmosphere.
    #[must_use]
    pub const fn summary(self) -> &'static str {
        match self {
            Self::Havana1960s => {
                "Malecón coral-stone seawall, vintage Bel-Air gaps & golden Caribbean sun"
            }
            Self::AncientKrakatoa => {
                "Obsidian basalt sea-cliffs, caldera rim spine & volcanic ember haze"
            }
            Self::AtlantisAliensEgypt => {
                "Saucer tractor-beam pyramids, crystal Nile aqueducts & sky gardens"
            }
            Self::AncientAthensHills => {
                "Acropolis marble hill-bombs, colonnade rails & Aegean stone bowls"
            }
        }
    }

    /// Resolves the active world from scene properties or `world.preset_index` override.
    #[must_use]
    pub fn from_scene(scene: &IrScene) -> Self {
        for node in scene.nodes.values() {
            if let Some(IrValue::String(id)) = node.properties.get("world_preset") {
                match id.as_str() {
                    "havana_1960s" => return Self::Havana1960s,
                    "ancient_krakatoa" => return Self::AncientKrakatoa,
                    "atlantis_aliens_egypt" => return Self::AtlantisAliensEgypt,
                    "ancient_athens_hills" => return Self::AncientAthensHills,
                    _ => {}
                }
            }
        }
        let idx = scene
            .feel_overrides
            .get("world.preset_index")
            .copied()
            .unwrap_or(0.0)
            .round() as usize;
        Self::ALL.get(idx).copied().unwrap_or(Self::Havana1960s)
    }
}

/// Selectable hero skater rigs.
#[derive(
    Clone, Copy, PartialEq, Eq, Hash, Debug, Default, serde::Serialize, serde::Deserialize,
)]
pub enum HeroRigPreset {
    #[default]
    Andreas,
    IanCrossland,
    Suprasurfer,
}

impl HeroRigPreset {
    /// All 3 selectable hero rigs.
    pub const ALL: [Self; 3] = [Self::Andreas, Self::IanCrossland, Self::Suprasurfer];

    /// Canonical rig identifier.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Andreas => "andreas",
            Self::IanCrossland => "ian_crossland",
            Self::Suprasurfer => "suprasurfer",
        }
    }

    /// Display name shown in the Studio UI.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Andreas => "Andreas",
            Self::IanCrossland => "Ian Crossland",
            Self::Suprasurfer => "Suprasurfer",
        }
    }

    /// Capability `res://` asset path for the rig.
    #[must_use]
    pub const fn asset_path(self) -> &'static str {
        match self {
            Self::Andreas => {
                "res://models/Meshy_AI_Andreas_Xirtus_Rigged_20261111_animated_mixamo_All_animation.glb"
            }
            Self::IanCrossland => "res://models/ian_crossland_rigged_24.glb",
            Self::Suprasurfer => "res://models/suprasurfer_pack_rigged_24.glb",
        }
    }

    /// Default skateboard stance (`Regular` or `Goofy`).
    #[must_use]
    pub const fn default_stance(self) -> &'static str {
        match self {
            Self::Andreas => "Regular",
            Self::IanCrossland => "Goofy",
            Self::Suprasurfer => "Regular",
        }
    }

    /// Resolves the active hero rig from scene nodes or `skate.hero_rig_index`.
    #[must_use]
    pub fn from_scene(scene: &IrScene) -> Self {
        for node in scene.nodes.values() {
            if let Some(IrValue::String(id)) = node.properties.get("hero_rig") {
                match id.as_str() {
                    "andreas" => return Self::Andreas,
                    "ian_crossland" => return Self::IanCrossland,
                    "suprasurfer" | "suprasurfer_roster" => return Self::Suprasurfer,
                    _ => {}
                }
            }
        }
        let idx = scene
            .feel_overrides
            .get("skate.hero_rig_index")
            .copied()
            .unwrap_or(0.0)
            .round() as usize;
        Self::ALL.get(idx).copied().unwrap_or(Self::Andreas)
    }
}

/// FF7R-inspired tactical duel stance selection for the GAS/Duel inspector.
#[derive(
    Clone, Copy, PartialEq, Eq, Hash, Debug, Default, serde::Serialize, serde::Deserialize,
)]
pub enum DuelStanceChoice {
    #[default]
    Operator,
    Punisher,
}

impl DuelStanceChoice {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Operator => "Operator",
            Self::Punisher => "Punisher",
        }
    }

    #[must_use]
    pub fn from_scene(scene: &IrScene) -> Self {
        for node in scene.nodes.values() {
            if let Some(IrValue::String(stance)) = node.properties.get("combat_stance") {
                if stance.eq_ignore_ascii_case("Punisher") {
                    return Self::Punisher;
                }
                if stance.eq_ignore_ascii_case("Operator") {
                    return Self::Operator;
                }
            }
        }
        if scene
            .feel_overrides
            .get("duel.stance_punisher")
            .copied()
            .unwrap_or(0.0)
            >= 0.5
        {
            Self::Punisher
        } else {
            Self::Operator
        }
    }
}

/// Logic Pro / Studio Obsidian dockable 5-tab toolkit panel strictly emitting [`EditorCommand`]s.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct UniversalToolkitPanel {
    pub active_tab: ToolkitTab,
    pub rollback_scrub_frame: u32,
    pub rollback_max_frames: u32,
    pub lod_probe_distance_m: f32,
    pub lod_probe_in_frustum: bool,
    pub lod_probe_prev_tier: DirectorTier,
    pub locomotion_studio: LocomotionStudioState,
    #[serde(skip)]
    widget_rects: BTreeMap<String, Rect>,
}

impl Default for UniversalToolkitPanel {
    fn default() -> Self {
        Self {
            active_tab: ToolkitTab::SkateAndWorlds,
            rollback_scrub_frame: 0,
            rollback_max_frames: 60,
            lod_probe_distance_m: 38.0,
            lod_probe_in_frustum: true,
            lod_probe_prev_tier: DirectorTier::Tier0FullActive,
            locomotion_studio: LocomotionStudioState::default(),
            widget_rects: BTreeMap::new(),
        }
    }
}

impl UniversalToolkitPanel {
    /// Creates a new [`UniversalToolkitPanel`] initialized to default studio settings.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the most recently laid-out screen rectangle for a widget key (useful for tests/automation).
    #[must_use]
    pub fn widget_rect(&self, key: &str) -> Option<Rect> {
        self.widget_rects.get(key).copied()
    }

    /// Renders the 4-tab Studio Obsidian toolkit panel and returns all emitted [`EditorCommand`]s.
    ///
    /// Never mutates `scene` directly — callers dispatch the returned commands through
    /// `HarnessSession::execute` / `ForeplayEditorApp::execute_command`.
    pub fn ui(&mut self, ui: &mut Ui, scene: &IrScene) -> Vec<EditorCommand> {
        self.widget_rects.clear();
        let mut commands = Vec::new();

        // Sync scrubber preview from scene feel override if present
        if let Some(&frame_val) = scene.feel_overrides.get("gas.rollback_scrub_frame") {
            let clamped = (frame_val.round().max(0.0) as u32).min(self.rollback_max_frames);
            self.rollback_scrub_frame = clamped;
        }

        // Studio header bar
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("Universal Studio Toolkit")
                    .strong()
                    .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
            );
            ui.colored_label(
                STUDIO_OBSIDIAN_TEXT_MUTED,
                format!("| Scene: '{}' ({} nodes)", scene.name, scene.nodes.len()),
            );
        });

        ui.add_space(4.0);

        // 4 Studio Tab Pills
        ui.horizontal_wrapped(|ui| {
            for tab in ToolkitTab::ALL {
                let selected = self.active_tab == tab;
                let accent = tab.accent_color();
                let label = if selected {
                    RichText::new(tab.title()).strong().color(Color32::WHITE)
                } else {
                    RichText::new(tab.title()).color(STUDIO_OBSIDIAN_TEXT_MUTED)
                };
                let fill = if selected {
                    STUDIO_OBSIDIAN_CARD
                } else {
                    STUDIO_OBSIDIAN_PANEL
                };
                let stroke = if selected {
                    Stroke::new(1.5, accent)
                } else {
                    Stroke::new(1.0, STUDIO_OBSIDIAN_BORDER)
                };
                let btn = egui::Button::new(label).fill(fill).stroke(stroke);
                let resp = ui.add(btn);
                self.widget_rects
                    .insert(tab.widget_key().to_owned(), resp.rect);
                if resp.clicked() {
                    self.active_tab = tab;
                }
            }
        });

        ui.separator();

        ScrollArea::vertical()
            .id_salt("universal_toolkit_scroll")
            .show(ui, |ui| match self.active_tab {
                ToolkitTab::SkateAndWorlds => {
                    self.render_skate_and_worlds_tab(ui, scene, &mut commands);
                }
                ToolkitTab::WaterAndCelestial => {
                    self.render_water_and_celestial_tab(ui, scene, &mut commands);
                }
                ToolkitTab::GasDuelAndFps => {
                    self.render_gas_duel_and_fps_tab(ui, scene, &mut commands);
                }
                ToolkitTab::AiAndWorldDirector => {
                    self.render_ai_and_world_director_tab(ui, scene, &mut commands);
                }
                ToolkitTab::MannequinsAndLocomotion => {
                    self.locomotion_studio
                        .ui(ui, scene, &mut self.widget_rects, &mut commands);
                }
            });

        commands
    }

    fn render_skate_and_worlds_tab(
        &mut self,
        ui: &mut Ui,
        scene: &IrScene,
        cmds: &mut Vec<EditorCommand>,
    ) {
        let active_world = HistoricalMythicWorld::from_scene(scene);
        let active_rig = HeroRigPreset::from_scene(scene);

        // 1. Historical-Mythic Worlds Selector
        ui.group(|ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("Historical-Mythic Worlds")
                        .strong()
                        .color(CHROMA_CYAN_2D),
                );
                ui.colored_label(
                    STUDIO_OBSIDIAN_TEXT_MUTED,
                    format!("Active: {}", active_world.display_name()),
                );
            });
            ui.label(
                RichText::new(active_world.summary())
                    .small()
                    .color(STUDIO_OBSIDIAN_TEXT_MUTED),
            );

            ui.horizontal_wrapped(|ui| {
                for (idx, world) in HistoricalMythicWorld::ALL.iter().enumerate() {
                    let selected = *world == active_world;
                    let resp =
                        studio_pill_button(ui, world.display_name(), selected, CHROMA_CYAN_2D);
                    self.widget_rects
                        .insert(format!("world:{}", world.id()), resp.rect);
                    if resp.clicked() {
                        emit_world_preset_commands(scene, *world, idx, cmds);
                    }
                }
            });
        });

        ui.add_space(4.0);

        // 2. Hero Skater Rig Selector
        ui.group(|ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("Hero Skater Rig (24-Joint Mixamo)")
                        .strong()
                        .color(CHROMA_GOLD_POLYAMOUR),
                );
                ui.colored_label(
                    STUDIO_OBSIDIAN_TEXT_MUTED,
                    format!(
                        "Active: {} ({} stance)",
                        active_rig.display_name(),
                        active_rig.default_stance()
                    ),
                );
            });

            ui.horizontal_wrapped(|ui| {
                for (idx, rig) in HeroRigPreset::ALL.iter().enumerate() {
                    let selected = *rig == active_rig;
                    let resp =
                        studio_pill_button(ui, rig.display_name(), selected, CHROMA_GOLD_POLYAMOUR);
                    self.widget_rects
                        .insert(format!("rig:{}", rig.id()), resp.rect);
                    if resp.clicked() {
                        emit_hero_rig_commands(scene, *rig, idx, cmds);
                    }
                }
            });
        });

        ui.add_space(4.0);

        // 3. Smart Controls Rotary Rack + Flick-It / Pop / Grind FeelSpec Sliders
        let skate_knobs = SkateTuning::default().to_feel_spec_knobs();
        ui.group(|ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("Skate Smart Controls")
                        .strong()
                        .color(STUDIO_OBSIDIAN_ACCENT),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let reset_resp = ui.small_button("Reset Skate Defaults");
                    self.widget_rects
                        .insert("skate:reset_defaults".into(), reset_resp.rect);
                    if reset_resp.clicked() {
                        reset_knobs_to_default(scene, &skate_knobs, cmds);
                    }
                });
            });

            ui.horizontal_wrapped(|ui| {
                render_feel_rotary_dial(
                    ui,
                    scene,
                    "Pop",
                    "skate.pop_impulse",
                    2.5,
                    9.0,
                    5.4,
                    CHROMA_CYAN_2D,
                    cmds,
                );
                render_feel_rotary_dial(
                    ui,
                    scene,
                    "Grind Lock",
                    "skate.grind_lock_radius",
                    0.15,
                    0.80,
                    0.38,
                    CHROMA_GOLD_POLYAMOUR,
                    cmds,
                );
                render_feel_rotary_dial(
                    ui,
                    scene,
                    "Flick Gate",
                    "skate.flickit.anticipation_gate",
                    0.50,
                    0.99,
                    0.90,
                    CHROMA_VIOLET_ANIM,
                    cmds,
                );
                render_feel_rotary_dial(
                    ui,
                    scene,
                    "Max Speed",
                    "skate.max_speed",
                    5.0,
                    20.0,
                    11.5,
                    CHROMA_CORAL_3D,
                    cmds,
                );
            });
        });

        ui.add_space(4.0);
        ui.label(RichText::new("Flick-It, Pop, Manual & Grind FeelSpec").strong());
        for knob in &skate_knobs {
            let rect = render_feel_slider_row(ui, scene, knob, CHROMA_CYAN_2D, cmds);
            self.widget_rects.insert(format!("feel:{}", knob.key), rect);
        }
    }

    fn render_water_and_celestial_tab(
        &mut self,
        ui: &mut Ui,
        scene: &IrScene,
        cmds: &mut Vec<EditorCommand>,
    ) {
        let water_knobs = WaterFeelSpec::default().to_feel_spec_knobs();
        let celestial_knobs = CelestialFeelSpec::default().to_feel_spec_knobs();

        let wind_speed = feel_f32(scene, "water.wind_speed", 12.0);
        let swell_height = feel_f32(scene, "water.swell_height", 1.0);
        let choppiness = feel_f32(scene, "water.choppiness", 1.0);
        let jerlov_turbidity = feel_f32(scene, "water.jerlov_turbidity", 0.33);
        let foam_threshold = feel_f32(scene, "water.foam_threshold", 0.78);
        let solar_hour = feel_f32(scene, "celestial.solar_time_hours", 10.5);
        let haze_turbidity = feel_f32(scene, "celestial.turbidity", 2.2);

        let celestial_spec = CelestialFeelSpec {
            solar_time_hours: solar_hour,
            day_of_year: feel_f32(scene, "celestial.day_of_year", 172.0),
            latitude_deg: feel_f32(scene, "celestial.latitude_deg", 37.77),
            turbidity: haze_turbidity,
            rayleigh_scale: feel_f32(scene, "celestial.rayleigh_scale", 1.0),
            mie_anisotropy: feel_f32(scene, "celestial.mie_anisotropy", 0.76),
            star_brightness: feel_f32(scene, "celestial.star_brightness", 1.0),
        };
        let clock = celestial_spec.to_clock();
        let ephemeris = clock.ephemeris();
        let palette = evaluate_sky_palette(&ephemeris, &celestial_spec.to_atmosphere_config());
        let optics = JerlovWaterOptics::from_turbidity(jerlov_turbidity);

        // Live Optical & Ephemeris Preview Banner
        ui.group(|ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("Atmospheric & Jerlov Water Preview")
                        .strong()
                        .color(CHROMA_EMERALD_THREEJS),
                );
                ui.colored_label(
                    STUDIO_OBSIDIAN_TEXT_MUTED,
                    format!(
                        "Phase: {} | Sun Elev: {:.1}° | Wind: {:.1} m/s | Swell: {:.2}x",
                        day_phase_label(ephemeris.day_phase),
                        ephemeris.sun_elevation_rad.to_degrees(),
                        wind_speed,
                        swell_height
                    ),
                );
            });
            draw_atmosphere_and_water_preview(
                ui,
                &palette.zenith_color,
                &palette.horizon_color,
                &optics,
                foam_threshold,
                choppiness,
            );
        });

        ui.add_space(4.0);

        // Jerlov Presets + Ocean Controls
        ui.group(|ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("Ocean & Jerlov Water Optics")
                        .strong()
                        .color(CHROMA_CYAN_2D),
                );
                ui.colored_label(
                    STUDIO_OBSIDIAN_TEXT_MUTED,
                    format!("(Turbidity {:.2})", jerlov_turbidity),
                );
            });

            ui.horizontal_wrapped(|ui| {
                let presets = [
                    ("water:jerlov_1", "Oceanic I", 0.0_f64),
                    ("water:jerlov_1c", "Coastal 1C", 0.33_f64),
                    ("water:jerlov_3c", "Coastal 3C", 0.66_f64),
                    ("water:jerlov_5c", "Nearshore 5C", 1.0_f64),
                ];
                for (wkey, label, t) in presets {
                    let selected = (f64::from(jerlov_turbidity) - t).abs() < 0.08;
                    let resp = studio_pill_button(ui, label, selected, CHROMA_CYAN_2D);
                    self.widget_rects.insert(wkey.to_owned(), resp.rect);
                    if resp.clicked() {
                        push_tune_feel(scene, "water.jerlov_turbidity", t, cmds);
                    }
                }
            });

            for knob in &water_knobs {
                let rect = render_feel_slider_row(ui, scene, knob, CHROMA_EMERALD_THREEJS, cmds);
                self.widget_rects.insert(format!("feel:{}", knob.key), rect);
            }
        });

        ui.add_space(4.0);

        // Celestial Sky & Atmospheric Haze Controls
        ui.group(|ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("Celestial Sky & Atmospheric Haze")
                        .strong()
                        .color(CHROMA_AMBER_AUDIO),
                );
                ui.colored_label(
                    STUDIO_OBSIDIAN_TEXT_MUTED,
                    format!(
                        "Solar {:02}:{:02}",
                        solar_hour as u32,
                        ((solar_hour.fract()) * 60.0) as u32
                    ),
                );
            });

            ui.horizontal_wrapped(|ui| {
                let solar_presets = [
                    ("water:solar_dawn", "Dawn 06:00", 6.0_f64),
                    ("water:solar_noon", "Noon 12:00", 12.0_f64),
                    ("water:solar_golden", "Golden 17:30", 17.5_f64),
                    ("water:solar_night", "Night 22:30", 22.5_f64),
                ];
                for (wkey, label, hr) in solar_presets {
                    let selected = (f64::from(solar_hour) - hr).abs() < 0.75;
                    let resp = studio_pill_button(ui, label, selected, CHROMA_AMBER_AUDIO);
                    self.widget_rects.insert(wkey.to_owned(), resp.rect);
                    if resp.clicked() {
                        push_tune_feel(scene, "celestial.solar_time_hours", hr, cmds);
                    }
                }
            });

            for knob in &celestial_knobs {
                let rect = render_feel_slider_row(ui, scene, knob, CHROMA_AMBER_AUDIO, cmds);
                self.widget_rects.insert(format!("feel:{}", knob.key), rect);
            }
        });
    }

    fn render_gas_duel_and_fps_tab(
        &mut self,
        ui: &mut Ui,
        scene: &IrScene,
        cmds: &mut Vec<EditorCommand>,
    ) {
        let active_stance = DuelStanceChoice::from_scene(scene);
        let atb_max_bars = feel_f64(scene, "duel.atb_max_bars", 2.0);
        let atb_gain = feel_f64(scene, "duel.atb_passive_gain_per_tick", 0.5);
        let posture_max = feel_f64(scene, "duel.posture_max", 100.0);
        let deflect_ticks = feel_f64(scene, "duel.deflect_window_ticks", 8.0);

        // 1. Rollback Frame Scrubber Preview
        ui.group(|ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("Rollback Frame Scrubber Preview (60 Hz)")
                        .strong()
                        .color(CHROMA_GOLD_POLYAMOUR),
                );
                let hash = rollback_preview_hash(self.rollback_scrub_frame, scene);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.colored_label(CHROMA_MINT_UI, format!("FNV-1a: 0x{hash:016x}"));
                });
            });

            ui.horizontal(|ui| {
                let reset_resp = ui.button("⏮ 0");
                self.widget_rects
                    .insert("gas:scrub_reset".into(), reset_resp.rect);
                if reset_resp.clicked() {
                    self.rollback_scrub_frame = 0;
                    push_tune_feel(scene, "gas.rollback_scrub_frame", 0.0, cmds);
                }

                let back_resp = ui.button("◀ -1");
                self.widget_rects
                    .insert("gas:scrub_back".into(), back_resp.rect);
                if back_resp.clicked() {
                    self.rollback_scrub_frame = self.rollback_scrub_frame.saturating_sub(1);
                    push_tune_feel(
                        scene,
                        "gas.rollback_scrub_frame",
                        f64::from(self.rollback_scrub_frame),
                        cmds,
                    );
                }

                let step_resp = ui.button("▶ +1");
                self.widget_rects
                    .insert("gas:scrub_step".into(), step_resp.rect);
                if step_resp.clicked() {
                    self.rollback_scrub_frame =
                        (self.rollback_scrub_frame + 1).min(self.rollback_max_frames);
                    push_tune_feel(
                        scene,
                        "gas.rollback_scrub_frame",
                        f64::from(self.rollback_scrub_frame),
                        cmds,
                    );
                }

                let mut frame = self.rollback_scrub_frame;
                let slider_resp = ui.add(
                    egui::Slider::new(&mut frame, 0..=self.rollback_max_frames)
                        .text("Tick")
                        .show_value(true),
                );
                self.widget_rects
                    .insert("gas:scrub_slider".into(), slider_resp.rect);
                if slider_resp.changed() && frame != self.rollback_scrub_frame {
                    self.rollback_scrub_frame = frame;
                    push_tune_feel(scene, "gas.rollback_scrub_frame", f64::from(frame), cmds);
                }
            });

            draw_rollback_frame_timeline(
                ui,
                self.rollback_scrub_frame,
                self.rollback_max_frames,
                deflect_ticks as u32,
                atb_max_bars,
                atb_gain,
                posture_max,
            );
        });

        ui.add_space(4.0);

        // 2. Duel Stance & Smart Controls
        ui.group(|ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("FF7R / Sekiro Duel Stance & Smart Controls")
                        .strong()
                        .color(CHROMA_CORAL_3D),
                );
                ui.horizontal_wrapped(|ui| {
                    let op_resp = studio_pill_button(
                        ui,
                        "Operator",
                        active_stance == DuelStanceChoice::Operator,
                        CHROMA_CYAN_2D,
                    );
                    self.widget_rects
                        .insert("gas:stance_operator".into(), op_resp.rect);
                    if op_resp.clicked() {
                        emit_duel_stance_commands(scene, DuelStanceChoice::Operator, cmds);
                    }

                    let pun_resp = studio_pill_button(
                        ui,
                        "Punisher",
                        active_stance == DuelStanceChoice::Punisher,
                        CHROMA_CORAL_3D,
                    );
                    self.widget_rects
                        .insert("gas:stance_punisher".into(), pun_resp.rect);
                    if pun_resp.clicked() {
                        emit_duel_stance_commands(scene, DuelStanceChoice::Punisher, cmds);
                    }
                });
            });

            ui.horizontal_wrapped(|ui| {
                render_feel_rotary_dial(
                    ui,
                    scene,
                    "ATB Gain",
                    "duel.atb_passive_gain_per_tick",
                    0.0,
                    5.0,
                    0.5,
                    CHROMA_CYAN_2D,
                    cmds,
                );
                render_feel_rotary_dial(
                    ui,
                    scene,
                    "Deflect",
                    "duel.deflect_window_ticks",
                    1.0,
                    20.0,
                    8.0,
                    CHROMA_GOLD_POLYAMOUR,
                    cmds,
                );
                render_feel_rotary_dial(
                    ui,
                    scene,
                    "Recoil",
                    "weapon.recoil_pitch_kick_deg",
                    0.1,
                    12.0,
                    2.2,
                    CHROMA_CORAL_3D,
                    cmds,
                );
                render_feel_rotary_dial(
                    ui,
                    scene,
                    "ADS Blend",
                    "weapon.ads_blend_speed",
                    2.0,
                    30.0,
                    10.0,
                    CHROMA_VIOLET_ANIM,
                    cmds,
                );
            });
        });

        ui.add_space(4.0);

        // 3. GAS & Duel Knobs
        ui.label(RichText::new("GAS Attributes, ATB & Sekiro Posture").strong());
        for knob in gas_duel_feel_knobs() {
            let rect = render_feel_slider_row(ui, scene, &knob, CHROMA_CORAL_3D, cmds);
            self.widget_rects.insert(format!("feel:{}", knob.key), rect);
        }

        ui.add_space(4.0);

        // 4. FPS Weapon Sway, Recoil & ADS Knobs
        ui.label(RichText::new("FPS Weapon Sway, Recoil & Optic ADS").strong());
        for knob in fps_weapon_feel_knobs() {
            let rect = render_feel_slider_row(ui, scene, &knob, CHROMA_VIOLET_ANIM, cmds);
            self.widget_rects.insert(format!("feel:{}", knob.key), rect);
        }
    }

    fn render_ai_and_world_director_tab(
        &mut self,
        ui: &mut Ui,
        scene: &IrScene,
        cmds: &mut Vec<EditorCommand>,
    ) {
        let cfg = world_director_config_from_scene(scene);
        let crowd_count = scene
            .nodes
            .values()
            .filter(|n| n.groups.iter().any(|g| g == "ai_crowd" || g == "enemies"))
            .count();

        // 1. 4-Tier LOD Radius Bands & Hysteresis Visualizer
        ui.group(|ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("WorldDirector 4-Tier LOD Hysteresis Bands")
                        .strong()
                        .color(CHROMA_MAGENTA_AI),
                );
                ui.colored_label(
                    STUDIO_OBSIDIAN_TEXT_MUTED,
                    format!("| {crowd_count} AI Crowd Actors in Scene"),
                );
            });

            ui.horizontal_wrapped(|ui| {
                let dense_resp =
                    studio_pill_button(ui, "Preset: Dense Arena", false, CHROMA_MAGENTA_AI);
                self.widget_rects
                    .insert("director:preset_dense_arena".into(), dense_resp.rect);
                if dense_resp.clicked() {
                    emit_world_director_preset(scene, [24.0, 32.0, 64.0, 82.0, 140.0, 175.0], cmds);
                }

                let open_resp = studio_pill_button(ui, "Preset: Open World", false, CHROMA_CYAN_2D);
                self.widget_rects
                    .insert("director:preset_open_world".into(), open_resp.rect);
                if open_resp.clicked() {
                    emit_world_director_preset(
                        scene,
                        [35.0, 45.0, 90.0, 110.0, 220.0, 260.0],
                        cmds,
                    );
                }
            });

            // Interactive Hysteresis Probe
            ui.horizontal(|ui| {
                let probe_resp = ui.add(
                    egui::Slider::new(&mut self.lod_probe_distance_m, 0.0..=320.0)
                        .text("Probe Distance")
                        .suffix(" m"),
                );
                self.widget_rects
                    .insert("director:probe_distance".into(), probe_resp.rect);
                ui.checkbox(&mut self.lod_probe_in_frustum, "In Frustum");
            });

            let eff_dist = if self.lod_probe_in_frustum {
                self.lod_probe_distance_m
            } else {
                self.lod_probe_distance_m * cfg.out_of_frustum_distance_scale
            };
            self.lod_probe_prev_tier =
                evaluate_tier_with_hysteresis(&cfg, self.lod_probe_prev_tier, eff_dist);

            draw_lod_hysteresis_visualizer(
                ui,
                &cfg,
                self.lod_probe_distance_m,
                eff_dist,
                self.lod_probe_prev_tier,
            );
        });

        ui.add_space(4.0);

        // 2. WorldDirector Radius & Budget Sliders (preserving promote < demote hysteresis invariant)
        ui.label(RichText::new("LOD Band Radii & Streaming Budgets").strong());
        for knob in cfg.to_feel_spec_knobs() {
            let current_val = scene
                .feel_overrides
                .get(&knob.key)
                .copied()
                .unwrap_or(knob.default_value);
            let mut slider_val = current_val;
            let rect = render_feel_slider_value(ui, &knob, &mut slider_val, CHROMA_MAGENTA_AI);
            self.widget_rects.insert(format!("feel:{}", knob.key), rect);

            if (slider_val - current_val).abs() > 1e-5 {
                let adjusted = enforce_hysteresis_pair(scene, &knob.key, slider_val, cmds);
                cmds.push(EditorCommand::TuneFeelSpec {
                    key: knob.key.clone(),
                    old_value: scene.feel_overrides.get(&knob.key).copied(),
                    new_value: Some(adjusted),
                });
            }
        }

        ui.add_space(4.0);

        // 3. Utility / GOAP / ORCA Crowd Tuning Knobs
        ui.label(RichText::new("Utility AI, GOAP Planner & ORCA Crowd Avoidance").strong());
        for knob in ai_crowd_feel_knobs() {
            let rect = render_feel_slider_row(ui, scene, &knob, CHROMA_MINT_UI, cmds);
            self.widget_rects.insert(format!("feel:{}", knob.key), rect);
        }
    }
}

fn studio_pill_button(ui: &mut Ui, label: &str, selected: bool, accent: Color32) -> egui::Response {
    let text = if selected {
        RichText::new(label).strong().color(Color32::WHITE)
    } else {
        RichText::new(label).color(STUDIO_OBSIDIAN_TEXT_NORMAL)
    };
    let fill = if selected {
        Color32::from_rgb(
            accent.r() / 4 + 18,
            accent.g() / 4 + 20,
            accent.b() / 4 + 28,
        )
    } else {
        STUDIO_OBSIDIAN_CARD
    };
    let stroke = if selected {
        Stroke::new(1.5, accent)
    } else {
        Stroke::new(1.0, STUDIO_OBSIDIAN_BORDER)
    };
    ui.add(egui::Button::new(text).fill(fill).stroke(stroke))
}

#[expect(clippy::too_many_arguments)]
fn render_feel_rotary_dial(
    ui: &mut Ui,
    scene: &IrScene,
    label: &str,
    key: &str,
    min: f64,
    max: f64,
    default_val: f64,
    accent: Color32,
    cmds: &mut Vec<EditorCommand>,
) {
    let current = scene
        .feel_overrides
        .get(key)
        .copied()
        .unwrap_or(default_val);
    let mut val = current;
    if rotary_arc_knob_f64(ui, label, &mut val, min, max, accent) && (val - current).abs() > 1e-5 {
        cmds.push(EditorCommand::TuneFeelSpec {
            key: key.to_owned(),
            old_value: scene.feel_overrides.get(key).copied(),
            new_value: Some(val),
        });
    }
}

fn render_feel_slider_row(
    ui: &mut Ui,
    scene: &IrScene,
    knob: &FeelSpecKnob,
    accent: Color32,
    cmds: &mut Vec<EditorCommand>,
) -> Rect {
    let current_val = scene
        .feel_overrides
        .get(&knob.key)
        .copied()
        .unwrap_or(knob.default_value);
    let mut slider_val = current_val;
    let rect = render_feel_slider_value(ui, knob, &mut slider_val, accent);
    if (slider_val - current_val).abs() > 1e-5 {
        cmds.push(EditorCommand::TuneFeelSpec {
            key: knob.key.clone(),
            old_value: scene.feel_overrides.get(&knob.key).copied(),
            new_value: Some(slider_val),
        });
    }
    rect
}

fn render_feel_slider_value(
    ui: &mut Ui,
    knob: &FeelSpecKnob,
    slider_val: &mut f64,
    accent: Color32,
) -> Rect {
    let mut slider_rect = Rect::NOTHING;
    ui.group(|ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new(&knob.key).strong().color(accent));
            ui.colored_label(STUDIO_OBSIDIAN_TEXT_MUTED, &knob.intent);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.colored_label(CHROMA_MINT_UI, format!("{:.3} {}", *slider_val, knob.unit));
            });
        });
        let resp = ui.add(
            egui::Slider::new(slider_val, knob.min..=knob.max)
                .suffix(format!(" {}", knob.unit))
                .show_value(true),
        );
        slider_rect = resp.rect;
    });
    slider_rect
}

fn push_tune_feel(scene: &IrScene, key: &str, new_val: f64, cmds: &mut Vec<EditorCommand>) {
    let old_value = scene.feel_overrides.get(key).copied();
    if old_value.is_some_and(|v| (v - new_val).abs() < 1e-6) {
        return;
    }
    cmds.push(EditorCommand::TuneFeelSpec {
        key: key.to_owned(),
        old_value,
        new_value: Some(new_val),
    });
}

fn push_set_property(node: &IrNode, key: &str, new_val: IrValue, cmds: &mut Vec<EditorCommand>) {
    let old_value = node.properties.get(key).cloned();
    if old_value.as_ref() == Some(&new_val) {
        return;
    }
    cmds.push(EditorCommand::SetProperty {
        node_id: node.id,
        key: key.to_owned(),
        old_value,
        new_value: Some(new_val),
    });
}

fn reset_knobs_to_default(scene: &IrScene, knobs: &[FeelSpecKnob], cmds: &mut Vec<EditorCommand>) {
    for knob in knobs {
        if let Some(&old) = scene.feel_overrides.get(&knob.key)
            && (old - knob.default_value).abs() > 1e-6
        {
            cmds.push(EditorCommand::TuneFeelSpec {
                key: knob.key.clone(),
                old_value: Some(old),
                new_value: Some(knob.default_value),
            });
        }
    }
}

fn find_root_node(scene: &IrScene) -> Option<&IrNode> {
    scene
        .nodes
        .values()
        .find(|n| n.parent.is_none())
        .or_else(|| scene.nodes.values().next())
}

fn find_skater_or_hero_node(scene: &IrScene) -> Option<&IrNode> {
    scene
        .nodes
        .values()
        .find(|n| {
            n.class_name == "CharacterBody3D"
                && n.groups
                    .iter()
                    .any(|g| g == "players" || g == "skaters" || g == "hero")
        })
        .or_else(|| {
            scene
                .nodes
                .values()
                .find(|n| n.class_name == "CharacterBody3D")
        })
}

fn find_world_director_node(scene: &IrScene) -> Option<&IrNode> {
    scene.nodes.values().find(|n| {
        n.name.eq_ignore_ascii_case("WorldDirector")
            || n.groups
                .iter()
                .any(|g| g == "world_director" || g == "ai_director")
    })
}

fn emit_world_preset_commands(
    scene: &IrScene,
    world: HistoricalMythicWorld,
    world_idx: usize,
    cmds: &mut Vec<EditorCommand>,
) {
    push_tune_feel(scene, "world.preset_index", world_idx as f64, cmds);
    push_tune_feel(
        scene,
        "celestial.solar_time_hours",
        world.solar_hour(),
        cmds,
    );
    push_tune_feel(scene, "celestial.turbidity", world.turbidity(), cmds);
    push_tune_feel(
        scene,
        "water.jerlov_turbidity",
        world.jerlov_turbidity(),
        cmds,
    );
    push_tune_feel(scene, "skate.gravity", world.gravity(), cmds);

    if let Some(root) = find_root_node(scene) {
        push_set_property(
            root,
            "world_preset",
            IrValue::String(world.id().to_owned()),
            cmds,
        );
        push_set_property(
            root,
            "world_archetype",
            IrValue::String(world.archetype().to_owned()),
            cmds,
        );
    }

    if let Some(sky) = scene
        .nodes
        .values()
        .find(|n| n.class_name == "WorldEnvironment" || n.groups.iter().any(|g| g == "sky"))
    {
        push_set_property(sky, "haze", IrValue::F64(world.haze()), cmds);
        push_set_property(
            sky,
            "solar_time_hours",
            IrValue::F64(world.solar_hour()),
            cmds,
        );
        push_set_property(sky, "turbidity", IrValue::F64(world.turbidity()), cmds);
    }
}

fn emit_hero_rig_commands(
    scene: &IrScene,
    rig: HeroRigPreset,
    rig_idx: usize,
    cmds: &mut Vec<EditorCommand>,
) {
    push_tune_feel(scene, "skate.hero_rig_index", rig_idx as f64, cmds);
    let goofy_flag = if rig == HeroRigPreset::IanCrossland {
        1.0
    } else {
        0.0
    };
    push_tune_feel(scene, "skate.stance_goofy", goofy_flag, cmds);

    if let Some(hero) = find_skater_or_hero_node(scene) {
        push_set_property(hero, "hero_rig", IrValue::String(rig.id().to_owned()), cmds);
        push_set_property(
            hero,
            "rig_path",
            IrValue::ResourcePath(rig.asset_path().to_owned()),
            cmds,
        );
        push_set_property(
            hero,
            "stance",
            IrValue::String(rig.default_stance().to_owned()),
            cmds,
        );
    }
}

fn emit_duel_stance_commands(
    scene: &IrScene,
    stance: DuelStanceChoice,
    cmds: &mut Vec<EditorCommand>,
) {
    let flag = match stance {
        DuelStanceChoice::Operator => 0.0,
        DuelStanceChoice::Punisher => 1.0,
    };
    push_tune_feel(scene, "duel.stance_punisher", flag, cmds);

    if let Some(hero) = find_skater_or_hero_node(scene) {
        push_set_property(
            hero,
            "combat_stance",
            IrValue::String(stance.as_str().to_owned()),
            cmds,
        );
    }
}

fn emit_world_director_preset(scene: &IrScene, radii: [f64; 6], cmds: &mut Vec<EditorCommand>) {
    let keys = [
        "world_director.tier0_promote_radius",
        "world_director.tier0_demote_radius",
        "world_director.tier1_promote_radius",
        "world_director.tier1_demote_radius",
        "world_director.tier2_promote_radius",
        "world_director.tier2_demote_radius",
    ];
    for (key, val) in keys.iter().zip(radii) {
        push_tune_feel(scene, key, val, cmds);
    }

    if let Some(director) = find_world_director_node(scene) {
        let prop_keys = [
            "tier0_promote_radius",
            "tier0_demote_radius",
            "tier1_promote_radius",
            "tier1_demote_radius",
            "tier2_promote_radius",
            "tier2_demote_radius",
        ];
        for (pkey, val) in prop_keys.iter().zip(radii) {
            push_set_property(director, pkey, IrValue::F64(val), cmds);
        }
    }
}

fn feel_f32(scene: &IrScene, key: &str, default_val: f32) -> f32 {
    scene
        .feel_overrides
        .get(key)
        .map(|v| *v as f32)
        .unwrap_or(default_val)
}

fn feel_f64(scene: &IrScene, key: &str, default_val: f64) -> f64 {
    scene
        .feel_overrides
        .get(key)
        .copied()
        .unwrap_or(default_val)
}

const fn day_phase_label(phase: DayPhase) -> &'static str {
    match phase {
        DayPhase::Night => "Night",
        DayPhase::AstronomicalTwilight => "Twilight",
        DayPhase::Dawn => "Dawn",
        DayPhase::Day => "Daylight",
        DayPhase::GoldenHour => "Golden Hour",
        DayPhase::Dusk => "Dusk",
    }
}

fn vec3_to_color32(v: &bevy_math::Vec3) -> Color32 {
    let to_u8 = |x: f32| (x.clamp(0.0, 1.0) * 255.0).round() as u8;
    Color32::from_rgb(to_u8(v.x), to_u8(v.y), to_u8(v.z))
}

fn draw_atmosphere_and_water_preview(
    ui: &mut Ui,
    zenith: &bevy_math::Vec3,
    horizon: &bevy_math::Vec3,
    optics: &JerlovWaterOptics,
    foam_threshold: f32,
    choppiness: f32,
) {
    let width = ui.available_width().max(180.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, 44.0), Sense::hover());
    if !ui.is_rect_visible(rect) {
        return;
    }
    let painter = ui.painter_at(rect);
    painter.rect(
        rect,
        6.0,
        STUDIO_OBSIDIAN_CANVAS,
        Stroke::new(1.0, STUDIO_OBSIDIAN_BORDER),
        StrokeKind::Inside,
    );

    let half_w = rect.width() * 0.5;
    let sky_top = Rect::from_min_max(
        rect.min + Vec2::splat(2.0),
        Pos2::new(rect.min.x + half_w - 1.0, rect.center().y),
    );
    let sky_bot = Rect::from_min_max(
        Pos2::new(rect.min.x + 2.0, rect.center().y),
        Pos2::new(rect.min.x + half_w - 1.0, rect.max.y - 2.0),
    );
    painter.rect_filled(sky_top, 3.0, vec3_to_color32(zenith));
    painter.rect_filled(sky_bot, 3.0, vec3_to_color32(horizon));
    painter.text(
        Pos2::new(sky_top.min.x + 6.0, rect.center().y),
        Align2::LEFT_CENTER,
        "Sky Zenith/Horizon",
        FontId::monospace(10.0),
        Color32::WHITE,
    );

    let water_rect = Rect::from_min_max(
        Pos2::new(rect.min.x + half_w + 1.0, rect.min.y + 2.0),
        rect.max - Vec2::splat(2.0),
    );
    painter.rect_filled(water_rect, 3.0, vec3_to_color32(&optics.deep_scatter_color));
    let foam_w = (water_rect.width() * (1.0 - foam_threshold).clamp(0.05, 0.7)).max(6.0);
    let foam_rect = Rect::from_min_size(
        Pos2::new(water_rect.max.x - foam_w, water_rect.min.y),
        Vec2::new(foam_w, water_rect.height()),
    );
    painter.rect_filled(
        foam_rect,
        3.0,
        Color32::from_rgba_unmultiplied(235, 248, 255, (choppiness.clamp(0.1, 1.5) * 140.0) as u8),
    );
    painter.text(
        Pos2::new(water_rect.min.x + 6.0, rect.center().y),
        Align2::LEFT_CENTER,
        format!("Jerlov Scatter | Foam>{foam_threshold:.2}"),
        FontId::monospace(10.0),
        Color32::WHITE,
    );
}

fn rollback_preview_hash(frame: u32, scene: &IrScene) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |h: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *h ^= u64::from(b);
            *h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    mix(&mut hash, &frame.to_le_bytes());
    mix(&mut hash, &(scene.nodes.len() as u64).to_le_bytes());
    for (k, v) in &scene.feel_overrides {
        mix(&mut hash, k.as_bytes());
        mix(&mut hash, &v.to_bits().to_le_bytes());
    }
    hash
}

fn draw_rollback_frame_timeline(
    ui: &mut Ui,
    scrub_frame: u32,
    max_frames: u32,
    deflect_ticks: u32,
    atb_max_bars: f64,
    atb_gain: f64,
    posture_max: f64,
) {
    let width = ui.available_width().max(180.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, 46.0), Sense::hover());
    if !ui.is_rect_visible(rect) {
        return;
    }
    let painter = ui.painter_at(rect);
    painter.rect(
        rect,
        6.0,
        STUDIO_OBSIDIAN_CANVAS,
        Stroke::new(1.0, STUDIO_OBSIDIAN_BORDER),
        StrokeKind::Inside,
    );

    let denom = max_frames.max(1) as f32;
    let inner = rect.shrink(6.0);
    let band_h = 14.0;
    let x_for = |tick: u32| inner.min.x + (tick.min(max_frames) as f32 / denom) * inner.width();

    let draw_span = |start: u32, end: u32, col: Color32, y: f32| {
        let r = Rect::from_min_max(
            Pos2::new(x_for(start), y),
            Pos2::new(x_for(end).max(x_for(start) + 2.0), y + band_h),
        );
        painter.rect_filled(r, 2.0, col);
    };

    draw_span(0, 5, CHROMA_AMBER_AUDIO, inner.min.y);
    draw_span(5, 11, CHROMA_CORAL_3D, inner.min.y);
    draw_span(11, 22, CHROMA_CYAN_2D, inner.min.y);
    draw_span(
        0,
        deflect_ticks.min(max_frames),
        Color32::from_rgba_unmultiplied(52, 211, 153, 180),
        inner.min.y + band_h + 3.0,
    );

    let playhead_x = x_for(scrub_frame);
    painter.line_segment(
        [
            Pos2::new(playhead_x, rect.min.y + 2.0),
            Pos2::new(playhead_x, rect.max.y - 2.0),
        ],
        Stroke::new(2.0, CHROMA_GOLD_POLYAMOUR),
    );

    let sim_atb = (f64::from(scrub_frame) * atb_gain).min(atb_max_bars * 100.0);
    let sim_posture = ((f64::from(scrub_frame) * 2.5) % posture_max.max(1.0)).min(posture_max);
    let deflect_open = scrub_frame < deflect_ticks;
    painter.text(
        Pos2::new(inner.max.x - 4.0, inner.min.y + band_h + 10.0),
        Align2::RIGHT_CENTER,
        format!(
            "Tick {scrub_frame} | ATB {sim_atb:.1}/{:.0} | Posture {sim_posture:.0}/{posture_max:.0} | Deflect: {}",
            atb_max_bars * 100.0,
            if deflect_open { "OPEN" } else { "GUARD" }
        ),
        FontId::monospace(10.0),
        STUDIO_OBSIDIAN_TEXT_NORMAL,
    );
}

fn gas_duel_feel_knobs() -> Vec<FeelSpecKnob> {
    vec![
        FeelSpecKnob {
            key: "hero.AttackPower".into(),
            intent: "Base GAS physical/ability attack scaling attribute".into(),
            unit: "pts".into(),
            min: 1.0,
            max: 100.0,
            default_value: 18.0,
        },
        FeelSpecKnob {
            key: "hero.DefensePower".into(),
            intent: "Base GAS damage mitigation defense attribute".into(),
            unit: "pts".into(),
            min: 1.0,
            max: 100.0,
            default_value: 10.0,
        },
        FeelSpecKnob {
            key: "hero.MoveSpeed".into(),
            intent: "Hero ground locomotion speed attribute".into(),
            unit: "m/s".into(),
            min: 1.0,
            max: 20.0,
            default_value: 6.5,
        },
        FeelSpecKnob {
            key: "duel.atb_max_bars".into(),
            intent: "Number of FF7R segmented ATB tactical resource bars".into(),
            unit: "bars".into(),
            min: 1.0,
            max: 4.0,
            default_value: 2.0,
        },
        FeelSpecKnob {
            key: "duel.atb_passive_gain_per_tick".into(),
            intent: "Passive ATB gauge fill rate per 60 Hz simulation tick".into(),
            unit: "pts/tick".into(),
            min: 0.0,
            max: 5.0,
            default_value: 0.5,
        },
        FeelSpecKnob {
            key: "duel.posture_max".into(),
            intent: "Maximum Sekiro posture capacity before guard break".into(),
            unit: "pts".into(),
            min: 20.0,
            max: 300.0,
            default_value: 100.0,
        },
        FeelSpecKnob {
            key: "duel.deflect_window_ticks".into(),
            intent: "Guard startup ticks qualifying as a perfect Sekiro deflect".into(),
            unit: "ticks".into(),
            min: 1.0,
            max: 20.0,
            default_value: 8.0,
        },
        FeelSpecKnob {
            key: "duel.riposte_window_ticks".into(),
            intent: "Vulnerability ticks opened on posture break for riposte".into(),
            unit: "ticks".into(),
            min: 10.0,
            max: 120.0,
            default_value: 60.0,
        },
        FeelSpecKnob {
            key: "duel.posture_recovery_per_tick".into(),
            intent: "Posture recovery rate after recovery delay expires".into(),
            unit: "pts/tick".into(),
            min: 0.0,
            max: 5.0,
            default_value: 0.5,
        },
    ]
}

fn fps_weapon_feel_knobs() -> Vec<FeelSpecKnob> {
    vec![
        FeelSpecKnob {
            key: "weapon.sway_stiffness".into(),
            intent: "Spring stiffness returning procedural weapon sway to center".into(),
            unit: "1/s^2".into(),
            min: 20.0,
            max: 400.0,
            default_value: 140.0,
        },
        FeelSpecKnob {
            key: "weapon.sway_damping".into(),
            intent: "Spring damping controlling weapon sway overshoot".into(),
            unit: "1/s".into(),
            min: 2.0,
            max: 60.0,
            default_value: 20.0,
        },
        FeelSpecKnob {
            key: "weapon.breath_amplitude".into(),
            intent: "Idle breathing figure-8 aim sway amplitude".into(),
            unit: "rad".into(),
            min: 0.0,
            max: 0.05,
            default_value: 0.008,
        },
        FeelSpecKnob {
            key: "weapon.recoil_pitch_kick_deg".into(),
            intent: "Upward pitch recoil kick per shot".into(),
            unit: "deg".into(),
            min: 0.1,
            max: 12.0,
            default_value: 2.2,
        },
        FeelSpecKnob {
            key: "weapon.recoil_recovery_stiffness".into(),
            intent: "Spring stiffness recovering weapon recoil back to aim point".into(),
            unit: "1/s^2".into(),
            min: 10.0,
            max: 300.0,
            default_value: 95.0,
        },
        FeelSpecKnob {
            key: "weapon.ads_blend_speed".into(),
            intent: "Speed of Aim Down Sights transition".into(),
            unit: "1/s".into(),
            min: 2.0,
            max: 30.0,
            default_value: 10.0,
        },
        FeelSpecKnob {
            key: "weapon.optic_magnification".into(),
            intent: "ADS optic zoom magnification factor".into(),
            unit: "x".into(),
            min: 1.0,
            max: 16.0,
            default_value: 1.5,
        },
    ]
}

fn ai_crowd_feel_knobs() -> Vec<FeelSpecKnob> {
    vec![
        FeelSpecKnob {
            key: "ai.utility.switch_threshold".into(),
            intent: "Utility AI hysteresis margin challenger must exceed to switch actions".into(),
            unit: "score".into(),
            min: 0.0,
            max: 0.5,
            default_value: 0.12,
        },
        FeelSpecKnob {
            key: "ai.utility.inertia_bonus".into(),
            intent: "Score inertia bonus preserving currently running Utility AI action".into(),
            unit: "score".into(),
            min: 0.0,
            max: 0.5,
            default_value: 0.08,
        },
        FeelSpecKnob {
            key: "ai.goap.max_depth".into(),
            intent: "Maximum HTN/GOAP hierarchical plan decomposition depth".into(),
            unit: "steps".into(),
            min: 4.0,
            max: 64.0,
            default_value: 32.0,
        },
        FeelSpecKnob {
            key: "ai.goap.max_expansions".into(),
            intent: "Bounded HTN/GOAP planner expansion budget per replan".into(),
            unit: "nodes".into(),
            min: 32.0,
            max: 2048.0,
            default_value: 512.0,
        },
        FeelSpecKnob {
            key: "ai.crowd.neighbor_dist".into(),
            intent: "ORCA crowd avoidance neighbor detection radius".into(),
            unit: "m".into(),
            min: 0.5,
            max: 50.0,
            default_value: 8.0,
        },
        FeelSpecKnob {
            key: "ai.crowd.time_horizon".into(),
            intent: "RVO2/ORCA look-ahead time horizon for reciprocal avoidance".into(),
            unit: "s".into(),
            min: 0.1,
            max: 10.0,
            default_value: 2.0,
        },
        FeelSpecKnob {
            key: "ai.crowd.safety_margin".into(),
            intent: "Extra radial clearance margin between crowd agents".into(),
            unit: "m".into(),
            min: 0.0,
            max: 1.0,
            default_value: 0.02,
        },
        FeelSpecKnob {
            key: "ai.tactics.max_melee_slots".into(),
            intent: "Maximum simultaneous melee attack-token holders around hero".into(),
            unit: "slots".into(),
            min: 1.0,
            max: 8.0,
            default_value: 2.0,
        },
        FeelSpecKnob {
            key: "ai.tactics.max_ranged_slots".into(),
            intent: "Maximum simultaneous ranged attack-token holders around hero".into(),
            unit: "slots".into(),
            min: 1.0,
            max: 12.0,
            default_value: 3.0,
        },
    ]
}

fn world_director_config_from_scene(scene: &IrScene) -> WorldDirectorConfig {
    let mut cfg = WorldDirectorConfig::default();
    let t0_p = feel_f32(
        scene,
        "world_director.tier0_promote_radius",
        cfg.tier0.promote_radius,
    );
    let t0_d = feel_f32(
        scene,
        "world_director.tier0_demote_radius",
        cfg.tier0.demote_radius,
    );
    let t1_p = feel_f32(
        scene,
        "world_director.tier1_promote_radius",
        cfg.tier1.promote_radius,
    );
    let t1_d = feel_f32(
        scene,
        "world_director.tier1_demote_radius",
        cfg.tier1.demote_radius,
    );
    let t2_p = feel_f32(
        scene,
        "world_director.tier2_promote_radius",
        cfg.tier2.promote_radius,
    );
    let t2_d = feel_f32(
        scene,
        "world_director.tier2_demote_radius",
        cfg.tier2.demote_radius,
    );
    cfg.tier0 = TierHysteresisBand::new(t0_p, t0_d);
    cfg.tier1 = TierHysteresisBand::new(t1_p, t1_d);
    cfg.tier2 = TierHysteresisBand::new(t2_p, t2_d);
    cfg.out_of_frustum_distance_scale = feel_f32(
        scene,
        "world_director.out_of_frustum_distance_scale",
        cfg.out_of_frustum_distance_scale,
    )
    .clamp(1.0, 4.0);
    cfg.max_promotions_per_tick = feel_f64(
        scene,
        "world_director.max_promotions_per_tick",
        cfg.max_promotions_per_tick as f64,
    )
    .round()
    .clamp(1.0, 1024.0) as usize;
    cfg
}

fn enforce_hysteresis_pair(
    scene: &IrScene,
    key: &str,
    new_val: f64,
    cmds: &mut Vec<EditorCommand>,
) -> f64 {
    let defaults = WorldDirectorConfig::default();
    let pair = match key {
        "world_director.tier0_promote_radius" => Some((
            true,
            "world_director.tier0_demote_radius",
            f64::from(defaults.tier0.demote_radius),
        )),
        "world_director.tier0_demote_radius" => Some((
            false,
            "world_director.tier0_promote_radius",
            f64::from(defaults.tier0.promote_radius),
        )),
        "world_director.tier1_promote_radius" => Some((
            true,
            "world_director.tier1_demote_radius",
            f64::from(defaults.tier1.demote_radius),
        )),
        "world_director.tier1_demote_radius" => Some((
            false,
            "world_director.tier1_promote_radius",
            f64::from(defaults.tier1.promote_radius),
        )),
        "world_director.tier2_promote_radius" => Some((
            true,
            "world_director.tier2_demote_radius",
            f64::from(defaults.tier2.demote_radius),
        )),
        "world_director.tier2_demote_radius" => Some((
            false,
            "world_director.tier2_promote_radius",
            f64::from(defaults.tier2.promote_radius),
        )),
        _ => None,
    };

    let Some((is_promote, sibling_key, sibling_default)) = pair else {
        return new_val;
    };
    let sibling_val = feel_f64(scene, sibling_key, sibling_default);
    if is_promote && new_val >= sibling_val {
        let bumped_demote = new_val + 2.0;
        push_tune_feel(scene, sibling_key, bumped_demote, cmds);
    } else if !is_promote && new_val <= sibling_val {
        let lowered_promote = (new_val - 2.0).max(5.0);
        push_tune_feel(scene, sibling_key, lowered_promote, cmds);
        return new_val.max(lowered_promote + 0.5);
    }
    new_val
}

fn evaluate_tier_with_hysteresis(
    cfg: &WorldDirectorConfig,
    prev: DirectorTier,
    effective_distance: f32,
) -> DirectorTier {
    if effective_distance <= cfg.tier0.promote_radius
        || (prev == DirectorTier::Tier0FullActive && effective_distance <= cfg.tier0.demote_radius)
    {
        DirectorTier::Tier0FullActive
    } else if effective_distance <= cfg.tier1.promote_radius
        || (prev.is_higher_fidelity_than(DirectorTier::Tier2InstancedProxy)
            && effective_distance <= cfg.tier1.demote_radius)
        || (prev == DirectorTier::Tier1ThrottledAnim
            && effective_distance <= cfg.tier1.demote_radius)
    {
        DirectorTier::Tier1ThrottledAnim
    } else if effective_distance <= cfg.tier2.promote_radius
        || (prev.is_higher_fidelity_than(DirectorTier::Tier3BackgroundSim)
            && effective_distance <= cfg.tier2.demote_radius)
    {
        DirectorTier::Tier2InstancedProxy
    } else {
        DirectorTier::Tier3BackgroundSim
    }
}

fn draw_lod_hysteresis_visualizer(
    ui: &mut Ui,
    cfg: &WorldDirectorConfig,
    raw_dist: f32,
    eff_dist: f32,
    active_tier: DirectorTier,
) {
    let width = ui.available_width().max(200.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, 64.0), Sense::hover());
    if !ui.is_rect_visible(rect) {
        return;
    }

    let painter = ui.painter_at(rect);
    painter.rect(
        rect,
        6.0,
        STUDIO_OBSIDIAN_CANVAS,
        Stroke::new(1.0, STUDIO_OBSIDIAN_BORDER),
        StrokeKind::Inside,
    );

    let max_range = (cfg.tier2.demote_radius * 1.15).max(300.0);
    let inner = rect.shrink(8.0);
    let x_for = |d: f32| inner.min.x + (d.clamp(0.0, max_range) / max_range) * inner.width();
    let bar_top = inner.min.y + 18.0;
    let bar_bottom = inner.min.y + 34.0;

    let bands = [
        (0.0, cfg.tier0.promote_radius, CHROMA_MINT_UI, "T0"),
        (
            cfg.tier0.promote_radius,
            cfg.tier0.demote_radius,
            Color32::from_rgba_unmultiplied(52, 211, 153, 95),
            "H0",
        ),
        (
            cfg.tier0.demote_radius,
            cfg.tier1.promote_radius,
            CHROMA_CYAN_2D,
            "T1",
        ),
        (
            cfg.tier1.promote_radius,
            cfg.tier1.demote_radius,
            Color32::from_rgba_unmultiplied(56, 189, 248, 95),
            "H1",
        ),
        (
            cfg.tier1.demote_radius,
            cfg.tier2.promote_radius,
            CHROMA_AMBER_AUDIO,
            "T2",
        ),
        (
            cfg.tier2.promote_radius,
            cfg.tier2.demote_radius,
            Color32::from_rgba_unmultiplied(245, 158, 11, 95),
            "H2",
        ),
        (cfg.tier2.demote_radius, max_range, CHROMA_MAGENTA_AI, "T3"),
    ];

    for (d0, d1, color, tag) in bands {
        let x0 = x_for(d0);
        let x1 = x_for(d1).max(x0 + 1.0);
        let seg = Rect::from_min_max(Pos2::new(x0, bar_top), Pos2::new(x1, bar_bottom));
        painter.rect_filled(seg, 2.0, color);
        if x1 - x0 > 18.0 {
            painter.text(
                seg.center(),
                Align2::CENTER_CENTER,
                tag,
                FontId::monospace(9.5),
                Color32::BLACK,
            );
        }
    }

    // Raw & Effective distance markers
    let raw_x = x_for(raw_dist);
    let eff_x = x_for(eff_dist);
    painter.line_segment(
        [
            Pos2::new(raw_x, bar_top - 4.0),
            Pos2::new(raw_x, bar_bottom + 4.0),
        ],
        Stroke::new(2.0, Color32::WHITE),
    );
    if (eff_x - raw_x).abs() > 1.0 {
        painter.line_segment(
            [
                Pos2::new(eff_x, bar_top - 4.0),
                Pos2::new(eff_x, bar_bottom + 4.0),
            ],
            Stroke::new(2.0, CHROMA_CORAL_3D),
        );
    }

    painter.text(
        Pos2::new(inner.min.x, inner.min.y + 6.0),
        Align2::LEFT_CENTER,
        format!(
            "Tier0 [<= {:.0}/{:.0}m] | Tier1 [<= {:.0}/{:.0}m] | Tier2 [<= {:.0}/{:.0}m]",
            cfg.tier0.promote_radius,
            cfg.tier0.demote_radius,
            cfg.tier1.promote_radius,
            cfg.tier1.demote_radius,
            cfg.tier2.promote_radius,
            cfg.tier2.demote_radius,
        ),
        FontId::monospace(9.5),
        STUDIO_OBSIDIAN_TEXT_MUTED,
    );

    let tier_label = match active_tier {
        DirectorTier::Tier0FullActive => "Tier0FullActive (1x tick)",
        DirectorTier::Tier1ThrottledAnim => "Tier1ThrottledAnim (2x tick)",
        DirectorTier::Tier2InstancedProxy => "Tier2InstancedProxy (4x tick)",
        DirectorTier::Tier3BackgroundSim => "Tier3BackgroundSim (8x tick)",
    };
    painter.text(
        Pos2::new(inner.min.x, bar_bottom + 12.0),
        Align2::LEFT_CENTER,
        format!("Probe {raw_dist:.1}m (eff {eff_dist:.1}m) -> {tier_label}"),
        FontId::monospace(10.0),
        STUDIO_OBSIDIAN_TEXT_NORMAL,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Event, Modifiers, PointerButton, RawInput};

    const HAVANA_1960S_FSCN: &str =
        include_str!("../../../templates/skate-sandbox/havana_1960s.fscn");
    const COMBAT_ARENA_FSCN: &str = include_str!("../../../templates/hyper-rpg/combat_arena.fscn");
    const MANNEQUIN_SHOWCASE_FSCN: &str =
        include_str!("../../../templates/standard-heroes/mannequin_locomotion_showcase.fscn");

    fn run_panel_pass(
        ctx: &egui::Context,
        panel: &mut UniversalToolkitPanel,
        scene: &IrScene,
        events: Vec<Event>,
    ) -> (egui::FullOutput, Vec<EditorCommand>) {
        run_panel_pass_sized(ctx, panel, scene, Vec2::new(1100.0, 2400.0), events)
    }

    fn run_panel_pass_sized(
        ctx: &egui::Context,
        panel: &mut UniversalToolkitPanel,
        scene: &IrScene,
        viewport_size: Vec2,
        events: Vec<Event>,
    ) -> (egui::FullOutput, Vec<EditorCommand>) {
        let raw_input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, viewport_size)),
            events,
            ..Default::default()
        };
        let mut emitted = Vec::new();
        let mut output = ctx.run_ui(raw_input, |ui| {
            emitted = panel.ui(ui, scene);
        });
        output.textures_delta.clear();
        (output, emitted)
    }

    fn click_widget(
        ctx: &egui::Context,
        panel: &mut UniversalToolkitPanel,
        scene: &IrScene,
        pos: Pos2,
    ) -> Vec<EditorCommand> {
        let mut all_cmds = Vec::new();
        let (_, c1) = run_panel_pass(
            ctx,
            panel,
            scene,
            vec![
                Event::PointerMoved(pos),
                Event::PointerButton {
                    pos,
                    button: PointerButton::Primary,
                    pressed: true,
                    modifiers: Modifiers::NONE,
                },
            ],
        );
        all_cmds.extend(c1);
        let (_, c2) = run_panel_pass(
            ctx,
            panel,
            scene,
            vec![
                Event::PointerMoved(pos),
                Event::PointerButton {
                    pos,
                    button: PointerButton::Primary,
                    pressed: false,
                    modifiers: Modifiers::NONE,
                },
            ],
        );
        all_cmds.extend(c2);
        all_cmds
    }

    fn click_slider_rail(
        ctx: &egui::Context,
        panel: &mut UniversalToolkitPanel,
        scene: &IrScene,
        rect: Rect,
        rail_fraction: f32,
    ) -> Vec<EditorCommand> {
        // Default egui horizontal slider rail is ~100px wide on the left side of the widget rect.
        let rail_span = (rect.width() * 0.60).clamp(40.0, 95.0);
        let pos = Pos2::new(
            rect.min.x + rail_span * rail_fraction.clamp(0.10, 0.90),
            rect.center().y,
        );
        click_widget(ctx, panel, scene, pos)
    }

    #[test]
    fn fscn_havana_1960s_and_combat_arena_lossless_roundtrip() {
        // 1. 1960s Havana Malecon Skate Vertical Slice
        let havana = IrScene::from_fscn_str(HAVANA_1960S_FSCN)
            .expect("havana_1960s.fscn must parse cleanly");
        assert_eq!(havana.name, "Havana1960sMalecon");
        assert_eq!(
            havana.to_fscn_string(),
            HAVANA_1960S_FSCN,
            "havana_1960s.fscn must match canonical IrScene::to_fscn_string() byte-for-byte"
        );
        let havana_roundtrip =
            IrScene::from_fscn_str(&havana.to_fscn_string()).expect("havana roundtrip must parse");
        assert_eq!(havana_roundtrip, havana);

        let havana_names: Vec<&str> = havana.nodes.values().map(|n| n.name.as_str()).collect();
        for required in [
            "Havana1960sMalecon",
            "AndreasSkater",
            "ZTargetSpringArm",
            "SkateCamera3D",
            "MaleconSeawallLedge",
            "VintageCarGap",
            "OceanWater",
            "CelestialSky",
        ] {
            assert!(
                havana_names.contains(&required),
                "havana_1960s.fscn missing node '{required}'"
            );
        }
        let havana_tree = foreplay_core::SceneTree::from_ir(havana);
        assert!(havana_tree.active_scene.nodes.len() >= 8);

        // 2. Hyper RPG Combat Arena Vertical Slice
        let arena = IrScene::from_fscn_str(COMBAT_ARENA_FSCN)
            .expect("combat_arena.fscn must parse cleanly");
        assert_eq!(arena.name, "HyperCombatArena");
        assert_eq!(
            arena.to_fscn_string(),
            COMBAT_ARENA_FSCN,
            "combat_arena.fscn must match canonical IrScene::to_fscn_string() byte-for-byte"
        );
        let arena_roundtrip = IrScene::from_fscn_str(&arena.to_fscn_string())
            .expect("combat_arena roundtrip must parse");
        assert_eq!(arena_roundtrip, arena);

        let arena_names: Vec<&str> = arena.nodes.values().map(|n| n.name.as_str()).collect();
        for required in [
            "HyperCombatArena",
            "PlayerHero",
            "GiantBoss",
            "BossPartLeftLeg",
            "BossPartRightLeg",
            "BossPartCoreTorso",
            "CrowdRaiderMelee1",
            "CrowdRaiderMelee2",
            "CrowdArcherRanged1",
            "CrowdSentinelRanged2",
            "WorldDirector",
            "ArenaCamera3D",
            "ArenaKeyLight",
        ] {
            assert!(
                arena_names.contains(&required),
                "combat_arena.fscn missing node '{required}'"
            );
        }
        let hero_node = arena
            .nodes
            .values()
            .find(|n| n.name == "PlayerHero")
            .expect("PlayerHero present");
        assert!(hero_node.properties.contains_key("gas_health"));
        assert!(hero_node.properties.contains_key("gas_abilities"));

        let arena_tree = foreplay_core::SceneTree::from_ir(arena);
        assert!(arena_tree.active_scene.nodes.len() >= 13);
    }

    #[test]
    fn headless_egui_all_five_tabs_render_without_panics() {
        assert_eq!(ToolkitTab::ALL.len(), 5);
        let havana = IrScene::from_fscn_str(HAVANA_1960S_FSCN).unwrap();
        let arena = IrScene::from_fscn_str(COMBAT_ARENA_FSCN).unwrap();
        let showcase = IrScene::from_fscn_str(MANNEQUIN_SHOWCASE_FSCN).unwrap();
        let empty = IrScene::new("EmptyTestScene");

        let ctx = egui::Context::default();
        let mut panel = UniversalToolkitPanel::new();

        for scene in [&havana, &arena, &showcase, &empty] {
            for tab in ToolkitTab::ALL {
                panel.active_tab = tab;
                let (output, cmds) = run_panel_pass_sized(
                    &ctx,
                    &mut panel,
                    scene,
                    Vec2::new(1100.0, 720.0),
                    Vec::new(),
                );
                assert!(
                    !output.shapes.is_empty(),
                    "Tab {tab:?} on scene '{}' must emit paint shapes",
                    scene.name
                );
                assert!(
                    cmds.is_empty(),
                    "Idle render of {tab:?} must not emit spurious EditorCommands"
                );
            }
        }
    }

    #[test]
    fn headless_egui_skate_and_worlds_emits_valid_editor_commands() {
        let mut scene = IrScene::from_fscn_str(HAVANA_1960S_FSCN).unwrap();
        let original = scene.clone();
        let ctx = egui::Context::default();
        let mut panel = UniversalToolkitPanel::new();

        let _ = run_panel_pass(&ctx, &mut panel, &scene, Vec::new());

        // 1. Switch world to Ancient Mid-Erupting Krakatoa via real pointer click
        let krakatoa_pos = panel
            .widget_rect("world:ancient_krakatoa")
            .expect("Krakatoa button rect recorded")
            .center();
        let world_cmds = click_widget(&ctx, &mut panel, &scene, krakatoa_pos);
        assert!(
            !world_cmds.is_empty(),
            "Clicking Krakatoa preset must emit EditorCommands"
        );
        assert!(world_cmds.iter().any(|c| matches!(
            c,
            EditorCommand::SetProperty {
                key,
                new_value: Some(IrValue::String(v)),
                ..
            } if key == "world_preset" && v == "ancient_krakatoa"
        )));
        for cmd in &world_cmds {
            cmd.apply(&mut scene).expect("apply world command");
        }
        assert_eq!(
            HistoricalMythicWorld::from_scene(&scene),
            HistoricalMythicWorld::AncientKrakatoa
        );

        // 2. Switch hero rig to Ian Crossland via real pointer click
        let _ = run_panel_pass(&ctx, &mut panel, &scene, Vec::new());
        let ian_pos = panel
            .widget_rect("rig:ian_crossland")
            .expect("Ian Crossland rig button rect recorded")
            .center();
        let rig_cmds = click_widget(&ctx, &mut panel, &scene, ian_pos);
        assert!(rig_cmds.iter().any(|c| matches!(
            c,
            EditorCommand::SetProperty {
                key,
                new_value: Some(IrValue::String(v)),
                ..
            } if key == "hero_rig" && v == "ian_crossland"
        )));
        for cmd in &rig_cmds {
            cmd.apply(&mut scene).expect("apply hero rig command");
        }
        assert_eq!(
            HeroRigPreset::from_scene(&scene),
            HeroRigPreset::IanCrossland
        );

        // 3. Interact with skate.pop_impulse FeelSpec slider
        let _ = run_panel_pass(&ctx, &mut panel, &scene, Vec::new());
        let pop_rect = panel
            .widget_rect("feel:skate.pop_impulse")
            .expect("pop_impulse slider rect recorded");
        let slider_cmds = click_slider_rail(&ctx, &mut panel, &scene, pop_rect, 0.78);
        assert!(
            slider_cmds.iter().any(|c| matches!(
                c,
                EditorCommand::TuneFeelSpec { key, .. } if key == "skate.pop_impulse"
            )),
            "Interacting with skate.pop_impulse slider must emit TuneFeelSpec"
        );
        for cmd in &slider_cmds {
            cmd.apply(&mut scene).expect("apply slider command");
        }

        // 4. Reverse undo restores original Havanna scene bit-for-bit
        for cmd in slider_cmds
            .iter()
            .chain(rig_cmds.iter())
            .chain(world_cmds.iter())
            .rev()
        {
            cmd.inverse().apply(&mut scene).expect("undo command");
        }
        assert_eq!(scene, original);
    }

    #[test]
    fn headless_egui_water_and_celestial_emits_valid_editor_commands() {
        let mut scene = IrScene::from_fscn_str(HAVANA_1960S_FSCN).unwrap();
        let original = scene.clone();
        let ctx = egui::Context::default();
        let mut panel = UniversalToolkitPanel::new();

        // Click Water & Celestial tab pill
        let _ = run_panel_pass(&ctx, &mut panel, &scene, Vec::new());
        let tab_pos = panel
            .widget_rect(ToolkitTab::WaterAndCelestial.widget_key())
            .expect("Water & Celestial tab rect")
            .center();
        let _ = click_widget(&ctx, &mut panel, &scene, tab_pos);
        assert_eq!(panel.active_tab, ToolkitTab::WaterAndCelestial);

        // Click Jerlov 5C + Night presets and adjust wind speed slider
        let _ = run_panel_pass(&ctx, &mut panel, &scene, Vec::new());
        let jerlov_pos = panel
            .widget_rect("water:jerlov_5c")
            .expect("Jerlov 5C rect")
            .center();
        let jerlov_cmds = click_widget(&ctx, &mut panel, &scene, jerlov_pos);
        assert!(jerlov_cmds.iter().any(|c| matches!(
            c,
            EditorCommand::TuneFeelSpec {
                key,
                new_value: Some(v),
                ..
            } if key == "water.jerlov_turbidity" && (*v - 1.0).abs() < 1e-6
        )));
        for cmd in &jerlov_cmds {
            cmd.apply(&mut scene).unwrap();
        }

        let _ = run_panel_pass(&ctx, &mut panel, &scene, Vec::new());
        let night_pos = panel
            .widget_rect("water:solar_night")
            .expect("Solar Night rect")
            .center();
        let solar_cmds = click_widget(&ctx, &mut panel, &scene, night_pos);
        assert!(solar_cmds.iter().any(|c| matches!(
            c,
            EditorCommand::TuneFeelSpec {
                key,
                new_value: Some(v),
                ..
            } if key == "celestial.solar_time_hours" && (*v - 22.5).abs() < 1e-6
        )));
        for cmd in &solar_cmds {
            cmd.apply(&mut scene).unwrap();
        }

        let _ = run_panel_pass(&ctx, &mut panel, &scene, Vec::new());
        let wind_rect = panel
            .widget_rect("feel:water.wind_speed")
            .expect("water.wind_speed slider rect");
        let wind_cmds = click_slider_rail(&ctx, &mut panel, &scene, wind_rect, 0.75);
        assert!(wind_cmds.iter().any(|c| matches!(
            c,
            EditorCommand::TuneFeelSpec { key, .. } if key == "water.wind_speed"
        )));
        for cmd in &wind_cmds {
            cmd.apply(&mut scene).unwrap();
        }

        for cmd in wind_cmds
            .iter()
            .chain(solar_cmds.iter())
            .chain(jerlov_cmds.iter())
            .rev()
        {
            cmd.inverse().apply(&mut scene).unwrap();
        }
        assert_eq!(scene, original);
    }

    #[test]
    fn headless_egui_gas_duel_and_fps_emits_valid_editor_commands() {
        let mut scene = IrScene::from_fscn_str(COMBAT_ARENA_FSCN).unwrap();
        let original = scene.clone();
        let ctx = egui::Context::default();
        let mut panel = UniversalToolkitPanel::new();

        // Click GAS, Duel & FPS tab pill
        let _ = run_panel_pass(&ctx, &mut panel, &scene, Vec::new());
        let tab_pos = panel
            .widget_rect(ToolkitTab::GasDuelAndFps.widget_key())
            .expect("GAS tab rect")
            .center();
        let _ = click_widget(&ctx, &mut panel, &scene, tab_pos);
        assert_eq!(panel.active_tab, ToolkitTab::GasDuelAndFps);

        // Step rollback scrubber +1 frame
        let _ = run_panel_pass(&ctx, &mut panel, &scene, Vec::new());
        let step_pos = panel
            .widget_rect("gas:scrub_step")
            .expect("scrub step button rect")
            .center();
        let scrub_cmds = click_widget(&ctx, &mut panel, &scene, step_pos);
        assert!(scrub_cmds.iter().any(|c| matches!(
            c,
            EditorCommand::TuneFeelSpec {
                key,
                new_value: Some(v),
                ..
            } if key == "gas.rollback_scrub_frame" && (*v - 1.0).abs() < 1e-6
        )));
        for cmd in &scrub_cmds {
            cmd.apply(&mut scene).unwrap();
        }

        // Switch Duel stance to Punisher
        let _ = run_panel_pass(&ctx, &mut panel, &scene, Vec::new());
        let punisher_pos = panel
            .widget_rect("gas:stance_punisher")
            .expect("Punisher button rect")
            .center();
        let stance_cmds = click_widget(&ctx, &mut panel, &scene, punisher_pos);
        assert!(stance_cmds.iter().any(|c| matches!(
            c,
            EditorCommand::SetProperty {
                key,
                new_value: Some(IrValue::String(v)),
                ..
            } if key == "combat_stance" && v == "Punisher"
        )));
        for cmd in &stance_cmds {
            cmd.apply(&mut scene).unwrap();
        }

        // Drag/click weapon recoil slider
        let _ = run_panel_pass(&ctx, &mut panel, &scene, Vec::new());
        let recoil_rect = panel
            .widget_rect("feel:weapon.recoil_pitch_kick_deg")
            .expect("recoil slider rect");
        let weapon_cmds = click_slider_rail(&ctx, &mut panel, &scene, recoil_rect, 0.75);
        assert!(weapon_cmds.iter().any(|c| matches!(
            c,
            EditorCommand::TuneFeelSpec { key, .. } if key == "weapon.recoil_pitch_kick_deg"
        )));
        for cmd in &weapon_cmds {
            cmd.apply(&mut scene).unwrap();
        }

        for cmd in weapon_cmds
            .iter()
            .chain(stance_cmds.iter())
            .chain(scrub_cmds.iter())
            .rev()
        {
            cmd.inverse().apply(&mut scene).unwrap();
        }
        assert_eq!(scene, original);
    }

    #[test]
    fn headless_egui_ai_and_world_director_emits_valid_editor_commands() {
        let mut scene = IrScene::from_fscn_str(COMBAT_ARENA_FSCN).unwrap();
        let original = scene.clone();
        let ctx = egui::Context::default();
        let mut panel = UniversalToolkitPanel::new();

        // Click AI & World Director tab pill
        let _ = run_panel_pass(&ctx, &mut panel, &scene, Vec::new());
        let tab_pos = panel
            .widget_rect(ToolkitTab::AiAndWorldDirector.widget_key())
            .expect("AI & World Director tab rect")
            .center();
        let _ = click_widget(&ctx, &mut panel, &scene, tab_pos);
        assert_eq!(panel.active_tab, ToolkitTab::AiAndWorldDirector);

        // Apply Dense Arena LOD preset
        let _ = run_panel_pass(&ctx, &mut panel, &scene, Vec::new());
        let preset_pos = panel
            .widget_rect("director:preset_dense_arena")
            .expect("Dense Arena preset rect")
            .center();
        let preset_cmds = click_widget(&ctx, &mut panel, &scene, preset_pos);
        assert!(preset_cmds.iter().any(|c| matches!(
            c,
            EditorCommand::TuneFeelSpec {
                key,
                new_value: Some(v),
                ..
            } if key == "world_director.tier0_promote_radius" && (*v - 24.0).abs() < 1e-6
        )));
        assert!(preset_cmds.iter().any(|c| matches!(
            c,
            EditorCommand::SetProperty { key, .. } if key == "tier0_promote_radius"
        )));
        for cmd in &preset_cmds {
            cmd.apply(&mut scene).unwrap();
        }

        let cfg = world_director_config_from_scene(&scene);
        assert!(cfg.tier0.promote_radius < cfg.tier0.demote_radius);
        assert!(cfg.tier1.promote_radius < cfg.tier1.demote_radius);
        assert!(cfg.tier2.promote_radius < cfg.tier2.demote_radius);

        // Adjust ORCA crowd neighbor_dist slider
        let _ = run_panel_pass(&ctx, &mut panel, &scene, Vec::new());
        let orca_rect = panel
            .widget_rect("feel:ai.crowd.neighbor_dist")
            .expect("ORCA neighbor_dist slider rect");
        let orca_cmds = click_slider_rail(&ctx, &mut panel, &scene, orca_rect, 0.75);
        assert!(orca_cmds.iter().any(|c| matches!(
            c,
            EditorCommand::TuneFeelSpec { key, .. } if key == "ai.crowd.neighbor_dist"
        )));
        for cmd in &orca_cmds {
            cmd.apply(&mut scene).unwrap();
        }

        for cmd in orca_cmds.iter().chain(preset_cmds.iter()).rev() {
            cmd.inverse().apply(&mut scene).unwrap();
        }
        assert_eq!(scene, original);
    }

    #[test]
    fn fscn_mannequin_locomotion_showcase_lossless_roundtrip() {
        let showcase = IrScene::from_fscn_str(MANNEQUIN_SHOWCASE_FSCN)
            .expect("mannequin_locomotion_showcase.fscn must parse cleanly");
        assert_eq!(showcase.name, "MannequinLocomotionShowcase");
        assert_eq!(
            showcase.to_fscn_string(),
            MANNEQUIN_SHOWCASE_FSCN,
            "mannequin_locomotion_showcase.fscn must match canonical IrScene::to_fscn_string() byte-for-byte"
        );
        let roundtrip = IrScene::from_fscn_str(&showcase.to_fscn_string())
            .expect("showcase roundtrip must parse");
        assert_eq!(roundtrip, showcase);

        let names: Vec<&str> = showcase.nodes.values().map(|n| n.name.as_str()).collect();
        for required in [
            "MannequinLocomotionShowcase",
            "AndreasXirtusHero",
            "BlondeHipsterHeroine",
            "LocomotionBlendDirector",
            "CrossRigRetargetHub",
            "ShowcaseFloor",
            "ShowcaseCamera3D",
            "ShowcaseKeyLight",
        ] {
            assert!(
                names.contains(&required),
                "mannequin_locomotion_showcase.fscn missing node '{required}'"
            );
        }
        assert!(
            showcase
                .feel_overrides
                .contains_key("loco.inertial_blend_sec")
        );
        assert!(showcase.feel_overrides.contains_key("loco.craft.hip_sway"));
        let tree = foreplay_core::SceneTree::from_ir(showcase);
        assert!(tree.active_scene.nodes.len() >= 8);
    }

    #[test]
    fn headless_egui_mannequins_and_locomotion_emits_valid_editor_commands() {
        use crate::locomotion_studio::{
            CRAFTER_KNOB_SPECS, GaitCrafterPreset, RigDialect, StandardMannequinPreset,
            WardrobePreset, compute_blendspace_weights,
        };

        // Part A: Empty scene spawns StandardMannequin3D via InsertNode and undoes cleanly
        let mut empty_scene = IrScene::new("EmptyMannequinStage");
        let empty_original = empty_scene.clone();
        let ctx = egui::Context::default();
        let mut panel = UniversalToolkitPanel::new();

        let _ = run_panel_pass(&ctx, &mut panel, &empty_scene, Vec::new());
        let tab_pos = panel
            .widget_rect(ToolkitTab::MannequinsAndLocomotion.widget_key())
            .expect("Mannequins & Locomotion tab rect")
            .center();
        let _ = click_widget(&ctx, &mut panel, &empty_scene, tab_pos);
        assert_eq!(panel.active_tab, ToolkitTab::MannequinsAndLocomotion);

        let _ = run_panel_pass(&ctx, &mut panel, &empty_scene, Vec::new());
        let hipster_pos = panel
            .widget_rect("loco:mannequin:suprasurfer_blonde_hipster")
            .expect("Blonde Hipster button rect")
            .center();
        let spawn_cmds = click_widget(&ctx, &mut panel, &empty_scene, hipster_pos);
        assert!(
            spawn_cmds.iter().any(|c| matches!(
                c,
                EditorCommand::InsertNode { node } if node.class_name == "StandardMannequin3D"
            )),
            "Selecting a mannequin on an empty scene must emit InsertNode for StandardMannequin3D"
        );
        for cmd in &spawn_cmds {
            cmd.apply(&mut empty_scene).unwrap();
        }
        assert_eq!(empty_scene.nodes.len(), 1);
        for cmd in spawn_cmds.iter().rev() {
            cmd.inverse().apply(&mut empty_scene).unwrap();
        }
        assert_eq!(empty_scene, empty_original);

        // Part B: Full interactive studio coverage on showcase scene with full undo verification
        let mut scene = IrScene::from_fscn_str(MANNEQUIN_SHOWCASE_FSCN).unwrap();
        let original = scene.clone();
        let mut panel = UniversalToolkitPanel::new();
        panel.active_tab = ToolkitTab::MannequinsAndLocomotion;
        let mut all_applied: Vec<EditorCommand> = Vec::new();

        // 1. Switch across every standard mannequin preset via UI clicks
        //    (Start after AndreasXirtus since AndreasXirtusHero is already active initially,
        //     then return to AndreasXirtus so all 5 transitions emit non-empty EditorCommands.)
        for preset in StandardMannequinPreset::ALL
            .iter()
            .skip(1)
            .chain(StandardMannequinPreset::ALL.iter().take(1))
        {
            let _ = run_panel_pass(&ctx, &mut panel, &scene, Vec::new());
            let pos = panel
                .widget_rect(&format!("loco:mannequin:{}", preset.id()))
                .expect("mannequin preset rect")
                .center();
            let cmds = click_widget(&ctx, &mut panel, &scene, pos);
            assert!(
                cmds.iter().any(|c| matches!(
                    c,
                    EditorCommand::SetProperty {
                        key,
                        new_value: Some(IrValue::ResourcePath(p)),
                        ..
                    } if key == "rig_path" && p == preset.asset_path()
                )) || cmds.iter().any(|c| matches!(
                    c,
                    EditorCommand::TuneFeelSpec { key, .. } if key == "loco.mannequin_preset_index"
                )),
                "Switching to {} must emit EditorCommands",
                preset.id()
            );
            for cmd in &cmds {
                cmd.apply(&mut scene).unwrap();
            }
            all_applied.extend(cmds);
        }

        // 2. Toggle Rig Dialect, Bind-Stance (T-Pose <-> A-Pose) & Leg-Ratio Pelvis Scaling
        for dialect in [RigDialect::Mixamo54, RigDialect::RigifyDef] {
            let _ = run_panel_pass(&ctx, &mut panel, &scene, Vec::new());
            let pos = panel
                .widget_rect(&format!("loco:dialect:{}", dialect.id()))
                .expect("rig dialect rect")
                .center();
            let cmds = click_widget(&ctx, &mut panel, &scene, pos);
            assert!(cmds.iter().any(|c| matches!(
                c,
                EditorCommand::SetProperty {
                    key,
                    new_value: Some(IrValue::String(s)),
                    ..
                } if key == "rig_dialect" && s == dialect.badge()
            )));
            for cmd in &cmds {
                cmd.apply(&mut scene).unwrap();
            }
            all_applied.extend(cmds);
        }

        let _ = run_panel_pass(&ctx, &mut panel, &scene, Vec::new());
        let bind_pos = panel
            .widget_rect("loco:bind_stance_toggle")
            .expect("bind stance toggle rect")
            .center();
        let bind_cmds = click_widget(&ctx, &mut panel, &scene, bind_pos);
        assert!(bind_cmds.iter().any(|c| matches!(
            c,
            EditorCommand::SetProperty { key, .. } if key == "bind_stance"
        )));
        for cmd in &bind_cmds {
            cmd.apply(&mut scene).unwrap();
        }
        all_applied.extend(bind_cmds);

        let _ = run_panel_pass(&ctx, &mut panel, &scene, Vec::new());
        let pelvis_pos = panel
            .widget_rect("loco:leg_ratio_pelvis_scale")
            .expect("pelvis scale toggle rect")
            .center();
        let pelvis_cmds = click_widget(&ctx, &mut panel, &scene, pelvis_pos);
        assert!(pelvis_cmds.iter().any(|c| matches!(
            c,
            EditorCommand::SetProperty { key, .. } if key == "leg_ratio_pelvis_scale"
        )));
        for cmd in &pelvis_cmds {
            cmd.apply(&mut scene).unwrap();
        }
        all_applied.extend(pelvis_cmds);

        // 3. Apply Wardrobe presets & sleeve style
        for w_preset in WardrobePreset::ALL {
            let _ = run_panel_pass(&ctx, &mut panel, &scene, Vec::new());
            let pos = panel
                .widget_rect(&format!("loco:wardrobe:{}", w_preset.id()))
                .expect("wardrobe preset rect")
                .center();
            let cmds = click_widget(&ctx, &mut panel, &scene, pos);
            for cmd in &cmds {
                cmd.apply(&mut scene).unwrap();
            }
            all_applied.extend(cmds);
        }
        let _ = run_panel_pass(&ctx, &mut panel, &scene, Vec::new());
        let sleeve_pos = panel
            .widget_rect("loco:sleeve:ShortGuayabera")
            .expect("sleeve style rect")
            .center();
        let sleeve_cmds = click_widget(&ctx, &mut panel, &scene, sleeve_pos);
        assert!(sleeve_cmds.iter().any(|c| matches!(
            c,
            EditorCommand::SetProperty {
                key,
                new_value: Some(IrValue::String(v)),
                ..
            } if key == "wardrobe_sleeve_style" && v == "ShortGuayabera"
        )));
        for cmd in &sleeve_cmds {
            cmd.apply(&mut scene).unwrap();
        }
        all_applied.extend(sleeve_cmds);

        // 4. Interact with 2D BlendSpace XY Canvas (click upper-right corner -> strafe > 0, forward > 0.5)
        let _ = run_panel_pass(&ctx, &mut panel, &scene, Vec::new());
        let canvas_rect = panel
            .widget_rect("loco:blend_canvas")
            .expect("blend canvas rect");
        let target_pos = Pos2::new(
            canvas_rect.min.x + canvas_rect.width() * 0.80,
            canvas_rect.min.y + canvas_rect.height() * 0.20,
        );
        let blend_cmds = click_widget(&ctx, &mut panel, &scene, target_pos);
        assert!(blend_cmds.iter().any(|c| matches!(
            c,
            EditorCommand::TuneFeelSpec { key, .. } if key == "loco.blend_x"
        )));
        assert!(blend_cmds.iter().any(|c| matches!(
            c,
            EditorCommand::TuneFeelSpec { key, .. } if key == "loco.blend_y"
        )));
        for cmd in &blend_cmds {
            cmd.apply(&mut scene).unwrap();
        }
        all_applied.extend(blend_cmds);

        let weights = compute_blendspace_weights(
            scene.feel_overrides["loco.blend_x"] as f32,
            scene.feel_overrides["loco.blend_y"] as f32,
        );
        let weight_sum: f32 = weights.iter().sum();
        assert!((weight_sum - 1.0).abs() < 1e-4);

        // Toggle Stride Warp & Orientation Warp
        let _ = run_panel_pass(&ctx, &mut panel, &scene, Vec::new());
        let sw_pos = panel
            .widget_rect("loco:stride_warp")
            .expect("stride warp rect")
            .center();
        let sw_cmds = click_widget(&ctx, &mut panel, &scene, sw_pos);
        for cmd in &sw_cmds {
            cmd.apply(&mut scene).unwrap();
        }
        all_applied.extend(sw_cmds);

        let _ = run_panel_pass(&ctx, &mut panel, &scene, Vec::new());
        let ow_pos = panel
            .widget_rect("loco:orientation_warp")
            .expect("orientation warp rect")
            .center();
        let ow_cmds = click_widget(&ctx, &mut panel, &scene, ow_pos);
        for cmd in &ow_cmds {
            cmd.apply(&mut scene).unwrap();
        }
        all_applied.extend(ow_cmds);

        // 5. Feather slider + Clip Crafter programmatic knob & Bake Procedural Gait Preset
        let _ = run_panel_pass(&ctx, &mut panel, &scene, Vec::new());
        let spine_rect = panel
            .widget_rect("feel:loco.mask.spine_01")
            .expect("spine_01 feather rect");
        let feather_cmds = click_slider_rail(&ctx, &mut panel, &scene, spine_rect, 0.80);
        assert!(feather_cmds.iter().any(|c| matches!(
            c,
            EditorCommand::TuneFeelSpec { key, .. } if key == "loco.mask.spine_01"
        )));
        for cmd in &feather_cmds {
            cmd.apply(&mut scene).unwrap();
        }
        all_applied.extend(feather_cmds);

        let mut knob_cmds = Vec::new();
        panel.locomotion_studio.set_crafter_knob(
            &scene,
            &CRAFTER_KNOB_SPECS[0],
            1.25,
            &mut knob_cmds,
        );
        panel
            .locomotion_studio
            .set_inertial_blend_sec(&scene, 0.42, &mut knob_cmds);
        for cmd in &knob_cmds {
            cmd.apply(&mut scene).unwrap();
        }
        all_applied.extend(knob_cmds);

        let _ = run_panel_pass(&ctx, &mut panel, &scene, Vec::new());
        let gait_pos = panel
            .widget_rect(&format!(
                "loco:gait:{}",
                GaitCrafterPreset::StealthCrouch.id()
            ))
            .expect("Stealth Crouch gait preset rect")
            .center();
        let gait_cmds = click_widget(&ctx, &mut panel, &scene, gait_pos);
        assert!(gait_cmds.iter().any(|c| matches!(
            c,
            EditorCommand::TuneFeelSpec { key, .. } if key == "loco.craft.crouch_depth"
        )));
        for cmd in &gait_cmds {
            cmd.apply(&mut scene).unwrap();
        }
        all_applied.extend(gait_cmds);

        // 6. Reverse undo restores the original showcase scene bit-for-bit
        for cmd in all_applied.iter().rev() {
            cmd.inverse().apply(&mut scene).unwrap();
        }
        assert_eq!(scene, original);
    }
}
