// SPDX-License-Identifier: GPL-3.0-only
//! Arbor Studio — Interactive Browser, 365-Day Phenology Inspector & Biome Scatter Brush (`foreplay-editor`).
//!
//! Exposes the zero-copy embedded `FPDN` v1 botanical & geological catalog (`2,237` species,
//! `402` phenology calendars, `986` normalized tags) inside `foreplay-editor` using the
//! "Studio Obsidian & Chroma" palette.
//!
//! Every scene mutation routes strictly through [`ForeplayEditorApp::execute_command`]
//! (`EditorCommand::Batch` of `EditorCommand::InsertNode`), guaranteeing full Undo / Redo
//! and deterministic `.fscn` serialization.

use std::collections::BTreeMap;

use egui::{
    Color32, CornerRadius, DragValue, Frame, Margin, ProgressBar, RichText, ScrollArea, Sense,
    Slider, Stroke, Ui,
};
use foreplay_core::arbor_catalog::{
    BARK_TYPE_NAMES, PhenologyEval, PhenologyStage, SPECIES_KINDS, SpeciesCategory, SpeciesDnaTable,
    SpeciesDnaView, SpeciesQuery, season_weather,
};
use foreplay_ir::{EditorCommand, IrNode, IrValue, NodeId};

use crate::ForeplayEditorApp;
use crate::theme::{
    CHROMA_AMBER_AUDIO, CHROMA_CORAL_3D, CHROMA_CYAN_2D, CHROMA_EMERALD_THREEJS,
    CHROMA_GOLD_POLYAMOUR, CHROMA_MINT_UI, CHROMA_VIOLET_ANIM, COLOR_SUCCESS_GREEN,
    STUDIO_OBSIDIAN_BORDER, STUDIO_OBSIDIAN_CARD, STUDIO_OBSIDIAN_PANEL,
    STUDIO_OBSIDIAN_TEXT_MUTED, STUDIO_OBSIDIAN_TEXT_NORMAL,
};

/// Maximum filtered species rows rendered at once for crisp 120 Hz scrolling.
const MAX_VISIBLE_ROWS: usize = 120;
/// Maximum instances emitted by a single biome scatter brush stroke.
const MAX_SCATTER_COUNT: u32 = 4_096;
/// Disjoint floor for deterministic `NodeId` allocation inside Arbor Studio scatter batches.
const ARBOR_NODE_BASE_INDEX: u32 = 20_000;
/// Golden angle in radians (~137.508°) for low-discrepancy sunflower disc scattering.
const GOLDEN_ANGLE_RAD: f32 = 2.399_963_2;

/// Persistent UI, filter, causal-environment, and scatter-brush state for the Arbor Studio tab.
#[derive(Clone, Debug)]
pub struct ArborStudioState {
    pub query: String,
    pub category: Option<SpeciesCategory>,
    pub evergreen_only: bool,
    pub deciduous_only: bool,
    pub min_height_m: f32,
    pub max_height_m: f32,
    pub selected_idx: Option<usize>,
    /// Day of year (`1..=365`), defaulting to `265` (crisp autumn equinox).
    pub day_of_year: u16,
    pub wind_speed_mps: f32,
    pub gustiness: f32,
    pub crown_shyness: f32,
    pub moisture: f32,
    pub snow_load: f32,
    pub burn_severity: f32,
    pub char_severity: f32,
    pub brush_radius_m: f32,
    pub brush_count: u32,
    pub brush_seed: u64,
    pub brush_center: [f32; 3],
    pub last_scatter_count: usize,
    pub cached_hits: Vec<usize>,
    pub cache_dirty: bool,
}

impl Default for ArborStudioState {
    fn default() -> Self {
        Self {
            query: String::new(),
            category: None,
            evergreen_only: false,
            deciduous_only: false,
            min_height_m: 0.0,
            max_height_m: 120.0,
            selected_idx: None,
            day_of_year: 265,
            wind_speed_mps: 3.5,
            gustiness: 0.25,
            crown_shyness: 0.35,
            moisture: 0.50,
            snow_load: 0.0,
            burn_severity: 0.0,
            char_severity: 0.0,
            brush_radius_m: 18.0,
            brush_count: 16,
            brush_seed: 0xA2B0_2026_0001,
            brush_center: [0.0, 0.0, 0.0],
            last_scatter_count: 0,
            cached_hits: Vec::new(),
            cache_dirty: true,
        }
    }
}

/// Deterministic placement record emitted by [`generate_scatter_placements`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScatterPlacement {
    pub species_id: usize,
    pub position: [f32; 3],
    pub yaw_rad: f32,
    pub scale: f32,
    pub seed: u64,
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn next_unit_f32(state: &mut u64) -> f32 {
    ((splitmix64(state) >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
}

#[inline]
fn sanitize_coord(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

/// Generates deterministic golden-angle sunflower/jittered scatter placements inside
/// `state.brush_radius_m` centered at `state.brush_center`.
///
/// Handles zero, negative, or non-finite radii without producing NaNs or panics.
#[must_use]
pub fn generate_scatter_placements(
    state: &ArborStudioState,
    species_id: usize,
) -> Vec<ScatterPlacement> {
    let count = state.brush_count.min(MAX_SCATTER_COUNT) as usize;
    if count == 0 {
        return Vec::new();
    }

    let radius = if state.brush_radius_m.is_finite() && state.brush_radius_m > 0.0 {
        state.brush_radius_m
    } else {
        0.0
    };
    let cx = sanitize_coord(state.brush_center[0]);
    let cy = sanitize_coord(state.brush_center[1]);
    let cz = sanitize_coord(state.brush_center[2]);

    let mut placements = Vec::with_capacity(count);
    let count_f = count as f32;
    let species_mix = (species_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);

    for i in 0..count {
        let mut rng = state
            .brush_seed
            .wrapping_add(species_mix)
            .wrapping_add((i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        let placement_seed = splitmix64(&mut rng);
        let u_r = next_unit_f32(&mut rng);
        let u_theta = next_unit_f32(&mut rng);
        let u_yaw = next_unit_f32(&mut rng);
        let u_scale = next_unit_f32(&mut rng);

        let (x, z) = if radius > 0.0 {
            let base_r = ((i as f32 + 0.5) / count_f).sqrt() * radius;
            let r = (base_r * (0.88 + 0.12 * u_r)).min(radius);
            let theta = (i as f32) * GOLDEN_ANGLE_RAD + (u_theta - 0.5) * 0.28;
            (cx + theta.cos() * r, cz + theta.sin() * r)
        } else {
            (cx, cz)
        };

        placements.push(ScatterPlacement {
            species_id,
            position: [x, cy, z],
            yaw_rad: u_yaw * std::f32::consts::TAU,
            scale: 0.80 + 0.45 * u_scale,
            seed: placement_seed,
        });
    }

    placements
}

fn is_evergreen_view(view: &SpeciesDnaView<'_>) -> bool {
    view.has_tag("evergreen") || view.has_tag("conifer")
}

fn is_deciduous_view(view: &SpeciesDnaView<'_>) -> bool {
    view.has_tag("deciduous")
        || (!is_evergreen_view(view)
            && !matches!(
                view.category,
                SpeciesCategory::Rock | SpeciesCategory::Mineral
            ))
}

/// Recomputes `state.cached_hits` from the active search, category, foliage-habit, and height filters.
pub fn refresh_filter_cache<'a>(state: &mut ArborStudioState, table: &'a SpeciesDnaTable<'a>) {
    let min_raw = sanitize_coord(state.min_height_m).max(0.0);
    let max_raw = sanitize_coord(state.max_height_m).max(0.0);
    let (min_h, max_h) = if min_raw <= max_raw {
        (min_raw, max_raw)
    } else {
        (max_raw, min_raw)
    };

    let trimmed = state.query.trim();
    let substring = (!trimmed.is_empty()).then_some(trimmed);
    let raw_hits = table.search(&SpeciesQuery {
        category: state.category,
        substring,
        ..Default::default()
    });

    state.cached_hits.clear();
    if !(state.evergreen_only && state.deciduous_only) {
        for idx_u16 in raw_hits {
            let idx = usize::from(idx_u16);
            let Some(view) = table.view(idx) else {
                continue;
            };
            let h = view.dna.height_m;
            if !h.is_finite() || h < min_h || h > max_h {
                continue;
            }
            if state.evergreen_only && !is_evergreen_view(&view) {
                continue;
            }
            if state.deciduous_only && !is_deciduous_view(&view) {
                continue;
            }
            state.cached_hits.push(idx);
        }
    }

    state.cache_dirty = false;
    let keep_selected = state
        .selected_idx
        .is_some_and(|sel| state.cached_hits.contains(&sel));
    if !keep_selected {
        state.selected_idx = state.cached_hits.first().copied();
    }
}

fn kind_display_name(kind_idx: u8) -> &'static str {
    SPECIES_KINDS
        .get(usize::from(kind_idx))
        .copied()
        .unwrap_or("nature")
}

fn bark_display_name(bark_idx: u8) -> &'static str {
    BARK_TYPE_NAMES
        .get(usize::from(bark_idx))
        .copied()
        .unwrap_or("none")
}

fn sanitize_node_slug(raw: &str) -> String {
    let mut slug = String::with_capacity(raw.len());
    let mut prev_underscore = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch);
            prev_underscore = false;
        } else if !prev_underscore && !slug.is_empty() {
            slug.push('_');
            prev_underscore = true;
        }
    }
    while slug.ends_with('_') {
        slug.pop();
    }
    if slug.is_empty() {
        "Species".to_string()
    } else {
        slug
    }
}

/// Builds an invertible [`EditorCommand::Batch`] placing a scatter group node and one child
/// specimen node per deterministic [`ScatterPlacement`].
#[must_use]
pub fn build_scatter_batch_command(
    app: &ForeplayEditorApp,
    state: &ArborStudioState,
    species_id: usize,
) -> Option<EditorCommand> {
    let table = SpeciesDnaTable::embedded();
    let view = table.view(species_id)?;
    let placements = generate_scatter_placements(state, species_id);
    if placements.is_empty() {
        return None;
    }

    let max_existing = app
        .session
        .tree
        .active_scene
        .nodes
        .keys()
        .map(|id| id.index)
        .max()
        .unwrap_or(0);
    let mut next_idx = max_existing
        .saturating_add(1)
        .max(ARBOR_NODE_BASE_INDEX);
    let mut alloc_id = || -> NodeId {
        let id = NodeId::new(next_idx.max(1), 1).expect("generation 1 is non-zero");
        next_idx = next_idx.saturating_add(1);
        id
    };

    let day = state.day_of_year.clamp(1, 365);
    let pheno = table
        .evaluate_phenology(view.dna.id, day, state.brush_seed)
        .unwrap_or_else(|| table.evaluate_phenology_or_default(species_id, day, state.brush_seed));
    let kind_name = kind_display_name(view.dna.kind);
    let bark_name = bark_display_name(view.dna.bark_type);
    let slug = sanitize_node_slug(view.common_name);

    let root_id = alloc_id();
    let mut root_props = BTreeMap::new();
    root_props.insert("position".into(), IrValue::Vec3(state.brush_center));
    root_props.insert("species_index".into(), IrValue::I64(species_id as i64));
    root_props.insert("model_id".into(), IrValue::I64(i64::from(view.dna.id)));
    root_props.insert(
        "common_name".into(),
        IrValue::String(view.common_name.to_string()),
    );
    root_props.insert(
        "latin_name".into(),
        IrValue::String(view.latin_name.to_string()),
    );
    root_props.insert(
        "category".into(),
        IrValue::String(view.category.as_str().to_string()),
    );
    root_props.insert("kind".into(), IrValue::String(kind_name.to_string()));
    root_props.insert("bark_type".into(), IrValue::String(bark_name.to_string()));
    root_props.insert("day_of_year".into(), IrValue::I64(i64::from(day)));
    root_props.insert(
        "phenology_stage".into(),
        IrValue::String(format!("{:?}", pheno.stage)),
    );
    root_props.insert(
        "leaf_frac".into(),
        IrValue::F64(f64::from(pheno.leaf_frac)),
    );
    root_props.insert(
        "flower_open".into(),
        IrValue::F64(f64::from(pheno.flower_open)),
    );
    root_props.insert(
        "seed_frac".into(),
        IrValue::F64(f64::from(pheno.seed_frac)),
    );
    root_props.insert(
        "wind_speed_mps".into(),
        IrValue::F64(f64::from(state.wind_speed_mps)),
    );
    root_props.insert(
        "gustiness".into(),
        IrValue::F64(f64::from(state.gustiness)),
    );
    root_props.insert(
        "crown_shyness".into(),
        IrValue::F64(f64::from(state.crown_shyness)),
    );
    root_props.insert("moisture".into(), IrValue::F64(f64::from(state.moisture)));
    root_props.insert(
        "snow_load".into(),
        IrValue::F64(f64::from(state.snow_load)),
    );
    root_props.insert(
        "burn_severity".into(),
        IrValue::F64(f64::from(state.burn_severity)),
    );
    root_props.insert(
        "char_severity".into(),
        IrValue::F64(f64::from(state.char_severity)),
    );
    root_props.insert(
        "brush_radius_m".into(),
        IrValue::F64(f64::from(state.brush_radius_m)),
    );
    root_props.insert(
        "brush_count".into(),
        IrValue::I64(placements.len() as i64),
    );
    root_props.insert("brush_seed".into(), IrValue::I64(state.brush_seed as i64));

    let mut commands = Vec::with_capacity(placements.len() + 1);
    commands.push(EditorCommand::InsertNode {
        node: IrNode {
            id: root_id,
            name: format!("ArborScatter_{slug}_{}", state.brush_seed & 0xFFFF),
            class_name: "ArborScatterGroup3D".into(),
            parent: app.selected_node,
            instance_scene: None,
            properties: root_props,
            groups: vec![
                "arbor_studio".into(),
                "flora_scatter".into(),
                "nanite_foliage".into(),
            ],
        },
    });

    for (i, placement) in placements.iter().enumerate() {
        let mut props = BTreeMap::new();
        props.insert("position".into(), IrValue::Vec3(placement.position));
        props.insert(
            "rotation".into(),
            IrValue::Vec3([0.0, placement.yaw_rad, 0.0]),
        );
        props.insert(
            "scale".into(),
            IrValue::Vec3([placement.scale, placement.scale, placement.scale]),
        );
        props.insert(
            "species_index".into(),
            IrValue::I64(placement.species_id as i64),
        );
        props.insert("model_id".into(), IrValue::I64(i64::from(view.dna.id)));
        props.insert("species_seed".into(), IrValue::I64(placement.seed as i64));
        props.insert("day_of_year".into(), IrValue::I64(i64::from(day)));
        props.insert("moisture".into(), IrValue::F64(f64::from(state.moisture)));
        props.insert(
            "snow_load".into(),
            IrValue::F64(f64::from(state.snow_load)),
        );
        props.insert(
            "burn_severity".into(),
            IrValue::F64(f64::from(state.burn_severity)),
        );
        props.insert(
            "char_severity".into(),
            IrValue::F64(f64::from(state.char_severity)),
        );

        commands.push(EditorCommand::InsertNode {
            node: IrNode {
                id: alloc_id(),
                name: format!("Arbor_{slug}_{i:03}"),
                class_name: "ArborSpecimen3D".into(),
                parent: Some(root_id),
                instance_scene: None,
                properties: props,
                groups: vec!["arbor_studio".into(), "arbor_specimen".into()],
            },
        });
    }

    Some(EditorCommand::Batch {
        label: format!(
            "Arbor Scatter: {} ({} instances)",
            view.common_name,
            placements.len()
        ),
        commands,
    })
}

fn approx_date_label(day: u16) -> String {
    const MONTHS: [(&str, u16); 12] = [
        ("Jan", 31),
        ("Feb", 28),
        ("Mar", 31),
        ("Apr", 30),
        ("May", 31),
        ("Jun", 30),
        ("Jul", 31),
        ("Aug", 31),
        ("Sep", 30),
        ("Oct", 31),
        ("Nov", 30),
        ("Dec", 31),
    ];
    let mut rem = day.clamp(1, 365);
    for (name, days) in MONTHS {
        if rem <= days {
            return format!("{name} {rem}");
        }
        rem -= days;
    }
    "Dec 31".to_string()
}

fn stage_color(stage: PhenologyStage) -> Color32 {
    match stage {
        PhenologyStage::Dormant => STUDIO_OBSIDIAN_TEXT_MUTED,
        PhenologyStage::Winter => CHROMA_CYAN_2D,
        PhenologyStage::Bud | PhenologyStage::Emerge => CHROMA_MINT_UI,
        PhenologyStage::Vegetative => CHROMA_EMERALD_THREEJS,
        PhenologyStage::Bloom => CHROMA_VIOLET_ANIM,
        PhenologyStage::Fading => CHROMA_GOLD_POLYAMOUR,
        PhenologyStage::Seed => COLOR_SUCCESS_GREEN,
        PhenologyStage::Fall => CHROMA_AMBER_AUDIO,
    }
}

fn draw_swatch(ui: &mut Ui, rgb: [u8; 3], size: egui::Vec2, tooltip: &str) {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(rect, CornerRadius::same(3), STUDIO_OBSIDIAN_BORDER);
    painter.rect_filled(
        rect.shrink(1.0),
        CornerRadius::same(2),
        Color32::from_rgb(rgb[0], rgb[1], rgb[2]),
    );
    resp.on_hover_text(format!("{tooltip}: RGB({}, {}, {})", rgb[0], rgb[1], rgb[2]));
}

fn category_label(cat: Option<SpeciesCategory>) -> &'static str {
    cat.map_or("All Categories", SpeciesCategory::as_str)
}

/// Renders the Arbor Studio tab inside `ui`, dispatching all scene mutations through `EditorCommand`.
pub fn show(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    let mut state = std::mem::take(&mut app.arbor_studio);
    show_with_state(ui, app, &mut state);
    app.arbor_studio = state;
}

fn show_with_state(ui: &mut Ui, app: &mut ForeplayEditorApp, state: &mut ArborStudioState) {
    let table = SpeciesDnaTable::embedded();
    state.day_of_year = state.day_of_year.clamp(1, 365);

    if state.cache_dirty {
        refresh_filter_cache(state, table);
    }

    draw_header(ui, app, state, table);
    ui.add_space(6.0);

    if draw_filter_bar(ui, state) {
        refresh_filter_cache(state, table);
    }
    ui.add_space(6.0);

    ScrollArea::vertical()
        .id_salt("arbor_studio_main_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            draw_species_list(ui, state, table);
            ui.add_space(8.0);
            draw_species_inspector(ui, state, table);
            ui.add_space(8.0);
            draw_environment_controls(ui, state);
            ui.add_space(8.0);
            draw_scatter_brush_section(ui, app, state, table);
        });
}

fn draw_header(
    ui: &mut Ui,
    app: &mut ForeplayEditorApp,
    state: &ArborStudioState,
    table: &SpeciesDnaTable<'_>,
) {
    let weather = season_weather(state.day_of_year);
    Frame::new()
        .fill(STUDIO_OBSIDIAN_PANEL)
        .stroke(Stroke::new(1.0, STUDIO_OBSIDIAN_BORDER))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("Arbor Studio")
                        .strong()
                        .color(CHROMA_EMERALD_THREEJS),
                );
                ui.separator();
                ui.colored_label(
                    STUDIO_OBSIDIAN_TEXT_NORMAL,
                    format!("{} species", table.len()),
                );
                ui.colored_label(
                    STUDIO_OBSIDIAN_TEXT_MUTED,
                    format!("({} phenology calendars)", table.phenology_count()),
                );
                ui.separator();
                ui.colored_label(
                    CHROMA_MINT_UI,
                    format!("{} matching", state.cached_hits.len()),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("Redo").clicked() {
                        app.redo();
                    }
                    if ui.small_button("Undo").clicked() {
                        app.undo();
                    }
                    ui.colored_label(
                        STUDIO_OBSIDIAN_TEXT_MUTED,
                        format!("Scene nodes: {}", app.session.tree.active_scene.nodes.len()),
                    );
                });
            });

            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                ui.colored_label(
                    CHROMA_GOLD_POLYAMOUR,
                    format!(
                        "Day {} ({})",
                        state.day_of_year,
                        approx_date_label(state.day_of_year)
                    ),
                );
                ui.separator();
                ui.colored_label(
                    CHROMA_CYAN_2D,
                    format!("Snow: {:.0}%", weather.snow * 100.0),
                );
                ui.colored_label(
                    CHROMA_VIOLET_ANIM,
                    format!("Frost: {:.0}%", weather.frost * 100.0),
                );
                ui.colored_label(
                    CHROMA_AMBER_AUDIO,
                    format!("Litter: {:.0}%", weather.litter * 100.0),
                );
            });
        });
}

fn draw_filter_bar(ui: &mut Ui, state: &mut ArborStudioState) -> bool {
    let mut dirty = false;
    Frame::new()
        .fill(STUDIO_OBSIDIAN_CARD)
        .stroke(Stroke::new(1.0, STUDIO_OBSIDIAN_BORDER))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label("Search:");
                let resp = ui.add_sized(
                    [200.0, 22.0],
                    egui::TextEdit::singleline(&mut state.query)
                        .hint_text("common or latin name..."),
                );
                if resp.changed() {
                    dirty = true;
                }
                if !state.query.is_empty() && ui.small_button("Clear").clicked() {
                    state.query.clear();
                    dirty = true;
                }

                ui.separator();
                ui.label("Category:");
                egui::ComboBox::from_id_salt("arbor_studio_category_combo")
                    .selected_text(category_label(state.category))
                    .show_ui(ui, |ui| {
                        if ui
                            .selectable_value(&mut state.category, None, "All Categories")
                            .changed()
                        {
                            dirty = true;
                        }
                        for cat in SpeciesCategory::ALL {
                            if ui
                                .selectable_value(&mut state.category, Some(cat), cat.as_str())
                                .changed()
                            {
                                dirty = true;
                            }
                        }
                    });
            });

            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                if ui
                    .checkbox(&mut state.evergreen_only, "Evergreen only")
                    .changed()
                {
                    if state.evergreen_only {
                        state.deciduous_only = false;
                    }
                    dirty = true;
                }
                if ui
                    .checkbox(&mut state.deciduous_only, "Deciduous only")
                    .changed()
                {
                    if state.deciduous_only {
                        state.evergreen_only = false;
                    }
                    dirty = true;
                }
                ui.separator();
                ui.label("Min H:");
                if ui
                    .add(Slider::new(&mut state.min_height_m, 0.0..=120.0).suffix(" m"))
                    .changed()
                {
                    if state.min_height_m > state.max_height_m {
                        state.max_height_m = state.min_height_m;
                    }
                    dirty = true;
                }
                ui.label("Max H:");
                if ui
                    .add(Slider::new(&mut state.max_height_m, 0.0..=120.0).suffix(" m"))
                    .changed()
                {
                    if state.max_height_m < state.min_height_m {
                        state.min_height_m = state.max_height_m;
                    }
                    dirty = true;
                }
                if ui.small_button("Reset Filters").clicked() {
                    state.query.clear();
                    state.category = None;
                    state.evergreen_only = false;
                    state.deciduous_only = false;
                    state.min_height_m = 0.0;
                    state.max_height_m = 120.0;
                    dirty = true;
                }
            });
        });

    if dirty {
        state.cache_dirty = true;
    }
    dirty
}

fn draw_species_list<'a>(
    ui: &mut Ui,
    state: &mut ArborStudioState,
    table: &'a SpeciesDnaTable<'a>,
) {
    Frame::new()
        .fill(STUDIO_OBSIDIAN_CARD)
        .stroke(Stroke::new(1.0, STUDIO_OBSIDIAN_BORDER))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(10, 8))
        .show(ui, |ui| {
            let total_hits = state.cached_hits.len();
            let shown = total_hits.min(MAX_VISIBLE_ROWS);
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("Species Catalog")
                        .strong()
                        .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
                );
                ui.colored_label(
                    STUDIO_OBSIDIAN_TEXT_MUTED,
                    if total_hits > MAX_VISIBLE_ROWS {
                        format!("Showing first {shown} of {total_hits} matches (refine filters)")
                    } else {
                        format!("{shown} matches")
                    },
                );
            });
            ui.add_space(4.0);

            if shown == 0 {
                ui.colored_label(
                    STUDIO_OBSIDIAN_TEXT_MUTED,
                    "No species match the active filters.",
                );
                return;
            }

            ScrollArea::vertical()
                .id_salt("arbor_studio_species_list")
                .max_height(210.0)
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    for &idx in state.cached_hits.iter().take(MAX_VISIBLE_ROWS) {
                        let Some(view) = table.view(idx) else {
                            continue;
                        };
                        let selected = state.selected_idx == Some(idx);
                        let kind = kind_display_name(view.dna.kind);
                        ui.horizontal(|ui| {
                            draw_swatch(ui, view.dna.leaf_rgb, egui::vec2(12.0, 12.0), "Leaf");
                            let row_label = format!(
                                "{}  —  {}  [{} / {}, {:.2} m]",
                                view.common_name,
                                view.latin_name,
                                view.category.as_str(),
                                kind,
                                view.dna.height_m
                            );
                            if ui.selectable_label(selected, row_label).clicked() {
                                state.selected_idx = Some(idx);
                            }
                        });
                    }
                });
        });
}

fn draw_species_inspector<'a>(
    ui: &mut Ui,
    state: &ArborStudioState,
    table: &'a SpeciesDnaTable<'a>,
) {
    Frame::new()
        .fill(STUDIO_OBSIDIAN_CARD)
        .stroke(Stroke::new(1.0, STUDIO_OBSIDIAN_BORDER))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.label(
                RichText::new("Selected Species Inspector")
                    .strong()
                    .color(CHROMA_CYAN_2D),
            );
            ui.add_space(4.0);

            let Some(idx) = state.selected_idx else {
                ui.colored_label(
                    STUDIO_OBSIDIAN_TEXT_MUTED,
                    "Select a species row above to inspect its DNA and annual phenology.",
                );
                return;
            };
            let Some(view) = table.view(idx) else {
                ui.colored_label(STUDIO_OBSIDIAN_TEXT_MUTED, "Selected index is out of range.");
                return;
            };

            let kind = kind_display_name(view.dna.kind);
            let bark = bark_display_name(view.dna.bark_type);
            let explicit_pheno =
                table.evaluate_phenology(view.dna.id, state.day_of_year, state.brush_seed);
            let has_explicit = explicit_pheno.is_some();
            let pheno = explicit_pheno.unwrap_or_else(|| {
                table.evaluate_phenology_or_default(idx, state.day_of_year, state.brush_seed)
            });

            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(view.common_name)
                        .strong()
                        .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
                );
                ui.colored_label(STUDIO_OBSIDIAN_TEXT_MUTED, view.latin_name);
                ui.separator();
                ui.colored_label(
                    CHROMA_MINT_UI,
                    format!("idx={} | model_id={}", view.index, view.dna.id),
                );
            });

            ui.horizontal_wrapped(|ui| {
                ui.label(format!("Category: {}", view.category.as_str()));
                ui.separator();
                ui.label(format!("Kind: {kind}"));
                ui.separator();
                ui.label(format!("Bark: {bark}"));
                ui.separator();
                ui.label(format!("Tree: {}", view.dna.is_tree()));
                ui.separator();
                ui.label(format!("Card: {}", view.dna.is_card()));
            });

            ui.horizontal_wrapped(|ui| {
                ui.label(format!("Height: {:.2} m", view.dna.height_m));
                ui.separator();
                ui.label(format!("Trunk R: {:.3} m", view.dna.radius_m));
                ui.separator();
                ui.label(format!("Tip R: {:.3} m", view.dna.tip_radius_m));
                ui.separator();
                ui.label(format!("Leaf: {:.3} m", view.dna.leaf_size_m));
                ui.separator();
                ui.label(format!(
                    "Branches: {} | Forks: {}",
                    view.dna.branches, view.dna.forks
                ));
            });

            ui.horizontal_wrapped(|ui| {
                ui.colored_label(
                    STUDIO_OBSIDIAN_TEXT_MUTED,
                    format!(
                        "Morph: start={:.2} spread={:.2} lift={:.2} bend={:.2} twist={:.2} droop={:.2} flare={:.2} density={:.2} ridges={:.2} weather={:.2} lichen={:.2}",
                        view.dna.start,
                        view.dna.spread,
                        view.dna.lift,
                        view.dna.bend,
                        view.dna.twist,
                        view.dna.droop,
                        view.dna.flare,
                        view.dna.density,
                        view.dna.ridges,
                        view.dna.weathering,
                        view.dna.lichen
                    ),
                );
            });

            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                ui.label("Palette:");
                draw_swatch(ui, view.dna.leaf_rgb, egui::vec2(16.0, 14.0), "Base Leaf");
                draw_swatch(ui, view.dna.tips_rgb, egui::vec2(16.0, 14.0), "Tips");
                draw_swatch(ui, view.dna.bark_rgb, egui::vec2(16.0, 14.0), "Bark");
                ui.separator();
                ui.label("Seasonal Tints:");
                draw_swatch(
                    ui,
                    pheno.seasonal_tints.foliage_rgb,
                    egui::vec2(16.0, 14.0),
                    "Foliage (Now)",
                );
                draw_swatch(
                    ui,
                    pheno.seasonal_tints.flower_rgb,
                    egui::vec2(16.0, 14.0),
                    "Flower",
                );
                draw_swatch(
                    ui,
                    pheno.seasonal_tints.fall_rgb,
                    egui::vec2(16.0, 14.0),
                    "Fall",
                );
                draw_swatch(
                    ui,
                    pheno.seasonal_tints.winter_rgb,
                    egui::vec2(16.0, 14.0),
                    "Winter",
                );
            });

            let tags = view.tags();
            if !tags.is_empty() {
                let preview: Vec<&str> = tags.iter().copied().take(16).collect();
                let suffix = if tags.len() > 16 { " ..." } else { "" };
                ui.colored_label(
                    STUDIO_OBSIDIAN_TEXT_MUTED,
                    format!("Tags: {}{suffix}", preview.join(", ")),
                );
            }

            ui.add_space(4.0);
            ui.separator();
            draw_phenology_bars(ui, &pheno, has_explicit);
        });
}

fn draw_phenology_bars(ui: &mut Ui, pheno: &PhenologyEval, has_explicit_calendar: bool) {
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new(format!("Stage: {:?}", pheno.stage))
                .strong()
                .color(stage_color(pheno.stage)),
        );
        ui.separator();
        ui.colored_label(
            STUDIO_OBSIDIAN_TEXT_MUTED,
            if has_explicit_calendar {
                "Explicit 402-species calendar"
            } else {
                "Botanical fallback calendar"
            },
        );
    });

    ui.horizontal_wrapped(|ui| {
        ui.label("Height:");
        ui.add(
            ProgressBar::new(pheno.height_frac.clamp(0.0, 1.0))
                .desired_width(100.0)
                .text(format!("{:.0}%", pheno.height_frac * 100.0)),
        );
        ui.label("Leaf:");
        ui.add(
            ProgressBar::new(pheno.leaf_frac.clamp(0.0, 1.0))
                .desired_width(100.0)
                .text(format!("{:.0}%", pheno.leaf_frac * 100.0)),
        );
        ui.label("Bloom:");
        ui.add(
            ProgressBar::new(pheno.flower_open.clamp(0.0, 1.0))
                .desired_width(100.0)
                .text(format!("{:.0}%", pheno.flower_open * 100.0)),
        );
        ui.label("Seed:");
        ui.add(
            ProgressBar::new(pheno.seed_frac.clamp(0.0, 1.0))
                .desired_width(100.0)
                .text(format!("{:.0}%", pheno.seed_frac * 100.0)),
        );
    });
}

fn draw_environment_controls(ui: &mut Ui, state: &mut ArborStudioState) {
    Frame::new()
        .fill(STUDIO_OBSIDIAN_CARD)
        .stroke(Stroke::new(1.0, STUDIO_OBSIDIAN_BORDER))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("Environment & Causal Controls")
                        .strong()
                        .color(CHROMA_AMBER_AUDIO),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("Autumn").clicked() {
                        state.day_of_year = 265;
                    }
                    if ui.small_button("Summer").clicked() {
                        state.day_of_year = 195;
                    }
                    if ui.small_button("Spring").clicked() {
                        state.day_of_year = 135;
                    }
                    if ui.small_button("Winter").clicked() {
                        state.day_of_year = 20;
                    }
                });
            });

            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label("Day of Year:");
                let date_suffix = format!(" ({})", approx_date_label(state.day_of_year));
                ui.add(Slider::new(&mut state.day_of_year, 1..=365).suffix(date_suffix));
            });

            ui.horizontal_wrapped(|ui| {
                ui.label("Wind:");
                ui.add(Slider::new(&mut state.wind_speed_mps, 0.0..=35.0).suffix(" m/s"));
                ui.label("Gustiness:");
                ui.add(Slider::new(&mut state.gustiness, 0.0..=1.0));
                ui.label("Crown Shyness:");
                ui.add(Slider::new(&mut state.crown_shyness, 0.0..=1.0));
            });

            ui.horizontal_wrapped(|ui| {
                ui.label("Moisture:");
                ui.add(Slider::new(&mut state.moisture, 0.0..=1.0));
                ui.label("Snow Load:");
                ui.add(Slider::new(&mut state.snow_load, 0.0..=1.0));
                ui.label("Burn:");
                ui.add(Slider::new(&mut state.burn_severity, 0.0..=1.0));
                ui.label("Char:");
                ui.add(Slider::new(&mut state.char_severity, 0.0..=1.0));
            });
        });
}

fn draw_scatter_brush_section<'a>(
    ui: &mut Ui,
    app: &mut ForeplayEditorApp,
    state: &mut ArborStudioState,
    table: &'a SpeciesDnaTable<'a>,
) {
    Frame::new()
        .fill(STUDIO_OBSIDIAN_CARD)
        .stroke(Stroke::new(1.0, STUDIO_OBSIDIAN_BORDER))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.label(
                RichText::new("Biome Scatter Brush")
                    .strong()
                    .color(CHROMA_CORAL_3D),
            );
            ui.add_space(4.0);

            ui.horizontal_wrapped(|ui| {
                ui.label("Center (m):");
                ui.add(
                    DragValue::new(&mut state.brush_center[0])
                        .speed(0.5)
                        .prefix("X: "),
                );
                ui.add(
                    DragValue::new(&mut state.brush_center[1])
                        .speed(0.5)
                        .prefix("Y: "),
                );
                ui.add(
                    DragValue::new(&mut state.brush_center[2])
                        .speed(0.5)
                        .prefix("Z: "),
                );
            });

            ui.horizontal_wrapped(|ui| {
                ui.label("Radius:");
                ui.add(Slider::new(&mut state.brush_radius_m, 0.0..=150.0).suffix(" m"));
                ui.label("Count:");
                ui.add(Slider::new(&mut state.brush_count, 1..=256));
                ui.label("Seed:");
                ui.add(DragValue::new(&mut state.brush_seed).speed(1));
                if ui.small_button("Next Seed").clicked() {
                    state.brush_seed = state.brush_seed.wrapping_add(1);
                }
            });

            ui.add_space(4.0);
            let selected_valid = state.selected_idx.and_then(|idx| table.view(idx).map(|v| (idx, v.common_name)));
            ui.horizontal_wrapped(|ui| {
                let button_enabled = selected_valid.is_some() && state.brush_count > 0;
                if ui
                    .add_enabled(button_enabled, egui::Button::new("Scatter via EditorCommand"))
                    .clicked()
                    && let Some((species_id, _)) = selected_valid
                    && let Some(cmd) = build_scatter_batch_command(app, state, species_id)
                {
                    let placed = match &cmd {
                        EditorCommand::Batch { commands, .. } => commands.len().saturating_sub(1),
                        _ => 0,
                    };
                    app.execute_command(cmd);
                    state.last_scatter_count = placed;
                }

                if let Some((_, name)) = selected_valid {
                    ui.colored_label(
                        STUDIO_OBSIDIAN_TEXT_MUTED,
                        format!("Active: {name}"),
                    );
                } else {
                    ui.colored_label(
                        STUDIO_OBSIDIAN_TEXT_MUTED,
                        "Select a species to enable scattering.",
                    );
                }

                if state.last_scatter_count > 0 {
                    ui.separator();
                    ui.colored_label(
                        COLOR_SUCCESS_GREEN,
                        format!("Last scatter: {} instances", state.last_scatter_count),
                    );
                }
            });
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tabs::{EditorTab, EditorTabViewer, build_default_dock_state};

    #[test]
    fn embedded_catalog_search_and_filter_narrowing() {
        let table = SpeciesDnaTable::embedded();
        let mut state = ArborStudioState::default();
        refresh_filter_cache(&mut state, table);
        let all_count = state.cached_hits.len();
        assert_eq!(all_count, table.len());
        assert!(state.selected_idx.is_some());

        state.category = Some(SpeciesCategory::Tree);
        refresh_filter_cache(&mut state, table);
        let tree_count = state.cached_hits.len();
        assert!(tree_count > 0 && tree_count < all_count);

        state.query = "oak".to_string();
        refresh_filter_cache(&mut state, table);
        let oak_count = state.cached_hits.len();
        assert!(oak_count > 0 && oak_count < tree_count);
        for &idx in &state.cached_hits {
            let v = table.view(idx).expect("valid view");
            assert_eq!(v.category, SpeciesCategory::Tree);
            let matched = v.common_name.to_ascii_lowercase().contains("oak")
                || v.latin_name.to_ascii_lowercase().contains("oak");
            assert!(matched, "unexpected non-oak hit: {}", v.common_name);
        }

        state.min_height_m = 20.0;
        state.max_height_m = 60.0;
        refresh_filter_cache(&mut state, table);
        for &idx in &state.cached_hits {
            let v = table.view(idx).expect("valid view");
            assert!(v.dna.height_m >= 20.0 && v.dna.height_m <= 60.0);
        }

        state.evergreen_only = true;
        refresh_filter_cache(&mut state, table);
        for &idx in &state.cached_hits {
            let v = table.view(idx).expect("valid view");
            assert!(is_evergreen_view(&v));
        }
    }

    #[test]
    fn phenology_365_day_curve_is_finite_and_bounded() {
        let table = SpeciesDnaTable::embedded();
        for day in 1..=365u16 {
            let weather = season_weather(day);
            for v in [weather.snow, weather.frost, weather.litter] {
                assert!(v.is_finite() && (0.0..=1.0).contains(&v));
            }
            let ev = table.evaluate_phenology(1455, day, 42).expect("phenology 1455");
            for v in [ev.height_frac, ev.leaf_frac, ev.flower_open, ev.seed_frac] {
                assert!(v.is_finite() && (0.0..=1.0).contains(&v));
            }
        }
    }

    #[test]
    fn scatter_generator_is_deterministic_and_handles_edge_inputs() {
        let mut state = ArborStudioState {
            brush_center: [10.0, 2.5, -4.0],
            brush_radius_m: 15.0,
            brush_count: 32,
            brush_seed: 0xDEAD_BEEF,
            ..Default::default()
        };

        let a = generate_scatter_placements(&state, 7);
        let b = generate_scatter_placements(&state, 7);
        assert_eq!(a.len(), 32);
        assert_eq!(a, b);
        for p in &a {
            let dx = p.position[0] - state.brush_center[0];
            let dz = p.position[2] - state.brush_center[2];
            assert!(dx.is_finite() && dz.is_finite() && p.position[1].is_finite());
            assert!(dx.hypot(dz) <= state.brush_radius_m + 1e-4);
            assert!(p.yaw_rad.is_finite() && (0.0..=std::f32::consts::TAU).contains(&p.yaw_rad));
            assert!(p.scale.is_finite() && p.scale > 0.0);
        }

        // Zero radius collapses cleanly to center with zero NaNs
        state.brush_radius_m = 0.0;
        let zero_r = generate_scatter_placements(&state, 7);
        assert_eq!(zero_r.len(), 32);
        for p in &zero_r {
            assert_eq!(p.position, state.brush_center);
            assert!(p.yaw_rad.is_finite() && p.scale.is_finite());
        }

        // NaN radius and NaN center components sanitize safely
        state.brush_radius_m = f32::NAN;
        state.brush_center = [f32::NAN, f32::INFINITY, 3.0];
        let nan_r = generate_scatter_placements(&state, 7);
        assert_eq!(nan_r.len(), 32);
        for p in &nan_r {
            assert_eq!(p.position, [0.0, 0.0, 3.0]);
        }

        // Zero count returns empty Vec
        state.brush_count = 0;
        assert!(generate_scatter_placements(&state, 7).is_empty());
    }

    #[test]
    fn arbor_studio_tab_renders_headlessly_via_tab_viewer() {
        let mut app = ForeplayEditorApp::new("ArborStudioTabTest");
        let mut tab = EditorTab::ArborStudio;
        assert_eq!(tab.title(), "Arbor Studio (2,237 Species)");
        assert!(build_default_dock_state().find_tab(&tab).is_some());

        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            let mut viewer = EditorTabViewer::new(&mut app);
            egui_dock::TabViewer::ui(&mut viewer, ui, &mut tab);
        });
        assert!(!out.shapes.is_empty());
        assert!(!app.arbor_studio.cache_dirty);
        assert_eq!(
            app.arbor_studio.cached_hits.len(),
            SpeciesDnaTable::embedded().len()
        );
        out.textures_delta.clear();

        let species_id = app.arbor_studio.selected_idx.expect("default selection");
        let cmd = build_scatter_batch_command(&app, &app.arbor_studio, species_id)
            .expect("scatter batch command");
        let expected_nodes = app.arbor_studio.brush_count as usize + 1;
        app.execute_command(cmd);
        assert_eq!(app.session.tree.active_scene.nodes.len(), expected_nodes);
        app.undo();
        assert!(app.session.tree.active_scene.nodes.is_empty());
    }
}
