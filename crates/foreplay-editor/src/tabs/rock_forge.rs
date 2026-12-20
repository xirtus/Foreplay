// SPDX-License-Identifier: GPL-3.0-only
//! Draft RockForge edits and asynchronous viewport cooks.

use bevy_math::{Quat, Vec3};
use egui::{Color32, Pos2, Sense, Ui, Vec2};
use foreplay_ir::rock_finish::{RockFinish, RockMaterialProfile};
use foreplay_ir::rock_recipe::{
    MAX_ROCK_ATTRIBUTE_SPLATS, MAX_ROCK_PASSAGE_WAYPOINTS, MAX_ROCK_PASSAGES,
    MAX_ROCK_WEATHERING_LAYERS, ROCK_RECIPE_CLASS, RockAttributeSplat, RockFormation, RockOutput,
    RockPassageSpec, RockRecipe, RockRecipeBinding, RockSilhouette, RockSplatTarget,
    RockWeathering, RockWeatheringKind,
};
use foreplay_ir::terrain_recipe::TerrainRockCaveBindings;
use foreplay_ir::{EditorCommand, IrNode, NodeId};
use foreplay_polyamour::rock_authoring::{ROCK_MASKS, RockPreviewMesh, assemble_rock_geometry};
use foreplay_render::rays_house::causal_matsynth::rock_material::{
    RockMaterial, RockMaterialMasks, RockSurfaceSample,
};
use std::cell::RefCell;
use std::collections::VecDeque;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, TryRecvError, channel};

use crate::ForeplayEditorApp;

type CookResult = Result<Arc<RockPreviewMesh>, String>;

struct Draft {
    scene: usize,
    source: IrNode,
    recipe: RockRecipe,
    mode: PreviewMode,
    orbit: f32,
    export_path: String,
}

struct CookJob {
    key: RockRecipe,
    receiver: Receiver<CookResult>,
}

enum BakeRequest {
    Glb(PathBuf),
    Reference(f32),
}

enum BakedArtifact {
    Glb(PathBuf),
    Reference(egui::ColorImage),
}

struct BakeJob {
    scene: usize,
    node: NodeId,
    recipe: RockRecipe,
    receiver: Receiver<Result<BakedArtifact, String>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PreviewMode {
    Clay,
    Material,
    Mask(usize),
}

impl PreviewMode {
    fn label(self) -> &'static str {
        match self {
            Self::Clay => "Clay",
            Self::Material => "Material",
            Self::Mask(index) => ROCK_MASKS[index],
        }
    }
}

#[derive(Default)]
pub(crate) struct RockAuthoringState {
    draft: Option<Draft>,
    job: Option<CookJob>,
    cache: RefCell<VecDeque<(RockRecipe, CookResult)>>,
    bake_job: Option<BakeJob>,
    bake_status: Option<String>,
    reference_image: Option<(usize, NodeId, RockRecipe, egui::TextureHandle)>,
}

impl RockAuthoringState {
    fn remember(&self, key: RockRecipe, result: CookResult) -> CookResult {
        let mut cache = self.cache.borrow_mut();
        if cache.len() >= 8 {
            cache.pop_front();
        }
        cache.push_back((key, result.clone()));
        result
    }

    fn cached(&self, key: &RockRecipe) -> Option<CookResult> {
        self.cache
            .borrow()
            .iter()
            .rev()
            .find_map(|(recipe, result)| (recipe == key).then(|| result.clone()))
    }

    pub fn committed_mesh(&self, recipe: &RockRecipe) -> CookResult {
        let key = geometry_key(recipe);
        self.cached(&key)
            .unwrap_or_else(|| self.remember(key.clone(), cook_preview(&key)))
    }

    fn preview(&mut self, ui: &Ui, recipe: &RockRecipe, coarse: bool) -> Option<CookResult> {
        let mut key = geometry_key(recipe);
        if coarse {
            key.subdivisions = key.subdivisions.min(8);
        }
        if let Some(job) = &self.job {
            let completed = match job.receiver.try_recv() {
                Ok(result) => Some(result),
                Err(TryRecvError::Disconnected) => {
                    Some(Err("RockForge preview worker ended".into()))
                }
                Err(TryRecvError::Empty) => None,
            };
            if let Some(result) = completed {
                let job = self.job.take().expect("completed preview job");
                let _ = self.remember(job.key, result);
            }
        }
        if let Some(result) = self.cached(&key) {
            return Some(result);
        }
        if self.job.is_none() {
            let (sender, receiver) = channel();
            let repaint = ui.ctx().clone();
            let draft = key.clone();
            let worker = std::thread::Builder::new()
                .name("rockforge-preview".into())
                .spawn(move || {
                    let _ = sender.send(cook_preview(&draft));
                    repaint.request_repaint();
                });
            if let Err(error) = worker {
                return Some(Err(error.to_string()));
            }
            self.job = Some(CookJob { key, receiver });
        }
        None
    }

    fn start_bake(&mut self, ui: &Ui, draft: &Draft, request: BakeRequest) {
        let recipe = draft.recipe.clone();
        let worker_recipe = recipe.clone();
        let (sender, receiver) = channel();
        let context = ui.ctx().clone();
        let result = std::thread::Builder::new()
            .name("rockforge-bake".into())
            .spawn(move || {
                let _ = sender.send(bake_artifact(&worker_recipe, request));
                context.request_repaint();
            });
        match result {
            Ok(_) => {
                self.bake_status = Some("Baking…".into());
                self.bake_job = Some(BakeJob {
                    scene: draft.scene,
                    node: draft.source.id,
                    recipe,
                    receiver,
                });
            }
            Err(error) => self.bake_status = Some(error.to_string()),
        }
    }

    fn show_bake(&mut self, ui: &mut Ui, draft: &mut Draft, enabled: bool) {
        if let Some(job) = &self.bake_job {
            let completed = match job.receiver.try_recv() {
                Ok(result) => Some(result),
                Err(TryRecvError::Disconnected) => Some(Err("RockForge bake worker ended".into())),
                Err(TryRecvError::Empty) => None,
            };
            if let Some(result) = completed {
                let job = self.bake_job.take().expect("completed bake job");
                self.bake_status = Some(match result {
                    Ok(BakedArtifact::Glb(path)) => format!("Saved {}", path.display()),
                    Ok(BakedArtifact::Reference(image)) => {
                        let texture = ui.ctx().load_texture(
                            "rockforge_reference",
                            image,
                            egui::TextureOptions::LINEAR,
                        );
                        self.reference_image = Some((job.scene, job.node, job.recipe, texture));
                        "Optics reference rendered".into()
                    }
                    Err(error) => error,
                });
            }
        }
        let ready = enabled && self.bake_job.is_none();
        ui.horizontal(|ui| {
            if ui
                .add_enabled(ready, egui::Button::new("Render optics reference"))
                .clicked()
            {
                self.start_bake(ui, draft, BakeRequest::Reference(draft.orbit.to_degrees()));
            }
        });
        ui.horizontal(|ui| {
            ui.text_edit_singleline(&mut draft.export_path)
                .on_hover_text("New .glb file path");
            if ui
                .add_enabled(
                    ready && !draft.export_path.trim().is_empty(),
                    egui::Button::new("Bake GLB"),
                )
                .clicked()
            {
                self.start_bake(
                    ui,
                    draft,
                    BakeRequest::Glb(PathBuf::from(draft.export_path.trim())),
                );
            }
        });
        if let Some(status) = &self.bake_status {
            ui.small(status);
        }
        if let Some((scene, node, recipe, texture)) = &self.reference_image
            && *scene == draft.scene
            && *node == draft.source.id
            && *recipe == draft.recipe
        {
            let size = ui.available_width().min(240.0);
            ui.add(egui::Image::new(texture).fit_to_exact_size(Vec2::splat(size)));
        }
    }
}

fn bake_artifact(recipe: &RockRecipe, request: BakeRequest) -> Result<BakedArtifact, String> {
    match request {
        BakeRequest::Glb(path) => {
            if path.extension().and_then(std::ffi::OsStr::to_str) != Some("glb") {
                return Err("Choose a path with the .glb extension".into());
            }
            let data = foreplay_export::rockforge::export_rock_glb(recipe)
                .map_err(|error| error.to_string())?;
            let file = std::fs::OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(&path);
            let mut file = file.map_err(|error| format!("{}: {error}", path.display()))?;
            if let Err(error) = file.write_all(&data).and_then(|()| file.sync_all()) {
                drop(file);
                let _ = std::fs::remove_file(&path);
                return Err(error.to_string());
            }
            Ok(BakedArtifact::Glb(path))
        }
        BakeRequest::Reference(turn) => {
            let png = foreplay_export::rockforge::render_rock_reference(recipe, 240, 12, turn)
                .map_err(|error| error.to_string())?;
            let rgba = image::load_from_memory(&png)
                .map_err(|error| error.to_string())?
                .into_rgba8();
            Ok(BakedArtifact::Reference(
                egui::ColorImage::from_rgba_unmultiplied(
                    [rgba.width() as usize, rgba.height() as usize],
                    rgba.as_raw(),
                ),
            ))
        }
    }
}

fn geometry_key(recipe: &RockRecipe) -> RockRecipe {
    RockRecipe {
        finish: RockFinish::default(),
        material_id: "rockforge/auto".into(),
        ..recipe.clone()
    }
}

fn cook_preview(recipe: &RockRecipe) -> CookResult {
    let pieces = foreplay_terrain::rockforge::cook_rock_asset_preview(recipe)?;
    let preview = RockPreviewMesh::from_cooked_geometry(&assemble_rock_geometry(&pieces));
    if preview.triangles.indices.is_empty() {
        return Err("This RockForge recipe produced no triangles".into());
    }
    Ok(Arc::new(preview))
}

pub(crate) fn sample_material(
    material: &RockMaterial,
    position: Vec3,
    masks: [f32; ROCK_MASKS.len()],
) -> RockSurfaceSample {
    let [
        mineral,
        deposition,
        crevice_ao,
        fracture_age,
        moisture,
        strata,
        erosion,
    ] = masks;
    material.sample(
        position,
        RockMaterialMasks {
            mineral,
            deposition,
            crevice_ao,
            fracture_age,
            moisture,
            strata,
            erosion,
            coatings: [0.0; 3],
        },
    )
}

pub(crate) fn is_rock(node: &IrNode) -> bool {
    node.class_name == ROCK_RECIPE_CLASS || node.properties.contains_key("rock_archetype")
}

pub(crate) fn is_terrain_source(app: &ForeplayEditorApp, node: &IrNode) -> bool {
    if !is_rock(node) {
        return false;
    }
    let Ok(binding) = RockRecipeBinding::from_node(node) else {
        return false;
    };
    match binding.recipe.output {
        RockOutput::Cliff | RockOutput::Mountain => matches!(
            node.properties.get("rock_world_source_only"),
            Some(foreplay_ir::IrValue::Bool(true))
        ),
        RockOutput::Cave | RockOutput::Tunnel => {
            app.rock_cave.previews_source(app, node.id)
                || app
                    .session
                    .tree
                    .active_scene
                    .nodes
                    .values()
                    .any(|terrain| TerrainRockCaveBindings::contains_source(terrain, node.id))
        }
        _ => false,
    }
}

pub(crate) fn insert_rock(app: &mut ForeplayEditorApp) {
    let last_index = app
        .session
        .tree
        .active_scene
        .nodes
        .keys()
        .map(|id| id.index)
        .max()
        .unwrap_or_default();
    let Some(node_id) = last_index
        .checked_add(1)
        .and_then(|index| NodeId::new(index, 1))
    else {
        app.log(
            crate::LogLevel::Warn,
            "No scene node ID is available for RockForge",
        );
        return;
    };
    let binding = RockRecipeBinding {
        recipe: RockRecipe {
            seed: u64::from(node_id.index),
            ..RockRecipe::default()
        },
    };
    match binding.insert_command(node_id, format!("Rock {}", node_id.index)) {
        Ok(EditorCommand::InsertNode { mut node }) => {
            node.properties.insert(
                "position".into(),
                foreplay_ir::IrValue::Vec3([0.0, binding.recipe.height_m * 0.4, 0.0]),
            );
            app.execute_command(EditorCommand::InsertNode { node });
            app.selected_node = Some(node_id);
            app.view_mode_3d = super::viewport_3d::ViewMode3D::LitPbrAgx;
            app.worldcraft.inspector_depth = crate::worldcraft::InspectorDepth::Quick;
        }
        Ok(_) => unreachable!("RockForge insertion produces an insert command"),
        Err(error) => app.log(crate::LogLevel::Warn, error),
    }
}

pub(crate) fn show_inspector(app: &mut ForeplayEditorApp, ui: &mut Ui, node: &IrNode) {
    let binding = match RockRecipeBinding::from_node(node) {
        Ok(binding) => binding,
        Err(error) => {
            ui.colored_label(crate::theme::COLOR_ERROR_RED, error);
            return;
        }
    };
    ui.separator();
    ui.heading("RockForge");
    let scene = app.open_scenes[app.active_scene_index].id;
    let state = &mut app.rock_authoring;
    let mut draft = state
        .draft
        .take()
        .filter(|draft| draft.scene == scene && draft.source == *node)
        .unwrap_or_else(|| Draft {
            scene,
            source: node.clone(),
            recipe: binding.recipe.clone(),
            mode: PreviewMode::Clay,
            orbit: 0.65,
            export_path: format!("rockforge-{}.glb", node.id.index),
        });
    recipe_controls(ui, &mut draft.recipe, true);
    ui.horizontal(|ui| {
        egui::ComboBox::from_id_salt("rock_preview_mode")
            .selected_text(draft.mode.label())
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut draft.mode, PreviewMode::Clay, "Clay");
                ui.selectable_value(&mut draft.mode, PreviewMode::Material, "Material");
                for (index, label) in ROCK_MASKS.iter().enumerate() {
                    ui.selectable_value(
                        &mut draft.mode,
                        PreviewMode::Mask(index),
                        label.replace('_', " "),
                    );
                }
            });
        ui.add(
            egui::Slider::new(
                &mut draft.orbit,
                -std::f32::consts::PI..=std::f32::consts::PI,
            )
            .text("Orbit"),
        );
    });
    let result = draft.recipe.validate();
    let coarse = ui.input(|input| input.pointer.any_down());
    let preview = match result {
        Ok(()) => state.preview(ui, &draft.recipe, coarse),
        Err(error) => Some(Err(error)),
    };
    if let Some(Ok(mesh)) = &preview {
        let rect = ui
            .allocate_exact_size(Vec2::new(ui.available_width(), 138.0), Sense::hover())
            .0;
        paint_preview(ui, rect, mesh, &draft.recipe, draft.mode, draft.orbit);
        ui.small(format!("{} triangles", mesh.triangles.indices.len() / 3));
    } else if let Some(Err(error)) = &preview {
        ui.colored_label(crate::theme::COLOR_ERROR_RED, error);
    } else {
        ui.label("Cooking preview…");
    }
    ui.collapsing("Seed variants", |ui| {
        let mut selected = None;
        ui.horizontal(|ui| {
            for offset in 1..=3 {
                let mut recipe = draft.recipe.clone();
                recipe.seed = recipe.seed.wrapping_add(offset);
                recipe.subdivisions = recipe.subdivisions.min(4);
                let (rect, response) = ui.allocate_exact_size(
                    Vec2::new((ui.available_width() / (4 - offset) as f32).max(8.0), 64.0),
                    Sense::click(),
                );
                if let Some(Ok(mesh)) = state.preview(ui, &recipe, true) {
                    paint_preview(ui, rect, &mesh, &recipe, PreviewMode::Clay, draft.orbit);
                } else {
                    ui.painter()
                        .rect_filled(rect, 4.0, Color32::from_rgb(23, 26, 30));
                }
                if response
                    .on_hover_text(format!("Use seed {}", recipe.seed))
                    .clicked()
                {
                    selected = Some(recipe.seed);
                }
            }
        });
        if let Some(seed) = selected {
            draft.recipe.seed = seed;
        }
    });
    let dirty = draft.recipe != binding.recipe;
    let preview_ready = draft.recipe.validate().is_ok()
        && state
            .cached(&geometry_key(&draft.recipe))
            .is_some_and(|result| result.is_ok());
    ui.collapsing("Bake", |ui| {
        state.show_bake(ui, &mut draft, preview_ready);
    });
    let (apply, reset) = ui
        .horizontal(|ui| {
            let apply = ui
                .add_enabled(dirty && preview_ready, egui::Button::new("Apply"))
                .clicked();
            let reset = ui
                .add_enabled(dirty, egui::Button::new("Reset draft"))
                .clicked();
            (apply, reset)
        })
        .inner;
    if apply {
        let draft_binding = RockRecipeBinding {
            recipe: draft.recipe.clone(),
        };
        if let Some(live) = app.session.tree.active_scene.nodes.get(&node.id)
            && live == node
        {
            match draft_binding.update_command(live) {
                Ok(command) => app.execute_command(command),
                Err(error) => app.log(crate::LogLevel::Warn, error),
            }
        }
    } else if !reset {
        app.rock_authoring.draft = Some(draft);
    }
    if matches!(
        binding.recipe.output,
        RockOutput::Cliff | RockOutput::Mountain
    ) {
        super::rock_terrain::show(app, ui, node, &binding.recipe);
    } else if matches!(binding.recipe.output, RockOutput::Cave | RockOutput::Tunnel) {
        super::rock_cave::show(app, ui, node, &binding.recipe);
    } else if matches!(
        binding.recipe.output,
        RockOutput::SingleStone | RockOutput::GravelPatch
    ) {
        super::rock_terrain::show_cluster(app, ui, node, &binding.recipe);
    }
}

pub(crate) fn recipe_controls(ui: &mut Ui, recipe: &mut RockRecipe, volume_outputs: bool) {
    let local_outputs = [
        RockOutput::SingleStone,
        RockOutput::FractureKit,
        RockOutput::GravelPatch,
        RockOutput::Cliff,
        RockOutput::Mountain,
        RockOutput::RawCrystal,
        RockOutput::CutGem,
    ];
    egui::Grid::new("rock_formation_controls")
        .num_columns(2)
        .show(ui, |ui| {
            ui.label("Formation");
            choice(
                ui,
                "formation",
                &mut recipe.formation,
                RockFormation::ALL,
                RockFormation::key,
            );
            ui.end_row();
            ui.label("Output");
            let outputs = if volume_outputs {
                RockOutput::ALL
            } else {
                &local_outputs
            };
            choice(ui, "output", &mut recipe.output, outputs, RockOutput::key);
            ui.end_row();
            if !matches!(recipe.output, RockOutput::Cave | RockOutput::Tunnel) {
                ui.label("Silhouette");
                choice(
                    ui,
                    "silhouette",
                    &mut recipe.silhouette,
                    RockSilhouette::ALL,
                    RockSilhouette::key,
                );
                ui.end_row();
            }
            ui.label("Diameter");
            ui.add(
                egui::DragValue::new(&mut recipe.diameter_m)
                    .range(0.02..=1000.0)
                    .speed(0.02)
                    .suffix(" m"),
            );
            ui.end_row();
            ui.label("Height");
            ui.add(
                egui::DragValue::new(&mut recipe.height_m)
                    .range(0.01..=500.0)
                    .speed(0.02)
                    .suffix(" m"),
            );
            ui.end_row();
            ui.label("Bedding strike / dip");
            ui.horizontal(|ui| {
                ui.add(
                    egui::DragValue::new(&mut recipe.bedding_strike_deg)
                        .range(-360.0..=360.0)
                        .suffix("°"),
                );
                ui.add(
                    egui::DragValue::new(&mut recipe.bedding_dip_deg)
                        .range(-90.0..=90.0)
                        .suffix("°"),
                );
            });
            ui.end_row();
            ui.label("Subdivisions");
            let mut half = recipe.subdivisions / 2;
            ui.add(
                egui::DragValue::new(&mut half)
                    .range(1..=24)
                    .custom_formatter(|value, _| format!("{}", value as u8 * 2))
                    .custom_parser(|input| input.parse::<f64>().ok().map(|value| value / 2.0)),
            );
            recipe.subdivisions = half * 2;
            ui.end_row();
            ui.label("Seed");
            ui.horizontal(|ui| {
                ui.add(egui::DragValue::new(&mut recipe.seed));
                if ui.small_button("Next seed").clicked() {
                    recipe.seed = recipe.seed.wrapping_add(1);
                }
            });
            ui.end_row();
        });
    ui.horizontal_wrapped(|ui| {
        seed_lock(
            ui,
            "Lock silhouette seed",
            recipe.seed,
            &mut recipe.shape_seed,
        );
        seed_lock(
            ui,
            "Lock weathering seed",
            recipe.seed,
            &mut recipe.weathering_seed,
        );
    });
    ui.collapsing("Structure", |ui| {
        optional_scalar(
            ui,
            "Layer spacing",
            &mut recipe.strata_spacing_m,
            0.35,
            0.001..=1000.0,
            " m",
        );
        optional_scalar(ui, "Roundness", &mut recipe.roundness, 0.25, 0.0..=1.0, "");
        if recipe.output == RockOutput::FractureKit {
            let mut count = recipe.fracture_count.map(f32::from);
            optional_scalar(ui, "Fracture count", &mut count, 8.0, 2.0..=64.0, "");
            recipe.fracture_count = count.map(|value| value.round() as u8);
        }
        ui.horizontal(|ui| {
            ui.label("Geology origin");
            for coordinate in &mut recipe.geology_origin_m {
                ui.add(
                    egui::DragValue::new(coordinate)
                        .range(-1_000_000.0..=1_000_000.0)
                        .suffix(" m"),
                );
            }
        });
        let structure = &mut recipe.structure;
        ui.horizontal(|ui| {
            ui.label("Joint azimuth / dip");
            ui.add(
                egui::DragValue::new(&mut structure.joint_azimuth_deg)
                    .range(-360.0..=360.0)
                    .suffix("°"),
            );
            ui.add(
                egui::DragValue::new(&mut structure.joint_dip_deg)
                    .range(-90.0..=90.0)
                    .suffix("°"),
            );
        });
        if recipe.formation == RockFormation::ColumnarBasalt {
            ui.add(
                egui::Slider::new(&mut structure.column_tilt_deg, -85.0..=85.0)
                    .text("Column tilt")
                    .suffix("°"),
            );
            optional_scalar(
                ui,
                "Column width",
                &mut structure.column_width_m,
                0.35,
                0.005..=500.0,
                " m",
            );
        }
        if matches!(
            recipe.formation,
            RockFormation::LayeredSandstone
                | RockFormation::Gneiss
                | RockFormation::Shale
                | RockFormation::SlateSlabs
                | RockFormation::Limestone
        ) {
            optional_scalar(
                ui,
                "Fold amplitude",
                &mut structure.fold_amplitude_m,
                0.12,
                0.0..=100.0,
                " m",
            );
            ui.horizontal(|ui| {
                ui.label("Fault throw");
                ui.add(
                    egui::DragValue::new(&mut structure.fault_throw_m)
                        .range(-500.0..=500.0)
                        .speed(0.01)
                        .suffix(" m"),
                );
            });
        }
        if matches!(recipe.output, RockOutput::Cave | RockOutput::Tunnel | RockOutput::Cliff | RockOutput::Mountain) {
            optional_scalar(ui, "Surface relief", &mut structure.surface_relief_m, 0.26, 0.0..=0.60, " m");
        }
        if matches!(recipe.output, RockOutput::Cave | RockOutput::Tunnel) {
            ui.checkbox(&mut structure.natural_passage, "Natural passage profile");
            optional_scalar(ui, "Beds and joint depth", &mut structure.face_detail_m, 0.12, 0.0..=0.32, " m");
            optional_scalar(ui, "Embedded rock density", &mut structure.embedded_dressing, 0.65, 0.0..=1.0, "");
            optional_scalar(ui, "Entrance ledge scale", &mut structure.portal_ledge_m, 0.42, 0.0..=0.65, " m");
            if structure.fold_amplitude_m.is_some_and(|amplitude| amplitude > 0.0) {
                optional_scalar(ui, "Bedding rib definition", &mut structure.rib_definition, 0.85, 0.0..=1.0, "");
            }
        }
        if matches!(recipe.output, RockOutput::CutGem | RockOutput::RawCrystal) {
            let mut count = structure.facet_count.map(f32::from);
            optional_scalar(ui, "Facet count", &mut count, 8.0, 3.0..=64.0, "");
            structure.facet_count = count.map(|value| value.round() as u8);
            if recipe.output == RockOutput::CutGem {
                ui.add(
                    egui::Slider::new(&mut structure.crown_fraction, 0.18..=0.86)
                        .text("Crown fraction"),
                );
            }
        }
    });
    weathering_controls(ui, &mut recipe.weathering);
    if matches!(recipe.output, RockOutput::Cave | RockOutput::Tunnel) {
        passage_controls(ui, recipe, [0.0; 3]);
    }
    material_controls(ui, recipe);
}

pub(crate) fn passage_controls(ui: &mut Ui, recipe: &mut RockRecipe, origin: [f32; 3]) {
    ui.collapsing("Passages and portals", |ui| {
        let count = recipe.passages.len();
        let mut remove_passage = None;
        for (index, passage) in recipe.passages.iter_mut().enumerate() {
            ui.push_id(("passage", index), |ui| {
                ui.horizontal(|ui| {
                    ui.label(format!("Passage {}", index + 1));
                    if ui.small_button("Remove passage").clicked() {
                        remove_passage = Some(index);
                    }
                });
                for (label, field, range) in [
                    ("Half width", &mut passage.half_width_m, 0.10..=100.0),
                    ("Headroom", &mut passage.headroom_m, 0.10..=100.0),
                    ("Vault rise", &mut passage.vault_rise_m, 0.0..=50.0),
                    (
                        "Floor allowance",
                        &mut passage.flat_floor_allowance_m,
                        0.0..=2.0,
                    ),
                ] {
                    ui.horizontal(|ui| {
                        ui.label(label);
                        ui.add(
                            egui::DragValue::new(field)
                                .range(range)
                                .speed(0.02)
                                .suffix(" m"),
                        );
                    });
                }
                edit_path(ui, &mut passage.waypoints_m);
                ui.separator();
            });
        }
        if let Some(index) = remove_passage {
            recipe.passages.remove(index);
        }
        if ui
            .add_enabled(count < MAX_ROCK_PASSAGES, egui::Button::new("Add passage"))
            .clicked()
        {
            let extent = recipe.diameter_m;
            let [x, y, z] = origin;
            let floor = y - recipe.height_m * 0.32;
            let offset = x + (recipe.passages.len() % 3) as f32 * extent * 0.10;
            recipe.passages.push(RockPassageSpec {
                waypoints_m: vec![[offset, floor, z - extent], [offset, floor, z + extent]],
                half_width_m: (extent * 0.21).clamp(0.10, 100.0),
                headroom_m: (recipe.height_m * 0.54).clamp(0.10, 100.0),
                vault_rise_m: (recipe.height_m * 0.13).clamp(0.0, 50.0),
                flat_floor_allowance_m: 0.03,
            });
        }
    });
}

pub(crate) fn edit_path(ui: &mut Ui, points: &mut Vec<[f32; 3]>) {
    let count = points.len();
    let mut remove_point = None;
    for (index, point) in points.iter_mut().enumerate() {
        ui.push_id(index, |ui| {
            ui.horizontal(|ui| {
                ui.small(format!("Point {}", index + 1));
                for (axis, coordinate) in ["X ", "Y ", "Z "].into_iter().zip(point) {
                    ui.add(
                        egui::DragValue::new(coordinate)
                            .range(-1_000_000.0..=1_000_000.0)
                            .speed(0.06)
                            .prefix(axis)
                            .suffix(" m"),
                    );
                }
                if ui
                    .add_enabled(count > 2, egui::Button::new("Remove"))
                    .clicked()
                {
                    remove_point = Some(index);
                }
            });
        });
    }
    if let Some(index) = remove_point {
        points.remove(index);
    }
    if ui
        .add_enabled(
            count < MAX_ROCK_PASSAGE_WAYPOINTS,
            egui::Button::new("Add point"),
        )
        .clicked()
    {
        let [x, y, z] = points.last().copied().unwrap_or_default();
        let increment = if z < 999_999.0 { 1.0 } else { -1.0 };
        points.push([x, y, z + increment]);
    }
}

fn seed_lock(ui: &mut Ui, label: &str, seed: u64, locked_seed: &mut Option<u64>) {
    let mut locked = locked_seed.is_some();
    if ui.checkbox(&mut locked, label).changed() {
        *locked_seed = locked.then_some(seed);
    }
}

fn choice<T: Copy + PartialEq>(
    ui: &mut Ui,
    id: &str,
    selected: &mut T,
    choices: &[T],
    key: impl Fn(T) -> &'static str,
) {
    egui::ComboBox::from_id_salt(id)
        .selected_text(key(*selected).replace('_', " "))
        .show_ui(ui, |ui| {
            for &item in choices {
                ui.selectable_value(selected, item, key(item).replace('_', " "));
            }
        });
}

fn optional_scalar(
    ui: &mut Ui,
    label: &str,
    value: &mut Option<f32>,
    initial: f32,
    range: std::ops::RangeInclusive<f32>,
    suffix: &str,
) {
    ui.horizontal(|ui| {
        let mut overridden = value.is_some();
        if ui.checkbox(&mut overridden, label).changed() {
            *value = overridden.then_some(initial);
        }
        if let Some(value) = value {
            ui.add(
                egui::DragValue::new(value)
                    .speed(0.01)
                    .range(range)
                    .suffix(suffix),
            );
        }
    });
}

fn weathering_controls(ui: &mut Ui, layers: &mut Vec<RockWeathering>) {
    ui.collapsing("Weathering", |ui| {
        let mut move_layer = None;
        let mut remove = None;
        let count = layers.len();
        for (index, layer) in layers.iter_mut().enumerate() {
            ui.push_id(index, |ui| {
                ui.horizontal_wrapped(|ui| {
                    choice(
                        ui,
                        "weathering",
                        &mut layer.kind,
                        RockWeatheringKind::ALL,
                        RockWeatheringKind::key,
                    );
                    if ui.add_enabled(index > 0, egui::Button::new("↑")).clicked() {
                        move_layer = Some((index, index - 1));
                    }
                    if ui
                        .add_enabled(index + 1 < count, egui::Button::new("↓"))
                        .clicked()
                    {
                        move_layer = Some((index, index + 1));
                    }
                    if ui.small_button("Remove").clicked() {
                        remove = Some(index);
                    }
                });
                ui.add(egui::Slider::new(&mut layer.intensity, 0.0..=1.0).text("Intensity"));
                ui.horizontal(|ui| {
                    ui.label("Feature size");
                    ui.add(
                        egui::DragValue::new(&mut layer.feature_scale_m)
                            .range(0.001..=1000.0)
                            .speed(0.01)
                            .suffix(" m"),
                    );
                });
                ui.horizontal(|ui| {
                    ui.label("Azimuth / elevation");
                    ui.add(
                        egui::DragValue::new(&mut layer.azimuth_deg)
                            .range(-360.0..=360.0)
                            .suffix("°"),
                    );
                    ui.add(
                        egui::DragValue::new(&mut layer.elevation_deg)
                            .range(-90.0..=90.0)
                            .suffix("°"),
                    );
                });
                ui.horizontal(|ui| {
                    let mut height_limit = layer.height_range_m.is_some();
                    if ui.checkbox(&mut height_limit, "Limit by height").changed() {
                        layer.height_range_m = height_limit.then_some([-0.5, 0.5]);
                    }
                    if let Some([lower, upper]) = &mut layer.height_range_m {
                        ui.add(
                            egui::DragValue::new(lower)
                                .range(-500.0..=*upper)
                                .speed(0.01)
                                .suffix(" m"),
                        );
                        ui.add(
                            egui::DragValue::new(upper)
                                .range(*lower..=500.0)
                                .speed(0.01)
                                .suffix(" m"),
                        );
                    }
                });
                ui.separator();
            });
        }
        if let Some(index) = remove {
            layers.remove(index);
        } else if let Some((from, to)) = move_layer {
            layers.swap(from, to);
        }
        if ui
            .add_enabled(
                layers.len() < MAX_ROCK_WEATHERING_LAYERS,
                egui::Button::new("Add weathering"),
            )
            .clicked()
        {
            layers.push(RockWeathering::default());
        }
    });
}

fn material_controls(ui: &mut Ui, recipe: &mut RockRecipe) {
    ui.collapsing("MatSynth attribute splats", |ui| {
        let mut remove = None;
        for (index, splat) in recipe.attribute_splats.iter_mut().enumerate() {
            ui.push_id(index, |ui| {
                ui.horizontal(|ui| {
                    choice(
                        ui,
                        "attribute",
                        &mut splat.target,
                        RockSplatTarget::ALL,
                        RockSplatTarget::key,
                    );
                    if ui.small_button("Remove").clicked() {
                        remove = Some(index);
                    }
                });
                ui.add(egui::Slider::new(&mut splat.strength, 0.0..=1.0).text("Strength"));
                for (label, axes, range) in [
                    (
                        "Local centre X / Y / Z",
                        &mut splat.center_m,
                        -1000.0..=1000.0,
                    ),
                    ("Spread X / Y / Z", &mut splat.sigma_m, 0.001..=1000.0),
                ] {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(label);
                        for axis in axes {
                            ui.add(
                                egui::DragValue::new(axis)
                                    .range(range.clone())
                                    .speed(0.01)
                                    .suffix(" m"),
                            );
                        }
                    });
                }
                ui.separator();
            });
        }
        if let Some(index) = remove {
            recipe.attribute_splats.remove(index);
        }
        if ui
            .add_enabled(
                recipe.attribute_splats.len() < MAX_ROCK_ATTRIBUTE_SPLATS,
                egui::Button::new("Add attribute splat"),
            )
            .clicked()
        {
            recipe.attribute_splats.push(RockAttributeSplat {
                target: RockSplatTarget::Moisture,
                center_m: [0.0, 0.0, recipe.diameter_m * 0.30],
                sigma_m: [
                    recipe.diameter_m * 0.18,
                    (recipe.height_m * 0.18).max(0.001),
                    recipe.diameter_m * 0.18,
                ],
                strength: 0.85,
            });
        }
    });
    ui.collapsing("MatSynth finish", |ui| {
        egui::ComboBox::from_id_salt("rock_material")
            .selected_text(&recipe.material_id)
            .show_ui(ui, |ui| {
                for &material in RockMaterialProfile::PRESET_IDS {
                    ui.selectable_value(&mut recipe.material_id, material.to_owned(), material);
                }
            });
        ui.text_edit_singleline(&mut recipe.material_id)
            .on_hover_text("MatSynth material ID");
        let profile = RockMaterialProfile::from_recipe(recipe);
        let finish = &mut recipe.finish;
        ui.add(egui::Slider::new(&mut finish.polish, 0.0..=1.0).text("Polish"));
        optional_scalar(
            ui,
            "Roughness",
            &mut finish.roughness,
            profile.roughness,
            0.0..=1.0,
            "",
        );
        optional_scalar(ui, "IOR", &mut finish.ior, profile.ior, 1.0..=4.0, "");
        optional_scalar(
            ui,
            "Transmission",
            &mut finish.transmission,
            profile.transmission,
            0.0..=1.0,
            "",
        );
        optional_scalar(
            ui,
            "Thickness",
            &mut finish.thickness_m,
            profile.thickness_m,
            0.000_001..=1000.0,
            " m",
        );
        optional_scalar(
            ui,
            "Absorption distance",
            &mut finish.attenuation_distance_m,
            profile.attenuation_distance_m,
            0.000_001..=1000.0,
            " m",
        );
        optional_scalar(
            ui,
            "Dispersion",
            &mut finish.dispersion,
            profile.dispersion,
            0.0..=1.0,
            "",
        );
        optional_scalar(
            ui,
            "Scattering",
            &mut finish.scattering,
            profile.scattering,
            0.0..=1.0,
            "",
        );
        ui.horizontal(|ui| {
            let mut color_override = finish.attenuation_color.is_some();
            if ui
                .checkbox(&mut color_override, "Absorption color")
                .changed()
            {
                finish.attenuation_color = color_override.then_some(profile.attenuation_color);
            }
            if let Some(color) = &mut finish.attenuation_color {
                ui.color_edit_button_rgb(color);
            }
        });
    });
}

fn paint_preview(
    ui: &Ui,
    rect: egui::Rect,
    mesh: &RockPreviewMesh,
    recipe: &RockRecipe,
    mode: PreviewMode,
    orbit: f32,
) {
    let painter = ui.painter().with_clip_rect(rect);
    painter.rect_filled(rect, 4.0, Color32::from_rgb(23, 26, 30));
    let positions = &mesh.triangles.positions;
    let rotation = Quat::from_rotation_x(0.38) * Quat::from_rotation_y(orbit);
    let radius = positions
        .iter()
        .map(|p| p.length())
        .fold(0.01_f32, f32::max);
    let zoom = rect.size().min_elem() * 0.44 / radius;
    let mut triangles = mesh
        .triangles
        .indices
        .chunks_exact(3)
        .filter_map(|indices| {
            let [a, b, c] = [
                indices[0] as usize,
                indices[1] as usize,
                indices[2] as usize,
            ];
            let points = [a, b, c].map(|index| rotation * positions[index]);
            let normal = (points[1] - points[0])
                .cross(points[2] - points[0])
                .normalize_or_zero();
            (normal.z > 0.0).then_some((points, normal, [a, b, c]))
        })
        .collect::<Vec<_>>();
    triangles.sort_by(|(a, _, _), (b, _, _)| {
        (a[0].z + a[1].z + a[2].z).total_cmp(&(b[0].z + b[1].z + b[2].z))
    });
    let material = (mode == PreviewMode::Material).then(|| RockMaterial::from_recipe(recipe));
    let light = Vec3::new(-0.38, 0.72, 0.58).normalize();
    let mut batch = egui::Mesh::default();
    for (points, normal, indices) in triangles {
        let intensity = 0.22 + normal.dot(light).max(0.0) * 0.78;
        let to_screen =
            |point: Vec3| -> Pos2 { rect.center() + Vec2::new(point.x * zoom, -point.y * zoom) };
        let first = batch.vertices.len() as u32;
        for (point, index) in points.into_iter().zip(indices) {
            let color = match mode {
                PreviewMode::Mask(mask) => {
                    let value = mesh.masks[index][mask].clamp(0.0, 1.0);
                    [value, value, value]
                }
                PreviewMode::Material => sample_material(
                    material.as_ref().expect("material mode has a material"),
                    positions[index],
                    mesh.masks[index],
                )
                .albedo
                .map(|color| color * intensity),
                PreviewMode::Clay => [0.48, 0.49, 0.50].map(|color| color * intensity),
            };
            let [r, g, b] = color.map(|value| (value * 255.0) as u8);
            batch.colored_vertex(to_screen(point), Color32::from_rgb(r, g, b));
        }
        batch.add_triangle(first, first + 1, first + 2);
    }
    painter.add(egui::Shape::mesh(batch));
}
