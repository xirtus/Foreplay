// SPDX-License-Identifier: GPL-3.0-only
//! Polyamour terrain strokes use the native recipe cook and scene command bus.

use std::path::Path;
use std::sync::mpsc::{Receiver, TryRecvError, channel};

use bevy_math::{Vec2, Vec3};
use egui::{Color32, PointerButton, Pos2, Rect, Response, Stroke, Ui};
use foreplay_ir::road::{ROAD_CLASS, ROAD_CROSSING_CLASS, RoadTerrain};
use foreplay_ir::terrain_recipe::{
    TERRAIN_RECIPE_CLASS, TERRAIN_RECIPE_PROPERTY, TerrainRecipeBinding,
};
use foreplay_ir::{EditorCommand, IrNode, IrScene, IrValue, NodeId};
use foreplay_polyamour::{Ray3D, TriangulatedMesh, terrain_pick::pick_terrain};
use foreplay_terrain::terrain_brush::{TerrainBrushCook, TerrainBrushStroke, cook_terrain_brush};

use crate::{ForeplayEditorApp, ViewMode3D};

const MAX_STAMPS: usize = 32;

#[derive(Clone, Copy, PartialEq, Eq)]
struct Target {
    document: usize,
    node: NodeId,
    history: (usize, u64),
}

struct Snapshot {
    target: Target,
    node: IrNode,
    recipe: TerrainRecipeBinding,
}

struct Preview {
    target: Target,
    cook: TerrainBrushCook,
    mesh: Option<TriangulatedMesh>,
}

pub(crate) struct TerrainBrushTool {
    viewport_enabled: bool,
    snapshot: Option<Snapshot>,
    stamps: Vec<TerrainBrushStroke>,
    painting: bool,
    job: Option<Receiver<Result<Preview, String>>>,
    preview: Option<Preview>,
    texture: Option<egui::TextureHandle>,
    revision: u64,
    radius_m: f32,
    strength_m: f32,
    carve: bool,
    export_path: String,
    publish_on_commit: bool,
    last_publish_ns: u128,
    status: String,
}

impl Default for TerrainBrushTool {
    fn default() -> Self {
        Self {
            viewport_enabled: false,
            snapshot: None,
            stamps: Vec::new(),
            painting: false,
            job: None,
            preview: None,
            texture: None,
            revision: 0,
            radius_m: 7.5,
            strength_m: 0.65,
            carve: false,
            export_path: String::new(),
            publish_on_commit: false,
            last_publish_ns: 0,
            status: String::new(),
        }
    }
}

fn target(app: &ForeplayEditorApp, node: NodeId) -> Target {
    Target {
        document: app.open_scenes[app.active_scene_index].id,
        node,
        history: (app.command_history_count, app.viewport_history_revision),
    }
}

impl TerrainBrushTool {
    fn clear_preview(&mut self) {
        self.preview = None;
        self.texture = None;
        self.revision = self.revision.wrapping_add(1);
    }

    fn clear_draft(&mut self) {
        self.clear_preview();
        self.stamps.clear();
        self.painting = false;
    }

    fn select(&mut self, identity: Option<Target>, node: Option<&IrNode>) {
        if self.snapshot.as_ref().map(|s| s.target) == identity {
            return;
        }
        let previous_owner = self
            .snapshot
            .as_ref()
            .map(|s| (s.target.document, s.target.node));
        if previous_owner != identity.map(|t| (t.document, t.node)) {
            self.publish_on_commit = false;
        }
        if self.snapshot.as_ref().map(|s| s.target.document) != identity.map(|t| t.document) {
            self.viewport_enabled = false;
        }
        self.clear_draft();
        self.snapshot = if let (Some(target), Some(node)) = (identity, node) {
            match TerrainRecipeBinding::from_node(node) {
                Ok(recipe) => Some(Snapshot {
                    target,
                    node: node.clone(),
                    recipe,
                }),
                Err(error) => {
                    self.status = error;
                    None
                }
            }
        } else {
            None
        };
    }

    fn start_stroke(&mut self, point: Vec2) {
        if self.job.is_none() && self.snapshot.is_some() {
            self.clear_draft();
            self.painting = true;
            self.push_point(point);
        }
    }

    fn push_point(&mut self, point: Vec2) {
        if !self.painting || !point.is_finite() || self.stamps.len() == MAX_STAMPS {
            return;
        }
        let stamp = TerrainBrushStroke {
            center_xz_m: point.to_array(),
            radius_m: self.radius_m,
            strength_m: if self.carve {
                -self.strength_m
            } else {
                self.strength_m
            },
        };
        let Some(previous) = self.stamps.last().copied() else {
            self.stamps.push(stamp);
            return;
        };
        let from = Vec2::from_array(previous.center_xz_m);
        let distance = point.distance(from);
        // Evenly spaced dabs make a stroke independent of mouse event cadence.
        let spacing = previous.radius_m * 0.5;
        let steps = ((distance / spacing).floor() as usize).min(MAX_STAMPS - self.stamps.len());
        for i in 1..=steps {
            let location = from.lerp(point, i as f32 * spacing / distance);
            self.stamps.push(TerrainBrushStroke {
                center_xz_m: location.to_array(),
                ..previous
            });
        }
    }

    fn finish_stroke(&mut self, ctx: &egui::Context) {
        self.painting = false;
        let Some(snapshot) = self.snapshot.as_ref() else {
            return;
        };
        if self.job.is_some() || self.stamps.is_empty() {
            return;
        }
        let target = snapshot.target;
        let input = snapshot.recipe.clone();
        let strokes = std::mem::take(&mut self.stamps);
        let context = ctx.clone();
        let (tx, rx) = channel();
        match std::thread::Builder::new()
            .name("terrainforge-brush".into())
            .spawn(move || {
                let result = cook_terrain_brush(&input, &strokes)
                    .map_err(|error| error.to_string())
                    .map(|cook| {
                        let mesh = super::rock_terrain::terrain_mesh(&cook.binding.terrain);
                        Preview { target, cook, mesh }
                    });
                let _ = tx.send(result);
                context.request_repaint();
            }) {
            Ok(_) => {
                self.job = Some(rx);
                self.status = "Cooking stroke…".into();
            }
            Err(error) => self.status = error.to_string(),
        }
    }

    fn poll(&mut self) {
        let Some(job) = &self.job else { return };
        let result = match job.try_recv() {
            Ok(result) => result,
            Err(TryRecvError::Disconnected) => Err("Terrain preview worker stopped".into()),
            Err(TryRecvError::Empty) => return,
        };
        self.job = None;
        match result {
            Ok(preview) if self.snapshot.as_ref().map(|s| s.target) == Some(preview.target) => {
                self.status = format!(
                    "{} adjusted samples · {:.2} m peak · {:.1}% added grade",
                    preview.cook.changed_sample_count,
                    preview.cook.max_delta_m,
                    preview.cook.max_added_grade * 100.0
                );
                self.preview = Some(preview);
                self.texture = None;
                self.revision = self.revision.wrapping_add(1);
            }
            Ok(_) => self.status = "Scene changed. Paint a new stroke.".into(),
            Err(error) => self.status = error,
        }
    }
}

pub(crate) fn show(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    ui.collapsing("TerrainForge brush", |ui| {
        if app.play_in_editor_running {
            ui.label("Stop play mode to edit terrain.");
            return;
        }
        let scene = &app.session.tree.active_scene;
        let mut selected = app
            .terrain_brush
            .snapshot
            .as_ref()
            .filter(|s| s.target.document == app.open_scenes[app.active_scene_index].id)
            .map(|s| s.target.node)
            .filter(|id| scene.nodes.contains_key(id));
        if selected.is_none() {
            selected = scene
                .nodes
                .values()
                .find(|node| node.class_name == TERRAIN_RECIPE_CLASS)
                .map(|node| node.id);
        }
        ui.push_id("terrainforge-tile", |ui| {
            egui::ComboBox::from_id_salt("tile")
                .selected_text(
                    selected
                        .and_then(|id| scene.nodes.get(&id))
                        .map_or("Terrain tile", |node| &node.name),
                )
                .show_ui(ui, |ui| {
                    for node in scene
                        .nodes
                        .values()
                        .filter(|node| node.class_name == TERRAIN_RECIPE_CLASS)
                    {
                        ui.selectable_value(&mut selected, Some(node.id), &node.name);
                    }
                });
        });
        let identity = selected.map(|node| target(app, node));
        app.terrain_brush
            .select(identity, selected.and_then(|id| scene.nodes.get(&id)));
        app.terrain_brush.poll();
        let mut frame = false;
        let mut toggle_view = false;
        let mut commit = false;
        let mut export = false;
        let current = app.terrain_brush.snapshot.as_ref().is_some();
        if current {
            ui.horizontal(|ui| {
                ui.selectable_value(&mut app.terrain_brush.carve, false, "Raise");
                ui.selectable_value(&mut app.terrain_brush.carve, true, "Carve");
                frame = ui.button("Frame terrain").clicked();
                toggle_view = ui
                    .selectable_label(app.terrain_brush.viewport_enabled, "Paint in 3D")
                    .clicked();
            });
            ui.add(
                egui::Slider::new(&mut app.terrain_brush.radius_m, 1.0..=35.0).text("Radius (m)"),
            );
            ui.add(
                egui::Slider::new(&mut app.terrain_brush.strength_m, 0.05..=1.5)
                    .text("Strength (m)"),
            );
            map_canvas(&mut app.terrain_brush, ui);
            ui.horizontal(|ui| {
                let ready = app
                    .terrain_brush
                    .preview
                    .as_ref()
                    .is_some_and(|p| p.cook.changed_sample_count > 0);
                commit = ui
                    .add_enabled(ready, egui::Button::new("Apply stroke"))
                    .clicked();
                if ui
                    .add_enabled(
                        app.terrain_brush.preview.is_some(),
                        egui::Button::new("Discard preview"),
                    )
                    .clicked()
                {
                    app.terrain_brush.clear_draft();
                    app.terrain_brush.status.clear();
                }
            });
            ui.horizontal(|ui| {
                if ui
                    .add(
                        egui::TextEdit::singleline(&mut app.terrain_brush.export_path)
                            .hint_text("Fernbank scene path (.fscn)"),
                    )
                    .changed()
                {
                    app.terrain_brush.publish_on_commit = false;
                }
                export = ui
                    .add_enabled(
                        !app.terrain_brush.export_path.trim().is_empty(),
                        egui::Button::new("Export accepted terrain"),
                    )
                    .clicked();
            });
            let valid_export_path = Path::new(app.terrain_brush.export_path.trim())
                .extension()
                .is_some_and(|extension| extension == "fscn");
            ui.add_enabled_ui(valid_export_path, |ui| {
                ui.checkbox(
                    &mut app.terrain_brush.publish_on_commit,
                    "Export each accepted stroke",
                );
            });
        } else if app.terrain_brush.status.is_empty() {
            ui.label("Open a scene with an accepted TerrainRecipe tile to paint it.");
        }
        if !app.terrain_brush.status.is_empty() {
            ui.small(&app.terrain_brush.status);
        }
        if toggle_view {
            app.terrain_brush.viewport_enabled = !app.terrain_brush.viewport_enabled;
            if app.terrain_brush.viewport_enabled {
                app.road_tool.cancel();
                app.worldcraft.receiver_source = None;
                frame = true;
            }
        }
        if frame {
            frame_target(app);
        }
        if commit {
            apply_preview(app);
        } else if export {
            export_target(app);
        }
    });
}

fn frame_target(app: &mut ForeplayEditorApp) {
    let Some(snapshot) = &app.terrain_brush.snapshot else {
        return;
    };
    let terrain = &snapshot.recipe.terrain;
    let min = Vec2::from_array(terrain.origin_xz_m);
    let max = Vec2::from_array(terrain.bounds_max_xz_m());
    let center = (min + max) * 0.5;
    let elevation = terrain.heights_m
        [terrain.height as usize / 2 * terrain.width as usize + terrain.width as usize / 2];
    app.camera_3d.target = Vec3::new(center.x, elevation, center.y);
    app.camera_3d.distance = (max - min).max_element() * 1.05;
    app.camera_3d.pitch = 0.82;
    app.view_mode_3d = ViewMode3D::LitPbrAgx;
}

fn apply_preview(app: &mut ForeplayEditorApp) {
    let Some(preview) = app.terrain_brush.preview.take() else {
        return;
    };
    let Some(snapshot) = &app.terrain_brush.snapshot else {
        return;
    };
    let scene = &app.session.tree.active_scene;
    if preview.target != target(app, preview.target.node)
        || scene.nodes.get(&preview.target.node) != Some(&snapshot.node)
    {
        app.terrain_brush.status = "Scene changed. Paint a new stroke.".into();
        app.terrain_brush.clear_draft();
        return;
    }
    let revision = app.command_history_count;
    match command_for_preview(scene, &snapshot.node, &preview.cook.binding) {
        Ok(command) => app.execute_command(command),
        Err(error) => {
            app.terrain_brush.clear_draft();
            app.terrain_brush.status = error;
            return;
        }
    }
    app.terrain_brush.clear_draft();
    if app.command_history_count != revision {
        app.terrain_brush.status = "Terrain stroke accepted".into();
        if app.terrain_brush.publish_on_commit {
            export_target(app);
        }
    } else {
        app.terrain_brush.status = "Stroke could not be applied".into();
    }
}

fn command_for_preview(
    scene: &IrScene,
    node: &IrNode,
    binding: &TerrainRecipeBinding,
) -> Result<EditorCommand, String> {
    for other in scene.nodes.values().filter(|other| other.id != node.id) {
        let support = match other.class_name.as_str() {
            TERRAIN_RECIPE_CLASS => Some(TerrainRecipeBinding::from_node(other)?.terrain),
            ROAD_CLASS | ROAD_CROSSING_CLASS => RoadTerrain::from_node(other)?,
            _ => None,
        };
        if support.is_some_and(|terrain| {
            binding.terrain != terrain && binding.terrain.overlaps_interior(&terrain)
        }) {
            return Err(format!("{} owns overlapping terrain support", other.name));
        }
    }
    Ok(EditorCommand::Batch {
        label: "TerrainForge brush stroke".into(),
        commands: vec![binding.update_command(node)?],
    })
}

fn export_target(app: &mut ForeplayEditorApp) {
    let tool = &mut app.terrain_brush;
    let Some(snapshot) = &tool.snapshot else {
        return;
    };
    let scene = &app.session.tree.active_scene;
    let Some(node) = scene.nodes.get(&snapshot.target.node) else {
        return;
    };
    tool.status = match export_accepted(
        node,
        Path::new(tool.export_path.trim()),
        &mut tool.last_publish_ns,
    ) {
        Ok(()) => format!("Exported accepted terrain to {}", tool.export_path),
        Err(error) => error,
    };
}

pub(crate) struct HistoryPublication {
    document: usize,
    node: NodeId,
    accepted: IrValue,
}

/// Capture only the enrolled live terrain before undo/redo; unrelated history
/// operations must not trigger a player reload.
pub(crate) fn before_history_change(app: &ForeplayEditorApp) -> Option<HistoryPublication> {
    if !app.terrain_brush.publish_on_commit {
        return None;
    }
    let enrolled = app.terrain_brush.snapshot.as_ref()?.target;
    if enrolled.document != app.open_scenes[app.active_scene_index].id {
        return None;
    }
    let node = app.session.tree.active_scene.nodes.get(&enrolled.node)?;
    Some(HistoryPublication {
        document: enrolled.document,
        node: enrolled.node,
        accepted: node.properties.get(TERRAIN_RECIPE_PROPERTY)?.clone(),
    })
}

pub(crate) fn publish_history_change(
    app: &mut ForeplayEditorApp,
    publication: Option<HistoryPublication>,
) {
    let Some(previous) = publication else { return };
    if previous.document != app.open_scenes[app.active_scene_index].id {
        return;
    }
    let Some(node) = app.session.tree.active_scene.nodes.get(&previous.node) else {
        return;
    };
    if node
        .properties
        .get(TERRAIN_RECIPE_PROPERTY)
        .is_some_and(|accepted| *accepted != previous.accepted)
    {
        export_target(app);
    }
}

fn export_accepted(node: &IrNode, path: &Path, last_publish_ns: &mut u128) -> Result<(), String> {
    if path.extension().is_none_or(|extension| extension != "fscn") {
        return Err("Enter an export path ending in .fscn".into());
    }
    TerrainRecipeBinding::from_node(node)?;
    let mut terrain = node.clone();
    terrain.parent = None;
    terrain.instance_scene = None;
    let mut scene = IrScene::new("TerrainForge");
    scene.nodes.insert(node.id, terrain);
    let queue = path.with_extension("terrainforge-queue");
    let timestamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|error| format!("Export clock: {error}"))?
        .as_nanos();
    let sequence = (|| -> std::io::Result<u128> {
        std::fs::create_dir_all(&queue)?;
        let latest = std::fs::read_dir(&queue)?
            .filter_map(Result::ok)
            .filter_map(|file| {
                let name = file.file_name();
                let digits = name.to_str()?.strip_suffix(".fscn")?;
                (digits.len() == 39)
                    .then(|| digits.parse::<u128>().ok())
                    .flatten()
            })
            .max()
            .unwrap_or(0);
        let sequence = timestamp.max(latest.max(*last_publish_ns).saturating_add(1));
        Ok(sequence)
    })()
    .map_err(|error| format!("Terrain queue: {error}"))?;
    let journal = queue.join(format!("{sequence:039}.fscn"));
    let contents = scene.to_fscn_string();
    publish_fscn(&journal, contents.as_bytes(), sequence, true)
        .map_err(|error| format!("Terrain queue: {error}"))?;
    *last_publish_ns = sequence;
    publish_fscn(path, contents.as_bytes(), sequence, false)
        .map_err(|error| format!("Terrain queued, latest snapshot write failed: {error}"))
}

fn publish_fscn(path: &Path, bytes: &[u8], sequence: u128, immutable: bool) -> std::io::Result<()> {
    use std::io::Write;
    let draft = path.with_extension(format!("{sequence:039}.{}.pending", std::process::id()));
    let mut file = std::fs::File::create_new(&draft)?;
    let result = file.write_all(bytes).and_then(|_| file.sync_all());
    drop(file);
    let result = result.and_then(|_| {
        if immutable {
            // Publish atomically without replacing another producer's queue entry.
            std::fs::hard_link(&draft, path)
        } else {
            std::fs::rename(&draft, path)
        }
    });
    if immutable || result.is_err() {
        let _ = std::fs::remove_file(&draft);
    }
    result
}

pub(crate) fn visible_revision(app: &ForeplayEditorApp) -> u64 {
    app.terrain_brush.revision
}

pub(crate) fn preview_mesh(app: &ForeplayEditorApp, node: &IrNode) -> Option<TriangulatedMesh> {
    let snapshot = app.terrain_brush.snapshot.as_ref()?;
    let preview = app.terrain_brush.preview.as_ref()?;
    (snapshot.target == target(app, node.id) && snapshot.node == *node)
        .then(|| preview.mesh.clone())
        .flatten()
}

pub(crate) fn show_viewport(
    app: &mut ForeplayEditorApp,
    ui: &Ui,
    painter: &egui::Painter,
    response: &Response,
    rect: Rect,
    canvas: Rect,
    blocked: bool,
) -> bool {
    if !app.terrain_brush.viewport_enabled || app.road_tool.is_open() || app.play_in_editor_running
    {
        return false;
    }
    let Some(snapshot) = app.terrain_brush.snapshot.as_ref() else {
        return false;
    };
    if snapshot.target.document != app.open_scenes[app.active_scene_index].id {
        return false;
    }
    let node_id = snapshot.target.node;
    let current = target(app, node_id);
    app.terrain_brush.select(
        Some(current),
        app.session.tree.active_scene.nodes.get(&node_id),
    );
    let visible_before = app.terrain_brush.revision;
    app.terrain_brush.poll();
    if app.terrain_brush.revision != visible_before {
        ui.ctx().request_repaint();
    }
    if !blocked && !ui.ctx().egui_wants_keyboard_input() {
        if ui.input(|input| input.key_pressed(egui::Key::Escape)) {
            app.terrain_brush.clear_draft();
            app.terrain_brush.viewport_enabled = false;
            return true;
        }
        if response.hovered()
            && ui.input(|input| input.key_pressed(egui::Key::Enter))
            && app
                .terrain_brush
                .preview
                .as_ref()
                .is_some_and(|p| p.cook.changed_sample_count > 0)
        {
            apply_preview(app);
            return true;
        }
    }
    let tool = &mut app.terrain_brush;
    let Some(terrain) = tool.snapshot.as_ref().map(|s| &s.recipe.terrain) else {
        return false;
    };
    let cam = app.camera_3d;
    let hit = response
        .interact_pointer_pos()
        .or_else(|| response.hover_pos())
        .filter(|&point| !blocked && canvas.contains(point))
        .and_then(|point| {
            let offset =
                (point - rect.center()) * (2.0 * (cam.fov_y * 0.5).tan() / rect.height().max(1.0));
            let direction =
                (cam.forward() + cam.right() * offset.x - cam.up() * offset.y).normalize_or_zero();
            pick_terrain(
                Ray3D {
                    origin: cam.eye(),
                    direction,
                },
                terrain,
                0.15,
            )
        });
    if let Some(hit) = hit {
        ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
        let ring: Vec<_> = (0..=40)
            .filter_map(|i| {
                let angle = std::f32::consts::TAU * i as f32 / 40.0;
                let x = hit.x + angle.cos() * tool.radius_m;
                let z = hit.z + angle.sin() * tool.radius_m;
                let y = sample_height(terrain, Vec2::new(x, z));
                cam.project(Vec3::new(x, y + 0.06, z), rect)
            })
            .collect();
        painter.add(egui::Shape::line(
            ring,
            Stroke::new(1.5, Color32::from_rgb(104, 219, 178)),
        ));
    }
    track_pointer(tool, ui, response, hit.map(|hit| Vec2::new(hit.x, hit.z)));
    if tool
        .preview
        .as_ref()
        .is_some_and(|p| p.cook.changed_sample_count > 0)
    {
        painter.text(
            canvas.center_top() + egui::vec2(0.0, 18.0),
            egui::Align2::CENTER_TOP,
            "Enter to apply terrain stroke · Esc to exit brush",
            egui::FontId::proportional(13.0),
            Color32::from_rgb(155, 239, 207),
        );
    }
    true
}

fn track_pointer(tool: &mut TerrainBrushTool, ui: &Ui, response: &Response, point: Option<Vec2>) {
    if response.clicked_by(PointerButton::Primary) {
        if let Some(point) = point {
            tool.start_stroke(point);
            tool.finish_stroke(ui.ctx());
        }
        return;
    }
    if let Some(point) = point {
        if response.drag_started_by(PointerButton::Primary) {
            tool.start_stroke(point);
        } else if response.dragged_by(PointerButton::Primary) {
            tool.push_point(point);
        }
    }
    if tool.painting && response.drag_stopped_by(PointerButton::Primary) {
        tool.finish_stroke(ui.ctx());
    }
}

fn map_canvas(tool: &mut TerrainBrushTool, ui: &mut Ui) {
    let Some(snapshot) = &tool.snapshot else {
        return;
    };
    let original = &snapshot.recipe.terrain;
    let accepted = tool
        .preview
        .as_ref()
        .map_or(original, |p| &p.cook.binding.terrain);
    let texture = tool.texture.get_or_insert_with(|| {
        ui.ctx().load_texture(
            "terrainforge-map",
            relief_map(original, accepted),
            egui::TextureOptions::LINEAR,
        )
    });
    let min = Vec2::from_array(original.origin_xz_m);
    let span = Vec2::from_array(original.bounds_max_xz_m()) - min;
    let scale = (ui.available_width().min(480.0) / span.x).min(260.0 / span.y);
    let size = egui::vec2(span.x * scale, span.y * scale);
    let (rect, response) = ui.allocate_exact_size(size, egui::Sense::click_and_drag());
    let painter = ui.painter_at(rect);
    painter.image(
        texture.id(),
        rect,
        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
        Color32::WHITE,
    );
    let point = response
        .interact_pointer_pos()
        .or_else(|| response.hover_pos())
        .filter(|&point| rect.contains(point));
    let brush_color = Color32::from_rgb(116, 234, 191);
    for stamp in &tool.stamps {
        let p = Vec2::from_array(stamp.center_xz_m) - min;
        painter.circle_stroke(
            rect.min + egui::vec2(p.x, p.y) * scale,
            stamp.radius_m * scale,
            Stroke::new(0.75, brush_color),
        );
    }
    if let Some(point) = point {
        painter.circle_stroke(point, tool.radius_m * scale, Stroke::new(1.5, brush_color));
    }
    track_pointer(
        tool,
        ui,
        &response,
        point.map(|p| min + Vec2::new(p.x - rect.min.x, p.y - rect.min.y) / scale),
    );
}

fn sample_height(terrain: &RoadTerrain, world: Vec2) -> f32 {
    let point = (world - Vec2::from_array(terrain.origin_xz_m)) / terrain.cell_size_m;
    let max = Vec2::new((terrain.width - 1) as f32, (terrain.height - 1) as f32);
    let point = point.clamp(Vec2::ZERO, max);
    let x = (point.x as u32).min(terrain.width - 2);
    let z = (point.y as u32).min(terrain.height - 2);
    let u = point.x - x as f32;
    let v = point.y - z as f32;
    let i = (z * terrain.width + x) as usize;
    let south = i + terrain.width as usize;
    let [a, b, c, d] = [i, i + 1, south, south + 1].map(|index| terrain.heights_m[index]);
    if u + v <= 1.0 {
        a * (1.0 - u - v) + b * u + c * v
    } else {
        d * (u + v - 1.0) + b * (1.0 - v) + c * (1.0 - u)
    }
}

fn relief_map(before: &RoadTerrain, after: &RoadTerrain) -> egui::ColorImage {
    const N: usize = 96;
    let min = Vec2::from_array(before.origin_xz_m);
    let span = Vec2::from_array(before.bounds_max_xz_m()) - min;
    let stride = before.cell_size_m;
    let peak = before
        .heights_m
        .iter()
        .zip(&after.heights_m)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f32, f32::max)
        .max(0.005);
    let pixels = (0..N * N)
        .map(|i| {
            let p = min + Vec2::new((i % N) as f32, (i / N) as f32) / (N - 1) as f32 * span;
            let y = sample_height(after, p);
            let dx = (sample_height(after, p + Vec2::X * stride) - y) / stride;
            let dz = (sample_height(after, p + Vec2::Y * stride) - y) / stride;
            let normal = Vec3::new(-dx, 1.0, -dz).normalize_or_zero();
            let shade = (0.3 + 0.7 * normal.dot(Vec3::new(-0.57, 0.62, -0.54))).clamp(0.0, 1.0);
            let delta = ((y - sample_height(before, p)) / peak).clamp(-1.0, 1.0);
            let soil = Vec3::new(116.0, 150.0, 132.0) * shade;
            let change = if delta < 0.0 {
                Vec3::new(78.0, 159.0, 239.0)
            } else {
                Vec3::new(245.0, 180.0, 96.0)
            };
            let color = soil.lerp(change, delta.abs().sqrt());
            Color32::from_rgb(color.x as u8, color.y as u8, color.z as u8)
        })
        .collect();
    egui::ColorImage::new([N, N], pixels)
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_ir::terrain_recipe::{GroundProfile, TerrainFeature, TerrainRecipe};
    use foreplay_terrain::terrain_recipe::cook_terrain_recipe;

    fn scene() -> (IrScene, NodeId, TerrainRecipeBinding) {
        let source = RoadTerrain {
            width: 33,
            height: 33,
            cell_size_m: 1.0,
            origin_xz_m: [0.0, 0.0],
            heights_m: (0..33).flat_map(|z| [12.0 - z as f32 * 0.18; 33]).collect(),
        };
        let recipe = TerrainRecipe {
            seed: 72,
            max_delta_m: 2.0,
            max_added_grade: 0.32,
            features: vec![TerrainFeature::NaturalizedGround {
                id: "graded".into(),
                profile: GroundProfile::MaintainedGrade,
                strength: 0.65,
                wind_direction_deg: 0.0,
                drainage_probes_xz_m: Vec::new(),
            }],
            ..TerrainRecipe::default()
        };
        let terrain = cook_terrain_recipe(&source, &recipe).unwrap().terrain;
        let binding = TerrainRecipeBinding {
            recipe,
            source,
            terrain,
            residual_m: None,
        };
        let mut scene = IrScene::new("Brush test");
        let id = NodeId::new(1, 1).unwrap();
        binding
            .insert_command(id, "Test tile".into())
            .unwrap()
            .apply(&mut scene)
            .unwrap();
        (scene, id, binding)
    }

    #[test]
    fn terrain_brush_accepts_one_undoable_replayable_edit() {
        let (scene, id, binding) = scene();
        let mut app = ForeplayEditorApp::from_scene(scene, None);
        let directory = test_export_dir();
        let path = directory.join("Fernbank.fscn");
        app.terrain_brush.export_path = path.to_str().unwrap().into();
        let read = || {
            let scene = IrScene::from_fscn_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
            TerrainRecipeBinding::from_node(&scene.nodes[&id]).unwrap()
        };
        let selected = target(&app, id);
        app.terrain_brush
            .select(Some(selected), app.session.tree.active_scene.nodes.get(&id));
        app.terrain_brush.publish_on_commit = true;
        let cook = cook_terrain_brush(
            &binding,
            &[TerrainBrushStroke {
                center_xz_m: [12.0, 12.0],
                radius_m: 4.0,
                strength_m: 0.20,
            }],
        )
        .unwrap();
        assert!(cook.changed_sample_count > 0);
        let expected = cook.binding.clone();
        app.terrain_brush.preview = Some(Preview {
            target: selected,
            cook,
            mesh: None,
        });
        apply_preview(&mut app);
        assert_eq!(app.command_history_count, 1);
        let node = &app.session.tree.active_scene.nodes[&id];
        assert_eq!(TerrainRecipeBinding::from_node(node).unwrap(), expected);
        assert_eq!(read(), expected);
        let applied = app.terrain_brush.last_publish_ns;
        let reload =
            IrScene::from_fscn_str(&app.session.tree.active_scene.to_fscn_string()).unwrap();
        assert_eq!(
            TerrainRecipeBinding::from_node(&reload.nodes[&id]).unwrap(),
            expected
        );
        app.undo();
        assert_eq!(
            TerrainRecipeBinding::from_node(&app.session.tree.active_scene.nodes[&id]).unwrap(),
            binding
        );
        assert_eq!(read(), binding);
        let restored = app.terrain_brush.last_publish_ns;
        assert!(restored > applied);
        app.redo();
        assert_eq!(
            TerrainRecipeBinding::from_node(&app.session.tree.active_scene.nodes[&id]).unwrap(),
            expected
        );
        assert_eq!(read(), expected);
        let redone = app.terrain_brush.last_publish_ns;
        assert!(redone > restored);
        app.execute_command(EditorCommand::SetProperty {
            node_id: id,
            key: "visible".into(),
            old_value: None,
            new_value: Some(IrValue::Bool(false)),
        });
        app.undo();
        assert_eq!(app.terrain_brush.last_publish_ns, redone);
        assert_eq!(
            std::fs::read_dir(path.with_extension("terrainforge-queue"))
                .unwrap()
                .count(),
            3
        );
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn terrain_brush_rejects_a_preview_after_another_command() {
        let (scene, id, binding) = scene();
        let mut app = ForeplayEditorApp::from_scene(scene, None);
        let selected = target(&app, id);
        app.terrain_brush
            .select(Some(selected), app.session.tree.active_scene.nodes.get(&id));
        let cook = cook_terrain_brush(
            &binding,
            &[TerrainBrushStroke {
                center_xz_m: [12.0, 12.0],
                radius_m: 4.0,
                strength_m: 0.20,
            }],
        )
        .unwrap();
        app.terrain_brush.preview = Some(Preview {
            target: selected,
            cook,
            mesh: None,
        });
        app.execute_command(EditorCommand::SetProperty {
            node_id: id,
            key: "visible".into(),
            old_value: None,
            new_value: Some(foreplay_ir::IrValue::Bool(false)),
        });
        apply_preview(&mut app);
        assert_eq!(app.command_history_count, 1);
        assert_eq!(
            TerrainRecipeBinding::from_node(&app.session.tree.active_scene.nodes[&id]).unwrap(),
            binding
        );
    }

    #[test]
    fn terrain_brush_preserves_a_separately_authored_road_tile() {
        let (mut scene, id, binding) = scene();
        let road_id = NodeId::new(2, 1).unwrap();
        let road = IrNode {
            id: road_id,
            name: "Causeway".into(),
            class_name: ROAD_CLASS.into(),
            parent: None,
            instance_scene: None,
            groups: Vec::new(),
            properties: std::collections::BTreeMap::from([(
                foreplay_ir::road::ROAD_TERRAIN_PROPERTY.into(),
                binding.terrain.to_value().unwrap(),
            )]),
        };
        scene.nodes.insert(road_id, road);
        let cooked = cook_terrain_brush(
            &binding,
            &[TerrainBrushStroke {
                center_xz_m: [12.0, 12.0],
                radius_m: 4.0,
                strength_m: 0.20,
            }],
        )
        .unwrap();
        assert!(cooked.changed_sample_count > 0);
        assert!(
            command_for_preview(&scene, &scene.nodes[&id], &cooked.binding)
                .unwrap_err()
                .contains("Causeway")
        );
    }

    #[test]
    fn terrain_brush_exports_an_ordered_snapshot_queue() {
        let (scene, id, binding) = scene();
        let directory = test_export_dir();
        let path = directory.join("Fernbank.fscn");
        let mut last = 0;
        export_accepted(&scene.nodes[&id], &path, &mut last).unwrap();
        let first = last;
        let cooked = cook_terrain_brush(
            &binding,
            &[TerrainBrushStroke {
                center_xz_m: [12.0, 12.0],
                radius_m: 4.0,
                strength_m: 0.20,
            }],
        )
        .unwrap();
        let mut scene = scene;
        cooked
            .binding
            .update_command(&scene.nodes[&id])
            .unwrap()
            .apply(&mut scene)
            .unwrap();
        export_accepted(&scene.nodes[&id], &path, &mut last).unwrap();
        assert!(last > first);
        let queue = path.with_extension("terrainforge-queue");
        let read = |path: &Path| {
            let scene = IrScene::from_fscn_str(&std::fs::read_to_string(path).unwrap()).unwrap();
            TerrainRecipeBinding::from_node(&scene.nodes[&id]).unwrap()
        };
        assert_eq!(read(&queue.join(format!("{first:039}.fscn"))), binding);
        assert_eq!(
            read(&queue.join(format!("{last:039}.fscn"))),
            cooked.binding
        );
        assert_eq!(read(&path), cooked.binding);
        let unwritable_latest = directory.join("Blocked.fscn");
        std::fs::create_dir(&unwritable_latest).unwrap();
        let before_failure = last;
        let failure =
            export_accepted(&scene.nodes[&id], &unwritable_latest, &mut last).unwrap_err();
        assert!(failure.contains("queued, latest snapshot write failed"));
        assert!(last > before_failure);
        let journal = unwritable_latest
            .with_extension("terrainforge-queue")
            .join(format!("{last:039}.fscn"));
        assert_eq!(read(&journal), cooked.binding);
        std::fs::remove_dir_all(directory).unwrap();
    }

    fn test_export_dir() -> std::path::PathBuf {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let directory = std::env::temp_dir().join(format!(
            "foreplay-terrain-export-{}-{unique}",
            std::process::id()
        ));
        std::fs::create_dir(&directory).unwrap();
        directory
    }
}
