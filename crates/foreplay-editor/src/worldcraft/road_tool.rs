// SPDX-License-Identifier: GPL-3.0-only
//! Scene-level road drafting through the same authored IR used by the harness.

use crate::ForeplayEditorApp;
use crate::camera::Camera3D;
use bevy_math::{Vec2, Vec3};
use egui::{Color32, Painter, PointerButton, Pos2, Rect, Response, Stroke, Ui};
use foreplay_ir::road::{
    BmxTrailProfile, MAX_ROAD_POINTS, MAX_ROAD_TERRAIN_SAMPLES, ROAD_CLASS, ROAD_JUNCTION_PROPERTY,
    ROAD_SURFACE_STATE_PROPERTY, ROAD_TERRAIN_PROPERTY, RoadEdgeStyle, RoadMaterial, RoadSpec,
    RoadTJunction, RoadTerrain,
};
use foreplay_ir::{EditorCommand, NodeId};
use foreplay_terrain::field::HeightField;
use foreplay_terrain::graph::MerkleHash;
use foreplay_terrain::roads::authored::{AuthoredRoadNetwork, cook_bound_road};
use foreplay_terrain::roads::scene::{SceneRoad, cook_scene_roads};

#[derive(Debug)]
struct RoadPreview {
    network: AuthoredRoadNetwork,
    road_index: usize,
}

impl RoadPreview {
    fn centerline(&self) -> &foreplay_terrain::roads::GradedRoadPolyline {
        &self.network.centerlines[self.road_index]
    }
}

#[derive(Debug, Default)]
pub(crate) struct RoadToolState {
    draft: Option<RoadSpec>,
    editing: Option<(NodeId, RoadSpec)>,
    bound_terrain: Option<HeightField>,
    junction_target: Option<NodeId>,
    junction: Option<RoadTJunction>,
    moving_knot: Option<usize>,
    scene_index: usize,
    scene_name: String,
    preview: Option<RoadPreview>,
    preview_terrain: Option<MerkleHash>,
    status: String,
}

impl RoadToolState {
    pub fn is_open(&self) -> bool {
        self.draft.is_some()
    }

    pub fn cancel(&mut self) {
        *self = Self::default();
    }

    fn place(&mut self, point: [f32; 3]) {
        if let Some(draft) = &mut self.draft {
            if let Some(index) = self.moving_knot.take() {
                if index + 1 == draft.points_m.len() {
                    self.junction = None;
                }
                draft.points_m[index] = point;
            } else if draft.points_m.len() < MAX_ROAD_POINTS {
                draft.points_m.push(point);
                self.junction = None;
            } else {
                self.status = format!("A road supports at most {MAX_ROAD_POINTS} control points.");
                return;
            }
            self.preview = None;
            self.status.clear();
        }
    }
}

pub(crate) fn begin(app: &mut ForeplayEditorApp) {
    if !app.road_tool.is_open() {
        app.road_tool = RoadToolState {
            draft: Some(RoadSpec::default()),
            scene_index: app.active_scene_index,
            scene_name: app.session.tree.active_scene.name.clone(),
            ..RoadToolState::default()
        };
        app.worldcraft.receiver_source = None;
    }
}

fn current_terrain(app: &ForeplayEditorApp) -> Option<&HeightField> {
    app.road_tool.bound_terrain.as_ref().or_else(|| {
        app.worldcraft
            .terrain_graph
            .last_eval_report
            .as_ref()
            .map(|report| &report.output.heightfield)
    })
}

fn draft_is_current(app: &ForeplayEditorApp) -> bool {
    app.road_tool.scene_index == app.active_scene_index
        && app.road_tool.scene_name == app.session.tree.active_scene.name
}

pub(crate) fn floating_controls(app: &mut ForeplayEditorApp, ctx: &egui::Context, canvas: Rect) {
    if app.road_tool.is_open() {
        egui::Window::new("Causeway")
            .id(egui::Id::new("Road tool"))
            .default_pos(canvas.min + egui::vec2(16.0, 68.0))
            .resizable(false)
            .show(ctx, |ui| controls(app, ui));
    }
}

pub(crate) fn controls(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    if app.road_tool.is_open() && !draft_is_current(app) {
        app.road_tool.cancel();
    }
    if !app.road_tool.is_open() {
        return;
    }

    let frame_target = current_terrain(app).map(|terrain| {
        let center = (terrain.bounds_min + terrain.bounds_max()) * 0.5;
        Vec3::new(center.x, terrain.sample_bilinear(center), center.y)
    });
    let has_terrain = frame_target.is_some();
    let selected = app.selected_node.and_then(|id| {
        let node = app.session.tree.active_scene.nodes.get(&id)?;
        RoadSpec::from_node(node).ok().map(|spec| {
            (
                id,
                spec,
                node_supports_junction(app, id),
                has_incoming_junction(app, id),
                node.properties.contains_key(ROAD_SURFACE_STATE_PROPERTY),
            )
        })
    });
    let through_roads: Vec<_> = app
        .session
        .tree
        .active_scene
        .nodes
        .iter()
        .filter(|(id, node)| {
            node.class_name == ROAD_CLASS
                && node.properties.contains_key(ROAD_TERRAIN_PROPERTY)
                && !node.properties.contains_key(ROAD_SURFACE_STATE_PROPERTY)
                && !node_supports_junction(app, **id)
        })
        .map(|(id, node)| (*id, node.name.clone()))
        .collect();
    let state = &mut app.road_tool;
    let draft = state.draft.as_mut().expect("open road draft");
    let mut changed = false;
    ui.label(if state.bound_terrain.is_some() {
        "Click the road's saved base terrain to place knots."
    } else if has_terrain {
        "Click terrain to place road knots."
    } else {
        "Click the ground plane to place knots. Evaluate the Terrain Graph to use terrain elevation."
    });
    let mut bmx_enabled = draft.bmx.is_some();
    if ui.checkbox(&mut bmx_enabled, "BMX singletrack").changed() {
        draft.bmx = bmx_enabled.then(BmxTrailProfile::default);
        if bmx_enabled {
            draft.material = RoadMaterial::Dirt;
            draft.half_width_m = 1.25;
            draft.shoulder_m = 0.40;
            draft.apron_m = 2.0;
            draft.edges = [RoadEdgeStyle::SoftVerge, RoadEdgeStyle::AngledDitch];
        }
        changed = true;
    }
    if let Some(bmx) = &mut draft.bmx {
        ui.horizontal_wrapped(|ui| {
            for (field, range, name) in [
                (&mut bmx.spacing_m, 5.0..=25.0, "Spacing "),
                (&mut bmx.roller_height_m, 0.0..=0.65, "Roller "),
                (&mut bmx.dip_depth_m, 0.0..=0.30, "Dip "),
                (&mut bmx.berm_height_m, 0.0..=0.60, "Berm "),
            ] {
                changed |= ui
                    .add(
                        egui::DragValue::new(field)
                            .range(range)
                            .speed(0.02)
                            .prefix(name)
                            .suffix(" m"),
                    )
                    .changed();
            }
        });
    }
    ui.horizontal_wrapped(|ui| {
        egui::ComboBox::from_id_salt("road_material")
            .selected_text(material_name(draft.material))
            .show_ui(ui, |ui| {
                for value in [
                    RoadMaterial::Dirt,
                    RoadMaterial::Gravel,
                    RoadMaterial::Cobblestone,
                    RoadMaterial::CrackedConcrete,
                    RoadMaterial::Asphalt,
                ] {
                    if bmx_enabled && value != RoadMaterial::Dirt {
                        continue;
                    }
                    changed |= ui
                        .selectable_value(&mut draft.material, value, material_name(value))
                        .changed();
                }
            });
        changed |= ui
            .add(
                egui::DragValue::new(&mut draft.half_width_m)
                    .range(0.5..=if bmx_enabled { 2.0 } else { 30.0 })
                    .speed(0.1)
                    .prefix("Half-width ")
                    .suffix(" m"),
            )
            .changed();
        changed |= ui
            .add(
                egui::DragValue::new(&mut draft.shoulder_m)
                    .range(0.0..=15.0)
                    .speed(0.1)
                    .prefix("Shoulder ")
                    .suffix(" m"),
            )
            .changed();
        changed |= ui
            .add(
                egui::DragValue::new(&mut draft.apron_m)
                    .range(0.1..=30.0)
                    .speed(0.1)
                    .prefix("Apron ")
                    .suffix(" m"),
            )
            .changed();
    });
    ui.horizontal_wrapped(|ui| {
        for (index, side) in ["Left", "Right"].into_iter().enumerate() {
            ui.label(side);
            egui::ComboBox::from_id_salt(("road_edge", index))
                .selected_text(edge_name(draft.edges[index]))
                .show_ui(ui, |ui| {
                    for edge in [
                        RoadEdgeStyle::SoftVerge,
                        RoadEdgeStyle::RaisedBank,
                        RoadEdgeStyle::AngledDitch,
                        RoadEdgeStyle::Divider,
                    ] {
                        changed |= ui
                            .selectable_value(&mut draft.edges[index], edge, edge_name(edge))
                            .changed();
                    }
                });
        }
        if !draft.points_m.is_empty() {
            let label = state.moving_knot.map_or("Move knot".to_owned(), |index| {
                format!("Moving knot {}", index + 1)
            });
            egui::ComboBox::from_id_salt("road_move_knot")
                .selected_text(label)
                .show_ui(ui, |ui| {
                    for index in 0..draft.points_m.len() {
                        ui.selectable_value(
                            &mut state.moving_knot,
                            Some(index),
                            format!("Knot {}", index + 1),
                        );
                    }
                });
        }
        if ui
            .add_enabled(
                !draft.points_m.is_empty(),
                egui::Button::new("Remove last knot"),
            )
            .clicked()
        {
            draft.points_m.pop();
            state.moving_knot = None;
            state.junction = None;
            changed = true;
        }
    });
    if changed {
        state.preview = None;
        state.status.clear();
    }
    ui.label(format!("{} knots", draft.points_m.len()));
    let mut snap = false;
    if !through_roads.is_empty() && draft.points_m.len() >= 2 {
        ui.horizontal_wrapped(|ui| {
            egui::ComboBox::from_id_salt("road_junction_target")
                .selected_text(
                    through_roads
                        .iter()
                        .find(|(id, _)| Some(*id) == state.junction_target)
                        .map_or("T-junction target", |(_, name)| name.as_str()),
                )
                .show_ui(ui, |ui| {
                    for (id, name) in &through_roads {
                        if state.editing.as_ref().is_none_or(|(edit, _)| edit != id)
                            && ui
                                .selectable_value(&mut state.junction_target, Some(*id), name)
                                .changed()
                        {
                            state.junction = None;
                            state.preview = None;
                        }
                    }
                });
            snap = ui
                .add_enabled(
                    state.junction_target.is_some(),
                    egui::Button::new("Snap last knot"),
                )
                .clicked();
            if state.junction.is_some() {
                ui.label("End pinned to through road");
            }
        });
    }
    let validation = draft.validate();
    let valid = validation.is_ok();
    if draft.points_m.len() >= 2
        && state.status.is_empty()
        && let Err(error) = validation
    {
        ui.label(error);
    }
    let mut preview = false;
    let mut commit = false;
    let mut delete = false;
    let mut cancel = false;
    let mut edit = false;
    let mut frame = false;
    ui.horizontal_wrapped(|ui| {
        preview = ui
            .add_enabled(valid, egui::Button::new("Preview grade"))
            .clicked();
        commit = ui
            .add_enabled(valid, egui::Button::new("Commit road"))
            .clicked();
        if let Some((_, _, joined, supports_branch, checkpointed)) = &selected {
            let reason = if *checkpointed {
                "Clear the saved road water and wear checkpoint before editing its alignment."
            } else {
                "This road belongs to a T-junction. Delete the branch before editing its alignment."
            };
            edit = ui
                .add_enabled(
                    !*joined && !*checkpointed,
                    egui::Button::new("Edit selected"),
                )
                .on_disabled_hover_text(reason)
                .clicked();
            delete = ui
                .add_enabled(!*supports_branch, egui::Button::new("Delete selected road"))
                .on_disabled_hover_text("Delete the branch before deleting the through road.")
                .clicked();
        }
        if has_terrain {
            frame = ui.button("Frame terrain").clicked();
        }
        cancel = ui.button("Cancel").clicked();
    });
    if !state.status.is_empty() {
        ui.label(&state.status);
    }
    if frame && let Some(target) = frame_target {
        app.camera_3d.target = target;
        app.camera_3d.distance = 42.0;
    }
    if cancel {
        state.cancel();
    } else if snap {
        if let Err(error) = snap_junction(app) {
            app.road_tool.status = error;
        }
    } else if let Some((id, spec, _, _, _)) = selected.filter(|_| edit || delete) {
        if edit {
            let loaded = app
                .session
                .tree
                .active_scene
                .nodes
                .get(&id)
                .ok_or("Road no longer exists".to_owned())
                .and_then(RoadTerrain::from_node)
                .and_then(|source| source.map(heightfield_from_saved).transpose());
            let terrain = match loaded {
                Ok(terrain) => terrain,
                Err(error) => {
                    app.road_tool.status = error;
                    return;
                }
            };
            state.draft = Some(spec.clone());
            state.editing = Some((id, spec));
            state.bound_terrain = terrain;
            state.junction_target = None;
            state.junction = None;
            state.preview = None;
            state.moving_knot = None;
            state.status.clear();
        } else if let Some(node) = app.session.tree.active_scene.nodes.get(&id).cloned() {
            app.execute_command(EditorCommand::RemoveNode { node });
            if !app.session.tree.active_scene.nodes.contains_key(&id) {
                app.selected_node = None;
                app.road_tool.cancel();
            }
        }
    } else if commit || preview {
        prepare(app, commit);
    }
}

fn has_incoming_junction(app: &ForeplayEditorApp, target: NodeId) -> bool {
    app.session.tree.active_scene.nodes.values().any(|node| {
        node.class_name == ROAD_CLASS
            && RoadTJunction::from_node(node)
                .ok()
                .flatten()
                .is_some_and(|junction| junction.through == target)
    })
}

fn node_supports_junction(app: &ForeplayEditorApp, target: NodeId) -> bool {
    has_incoming_junction(app, target)
        || app
            .session
            .tree
            .active_scene
            .nodes
            .get(&target)
            .is_some_and(|node| node.properties.contains_key(ROAD_JUNCTION_PROPERTY))
}

fn snap_junction(app: &mut ForeplayEditorApp) -> Result<(), String> {
    let target = app
        .road_tool
        .junction_target
        .ok_or("Choose a through road first")?;
    let node = app
        .session
        .tree
        .active_scene
        .nodes
        .get(&target)
        .ok_or("The through road was removed")?;
    if node_supports_junction(app, target)
        || node.properties.contains_key(ROAD_SURFACE_STATE_PROPERTY)
        || app
            .road_tool
            .editing
            .as_ref()
            .is_some_and(|(id, _)| *id == target)
    {
        return Err(
            "Choose a through road without an existing junction or surface checkpoint.".into(),
        );
    }
    let spec = RoadSpec::from_node(node)?;
    let terrain =
        RoadTerrain::from_node(node)?.ok_or("The through road needs a saved terrain tile")?;
    let cooked = cook_bound_road(&terrain, &spec).map_err(|error| error.to_string())?;
    let bound = heightfield_from_saved(terrain)?;
    if app.road_tool.editing.is_some()
        && app
            .road_tool
            .bound_terrain
            .as_ref()
            .is_some_and(|other| other != &bound)
    {
        return Err("The branch and through road need the same saved terrain tile.".into());
    }
    let last = app
        .road_tool
        .draft
        .as_mut()
        .and_then(|draft| draft.points_m.last_mut())
        .ok_or("Place the branch knots first")?;
    let end = Vec2::new(last[0], last[2]);
    let point = cooked
        .centerline
        .stations
        .windows(2)
        .filter_map(|pair| {
            let a = pair[0].position;
            let delta = pair[1].position - a;
            let squared = delta.length_squared();
            (squared > 1e-6).then(|| a + delta * ((end - a).dot(delta) / squared).clamp(0.0, 1.0))
        })
        .min_by(|a, b| a.distance_squared(end).total_cmp(&b.distance_squared(end)))
        .ok_or("The through road has no usable segment")?;
    if point.distance_squared(end) > 25.0 {
        return Err("Place the branch end within 5 m of the through road before snapping.".into());
    }
    let height = cooked
        .sample_height(point)
        .ok_or("The through road has no support at this pin")?;
    *last = [point.x, height, point.y];
    app.road_tool.bound_terrain = Some(bound);
    app.road_tool.junction = Some(RoadTJunction {
        through: target,
        position_xz_m: point.to_array(),
        pinned_height_m: height,
    });
    app.road_tool.preview = None;
    app.road_tool.moving_knot = None;
    app.road_tool.status = "T-junction pinned. Preview the joined grade before committing.".into();
    Ok(())
}

fn material_name(material: RoadMaterial) -> &'static str {
    match material {
        RoadMaterial::Dirt => "Dirt",
        RoadMaterial::Gravel => "Gravel",
        RoadMaterial::Cobblestone => "Cobblestone",
        RoadMaterial::CrackedConcrete => "Cracked concrete",
        RoadMaterial::Asphalt => "Asphalt",
    }
}

fn edge_name(edge: RoadEdgeStyle) -> &'static str {
    match edge {
        RoadEdgeStyle::SoftVerge => "Soft verge",
        RoadEdgeStyle::RaisedBank => "Raised bank",
        RoadEdgeStyle::AngledDitch => "Ditch",
        RoadEdgeStyle::Divider => "Divider",
    }
}

fn prepare(app: &mut ForeplayEditorApp, commit: bool) {
    match prepare_road(app, commit) {
        Ok(()) => {}
        Err(error) => {
            app.road_tool.preview = None;
            app.road_tool.status = error;
        }
    }
}

fn prepare_road(app: &mut ForeplayEditorApp, commit: bool) -> Result<(), String> {
    let spec = app.road_tool.draft.clone().ok_or("No road draft")?;
    spec.validate()?;
    let scene = &app.session.tree.active_scene;
    let editing = app.road_tool.editing.as_ref().map(|(id, _)| *id);
    let id = if let Some(id) = editing {
        if scene
            .nodes
            .get(&id)
            .is_some_and(|node| node.properties.contains_key(ROAD_SURFACE_STATE_PROPERTY))
        {
            return Err("Clear saved road water and wear before editing this road.".into());
        }
        id
    } else {
        let next = scene
            .nodes
            .keys()
            .map(|id| id.index)
            .max()
            .unwrap_or(0)
            .checked_add(1)
            .ok_or("Scene node IDs exhausted")?;
        NodeId::new(next, 1).ok_or("Invalid scene node ID")?
    };
    let mut existing_roads = Vec::new();
    for (&id, node) in &scene.nodes {
        if node.class_name == ROAD_CLASS
            && Some(id) != editing
            && let Some(base) = RoadTerrain::from_node(node)?
        {
            existing_roads.push((
                SceneRoad {
                    id,
                    spec: RoadSpec::from_node(node)?,
                    junction: RoadTJunction::from_node(node)?,
                },
                base,
            ));
        }
    }
    let source;
    let terrain = if let Some(bound) = &app.road_tool.bound_terrain {
        bound
    } else if let Some((_, shared)) = existing_roads
        .iter()
        .find(|(_, tile)| route_fits(tile, &spec))
    {
        source = heightfield_from_saved(shared.clone())?;
        &source
    } else if let Some(graph_surface) = current_terrain(app) {
        source = cropped_terrain(graph_surface, &spec)?;
        &source
    } else {
        source = flat_preview_terrain(&spec)?;
        &source
    };
    let base = RoadTerrain {
        width: terrain.width,
        height: terrain.height,
        origin_xz_m: terrain.bounds_min.to_array(),
        cell_size_m: terrain.cell_size,
        heights_m: terrain.data.clone(),
    };
    for (road, other) in &existing_roads {
        if *other == base
            && scene.nodes[&road.id]
                .properties
                .contains_key(ROAD_SURFACE_STATE_PROPERTY)
        {
            return Err(
                "Clear saved road water and wear before adding another road on this terrain tile."
                    .into(),
            );
        }
        if *other != base && tiles_overlap(other, &base) {
            return Err("This road's base terrain overlaps a distinct saved terrain tile. Fit the road inside the existing tile or move it to a separate area.".into());
        }
    }
    let mut shared: Vec<_> = existing_roads
        .into_iter()
        .filter_map(|(entry, tile)| (tile == base).then_some(entry))
        .collect();
    let road_index = shared.len();
    shared.push(SceneRoad {
        id,
        spec: spec.clone(),
        junction: app.road_tool.junction.clone(),
    });
    let cooked = RoadPreview {
        network: cook_scene_roads(&base, &shared)?,
        road_index,
    };
    let status = format!(
        "Grade preview · {:.1} m · {} refined cells",
        cooked.centerline().total_length,
        cooked.network.patches.len()
    );
    if commit {
        let command = if let Some((id, original)) = &app.road_tool.editing {
            let node = scene
                .nodes
                .get(id)
                .ok_or("The road was removed while editing")?;
            if RoadSpec::from_node(node)? != *original {
                return Err("The road changed while editing. Reopen it before committing.".into());
            }
            if RoadTerrain::from_node(node)?
                .map(heightfield_from_saved)
                .transpose()?
                != app.road_tool.bound_terrain
            {
                return Err(
                    "The road terrain changed while editing. Reopen the road before committing."
                        .into(),
                );
            }
            if node_supports_junction(app, *id) {
                return Err("A T-junction now depends on this road. Delete the branch before editing its alignment.".into());
            }
            let mut commands = vec![spec.update_command(node)?];
            if !node.properties.contains_key(ROAD_TERRAIN_PROPERTY) {
                commands.push(EditorCommand::SetProperty {
                    node_id: *id,
                    key: ROAD_TERRAIN_PROPERTY.into(),
                    old_value: None,
                    new_value: Some(base.to_value()?),
                });
            }
            if let Some(junction) = &app.road_tool.junction {
                commands.push(EditorCommand::SetProperty {
                    node_id: *id,
                    key: ROAD_JUNCTION_PROPERTY.into(),
                    old_value: None,
                    new_value: Some(junction.to_value()?),
                });
            }
            EditorCommand::Batch {
                label: "Edit road".into(),
                commands,
            }
        } else {
            let mut command = spec.insert_command(id, format!("Road {}", id.index), None)?;
            let EditorCommand::InsertNode { node } = &mut command else {
                return Err("Road insertion returned an unexpected editor command".into());
            };
            node.properties
                .insert(ROAD_TERRAIN_PROPERTY.into(), base.to_value()?);
            if let Some(junction) = &app.road_tool.junction {
                node.properties
                    .insert(ROAD_JUNCTION_PROPERTY.into(), junction.to_value()?);
            }
            command
        };
        let before = app.command_history_count;
        app.execute_command(command);
        if app.command_history_count == before {
            return Err("Road command failed. See the editor log.".into());
        }
        app.selected_node = Some(id);
        app.road_tool.cancel();
    } else {
        if app.road_tool.bound_terrain.is_none() {
            app.road_tool.preview_terrain = evaluated_terrain_hash(app);
        }
        app.road_tool.preview = Some(cooked);
        app.road_tool.status = status;
    }
    Ok(())
}

fn evaluated_terrain_hash(app: &ForeplayEditorApp) -> Option<MerkleHash> {
    app.worldcraft
        .terrain_graph
        .last_eval_report
        .as_ref()
        .map(|report| report.target_hash)
}

fn tile_bounds(tile: &RoadTerrain) -> (Vec2, Vec2) {
    let min = Vec2::from_array(tile.origin_xz_m);
    let max = min + Vec2::new((tile.width - 1) as f32, (tile.height - 1) as f32) * tile.cell_size_m;
    (min, max)
}

fn route_fits(tile: &RoadTerrain, spec: &RoadSpec) -> bool {
    let (min, max) = tile_bounds(tile);
    let margin = Vec2::splat(spec.half_width_m + spec.shoulder_m + spec.apron_m);
    spec.points_m.iter().all(|point| {
        let xz = Vec2::new(point[0], point[2]);
        xz.cmpge(min + margin).all() && xz.cmple(max - margin).all()
    })
}

fn tiles_overlap(a: &RoadTerrain, b: &RoadTerrain) -> bool {
    let (a_min, a_max) = tile_bounds(a);
    let (b_min, b_max) = tile_bounds(b);
    a_min.max(b_min).cmplt(a_max.min(b_max)).all()
}

fn heightfield_from_saved(terrain: RoadTerrain) -> Result<HeightField, String> {
    HeightField::from_data(
        terrain.width,
        terrain.height,
        Vec2::from_array(terrain.origin_xz_m),
        terrain.cell_size_m,
        terrain.heights_m,
    )
    .map_err(|error| error.to_string())
}

fn road_bounds(spec: &RoadSpec) -> (Vec2, Vec2) {
    let (min, max) = spec.points_m.iter().fold(
        (Vec2::splat(f32::INFINITY), Vec2::splat(f32::NEG_INFINITY)),
        |(min, max), p| {
            let xz = Vec2::new(p[0], p[2]);
            (min.min(xz), max.max(xz))
        },
    );
    let margin = spec.half_width_m + spec.shoulder_m + spec.apron_m + 20.0;
    (min - Vec2::splat(margin), max + Vec2::splat(margin))
}

fn cropped_terrain(terrain: &HeightField, spec: &RoadSpec) -> Result<HeightField, String> {
    let (min, max) = road_bounds(spec);
    let min = terrain.world_to_grid(min).floor().as_uvec2();
    let max = terrain.world_to_grid(max).ceil().as_uvec2();
    let width = max.x - min.x + 1;
    let height = max.y - min.y + 1;
    let count = width as usize * height as usize;
    if count > MAX_ROAD_TERRAIN_SAMPLES {
        return Err("Road terrain snapshot is too large. Evaluate the Terrain Graph at a coarser preview resolution.".into());
    }
    let mut data = Vec::with_capacity(count);
    for z in min.y..=max.y {
        let row = z as usize * terrain.width as usize + min.x as usize;
        data.extend_from_slice(&terrain.data[row..row + width as usize]);
    }
    let origin = terrain.bounds_min + min.as_vec2() * terrain.cell_size;
    HeightField::from_data(width, height, origin, terrain.cell_size, data)
        .map_err(|error| error.to_string())
}

fn flat_preview_terrain(spec: &RoadSpec) -> Result<HeightField, String> {
    let (min, max) = road_bounds(spec);
    let min = min.floor();
    let max = max.ceil();
    let size = max - min + Vec2::ONE;
    if size.x * size.y > MAX_ROAD_TERRAIN_SAMPLES as f32 {
        return Err(
            "Road exceeds the flat preview bounds. Use an evaluated terrain for larger roads."
                .into(),
        );
    }
    HeightField::new(size.x as u32, size.y as u32, min, 1.0).map_err(|error| error.to_string())
}

pub(crate) fn show_canvas(
    app: &mut ForeplayEditorApp,
    ui: &Ui,
    painter: &Painter,
    response: &Response,
    rect: Rect,
    canvas: Rect,
    over_axes: bool,
) -> bool {
    if app.road_tool.is_open()
        && app.road_tool.bound_terrain.is_none()
        && app.road_tool.preview.is_some()
        && app.road_tool.preview_terrain != evaluated_terrain_hash(app)
    {
        app.road_tool.preview = None;
        app.road_tool.status = "The evaluated terrain changed. Preview the grade again.".into();
    }
    let camera = app.camera_3d;
    let state = &app.road_tool;
    let mut picked_road = None;
    let mouse = response
        .hover_pos()
        .filter(|p| canvas.contains(*p) && !over_axes);
    for (id, node) in &app.session.tree.active_scene.nodes {
        if node.class_name != ROAD_CLASS
            || state
                .editing
                .as_ref()
                .is_some_and(|(editing, _)| editing == id)
        {
            continue;
        }
        if let Ok(spec) = RoadSpec::from_node(node) {
            draw_route(
                painter,
                &camera,
                rect,
                &spec,
                None,
                if app.selected_node == Some(*id) {
                    Color32::GOLD
                } else {
                    Color32::LIGHT_BLUE
                },
            );
            if mouse.is_some_and(|cursor| route_hit(&camera, rect, &spec, cursor)) {
                picked_road = Some(*id);
            }
        }
    }
    if !state.is_open() {
        if app.active_modal.is_none()
            && app.worldcraft.receiver_source.is_none()
            && !egui::Popup::is_any_open(ui.ctx())
            && response.clicked_by(PointerButton::Primary)
            && let Some(id) = picked_road
        {
            app.selected_node = Some(id);
            return true;
        }
        return false;
    }
    if !draft_is_current(app) {
        app.road_tool.cancel();
        return false;
    }
    if !ui.ctx().egui_wants_keyboard_input()
        && ui.input(|input| input.key_pressed(egui::Key::Escape))
    {
        app.road_tool.cancel();
        return false;
    }
    let point = mouse
        .filter(|_| app.active_modal.is_none() && !egui::Popup::is_any_open(ui.ctx()))
        .and_then(|cursor| {
            let hit = surface_hit(&camera, rect, cursor, current_terrain(app))?;
            let nearest = app
                .session
                .tree
                .active_scene
                .nodes
                .values()
                .filter(|node| !state.editing.as_ref().is_some_and(|(id, _)| *id == node.id))
                .filter_map(|node| RoadSpec::from_node(node).ok())
                .flat_map(|spec| {
                    [
                        spec.points_m.first().copied(),
                        spec.points_m.last().copied(),
                    ]
                    .into_iter()
                    .flatten()
                })
                .map(Vec3::from_array)
                .filter(|p| p.distance_squared(hit) < 1.0)
                .min_by(|a, b| a.distance_squared(hit).total_cmp(&b.distance_squared(hit)));
            Some(nearest.unwrap_or(hit).to_array())
        });
    if let Some(draft) = &state.draft {
        draw_route(
            painter,
            &camera,
            rect,
            draft,
            state.preview.as_ref(),
            Color32::GOLD,
        );
        for (index, point) in draft.points_m.iter().enumerate() {
            if let Some(screen) = camera.project(Vec3::from_array(*point), rect) {
                painter.circle_filled(
                    screen,
                    if state.moving_knot == Some(index) {
                        6.0
                    } else {
                        4.0
                    },
                    Color32::GOLD,
                );
            }
        }
        if let Some(hit) = point.and_then(|p| camera.project(Vec3::from_array(p), rect)) {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
            painter.circle_stroke(hit, 6.0, Stroke::new(1.5, Color32::GOLD));
            if state.moving_knot.is_none()
                && let Some(last) = draft
                    .points_m
                    .last()
                    .and_then(|p| camera.project(Vec3::from_array(*p), rect))
            {
                painter.line_segment([last, hit], Stroke::new(1.0, Color32::GOLD));
            }
        }
    }
    if response.clicked_by(PointerButton::Primary)
        && let Some(point) = point
    {
        app.road_tool.place(point);
    }
    false
}

fn route_hit(camera: &Camera3D, rect: Rect, spec: &RoadSpec, mouse: Pos2) -> bool {
    spec.points_m.windows(2).any(|w| {
        let Some(a) = camera.project(Vec3::from_array(w[0]), rect) else {
            return false;
        };
        let Some(b) = camera.project(Vec3::from_array(w[1]), rect) else {
            return false;
        };
        let delta = b - a;
        let f = ((mouse - a).dot(delta) / delta.length_sq().max(0.01)).clamp(0.0, 1.0);
        mouse.distance(a + delta * f) < 8.0
    })
}

fn draw_route(
    painter: &Painter,
    camera: &Camera3D,
    rect: Rect,
    spec: &RoadSpec,
    cooked: Option<&RoadPreview>,
    color: Color32,
) {
    let line = |a, b, stroke| {
        if let (Some(a), Some(b)) = (camera.project(a, rect), camera.project(b, rect)) {
            painter.line_segment([a, b], stroke);
        }
    };
    let edge = Stroke::new(1.0, color.gamma_multiply(0.62));
    let center = Stroke::new(2.0, color);
    let apron = spec.half_width_m + spec.shoulder_m + spec.apron_m;
    if let Some(road) = cooked {
        let wheel = (spec.half_width_m * 0.45).min(0.85);
        let sample = |station: &foreplay_terrain::roads::RoadStation, offset: f32| {
            let xz = station.position + offset * Vec2::new(-station.tangent.y, station.tangent.x);
            Vec3::new(
                xz.x,
                road.network.sample_height(xz).unwrap_or(station.elevation),
                xz.y,
            )
        };
        for pair in road.centerline().stations.windows(2) {
            for offset in [
                -apron,
                -spec.half_width_m,
                -wheel,
                0.0,
                wheel,
                spec.half_width_m,
                apron,
            ] {
                line(
                    sample(&pair[0], offset),
                    sample(&pair[1], offset),
                    if offset == 0.0 { center } else { edge },
                );
            }
        }
        let station_stride = road.centerline().stations.len().div_ceil(20).max(1);
        let splits = ((2.0 * spec.half_width_m / 0.05).ceil() as usize).clamp(8, 256);
        for station in road.centerline().stations.iter().step_by(station_stride) {
            line(
                sample(station, -apron),
                sample(station, -spec.half_width_m),
                edge,
            );
            line(
                sample(station, spec.half_width_m),
                sample(station, apron),
                edge,
            );
            let offset = |index| spec.half_width_m * (2.0 * index as f32 / splits as f32 - 1.0);
            for j in 0..splits {
                line(
                    sample(station, offset(j)),
                    sample(station, offset(j + 1)),
                    edge,
                );
            }
        }
    } else {
        for pair in spec.points_m.windows(2) {
            let a = Vec3::from_array(pair[0]);
            let b = Vec3::from_array(pair[1]);
            let delta = b - a;
            let lateral = Vec3::new(-delta.z, 0.0, delta.x).normalize_or_zero();
            line(a, b, center);
            for offset in [-apron, -spec.half_width_m, spec.half_width_m, apron] {
                line(a + lateral * offset, b + lateral * offset, edge);
            }
        }
    }
}

fn surface_hit(
    camera: &Camera3D,
    rect: Rect,
    cursor: Pos2,
    terrain: Option<&HeightField>,
) -> Option<Vec3> {
    let v = (cursor - rect.center()) * (2.0 * (camera.fov_y * 0.5).tan() / rect.height().max(1.0));
    let direction = camera.forward() + camera.right() * v.x - camera.up() * v.y;
    let eye = camera.eye();
    let Some(terrain) = terrain else {
        let t = -eye.y / direction.y;
        return (t.is_finite() && t >= 0.15).then(|| eye + direction * t);
    };
    let min = terrain.bounds_min;
    let max = min
        + terrain.cell_size * Vec2::new((terrain.width - 1) as f32, (terrain.height - 1) as f32);
    let mut enter = 0.15_f32;
    let mut exit = 2000.0_f32;
    for (origin, step, low, high) in [
        (eye.x, direction.x, min.x, max.x),
        (eye.z, direction.z, min.y, max.y),
    ] {
        if step.abs() < 1e-6 {
            if origin < low || origin > high {
                return None;
            }
        } else {
            let a = (low - origin) / step;
            let b = (high - origin) / step;
            enter = enter.max(a.min(b));
            exit = exit.min(a.max(b));
        }
    }
    if enter > exit {
        return None;
    }
    let gap = |t| {
        let p: Vec3 = eye + direction * t;
        p.y - terrain.sample_bilinear(Vec2::new(p.x, p.z))
    };
    let mut t = enter;
    let mut previous_gap = gap(t);
    let step = (terrain.cell_size * 0.45 / Vec2::new(direction.x, direction.z).length().max(0.01))
        .min(4.0);
    while t < exit {
        let next = (t + step).min(exit);
        let next_gap = gap(next);
        if previous_gap >= 0.0 && next_gap <= 0.0 {
            let (mut a, mut b) = (t, next);
            for _ in 0..14 {
                let middle = (a + b) * 0.5;
                if gap(middle) > 0.0 {
                    a = middle;
                } else {
                    b = middle;
                }
            }
            return Some(eye + direction * ((a + b) * 0.5));
        }
        t = next;
        previous_gap = next_gap;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_ir::IrScene;

    #[test]
    fn viewport_road_preview_commit_reopen_edit_and_undo() {
        let mut app = ForeplayEditorApp::new("Road scene");
        begin(&mut app);
        prepare(&mut app, true);
        assert!(app.session.tree.active_scene.nodes.is_empty());
        assert!(!app.road_tool.status.is_empty());
        app.road_tool.place([0.0, 0.0, 0.0]);
        app.road_tool.place([10.0, 0.0, 1.0]);
        app.road_tool.place([20.0, 0.0, 4.0]);
        prepare_road(&mut app, false).unwrap();
        assert!(
            app.road_tool
                .preview
                .as_ref()
                .unwrap()
                .centerline()
                .total_length
                > 20.0
        );
        assert!(app.session.tree.active_scene.nodes.is_empty());
        prepare_road(&mut app, true).unwrap();
        let id = app.selected_node.unwrap();
        let authored = RoadSpec::from_node(&app.session.tree.active_scene.nodes[&id]).unwrap();
        let base = RoadTerrain::from_node(&app.session.tree.active_scene.nodes[&id])
            .unwrap()
            .unwrap();
        assert_eq!(authored.points_m.len(), 3);
        app.undo();
        assert!(!app.session.tree.active_scene.nodes.contains_key(&id));
        app.redo();
        let disk = app.session.tree.active_scene.to_fscn_string();
        let scene = IrScene::from_fscn_str(&disk).unwrap();
        let mut reopened = ForeplayEditorApp::from_scene(scene, None);
        begin(&mut reopened);
        reopened.road_tool.editing = Some((id, authored.clone()));
        reopened.road_tool.draft = Some(authored.clone());
        reopened.road_tool.bound_terrain = Some(heightfield_from_saved(base.clone()).unwrap());
        reopened.road_tool.moving_knot = Some(1);
        reopened.road_tool.place([10.0, 0.0, 1.5]);
        prepare_road(&mut reopened, true).unwrap();
        let edited = &reopened.session.tree.active_scene.nodes[&id];
        assert_eq!(RoadSpec::from_node(edited).unwrap().points_m[1][2], 1.5);
        assert_eq!(RoadTerrain::from_node(edited).unwrap(), Some(base));
        reopened.undo();
        assert_eq!(
            RoadSpec::from_node(&reopened.session.tree.active_scene.nodes[&id]).unwrap(),
            authored
        );
    }

    #[test]
    fn viewport_road_clicks_sample_terrain_and_reject_outside_its_bounds() {
        let viewport = Rect::from_min_size(Pos2::ZERO, egui::vec2(800.0, 600.0));
        let camera = Camera3D::default();
        let ground =
            HeightField::from_data(21, 21, Vec2::splat(-10.0), 1.0, vec![2.0; 21 * 21]).unwrap();
        let target = Vec3::new(-3.0, 2.0, 4.0);
        let cursor = camera.project(target, viewport).unwrap();
        let picked = surface_hit(&camera, viewport, cursor, Some(&ground)).unwrap();
        assert!(picked.distance(target) < 0.002);
        let beyond = camera
            .project(Vec3::new(-30.0, 2.0, 4.0), viewport)
            .unwrap();
        assert!(surface_hit(&camera, viewport, beyond, Some(&ground)).is_none());
        let on_plane = surface_hit(&camera, viewport, viewport.center(), None).unwrap();
        assert!(on_plane.y.abs() < 0.0001);
    }

    #[test]
    fn viewport_road_reuses_base_and_rejects_support_conflicts() {
        let mut app = ForeplayEditorApp::new("Road network scene");
        let draft = |app: &mut ForeplayEditorApp, z| {
            begin(app);
            app.road_tool.place([0.0, 0.0, z]);
            app.road_tool.place([12.0, 0.0, z]);
        };
        draft(&mut app, 0.0);
        prepare_road(&mut app, true).unwrap();
        let first = app.selected_node.unwrap();
        draft(&mut app, 19.0);
        prepare_road(&mut app, true).unwrap();
        let second = app.selected_node.unwrap();
        let scene = &app.session.tree.active_scene;
        assert_eq!(
            RoadTerrain::from_node(&scene.nodes[&first]).unwrap(),
            RoadTerrain::from_node(&scene.nodes[&second]).unwrap()
        );
        draft(&mut app, 2.0);
        let failure = prepare_road(&mut app, true).unwrap_err();
        assert!(failure.contains("support cell"), "{failure}");
        assert_eq!(app.session.tree.active_scene.nodes.len(), 2);
    }
}
