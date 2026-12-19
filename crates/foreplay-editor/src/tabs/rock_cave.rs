// SPDX-License-Identifier: GPL-3.0-only
//! Author terrain-bound cave routes and validate the carved surface before committing.

use std::sync::mpsc::{Receiver, TryRecvError, channel};
use std::{cell::RefCell, collections::VecDeque, sync::Arc};

use egui::Ui;
use foreplay_ir::road::{ROAD_CLASS, ROAD_CROSSING_CLASS, RoadCrossingSpec, RoadTerrain};
use foreplay_ir::rock_recipe::RockRecipe;
use foreplay_ir::terrain_recipe::{
    TERRAIN_RECIPE_CLASS, TerrainRecipeBinding, TerrainRockCaveBindings,
};
use foreplay_ir::{EditorCommand, IrNode, IrValue, NodeId};
use foreplay_polyamour::TriangulatedMesh;
use foreplay_terrain::roads::{
    authored::RoadPatchMesh,
    scene::{SceneRoad, read_surface_checkpoint},
};
use foreplay_terrain::rockforge::preview_bound_cave_on_roads;

use crate::ForeplayEditorApp;

#[derive(Default)]
pub(crate) struct RockCaveAuthoring {
    draft: Option<CaveDraft>,
    preview: Option<CaveProposal>,
    job: Option<Receiver<Result<CaveProposal, String>>>,
    message: String,
    preview_epoch: u64,
    committed_meshes: RefCell<VecDeque<(TerrainViewKey, Arc<TriangulatedMesh>)>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TerrainViewKey {
    scene: usize,
    node: NodeId,
    revision: (usize, u64),
}

struct CaveDraft {
    scene: usize,
    source: IrNode,
    terrain: NodeId,
    recipe: RockRecipe,
    origin: [f32; 3],
}

struct CaveProposal {
    scene: usize,
    revision: (usize, u64),
    source: IrNode,
    target: IrNode,
    recipe: RockRecipe,
    command: EditorCommand,
    mesh: Arc<TriangulatedMesh>,
}

impl RockCaveAuthoring {
    pub(crate) fn committed_mesh(
        &self,
        app: &ForeplayEditorApp,
        node: &IrNode,
    ) -> Option<TriangulatedMesh> {
        if !node
            .properties
            .contains_key(foreplay_ir::terrain_recipe::ROCK_TERRAIN_CAVES_PROPERTY)
        {
            return None;
        }
        let key = TerrainViewKey {
            scene: app.open_scenes[app.active_scene_index].id,
            node: node.id,
            revision: scene_revision(app),
        };
        if let Some((_, mesh)) = self
            .committed_meshes
            .borrow()
            .iter()
            .find(|(entry, _)| *entry == key)
        {
            return Some((**mesh).clone());
        }
        let binding = TerrainRecipeBinding::from_node(node).ok()?;
        let caves = TerrainRockCaveBindings::from_node(node)
            .ok()?
            .caves
            .into_values()
            .collect::<Vec<_>>();
        if caves.is_empty() {
            return None;
        }
        let mesh = Arc::new(terrain_patch_mesh(
            carve_scene_roads(
                &binding,
                &caves,
                app.session.tree.active_scene.nodes.values(),
            )
            .ok()?,
        ));
        let mut cache = self.committed_meshes.borrow_mut();
        cache.retain(|(entry, _)| entry.revision == key.revision && entry.scene == key.scene);
        if cache.len() >= 4 {
            cache.pop_front();
        }
        cache.push_back((key, Arc::clone(&mesh)));
        Some((*mesh).clone())
    }

    fn visible_proposal(&self, app: &ForeplayEditorApp) -> Option<&CaveProposal> {
        let draft = self.draft.as_ref()?;
        let proposal = self.preview.as_ref()?;
        let scene = &app.session.tree.active_scene;
        (app.selected_node == Some(draft.source.id)
            && app.open_scenes[app.active_scene_index].id == draft.scene
            && proposal.revision == scene_revision(app)
            && scene.nodes.get(&proposal.source.id) == Some(&proposal.source)
            && scene.nodes.get(&proposal.target.id) == Some(&proposal.target)
            && proposal.target.id == draft.terrain
            && proposal.recipe == draft.recipe)
            .then_some(proposal)
    }

    pub(crate) fn visible_epoch(&self, app: &ForeplayEditorApp) -> u64 {
        self.visible_proposal(app).map_or(0, |_| self.preview_epoch)
    }

    pub(crate) fn preview_mesh(
        &self,
        app: &ForeplayEditorApp,
        id: NodeId,
    ) -> Option<TriangulatedMesh> {
        self.visible_proposal(app)
            .filter(|proposal| proposal.target.id == id)
            .map(|proposal| (*proposal.mesh).clone())
    }

    pub(crate) fn previews_source(&self, app: &ForeplayEditorApp, id: NodeId) -> bool {
        self.visible_proposal(app)
            .is_some_and(|proposal| proposal.source.id == id)
    }
}

fn scene_revision(app: &ForeplayEditorApp) -> (usize, u64) {
    (app.command_history_count, app.viewport_history_revision)
}

pub(crate) fn show(app: &mut ForeplayEditorApp, ui: &mut Ui, source: &IrNode, recipe: &RockRecipe) {
    let scene_id = app.open_scenes[app.active_scene_index].id;
    let revision = scene_revision(app);
    let scene = &app.session.tree.active_scene;
    let targets = scene
        .nodes
        .values()
        .filter(|node| node.class_name == TERRAIN_RECIPE_CLASS)
        .collect::<Vec<_>>();
    let bound_targets = targets
        .iter()
        .copied()
        .filter(|node| TerrainRockCaveBindings::contains_source(node, source.id))
        .collect::<Vec<_>>();
    let state = &mut app.rock_cave;
    let mut commit = None;
    ui.collapsing("Terrain cave placement", |ui| {
        let Some(first) = bound_targets.first().or(targets.first()) else {
            ui.label("Add an authored terrain tile to place this cave or tunnel.");
            return;
        };
        if state.draft.as_ref().is_none_or(|draft| {
            draft.scene != scene_id
                || draft.source != *source
                || !targets.iter().any(|node| node.id == draft.terrain)
        }) {
            state.draft = Some(CaveDraft {
                scene: scene_id,
                source: source.clone(),
                terrain: first.id,
                recipe: draft_recipe(first, source, recipe),
                origin: tile_center(first),
            });
            state.preview = None;
            state.message.clear();
        }
        let draft = state.draft.as_mut().expect("terrain cave draft");
        let before = draft.terrain;
        egui::ComboBox::from_id_salt("rock_cave_target")
            .selected_text(&scene.nodes[&draft.terrain].name)
            .show_ui(ui, |ui| {
                for target in &targets {
                    ui.selectable_value(&mut draft.terrain, target.id, &target.name);
                }
            });
        let terrain = &scene.nodes[&draft.terrain];
        let already_bound = TerrainRockCaveBindings::contains_source(terrain, source.id);
        if before != draft.terrain {
            draft.recipe = draft_recipe(terrain, source, recipe);
            draft.origin = tile_center(terrain);
            state.preview = None;
            state.message.clear();
        }
        if already_bound {
            ui.small("This tile has a committed passage from this rock.");
        }
        if !recipe.passages.is_empty()
            && ui.button("Use source waypoints at rock position").clicked()
        {
            draft.recipe = world_recipe(recipe, source_position(source));
        }
        ui.label("Floor waypoints use world metres.");
        super::rock_forge::passage_controls(ui, &mut draft.recipe, draft.origin);
        if let Some(receiver) = &state.job {
            let result = match receiver.try_recv() {
                Ok(result) => Some(result),
                Err(TryRecvError::Disconnected) => {
                    Some(Err("Terrain cave preview worker ended".into()))
                }
                Err(TryRecvError::Empty) => None,
            };
            if let Some(result) = result {
                state.job = None;
                match result {
                    Ok(proposal)
                        if proposal.scene == scene_id
                            && proposal.revision == revision
                            && proposal.source == *source
                            && proposal.target == *terrain
                            && proposal.recipe == draft.recipe =>
                    {
                        state.message = format!(
                            "Terrain shell preview · {} triangles",
                            proposal.mesh.indices.len() / 3
                        );
                        state.preview_epoch = state.preview_epoch.wrapping_add(1).max(1);
                        state.preview = Some(proposal);
                    }
                    Ok(_) => state.message.clear(),
                    Err(error) => state.message = error,
                }
            }
        }
        let validation = draft.recipe.validate();
        if let Err(error) = &validation {
            ui.colored_label(crate::theme::COLOR_ERROR_RED, error);
        }
        let ready = state.preview.as_ref().is_some_and(|proposal| {
            proposal.scene == scene_id
                && proposal.revision == revision
                && proposal.source == *source
                && proposal.target == *terrain
                && proposal.recipe == draft.recipe
        });
        let (preview, apply, detach, discard) = ui
            .horizontal_wrapped(|ui| {
                let preview = ui
                    .add_enabled(
                        state.job.is_none()
                            && validation.is_ok()
                            && !draft.recipe.passages.is_empty(),
                        egui::Button::new("Preview terrain cave"),
                    )
                    .clicked();
                let apply = ui
                    .add_enabled(ready, egui::Button::new("Apply terrain cave"))
                    .clicked();
                let detach = ui
                    .add_enabled(already_bound, egui::Button::new("Detach cave"))
                    .clicked();
                let discard = ui
                    .add_enabled(ready, egui::Button::new("Discard preview"))
                    .clicked();
                (preview, apply, detach, discard)
            })
            .inner;
        if preview {
            let (sender, receiver) = channel();
            let worker_source = source.clone();
            let worker_target = terrain.clone();
            let worker_recipe = draft.recipe.clone();
            let worker_roads = scene
                .nodes
                .values()
                .filter(|node| matches!(node.class_name.as_str(), ROAD_CLASS | ROAD_CROSSING_CLASS))
                .cloned()
                .collect::<Vec<_>>();
            let context = ui.ctx().clone();
            state.preview = None;
            match std::thread::Builder::new()
                .name("rockforge-cave-preview".into())
                .spawn(move || {
                    let _ = sender.send(cook_proposal(
                        scene_id,
                        revision,
                        worker_source,
                        worker_target,
                        worker_recipe,
                        &worker_roads,
                    ));
                    context.request_repaint();
                }) {
                Ok(_) => {
                    state.job = Some(receiver);
                    state.message = "Cooking terrain passage…".into();
                }
                Err(error) => state.message = error.to_string(),
            }
        }
        if !state.message.is_empty() {
            ui.small(&state.message);
        }
        if discard {
            state.preview = None;
            state.message.clear();
        }
        if detach {
            match detach_command(terrain, source.id) {
                Ok(command) => commit = Some(command),
                Err(error) => state.message = error,
            }
        } else if apply && let Some(proposal) = state.preview.take() {
            // Prepare both sides of a tile move before committing either side.
            let commands = bound_targets
                .iter()
                .copied()
                .filter(|target| target.id != terrain.id)
                .map(|target| detach_command(target, source.id))
                .collect::<Result<Vec<_>, _>>();
            match commands {
                Ok(mut commands) => {
                    commands.push(proposal.command);
                    commit = Some(EditorCommand::Batch {
                        label: "Apply RockForge terrain cave".into(),
                        commands,
                    });
                }
                Err(error) => state.message = error,
            }
        }
    });
    if let Some(command) = commit {
        app.execute_command(command);
    }
}

fn tile_center(node: &IrNode) -> [f32; 3] {
    let Ok(binding) = TerrainRecipeBinding::from_node(node) else {
        return [0.0; 3];
    };
    let tile = &binding.terrain;
    let [x0, z0] = tile.origin_xz_m;
    let [x1, z1] = tile.bounds_max_xz_m();
    let y =
        tile.heights_m[(tile.height as usize / 2) * tile.width as usize + tile.width as usize / 2];
    [(x0 + x1) * 0.5, y, (z0 + z1) * 0.5]
}

fn source_position(node: &IrNode) -> [f32; 3] {
    match node.properties.get("position") {
        Some(IrValue::Vec3(position)) => *position,
        _ => [0.0; 3],
    }
}

fn world_recipe(recipe: &RockRecipe, translation: [f32; 3]) -> RockRecipe {
    let mut world = recipe.clone();
    for passage in &mut world.passages {
        for point in &mut passage.waypoints_m {
            for (coordinate, shift) in point.iter_mut().zip(translation) {
                *coordinate += shift;
            }
        }
    }
    world
}

fn draft_recipe(terrain: &IrNode, source: &IrNode, recipe: &RockRecipe) -> RockRecipe {
    let mut draft = world_recipe(recipe, source_position(source));
    if let Ok(mut known) = TerrainRockCaveBindings::from_node(terrain)
        && let Some(saved) = known.caves.remove(&source.id)
    {
        draft.passages = saved.passages;
    }
    draft
}

fn cook_proposal(
    scene: usize,
    revision: (usize, u64),
    source: IrNode,
    target: IrNode,
    recipe: RockRecipe,
    roads: &[IrNode],
) -> Result<CaveProposal, String> {
    let terrain = TerrainRecipeBinding::from_node(&target)?;
    let mut bindings = TerrainRockCaveBindings::from_node(&target)?;
    bindings.caves.insert(source.id, recipe.clone());
    let command = bindings.update_command(&target)?;
    let caves = bindings.caves.into_values().collect::<Vec<_>>();
    let mesh = Arc::new(terrain_patch_mesh(carve_scene_roads(
        &terrain,
        &caves,
        roads.iter(),
    )?));
    Ok(CaveProposal {
        scene,
        revision,
        source,
        target,
        recipe,
        command,
        mesh,
    })
}

fn carve_scene_roads<'a>(
    terrain: &TerrainRecipeBinding,
    caves: &[RockRecipe],
    nodes: impl Iterator<Item = &'a IrNode>,
) -> Result<RoadPatchMesh, String> {
    let mut roads = Vec::new();
    let mut crossings = Vec::new();
    let mut checkpoint = None;
    for node in
        nodes.filter(|node| matches!(node.class_name.as_str(), ROAD_CLASS | ROAD_CROSSING_CLASS))
    {
        if !RoadTerrain::from_node(node)
            .is_ok_and(|binding| binding.as_ref() == Some(&terrain.terrain))
        {
            continue;
        }
        if node.class_name == ROAD_CLASS {
            roads.push(SceneRoad::from_node(node)?);
            if let Some(state) = read_surface_checkpoint(node)? {
                if checkpoint.replace(state).is_some() {
                    return Err(
                        "terrain cave preview supports one road surface checkpoint per tile".into(),
                    );
                }
            }
        } else {
            crossings.push(RoadCrossingSpec::from_node(node)?);
        }
    }
    preview_bound_cave_on_roads(terrain, caves, &roads, &crossings, checkpoint.as_ref())
}

pub(crate) fn terrain_patch_mesh(mesh: RoadPatchMesh) -> TriangulatedMesh {
    use bevy_math::Vec3;
    let positions = mesh
        .positions_m
        .into_iter()
        .map(Vec3::from_array)
        .collect::<Vec<_>>();
    let mut normals = vec![Vec3::ZERO; positions.len()];
    for triangle in mesh.triangle_indices.chunks_exact(3) {
        let [a, b, c] = [triangle[0], triangle[1], triangle[2]].map(|index| index as usize);
        let normal = (positions[b] - positions[a]).cross(positions[c] - positions[a]);
        for index in [a, b, c] {
            normals[index] += normal;
        }
    }
    for normal in &mut normals {
        *normal = normal.normalize_or(Vec3::Y);
    }
    TriangulatedMesh {
        uvs: positions
            .iter()
            .map(|position| [position.x, position.z])
            .collect(),
        positions,
        normals,
        indices: mesh.triangle_indices,
        material_slots: Vec::new(),
    }
}

fn detach_command(target: &IrNode, source: NodeId) -> Result<EditorCommand, String> {
    let mut bindings = TerrainRockCaveBindings::from_node(target)?;
    bindings.caves.remove(&source);
    bindings.update_command(target)
}
