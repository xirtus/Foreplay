// SPDX-License-Identifier: GPL-3.0-only
//! Author terrain-bound cave routes and validate the carved surface before committing.

use std::sync::mpsc::{Receiver, TryRecvError, channel};
use std::{cell::RefCell, collections::BTreeMap};

use egui::Ui;
use foreplay_harness::terrain_cave_authoring::{
    committed_terrain_cave_meshes, prepare_terrain_cave_edit,
};
use foreplay_ir::road::{ROAD_CLASS, ROAD_CROSSING_CLASS};
use foreplay_ir::rock_recipe::RockRecipe;
use foreplay_ir::terrain_recipe::{
    TERRAIN_RECIPE_CLASS, TerrainRecipeBinding, TerrainRockCaveBindings,
};
use foreplay_ir::{EditorCommand, IrNode, IrValue, NodeId};
use foreplay_polyamour::TriangulatedMesh;
use foreplay_terrain::roads::authored::RoadPatchMesh;

use crate::ForeplayEditorApp;

#[derive(Default)]
pub(crate) struct RockCaveAuthoring {
    draft: Option<CaveDraft>,
    preview: Option<CaveProposal>,
    job: Option<Receiver<Result<CaveProposal, String>>>,
    message: String,
    preview_epoch: u64,
    committed_meshes: RefCell<Option<CommittedMeshes>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TerrainViewKey {
    scene: usize,
    revision: (usize, u64),
}

struct CommittedMeshes {
    key: TerrainViewKey,
    meshes: BTreeMap<NodeId, TriangulatedMesh>,
}

struct CaveDraft {
    scene: usize,
    source: IrNode,
    terrain: NodeId,
    saved_recipe: Option<RockRecipe>,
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
    meshes: BTreeMap<NodeId, TriangulatedMesh>,
}

impl RockCaveAuthoring {
    pub(crate) fn committed_mesh(
        &self,
        app: &ForeplayEditorApp,
        node: &IrNode,
    ) -> Option<TriangulatedMesh> {
        let key = TerrainViewKey {
            scene: app.open_scenes[app.active_scene_index].id,
            revision: scene_revision(app),
        };
        let mut cache = self.committed_meshes.borrow_mut();
        if cache.as_ref().is_none_or(|entry| entry.key != key) {
            let meshes = committed_terrain_cave_meshes(&app.session.tree.active_scene.nodes)
                .into_iter()
                .map(|(id, mesh)| (id, terrain_patch_mesh(mesh)))
                .collect();
            *cache = Some(CommittedMeshes { key, meshes });
        }
        cache.as_ref()?.meshes.get(&node.id).cloned()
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
            .and_then(|proposal| proposal.meshes.get(&id))
            .cloned()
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
        let saved_recipe = bound_targets
            .first()
            .and_then(|anchor| saved_cave_recipe(anchor, source.id));
        if state.draft.as_ref().is_none_or(|draft| {
            draft.scene != scene_id
                || draft.source != *source
                || draft.saved_recipe != saved_recipe
                || !targets.iter().any(|node| node.id == draft.terrain)
        }) {
            state.draft = Some(CaveDraft {
                scene: scene_id,
                source: source.clone(),
                terrain: first.id,
                recipe: saved_recipe
                    .clone()
                    .unwrap_or_else(|| world_recipe(recipe, source_position(source))),
                saved_recipe,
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
        if before != draft.terrain {
            draft.origin = tile_center(terrain);
            state.preview = None;
            state.message.clear();
        }
        if let Some(anchor) = bound_targets.first() {
            ui.small(format!("Committed passage anchored to {}", anchor.name));
        }
        ui.horizontal_wrapped(|ui| {
            if !recipe.passages.is_empty()
                && ui.button("Use source waypoints at rock position").clicked()
            {
                draft.recipe.passages = world_recipe(recipe, source_position(source)).passages;
            }
            if draft.saved_recipe.is_some() && ui.button("Use source rock settings").clicked() {
                draft.recipe = RockRecipe {
                    passages: std::mem::take(&mut draft.recipe.passages),
                    ..recipe.clone()
                };
            }
        });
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
                            "Terrain shell preview · {} affected tiles · {} triangles",
                            proposal.meshes.len(),
                            proposal
                                .meshes
                                .values()
                                .map(|mesh| mesh.indices.len() / 3)
                                .sum::<usize>(),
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
                    .add_enabled(!bound_targets.is_empty(), egui::Button::new("Detach cave"))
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
            let worker_nodes = scene
                .nodes
                .iter()
                .filter(|(_, node)| {
                    matches!(
                        node.class_name.as_str(),
                        TERRAIN_RECIPE_CLASS | ROAD_CLASS | ROAD_CROSSING_CLASS
                    )
                })
                .map(|(&id, node)| (id, node.clone()))
                .collect::<BTreeMap<_, _>>();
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
                        &worker_nodes,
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
            match prepare_terrain_cave_edit(&scene.nodes, source.id, None) {
                Ok(prepared) => {
                    commit = Some(EditorCommand::Batch {
                        label: "Detach RockForge terrain cave".into(),
                        commands: prepared.commands,
                    });
                    state.preview = None;
                    state.message.clear();
                }
                Err(error) => state.message = error,
            }
        } else if apply && let Some(proposal) = state.preview.take() {
            commit = Some(proposal.command);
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

fn saved_cave_recipe(terrain: &IrNode, source: NodeId) -> Option<RockRecipe> {
    TerrainRockCaveBindings::from_node(terrain)
        .ok()?
        .caves
        .remove(&source)
}

fn cook_proposal(
    scene: usize,
    revision: (usize, u64),
    source: IrNode,
    target: IrNode,
    recipe: RockRecipe,
    nodes: &BTreeMap<NodeId, IrNode>,
) -> Result<CaveProposal, String> {
    let prepared = prepare_terrain_cave_edit(nodes, source.id, Some((target.id, &recipe)))?;
    let command = EditorCommand::Batch {
        label: "Apply RockForge terrain cave".into(),
        commands: prepared.commands,
    };
    let meshes = prepared
        .meshes
        .into_iter()
        .map(|(id, mesh)| (id, terrain_patch_mesh(mesh)))
        .collect();
    Ok(CaveProposal {
        scene,
        revision,
        source,
        target,
        recipe,
        command,
        meshes,
    })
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

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_ir::{
        rock_recipe::{RockFormation, RockOutput, RockPassageSpec},
        terrain_recipe::ROCK_TERRAIN_CAVES_PROPERTY,
    };

    #[test]
    fn saved_cave_draft_retains_passage_geology_and_weathering_seed() {
        let source = NodeId::new(1, 1).unwrap();
        let recipe = RockRecipe {
            output: RockOutput::Cave,
            weathering_seed: Some(140),
            passages: vec![RockPassageSpec {
                waypoints_m: vec![[-4.0, 0.2, 1.0], [4.0, 0.5, 1.0]],
                half_width_m: 0.8,
                headroom_m: 1.9,
                vault_rise_m: 0.2,
                flat_floor_allowance_m: 0.1,
            }],
            ..RockRecipe::preset(RockFormation::Limestone, 9.0, 3.4, 51)
        };
        let binding = TerrainRockCaveBindings {
            caves: [(source, recipe.clone())].into(),
        };
        let anchor = IrNode {
            id: NodeId::new(2, 1).unwrap(),
            name: "Limestone anchor".into(),
            class_name: TERRAIN_RECIPE_CLASS.into(),
            parent: None,
            instance_scene: None,
            properties: [(
                ROCK_TERRAIN_CAVES_PROPERTY.into(),
                binding.to_value().unwrap().unwrap(),
            )]
            .into(),
            groups: Vec::new(),
        };
        assert_eq!(saved_cave_recipe(&anchor, source), Some(recipe));
    }
}
