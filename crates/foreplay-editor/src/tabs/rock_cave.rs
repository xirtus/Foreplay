// SPDX-License-Identifier: GPL-3.0-only
//! Author terrain-bound cave routes and validate the carved surface before committing.

use std::sync::mpsc::{Receiver, TryRecvError, channel};
use std::{cell::RefCell, collections::BTreeMap, sync::Arc};

use egui::Ui;
use foreplay_ir::road::{ROAD_CLASS, ROAD_CROSSING_CLASS, RoadCrossingSpec, RoadTerrain};
use foreplay_ir::rock_recipe::RockRecipe;
use foreplay_ir::terrain_recipe::{
    ROCK_TERRAIN_CAVES_PROPERTY, TERRAIN_RECIPE_CLASS, TerrainRecipeBinding,
    TerrainRockCaveBindings,
};
use foreplay_ir::{EditorCommand, IrNode, IrValue, NodeId};
use foreplay_polyamour::TriangulatedMesh;
use foreplay_terrain::roads::{
    authored::RoadPatchMesh,
    scene::{SceneRoad, cook_scene_roads, read_surface_checkpoint},
};
use foreplay_terrain::rockforge::{
    BoundCaveGroup, carve_bound_terrain_tiles, group_bound_caves, roads_permit_cave_opening,
    terrain_permits_cave_opening,
};

use crate::ForeplayEditorApp;

#[derive(Default)]
pub(crate) struct RockCaveAuthoring {
    draft: Option<CaveDraft>,
    preview: Option<CaveProposal>,
    job: Option<Receiver<Result<CaveProposal, String>>>,
    message: String,
    preview_epoch: u64,
    committed: RefCell<Option<CommittedMeshes>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TerrainViewKey {
    scene: usize,
    revision: (usize, u64),
}

type TerrainMeshes = BTreeMap<NodeId, Arc<TriangulatedMesh>>;

struct CommittedMeshes {
    key: TerrainViewKey,
    meshes: TerrainMeshes,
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
    meshes: TerrainMeshes,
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
        let mut cached = self.committed.borrow_mut();
        if cached.as_ref().is_none_or(|cache| cache.key != key) {
            let nodes = &app.session.tree.active_scene.nodes;
            let meshes = if nodes.values().any(|node| {
                node.class_name == TERRAIN_RECIPE_CLASS
                    && node.properties.contains_key(ROCK_TERRAIN_CAVES_PROPERTY)
            }) {
                let tiles = scene_tiles(nodes.values());
                let (groups, _) = planned_groups(&tiles);
                let nodes = nodes.values().collect::<Vec<_>>();
                groups
                    .iter()
                    .filter_map(|group| cook_group(&tiles, group, &nodes).ok())
                    .flatten()
                    .collect()
            } else {
                BTreeMap::new()
            };
            *cached = Some(CommittedMeshes { key, meshes });
        }
        cached
            .as_ref()?
            .meshes
            .get(&node.id)
            .map(|mesh| (**mesh).clone())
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
            .map(|mesh| (**mesh).clone())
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
                            "Terrain shell preview · {} tiles · {} triangles",
                            proposal.meshes.len(),
                            proposal
                                .meshes
                                .values()
                                .map(|mesh| mesh.indices.len() / 3)
                                .sum::<usize>()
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
            let worker_nodes = scene
                .nodes
                .values()
                .filter(|node| {
                    matches!(
                        node.class_name.as_str(),
                        TERRAIN_RECIPE_CLASS | ROAD_CLASS | ROAD_CROSSING_CLASS
                    )
                })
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
    nodes: &[IrNode],
) -> Result<CaveProposal, String> {
    let mut bindings = TerrainRockCaveBindings::from_node(&target)?;
    bindings.caves.insert(source.id, recipe.clone());
    let command = bindings.update_command(&target)?;
    let mut tiles = scene_tiles(nodes.iter());
    let anchor = tiles
        .iter()
        .position(|tile| tile.id == target.id)
        .ok_or("selected terrain has no valid accepted binding")?;
    let (old_groups, _) = planned_groups(&tiles);
    let old_tiles = old_groups
        .iter()
        .find(|group| group.caves.contains_key(&source.id))
        .map(|group| group.tiles.clone())
        .unwrap_or_default();

    // Preview the resulting scene as a move, with one owner and one instance of the source.
    for tile in &mut tiles {
        tile.caves.remove(&source.id);
    }
    tiles[anchor].caves.insert(source.id, recipe.clone());
    let (groups, errors) = planned_groups(&tiles);
    if let Some((_, _, error)) = errors.into_iter().find(|(_, id, _)| *id == source.id) {
        return Err(error);
    }
    let group = groups
        .iter()
        .find(|group| group.caves.contains_key(&source.id))
        .ok_or("RockForge found no affected terrain tiles")?;
    let nodes = nodes.iter().collect::<Vec<_>>();
    let mut meshes = cook_group(&tiles, group, &nodes)?;
    for sibling in &groups {
        if sibling.caves.contains_key(&source.id) {
            continue;
        }
        if sibling.tiles.iter().any(|tile| old_tiles.contains(tile)) {
            meshes.extend(cook_group(&tiles, sibling, &nodes)?);
        }
    }

    // A route edit can vacate tiles. Show their recovered base surfaces until the commit.
    for index in old_tiles {
        let tile = &tiles[index];
        if let std::collections::btree_map::Entry::Vacant(entry) = meshes.entry(tile.id) {
            let surface = cook_tile_surface(&tile.binding, &nodes)?;
            entry.insert(Arc::new(terrain_patch_mesh(surface.mesh)));
        }
    }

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

struct SceneTerrainTile {
    id: NodeId,
    binding: TerrainRecipeBinding,
    caves: BTreeMap<NodeId, RockRecipe>,
}

fn scene_tiles<'a>(nodes: impl Iterator<Item = &'a IrNode>) -> Vec<SceneTerrainTile> {
    nodes
        .filter(|node| node.class_name == TERRAIN_RECIPE_CLASS)
        .filter_map(|node| {
            Some(SceneTerrainTile {
                id: node.id,
                binding: TerrainRecipeBinding::from_node(node).ok()?,
                caves: TerrainRockCaveBindings::from_node(node)
                    .unwrap_or_default()
                    .caves,
            })
        })
        .collect()
}

fn planned_groups(
    tiles: &[SceneTerrainTile],
) -> (Vec<BoundCaveGroup<'_>>, Vec<(usize, NodeId, String)>) {
    let terrains = tiles
        .iter()
        .map(|tile| &tile.binding.terrain)
        .collect::<Vec<_>>();
    group_bound_caves(
        &terrains,
        tiles.iter().enumerate().flat_map(|(index, tile)| {
            tile.caves
                .iter()
                .map(move |(&source, recipe)| (index, source, recipe))
        }),
    )
}

fn cook_group(
    tiles: &[SceneTerrainTile],
    group: &BoundCaveGroup<'_>,
    nodes: &[&IrNode],
) -> Result<TerrainMeshes, String> {
    let surfaces = group
        .tiles
        .iter()
        .map(|&index| cook_tile_surface(&tiles[index].binding, nodes))
        .collect::<Result<Vec<_>, _>>()?;
    let base_meshes = surfaces
        .iter()
        .map(|surface| &surface.mesh)
        .collect::<Vec<_>>();
    let caves = group
        .caves
        .values()
        .map(|recipe| (*recipe).clone())
        .collect::<Vec<_>>();
    let carved = carve_bound_terrain_tiles(&base_meshes, &caves, |point| {
        group.tiles.iter().zip(&surfaces).all(|(&index, surface)| {
            let binding = &tiles[index].binding;
            terrain_permits_cave_opening(&binding.recipe, point)
                && roads_permit_cave_opening(
                    surface.roads.iter().map(|road| &road.spec),
                    &surface.crossings,
                    point,
                )
        })
    })?;
    Ok(group
        .tiles
        .iter()
        .zip(carved)
        .map(|(&index, mesh)| (tiles[index].id, Arc::new(terrain_patch_mesh(mesh))))
        .collect())
}

struct TileSurface {
    mesh: RoadPatchMesh,
    roads: Vec<SceneRoad>,
    crossings: Vec<RoadCrossingSpec>,
}

fn cook_tile_surface(
    terrain: &TerrainRecipeBinding,
    nodes: &[&IrNode],
) -> Result<TileSurface, String> {
    let mut roads = Vec::new();
    let mut crossings = Vec::new();
    let mut checkpoint = None;
    for node in nodes
        .iter()
        .copied()
        .filter(|node| matches!(node.class_name.as_str(), ROAD_CLASS | ROAD_CROSSING_CLASS))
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
    let base = cook_scene_roads(&terrain.terrain, &roads)?;
    let network = match checkpoint {
        Some(state) if roads.len() == 1 => state
            .deformed_network(&base)
            .map_err(|error| error.to_string())?,
        Some(_) => {
            return Err("a tile with persistent surface state supports one authored road".into());
        }
        None => base,
    };
    Ok(TileSurface {
        mesh: network.surface_mesh(),
        roads,
        crossings,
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

fn detach_command(target: &IrNode, source: NodeId) -> Result<EditorCommand, String> {
    let mut bindings = TerrainRockCaveBindings::from_node(target)?;
    bindings.caves.remove(&source);
    bindings.update_command(target)
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_ir::rock_recipe::{RockFormation, RockOutput, RockPassageSpec, RockRecipeBinding};
    use foreplay_ir::terrain_recipe::{TerrainFeature, TerrainRecipe};

    fn ridge_tile(x0: f32) -> TerrainRecipeBinding {
        let terrain = RoadTerrain {
            width: 13,
            height: 17,
            origin_xz_m: [x0, -4.0],
            cell_size_m: 0.5,
            heights_m: (0..17)
                .flat_map(|_| {
                    (0..13).map(move |x| (3.5 - (x0 + x as f32 * 0.5).abs()).clamp(0.0, 1.2) * 2.25)
                })
                .collect(),
        };
        TerrainRecipeBinding {
            recipe: TerrainRecipe {
                features: vec![TerrainFeature::ProtectedPad {
                    id: "ridge-overlook".into(),
                    center_xz_m: [x0 + 3.0, 2.8],
                    radius_m: 0.5,
                    elevation_m: 1.125,
                }],
                ..TerrainRecipe::default()
            },
            source: terrain.clone(),
            residual_m: None,
            terrain,
        }
    }

    #[test]
    fn rock_cave_preview_and_commit_share_both_tiles_with_one_owner() {
        let mut app = ForeplayEditorApp::new("Two-tile cave");
        let left = NodeId::new(1, 1).unwrap();
        let right = NodeId::new(2, 1).unwrap();
        let source = NodeId::new(3, 1).unwrap();
        for (id, x, name) in [(left, -6.0, "West"), (right, 0.0, "East")] {
            app.execute_command(ridge_tile(x).insert_command(id, name.into()).unwrap());
        }
        let recipe = RockRecipe {
            output: RockOutput::Tunnel,
            passages: vec![RockPassageSpec {
                waypoints_m: vec![[-4.0, 0.073, 0.1], [4.0, 0.073, 0.1]],
                half_width_m: 0.74,
                headroom_m: 1.8,
                vault_rise_m: 0.19,
                flat_floor_allowance_m: 0.11,
            }],
            ..RockRecipe::preset(RockFormation::Limestone, 9.0, 3.4, 51)
        };
        app.execute_command(
            RockRecipeBinding {
                recipe: recipe.clone(),
            }
            .insert_command(source, "Tunnel".into())
            .unwrap(),
        );

        let scene = &app.session.tree.active_scene;
        let proposal = cook_proposal(
            app.open_scenes[app.active_scene_index].id,
            scene_revision(&app),
            scene.nodes[&source].clone(),
            scene.nodes[&left].clone(),
            recipe.clone(),
            &scene.nodes.values().cloned().collect::<Vec<_>>(),
        )
        .unwrap();
        assert_eq!(
            proposal.meshes.keys().copied().collect::<Vec<_>>(),
            [left, right]
        );
        app.execute_command(proposal.command);
        let scene = &app.session.tree.active_scene;
        assert_eq!(
            TerrainRockCaveBindings::from_node(&scene.nodes[&left])
                .unwrap()
                .caves[&source],
            recipe,
        );
        assert!(
            TerrainRockCaveBindings::from_node(&scene.nodes[&right])
                .unwrap()
                .caves
                .is_empty()
        );
        for id in [left, right] {
            let mesh = app
                .rock_cave
                .committed_mesh(&app, &scene.nodes[&id])
                .unwrap();
            assert_eq!(mesh, *proposal.meshes[&id]);
        }

        let mut shortened = recipe;
        shortened.passages[0].waypoints_m[1][0] = -1.8;
        let preview = cook_proposal(
            app.open_scenes[app.active_scene_index].id,
            scene_revision(&app),
            scene.nodes[&source].clone(),
            scene.nodes[&left].clone(),
            shortened,
            &scene.nodes.values().cloned().collect::<Vec<_>>(),
        )
        .unwrap();
        let restored_right =
            terrain_patch_mesh(cook_tile_surface(&ridge_tile(0.0), &[]).unwrap().mesh);
        assert_eq!(*preview.meshes[&right], restored_right);
        assert_ne!(*preview.meshes[&left], *proposal.meshes[&left]);

        app.undo();
        for id in [left, right] {
            assert!(
                app.rock_cave
                    .committed_mesh(&app, &app.session.tree.active_scene.nodes[&id])
                    .is_none()
            );
        }
    }
}
