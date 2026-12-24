// SPDX-License-Identifier: GPL-3.0-only
//! Shared, read-only preparation of a terrain cave edit for the editor and RPC.

use std::collections::{BTreeMap, BTreeSet};

use foreplay_ir::{
    EditorCommand, IrNode, NodeId,
    rock_recipe::RockRecipe,
    terrain_recipe::{TERRAIN_RECIPE_CLASS, TerrainRecipeBinding, TerrainRockCaveBindings},
};
use foreplay_terrain::{
    roads::authored::RoadPatchMesh,
    rockforge::{
        BoundCaveGroup, cave_tile_group, group_bound_caves, preview_bound_cave_group_in_scene,
        preview_bound_cave_in_scene,
    },
};

type SceneNodes = BTreeMap<NodeId, IrNode>;
type CavePlanError = (usize, NodeId, String);

struct Tile<'a> {
    node: &'a IrNode,
    terrain: TerrainRecipeBinding,
    caves: TerrainRockCaveBindings,
}

#[derive(Debug)]
pub struct PreparedTerrainCaveEdit {
    /// Tiles reached by the new route. Only the chosen anchor stores the recipe.
    pub terrain_node_ids: Vec<NodeId>,
    /// Includes recovered base surfaces if this edit vacates a tile.
    pub meshes: BTreeMap<NodeId, RoadPatchMesh>,
    pub commands: Vec<EditorCommand>,
}

fn tiles(nodes: &SceneNodes) -> Result<Vec<Tile<'_>>, String> {
    nodes
        .values()
        .filter(|node| node.class_name == TERRAIN_RECIPE_CLASS)
        .map(|node| {
            Ok(Tile {
                node,
                terrain: TerrainRecipeBinding::from_node(node)?,
                caves: TerrainRockCaveBindings::from_node(node)?,
            })
        })
        .collect()
}

fn plan_groups<'a>(tiles: &'a [Tile<'_>]) -> (Vec<BoundCaveGroup<'a>>, Vec<CavePlanError>) {
    let terrains: Vec<_> = tiles.iter().map(|tile| &tile.terrain.terrain).collect();
    group_bound_caves(
        &terrains,
        tiles.iter().enumerate().flat_map(|(index, tile)| {
            tile.caves
                .caves
                .iter()
                .map(move |(&id, recipe)| (index, id, recipe))
        }),
    )
}

fn cook_group(
    tiles: &[Tile<'_>],
    group: &BoundCaveGroup<'_>,
    nodes: &SceneNodes,
) -> Result<Vec<(NodeId, RoadPatchMesh)>, String> {
    let members: Vec<_> = group
        .tiles
        .iter()
        .map(|&index| &tiles[index].terrain)
        .collect();
    let caves: Vec<_> = group.caves.values().map(|&recipe| recipe.clone()).collect();
    let meshes = preview_bound_cave_group_in_scene(&members, &caves, nodes.values())?;
    Ok(group
        .tiles
        .iter()
        .map(|&index| tiles[index].node.id)
        .zip(meshes)
        .collect())
}

/// Cook accepted caves, including reached tiles without a recipe property.
pub fn committed_terrain_cave_meshes(nodes: &SceneNodes) -> BTreeMap<NodeId, RoadPatchMesh> {
    if !nodes.values().any(|node| {
        node.properties
            .contains_key(foreplay_ir::terrain_recipe::ROCK_TERRAIN_CAVES_PROPERTY)
    }) {
        return BTreeMap::new();
    }
    let Ok(tiles) = tiles(nodes) else {
        return BTreeMap::new();
    };
    let (groups, _) = plan_groups(&tiles);
    groups
        .iter()
        .filter_map(|group| cook_group(&tiles, group, nodes).ok())
        .flatten()
        .collect()
}

/// Stage and validate all terrain changes. The caller commits the returned commands as one batch.
pub fn prepare_terrain_cave_edit(
    nodes: &SceneNodes,
    source_id: NodeId,
    placement: Option<(NodeId, &RockRecipe)>,
) -> Result<PreparedTerrainCaveEdit, String> {
    let mut tiles = tiles(nodes)?;
    let (old_groups, _) = plan_groups(&tiles);
    let mut affected: BTreeSet<_> = old_groups
        .iter()
        .filter(|group| group.caves.contains_key(&source_id))
        .flat_map(|group| group.tiles.iter().copied())
        .collect();
    let mut terrain_node_ids = Vec::new();
    if let Some((anchor_id, recipe)) = placement {
        let anchor = tiles
            .iter()
            .position(|tile| tile.node.id == anchor_id)
            .ok_or("unknown RockForge anchor terrain tile")?;
        let terrains: Vec<_> = tiles.iter().map(|tile| &tile.terrain.terrain).collect();
        let members = cave_tile_group(&terrains, anchor, std::slice::from_ref(recipe))?;
        terrain_node_ids.extend(members.iter().map(|&index| tiles[index].node.id));
        affected.extend(members);
    }

    let mut commands = Vec::new();
    for (index, tile) in tiles.iter_mut().enumerate() {
        let previous = tile.caves.caves.remove(&source_id);
        let replacement = placement
            .filter(|(id, _)| *id == tile.node.id)
            .map(|(_, recipe)| recipe);
        if let Some(recipe) = replacement {
            tile.caves.caves.insert(source_id, recipe.clone());
        }
        if previous.as_ref() != replacement {
            commands.push(tile.caves.update_command(tile.node)?);
        }
        if previous.is_some() {
            affected.insert(index);
        }
    }

    let (groups, errors) = plan_groups(&tiles);
    if let Some((_, _, error)) = errors
        .into_iter()
        .find(|(index, _, _)| affected.contains(index))
    {
        return Err(error);
    }
    let mut meshes = BTreeMap::new();
    for group in groups
        .iter()
        .filter(|group| group.tiles.iter().any(|index| affected.contains(index)))
    {
        meshes.extend(cook_group(&tiles, group, nodes)?);
    }
    for index in affected {
        let tile = &tiles[index];
        if let std::collections::btree_map::Entry::Vacant(entry) = meshes.entry(tile.node.id) {
            entry.insert(preview_bound_cave_in_scene(
                &tile.terrain,
                &[],
                nodes.values(),
            )?);
        }
    }
    Ok(PreparedTerrainCaveEdit {
        terrain_node_ids,
        commands,
        meshes,
    })
}
