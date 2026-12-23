// SPDX-License-Identifier: MPL-2.0
//! Resolve accepted cave owners into non-overlapping terrain cook groups.

use std::collections::{BTreeMap, BTreeSet};

use foreplay_ir::{NodeId, road::RoadTerrain, rock_recipe::RockRecipe};

use super::bound_cave::cave_tile_group;

#[derive(Debug)]
pub struct BoundCaveGroup<'a> {
    pub tiles: Vec<usize>,
    pub caves: BTreeMap<NodeId, &'a RockRecipe>,
}

/// Cave recipes remain on their authoring tile. Merge every connected set that
/// shares a support tile so simultaneous openings are carved from one field.
pub fn group_bound_caves<'a>(
    terrains: &[&RoadTerrain],
    bindings: impl IntoIterator<Item = (usize, NodeId, &'a RockRecipe)>,
) -> (Vec<BoundCaveGroup<'a>>, Vec<(usize, NodeId, String)>) {
    let mut groups: Vec<(BTreeSet<usize>, BTreeMap<NodeId, &RockRecipe>)> = Vec::new();
    let mut sources = BTreeSet::new();
    let mut errors = Vec::new();
    for (anchor, id, recipe) in bindings {
        if sources.contains(&id) {
            errors.push((
                anchor,
                id,
                "RockForge source has more than one terrain owner".into(),
            ));
            continue;
        }
        let tiles = match cave_tile_group(terrains, anchor, std::slice::from_ref(recipe)) {
            Ok(tiles) => tiles,
            Err(error) => {
                errors.push((anchor, id, error));
                continue;
            }
        };
        sources.insert(id);
        let mut members = tiles.into_iter().collect::<BTreeSet<_>>();
        let mut caves = BTreeMap::from([(id, recipe)]);
        groups.retain_mut(|(existing, recipes)| {
            if members.is_disjoint(existing) {
                true
            } else {
                members.append(existing);
                caves.append(recipes);
                false
            }
        });
        groups.push((members, caves));
    }
    groups.sort_by_key(|(tiles, _)| tiles.first().copied());
    (
        groups
            .into_iter()
            .map(|(tiles, caves)| BoundCaveGroup {
                tiles: tiles.into_iter().collect(),
                caves,
            })
            .collect(),
        errors,
    )
}
