// SPDX-License-Identifier: GPL-3.0-only

use foreplay_editor::{ForeplayEditorApp, tabs::viewport_3d::resolve_node_tri_mesh};
use foreplay_ir::rock_recipe::{RockRecipe, RockRecipeBinding, RockWeathering};
use foreplay_ir::{IrScene, NodeId};
use foreplay_polyamour::rock_authoring::RockPreviewMesh;

#[test]
fn rock_recipe_uses_committed_preview_on_edit_undo_and_reopen() {
    let id = NodeId::new(1, 1).unwrap();
    let mut app = ForeplayEditorApp::new("RockForge fixture");
    let original = RockRecipeBinding::default();
    app.execute_command(original.insert_command(id, "Sandstone".into()).unwrap());
    let node = app.session.tree.active_scene.nodes[&id].clone();
    let original_preview = resolve_node_tri_mesh(&app, &node).unwrap();
    let edited = RockRecipeBinding {
        recipe: RockRecipe {
            diameter_m: 4.2,
            height_m: 2.8,
            weathering: vec![RockWeathering {
                azimuth_deg: 88.0,
                ..RockWeathering::default()
            }],
            ..original.recipe.clone()
        },
    };
    app.execute_command(edited.update_command(&node).unwrap());
    let active = &app.session.tree.active_scene;
    let new_preview = resolve_node_tri_mesh(&app, &active.nodes[&id]).unwrap();
    assert_ne!(new_preview.positions, original_preview.positions);
    let pieces = foreplay_terrain::rockforge::cook_rock_asset_preview(&edited.recipe).unwrap();
    let geometry = foreplay_polyamour::rock_authoring::assemble_rock_geometry(&pieces);
    assert_eq!(
        new_preview,
        RockPreviewMesh::from_cooked_geometry(&geometry).triangles
    );
    let reopened = IrScene::from_fscn_str(&active.to_fscn_string()).unwrap();
    assert_eq!(
        RockRecipeBinding::from_node(&reopened.nodes[&id]).unwrap(),
        edited
    );
    app.undo();
    assert_eq!(
        resolve_node_tri_mesh(&app, &app.session.tree.active_scene.nodes[&id]).unwrap(),
        original_preview
    );
    app.redo();
    assert_eq!(
        resolve_node_tri_mesh(&app, &app.session.tree.active_scene.nodes[&id]).unwrap(),
        new_preview
    );
}

#[test]
fn rock_cave_binding_updates_visible_terrain_and_undoes_as_one_edit() {
    use foreplay_ir::{
        IrError,
        road::RoadTerrain,
        rock_recipe::{RockFormation, RockOutput, RockPassageSpec},
        terrain_recipe::{
            TerrainFeature, TerrainRecipe, TerrainRecipeBinding, TerrainRockCaveBindings,
        },
    };
    let terrain_id = NodeId::new(1, 1).unwrap();
    let cave_id = NodeId::new(2, 1).unwrap();
    let field = RoadTerrain {
        width: 25,
        height: 17,
        origin_xz_m: [-6.0, -4.0],
        cell_size_m: 0.5,
        heights_m: (0..17)
            .flat_map(|_| {
                (0..25).map(|x| (3.5 - (x as f32 * 0.5 - 6.0).abs()).clamp(0.0, 1.2) * 2.25)
            })
            .collect(),
    };
    let tile = TerrainRecipeBinding {
        recipe: TerrainRecipe {
            features: vec![TerrainFeature::ProtectedPad {
                id: "ridge-overlook".into(),
                center_xz_m: [0.0, 2.8],
                radius_m: 0.5,
                elevation_m: 2.7,
            }],
            ..TerrainRecipe::default()
        },
        source: field.clone(),
        residual_m: None,
        terrain: field,
    };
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
    let mut app = ForeplayEditorApp::new("Terrain tunnel fixture");
    app.execute_command(tile.insert_command(terrain_id, "Ridge".into()).unwrap());
    app.execute_command(
        RockRecipeBinding {
            recipe: recipe.clone(),
        }
        .insert_command(cave_id, "Ridge tunnel".into())
        .unwrap(),
    );
    let before = app.session.tree.active_scene.nodes[&terrain_id].clone();
    let uncut = resolve_node_tri_mesh(&app, &before).unwrap();
    let mut bindings = TerrainRockCaveBindings::default();
    bindings.caves.insert(cave_id, recipe);
    let command = bindings.update_command(&before).unwrap();
    app.execute_command(command.clone());
    let scene = &app.session.tree.active_scene;
    let bound = &scene.nodes[&terrain_id];
    assert_eq!(TerrainRockCaveBindings::from_node(bound).unwrap(), bindings);
    assert!(matches!(
        command.apply(&mut scene.clone()),
        Err(IrError::InvalidTerrainRecipe(_))
    ));
    let tunneled = resolve_node_tri_mesh(&app, bound).unwrap();
    assert_ne!(tunneled.indices, uncut.indices);
    let reopened = IrScene::from_fscn_str(&scene.to_fscn_string()).unwrap();
    assert_eq!(
        TerrainRockCaveBindings::from_node(&reopened.nodes[&terrain_id]).unwrap(),
        bindings
    );
    app.undo();
    let undone = &app.session.tree.active_scene.nodes[&terrain_id];
    assert_eq!(undone, &before);
    assert_eq!(resolve_node_tri_mesh(&app, undone).unwrap(), uncut);
    app.redo();
    let redone = &app.session.tree.active_scene.nodes[&terrain_id];
    assert_eq!(resolve_node_tri_mesh(&app, redone).unwrap(), tunneled);
    app.execute_command(
        TerrainRockCaveBindings::default()
            .update_command(redone)
            .unwrap(),
    );
    assert_eq!(
        resolve_node_tri_mesh(&app, &app.session.tree.active_scene.nodes[&terrain_id]).unwrap(),
        uncut
    );
}

#[test]
fn terrain_cave_viewport_reopens_both_tiles_from_one_anchor() {
    use foreplay_harness::terrain_cave_authoring::prepare_terrain_cave_edit;
    use foreplay_ir::{
        EditorCommand,
        road::RoadTerrain,
        rock_recipe::{RockFormation, RockOutput, RockPassageSpec},
        terrain_recipe::{
            TerrainFeature, TerrainRecipe, TerrainRecipeBinding, TerrainRockCaveBindings,
        },
    };

    let west = NodeId::new(1, 1).unwrap();
    let east = NodeId::new(2, 1).unwrap();
    let source = NodeId::new(3, 1).unwrap();
    let mut app = ForeplayEditorApp::new("Limestone seam editor");
    for (id, origin, name) in [(west, -6.0f32, "West ridge"), (east, 0.0, "East ridge")] {
        let field = RoadTerrain {
            width: 13,
            height: 17,
            origin_xz_m: [origin, -4.0],
            cell_size_m: 0.5,
            heights_m: (0..17)
                .flat_map(|_| {
                    (0..13).map(move |x| {
                        (3.5 - (origin + x as f32 * 0.5).abs()).clamp(0.0, 1.2) * 2.25
                    })
                })
                .collect(),
        };
        let binding = TerrainRecipeBinding {
            recipe: TerrainRecipe {
                features: vec![TerrainFeature::ProtectedPad {
                    id: "ridge-overlook".into(),
                    center_xz_m: [origin + 3.0, 2.8],
                    radius_m: 0.5,
                    elevation_m: 1.125,
                }],
                ..Default::default()
            },
            source: field.clone(),
            terrain: field,
            residual_m: None,
        };
        app.execute_command(binding.insert_command(id, name.into()).unwrap());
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
        (RockRecipeBinding {
            recipe: recipe.clone(),
        })
        .insert_command(source, "Tunnel".into())
        .unwrap(),
    );
    let before = app.session.tree.active_scene.clone();
    let preview = prepare_terrain_cave_edit(&before.nodes, source, Some((west, &recipe))).unwrap();
    assert_eq!(preview.terrain_node_ids, [west, east]);
    app.execute_command(EditorCommand::Batch {
        label: "Apply RockForge terrain cave".into(),
        commands: preview.commands,
    });

    let saved = app.session.tree.active_scene.to_fscn_string();
    let reopened = ForeplayEditorApp::from_scene(IrScene::from_fscn_str(&saved).unwrap(), None);
    assert!(
        TerrainRockCaveBindings::from_node(&reopened.session.tree.active_scene.nodes[&east])
            .unwrap()
            .caves
            .is_empty()
    );
    for id in [west, east] {
        let rendered =
            resolve_node_tri_mesh(&reopened, &reopened.session.tree.active_scene.nodes[&id])
                .unwrap();
        assert_eq!(rendered.indices, preview.meshes[&id].triangle_indices);
        assert!(
            rendered
                .positions
                .iter()
                .map(|point| point.to_array())
                .eq(preview.meshes[&id].positions_m.iter().copied())
        );
    }
    app.undo();
    assert_eq!(app.session.tree.active_scene, before);
}
