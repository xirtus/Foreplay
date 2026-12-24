// SPDX-License-Identifier: GPL-3.0-only
//! Preview and apply an authored cliff or ridge to a scene terrain tile.

use std::collections::BTreeMap;
use std::sync::mpsc::{Receiver, TryRecvError, channel};

use egui::{Color32, Rect, Sense, Ui, Vec2};
use foreplay_ir::rock_recipe::{RockRecipe, RockRecipeBinding};
use foreplay_ir::terrain_recipe::{
    ROCK_TERRAIN_GEOLOGY_PROPERTY, TERRAIN_RECIPE_CLASS, TerrainRecipeBinding,
};
use foreplay_ir::{EditorCommand, IrNode, IrValue, NodeId};
use foreplay_terrain::{cliffs::CliffSkirtConfig, rockforge::cook_rock_terrain_with_residual};

use crate::ForeplayEditorApp;

pub(crate) fn show_cluster(
    app: &mut ForeplayEditorApp,
    ui: &mut Ui,
    node: &IrNode,
    recipe: &RockRecipe,
) {
    use bevy_math::{Vec2, Vec3};
    use foreplay_ir::road::{ROAD_CLASS, RoadSpec};
    use foreplay_terrain::rockforge::{RockClusterSpec, RockGroundSample, plan_rock_cluster};

    ui.collapsing("Grounded cluster", |ui| {
        let key = ui.id().with(node.id);
        let origin = match node.properties.get("position") {
            Some(IrValue::Vec3([x, _, z])) => [*x, *z],
            _ => [0.0; 2],
        };
        let (mut anchor, mut fragments, mut embed) = ui.ctx().data_mut(|data| {
            data.get_temp::<([f32; 2], u8, f32)>(key).unwrap_or((
                [origin[0] + recipe.diameter_m * 1.75, origin[1]],
                4,
                0.30,
            ))
        });
        ui.horizontal(|ui| {
            ui.label("Anchor X / Z");
            for coordinate in &mut anchor {
                ui.add(
                    egui::DragValue::new(coordinate)
                        .range(-1_000_000.0..=1_000_000.0)
                        .speed(0.1)
                        .suffix(" m"),
                );
            }
        });
        ui.add(egui::Slider::new(&mut fragments, 1..=16).text("Fragments"));
        ui.add(egui::Slider::new(&mut embed, 0.0..=0.85).text("Buried fraction"));
        ui.ctx()
            .data_mut(|data| data.insert_temp(key, (anchor, fragments, embed)));
        if !ui.button("Place cluster").clicked() {
            return;
        }
        let scene = &app.session.tree.active_scene;
        let fields = scene
            .nodes
            .values()
            .filter_map(|node| {
                let terrain = TerrainRecipeBinding::from_node(node).ok()?.terrain;
                foreplay_terrain::HeightField::from_data(
                    terrain.width,
                    terrain.height,
                    Vec2::from_array(terrain.origin_xz_m),
                    terrain.cell_size_m,
                    terrain.heights_m,
                )
                .ok()
            })
            .collect::<Vec<_>>();
        let roads = scene
            .nodes
            .values()
            .filter(|node| node.class_name == ROAD_CLASS)
            .filter_map(|node| RoadSpec::from_node(node).ok())
            .collect::<Vec<_>>();
        let mut index = scene
            .nodes
            .keys()
            .map(|id| id.index)
            .max()
            .unwrap_or_default();
        let spec = RockClusterSpec {
            id: u64::from(index) + 1,
            anchor_xz_m: Vec2::from_array(anchor),
            fragments,
            embed_fraction: embed,
        };
        let cluster = plan_rock_cluster(
            recipe,
            spec,
            |point| {
                if fields.is_empty() {
                    return Some(RockGroundSample {
                        position: Vec3::new(point.x, 0.0, point.y),
                        normal: Vec3::Y,
                    });
                }
                let field = fields.iter().find(|field| {
                    point.cmpge(field.bounds_min).all() && point.cmple(field.bounds_max()).all()
                })?;
                Some(RockGroundSample {
                    position: Vec3::new(point.x, field.sample_bilinear(point), point.y),
                    normal: field.normal_at(point),
                })
            },
            |position, radius| {
                let point = Vec2::new(position.x, position.z);
                roads.iter().all(|road| {
                    road.points_m.windows(2).all(|pair| {
                        let a = Vec2::new(pair[0][0], pair[0][2]);
                        let b = Vec2::new(pair[1][0], pair[1][2]);
                        let delta = b - a;
                        let t = ((point - a).dot(delta) / delta.length_squared()).clamp(0.0, 1.0);
                        point.distance(a + delta * t)
                            >= road.half_width_m + road.shoulder_m + radius
                    })
                })
            },
        );
        let commands = cluster.and_then(|cluster| {
            if cluster.stones.is_empty() {
                return Err("Cluster anchor needs supporting ground clear of roads".into());
            }
            cluster
                .stones
                .into_iter()
                .map(|stone| {
                    index = index
                        .checked_add(1)
                        .ok_or("No cluster node IDs are available")?;
                    let id = NodeId::new(index, 1).ok_or("Invalid cluster node ID")?;
                    let binding = RockRecipeBinding {
                        recipe: stone.recipe,
                    };
                    let EditorCommand::InsertNode { mut node } =
                        binding.insert_command(id, format!("Cluster stone {index}"))?
                    else {
                        unreachable!("RockForge insertion produces an insert command")
                    };
                    node.properties.insert(
                        "position".into(),
                        IrValue::Vec3(stone.translation.to_array()),
                    );
                    node.properties
                        .insert("rotation".into(), IrValue::Quat(stone.rotation.to_array()));
                    node.properties.insert(
                        "rock_cluster_member".into(),
                        IrValue::String(stone.id.to_string()),
                    );
                    Ok(EditorCommand::InsertNode { node })
                })
                .collect::<Result<Vec<_>, String>>()
        });
        match commands {
            Ok(commands) => app.execute_command(EditorCommand::Batch {
                label: "Place grounded RockForge cluster".into(),
                commands,
            }),
            Err(error) => app.log(crate::LogLevel::Warn, error),
        }
    });
}

/// Scene preview of the approved terrain. Preserve the outer sample row when reducing large tiles.
pub(crate) fn committed_mesh(node: &IrNode) -> Option<foreplay_polyamour::TriangulatedMesh> {
    let approved = TerrainRecipeBinding::from_node(node).ok()?.terrain;
    terrain_mesh(&approved)
}

pub(crate) fn terrain_mesh(
    approved: &foreplay_ir::road::RoadTerrain,
) -> Option<foreplay_polyamour::TriangulatedMesh> {
    use bevy_math::{Vec2, Vec3};
    let field = foreplay_terrain::HeightField::from_data(
        approved.width,
        approved.height,
        Vec2::from_array(approved.origin_xz_m),
        approved.cell_size_m,
        approved.heights_m.clone(),
    )
    .ok()?;
    let axis = |samples: u32| {
        let last = samples - 1;
        let stride = last.div_ceil(256) as usize;
        (0..last)
            .step_by(stride)
            .chain(std::iter::once(last))
            .collect::<Vec<_>>()
    };
    let columns = axis(approved.width);
    let rows = axis(approved.height);
    let mut mesh = foreplay_polyamour::TriangulatedMesh::default();
    for &z in &rows {
        for &x in &columns {
            let u = x as f32 / (approved.width - 1) as f32;
            let v = z as f32 / (approved.height - 1) as f32;
            let position = field.bounds_min + Vec2::new(x as f32, z as f32) * approved.cell_size_m;
            mesh.positions
                .push(Vec3::new(position.x, field.get(x, z)?, position.y));
            mesh.normals.push(field.normal_at_cell(x, z));
            mesh.uvs.push([u, v]);
        }
    }
    let width = columns.len() as u32;
    for z in 0..rows.len() as u32 - 1 {
        for x in 0..width - 1 {
            let point = z * width + x;
            mesh.indices.extend([
                point,
                point + width,
                point + 1,
                point + 1,
                point + width,
                point + width + 1,
            ]);
        }
    }
    Some(mesh)
}

#[derive(Default)]
pub(crate) struct RockTerrainAuthoring {
    rock: Option<(usize, NodeId)>,
    terrain: Option<NodeId>,
    points: Vec<[f32; 3]>,
    job: Option<Receiver<Result<TerrainProposal, String>>>,
    proposal: Option<TerrainProposal>,
    status: String,
}

struct TerrainProposal {
    rock: (usize, NodeId),
    target: IrNode,
    recipe: RockRecipe,
    points: Vec<[f32; 3]>,
    binding: TerrainRecipeBinding,
    command: EditorCommand,
    changed_samples: usize,
    cliff_triangles: usize,
}

pub(crate) fn show(app: &mut ForeplayEditorApp, ui: &mut Ui, rock: &IrNode, recipe: &RockRecipe) {
    let rock_id = (app.open_scenes[app.active_scene_index].id, rock.id);
    let scene = &app.session.tree.active_scene;
    let targets: Vec<_> = scene
        .nodes
        .values()
        .filter(|node| node.class_name == TERRAIN_RECIPE_CLASS)
        .collect();
    let mut commit = None;
    ui.collapsing("Terrain placement", |ui| {
        let state = &mut app.rock_terrain;
        if state.rock != Some(rock_id) {
            state.rock = Some(rock_id);
            state.terrain = None;
            state.proposal = None;
            state.points.clear();
        }
        if targets.is_empty() {
            ui.label("Add an authored terrain tile to place this cliff or ridge in the scene.");
            return;
        }
        let before = state.terrain;
        if state
            .terrain
            .is_none_or(|id| !targets.iter().any(|node| node.id == id))
        {
            state.terrain = Some(targets[0].id);
        }
        let title = targets
            .iter()
            .find(|node| Some(node.id) == state.terrain)
            .map_or("Choose terrain", |node| node.name.as_str());
        egui::ComboBox::from_id_salt("rock_terrain_target")
            .selected_text(title)
            .show_ui(ui, |ui| {
                for target in &targets {
                    ui.selectable_value(&mut state.terrain, Some(target.id), &target.name);
                }
            });
        let Some(target) = state.terrain.and_then(|id| scene.nodes.get(&id)) else {
            return;
        };
        if before != state.terrain || state.points.is_empty() {
            match initial_points(target, rock.id) {
                Ok(points) => state.points = points,
                Err(error) => {
                    ui.colored_label(crate::theme::COLOR_ERROR_RED, error);
                    return;
                }
            }
        }
        super::rock_forge::edit_path(ui, &mut state.points);

        if let Some(receiver) = &state.job {
            let result = match receiver.try_recv() {
                Ok(result) => Some(result),
                Err(TryRecvError::Disconnected) => Some(Err("Terrain preview worker ended".into())),
                Err(TryRecvError::Empty) => None,
            };
            if let Some(result) = result {
                state.job = None;
                match result {
                    Ok(proposal) => {
                        state.status = format!(
                            "{} height samples changed · {} cliff triangles",
                            proposal.changed_samples, proposal.cliff_triangles
                        );
                        state.proposal = Some(proposal);
                    }
                    Err(error) => state.status = error,
                }
            }
        }

        let relevant = state.proposal.as_ref().filter(|proposal| {
            proposal.rock == rock_id
                && proposal.target == *target
                && proposal.recipe == *recipe
                && proposal.points == state.points
        });
        let conflict = relevant.and_then(|proposal| {
            scene.nodes.values().find(|other| {
                if other.id == target.id {
                    return false;
                }
                let terrain = match other.class_name.as_str() {
                    TERRAIN_RECIPE_CLASS => TerrainRecipeBinding::from_node(other)
                        .ok()
                        .map(|binding| binding.terrain),
                    foreplay_ir::road::ROAD_CLASS | foreplay_ir::road::ROAD_CROSSING_CLASS => {
                        foreplay_ir::road::RoadTerrain::from_node(other)
                            .ok()
                            .flatten()
                    }
                    _ => None,
                };
                terrain.is_some_and(|terrain| {
                    let accepted = &proposal.binding.terrain;
                    terrain != *accepted && accepted.overlaps_interior(&terrain)
                })
            })
        });
        let ready = relevant.is_some() && conflict.is_none();
        let (preview, apply) = ui
            .horizontal(|ui| {
                let preview = ui
                    .add_enabled(state.job.is_none(), egui::Button::new("Preview terrain"))
                    .clicked();
                let apply = ui
                    .add_enabled(ready, egui::Button::new("Apply to terrain"))
                    .clicked();
                (preview, apply)
            })
            .inner;
        if preview {
            let target = target.clone();
            let recipe = recipe.clone();
            let points = state.points.clone();
            let context = ui.ctx().clone();
            let (sender, receiver) = channel();
            state.proposal = None;
            match std::thread::Builder::new()
                .name("rockforge-terrain-preview".into())
                .spawn(move || {
                    let _ = sender.send(cook(rock_id, target, recipe, points));
                    context.request_repaint();
                }) {
                Ok(_) => {
                    state.status = "Cooking terrain…".into();
                    state.job = Some(receiver);
                }
                Err(error) => state.status = error.to_string(),
            }
        }
        if !state.status.is_empty() {
            ui.small(&state.status);
        }
        if let Some(conflict) = conflict {
            ui.colored_label(
                crate::theme::COLOR_ERROR_RED,
                format!("Terrain overlaps {}", conflict.name),
            );
        }
        if ready && let Some(proposal) = &state.proposal {
            draw_delta(ui, &proposal.binding, target);
        }
        if apply && let Some(proposal) = state.proposal.take() {
            commit = Some(EditorCommand::Batch {
                label: "Place RockForge on terrain".into(),
                commands: vec![
                    proposal.command,
                    EditorCommand::SetProperty {
                        node_id: rock.id,
                        key: "rock_world_source_only".into(),
                        old_value: rock.properties.get("rock_world_source_only").cloned(),
                        new_value: Some(IrValue::Bool(true)),
                    },
                ],
            });
        }
    });
    if let Some(command) = commit
        && app.session.tree.active_scene.nodes.get(&rock.id) == Some(rock)
    {
        app.execute_command(command);
    }
}

fn feature_id(rock: NodeId) -> String {
    format!("rockforge-{}-{}", rock.index, rock.generation)
}

fn initial_points(target: &IrNode, rock: NodeId) -> Result<Vec<[f32; 3]>, String> {
    use foreplay_ir::terrain_recipe::TerrainFeature;
    let binding = TerrainRecipeBinding::from_node(target)?;
    let id = feature_id(rock);
    if let Some(points) = binding
        .recipe
        .features
        .iter()
        .find_map(|feature| match feature {
            TerrainFeature::Ridge {
                id: feature_id,
                points_m,
                ..
            }
            | TerrainFeature::RockBreak {
                id: feature_id,
                points_m,
                ..
            } if *feature_id == id => Some(points_m.clone()),
            _ => None,
        })
    {
        return Ok(points);
    }
    let [x0, z0] = binding.source.origin_xz_m;
    let [x1, z1] = binding.source.bounds_max_xz_m();
    let z = (z0 + z1) * 0.5;
    let y = binding.terrain.heights_m[(binding.terrain.height as usize / 2)
        * binding.terrain.width as usize
        + binding.terrain.width as usize / 2];
    Ok(vec![
        [x0 + (x1 - x0) * 0.32, y, z],
        [x0 + (x1 - x0) * 0.68, y, z],
    ])
}

fn cook(
    rock: (usize, NodeId),
    target: IrNode,
    recipe: RockRecipe,
    points: Vec<[f32; 3]>,
) -> Result<TerrainProposal, String> {
    let before = TerrainRecipeBinding::from_node(&target)?;
    let id = feature_id(rock.1);
    let old_geology = target.properties.get(ROCK_TERRAIN_GEOLOGY_PROPERTY);
    let mut geology = match old_geology {
        Some(IrValue::Map(map)) => map.clone(),
        None => BTreeMap::new(),
        Some(_) => return Err("Terrain RockForge geology must be a map".into()),
    };
    let mut terrain_recipe = before.recipe;
    if geology.contains_key(&id) {
        terrain_recipe.features.retain(|feature| feature.id() != id);
    }
    let cooked = cook_rock_terrain_with_residual(
        &before.source,
        &terrain_recipe,
        id.clone(),
        points.clone(),
        &recipe,
        &CliffSkirtConfig::default(),
        before.residual_m.as_deref(),
    )
    .map_err(|error| error.to_string())?;
    let changed_samples = before
        .terrain
        .heights_m
        .iter()
        .zip(&cooked.terrain.terrain.heights_m)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let cliff_triangles = cooked
        .cliff_skirts
        .iter()
        .map(|skirt| skirt.indices.len() / 3)
        .sum();
    let binding = TerrainRecipeBinding {
        source: before.source,
        residual_m: before.residual_m,
        recipe: cooked.recipe,
        terrain: cooked.terrain.terrain,
    };
    geology.insert(
        id,
        RockRecipeBinding {
            recipe: recipe.clone(),
        }
        .to_value()?,
    );
    let command = EditorCommand::Batch {
        label: "Apply RockForge terrain".into(),
        commands: vec![
            binding.update_command(&target)?,
            EditorCommand::SetProperty {
                node_id: target.id,
                key: ROCK_TERRAIN_GEOLOGY_PROPERTY.into(),
                old_value: old_geology.cloned(),
                new_value: Some(IrValue::Map(geology)),
            },
        ],
    };
    Ok(TerrainProposal {
        rock,
        target,
        recipe,
        points,
        binding,
        command,
        changed_samples,
        cliff_triangles,
    })
}

fn draw_delta(ui: &mut Ui, proposal: &TerrainRecipeBinding, target: &IrNode) {
    let Ok(before) = TerrainRecipeBinding::from_node(target) else {
        return;
    };
    let width = proposal.terrain.width as usize;
    let height = proposal.terrain.height as usize;
    let points = [width.min(32), height.min(32)];
    let size = ui.available_width().min(160.0);
    let rect = ui.allocate_exact_size(Vec2::splat(size), Sense::hover()).0;
    let cell_size = Vec2::new(size / points[0] as f32, size / points[1] as f32);
    for z in 0..points[1] {
        for x in 0..points[0] {
            let index = (z * height / points[1]) * width + x * width / points[0];
            let delta = proposal.terrain.heights_m[index] - before.terrain.heights_m[index];
            let strength = (delta.abs() / proposal.recipe.max_delta_m.max(0.01)).min(1.0);
            let color = if delta < 0.0 {
                Color32::from_rgb(
                    27,
                    38 + (strength * 100.0) as u8,
                    47 + (strength * 140.0) as u8,
                )
            } else {
                Color32::from_rgb(
                    27 + (strength * 150.0) as u8,
                    38 + (strength * 70.0) as u8,
                    47,
                )
            };
            let p = rect.min + Vec2::new(x as f32 * cell_size.x, z as f32 * cell_size.y);
            ui.painter()
                .rect_filled(Rect::from_min_size(p, cell_size), 0.0, color);
        }
    }
}
