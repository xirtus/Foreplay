// SPDX-License-Identifier: MPL-2.0
//! Cook saved RockForge assets once at player load and share the result between drawing and collision.

use std::collections::{BTreeMap, BTreeSet};

use bevy_math::{EulerRot, Mat4, Quat, Vec3};
use foreplay_ir::{
    EditorCommand, IrNode, IrScene, IrValue, NodeId,
    rock_recipe::{
        ROCK_RECIPE_CLASS, ROCK_RECIPE_PROPERTY, RockOutput, RockRecipe, RockRecipeBinding,
    },
};
use foreplay_physics::{BodyType, RapierSpace3D, RigidBodyConfig3D, ShapeConfig3D};
use foreplay_render::{
    HardwareDrawItem3D, HardwareVertex3D, PerspectiveCamera3D,
    meshlet::{MeshletDag, build_meshlet_dag},
    rays_house::causal_matsynth::rock_material::{
        LiveRockMaterial, RockMaterial, RockMaterialMasks,
    },
};
use foreplay_terrain::rockforge::cook_rock_asset_preview;

use super::{extract_bool_prop, extract_vec3_prop};

#[derive(Debug, Default)]
pub(super) struct RockScene {
    pub draws: BTreeMap<NodeId, (HardwareDrawItem3D, LiveRockMaterial)>,
    render_lods: BTreeMap<NodeId, MeshletDag>,
    pub diagnostics: Vec<String>,
}

pub(super) fn is_rock(node: &IrNode) -> bool {
    node.class_name == ROCK_RECIPE_CLASS
        || node.properties.contains_key(ROCK_RECIPE_PROPERTY)
        || node.properties.contains_key("rock_archetype")
}

impl RockScene {
    pub fn load(
        scene: &IrScene,
        physics: &mut RapierSpace3D,
        bound_sources: &BTreeSet<NodeId>,
    ) -> Self {
        let mut rocks = Self::default();
        for (&id, node) in &scene.nodes {
            if !is_rock(node) || bound_sources.contains(&id) {
                continue;
            }
            let binding = match RockRecipeBinding::from_node(node) {
                Ok(binding) => binding,
                Err(error) => {
                    rocks.diagnostics.push(format!("{}: {error}", node.name));
                    continue;
                }
            };
            if matches!(
                binding.recipe.output,
                RockOutput::Cliff | RockOutput::Mountain
            ) && extract_bool_prop(node, "rock_world_source_only") == Some(true)
            {
                continue;
            }
            match cook_node(node, &binding.recipe).and_then(|(draw, material)| {
                let collision_enabled = extract_bool_prop(node, "collision_enabled")
                    .unwrap_or(binding.recipe.output != RockOutput::GravelPatch);
                if collision_enabled {
                    install_collider(physics, id, &draw)?;
                }
                Ok((draw, material))
            }) {
                Ok((draw, material)) => {
                    if draw.indices.len() >= 6_144
                        && !matches!(binding.recipe.output, RockOutput::Cave | RockOutput::Tunnel)
                    {
                        let positions: Vec<_> =
                            draw.vertices.iter().map(|vertex| vertex.position).collect();
                        let lod = build_meshlet_dag(&positions, &draw.indices);
                        if lod.max_lod_level > 0 && lod.verify_monotonic_error_invariant() {
                            rocks.render_lods.insert(id, lod);
                        }
                    }
                    rocks.draws.insert(id, (draw, material));
                }
                Err(error) => rocks.diagnostics.push(format!("{}: {error}", node.name)),
            }
        }
        rocks
    }

    /// Keep the finest committed support for Rapier and choose only a visual cut per camera.
    pub fn draws_for_view(
        &self,
        camera: &PerspectiveCamera3D,
        viewport_height: u32,
    ) -> impl Iterator<Item = (HardwareDrawItem3D, LiveRockMaterial)> + '_ {
        let position = camera.position;
        let fov = camera.fov_y_radians;
        self.draws.iter().map(move |(id, (draw, material))| {
            let mut render = draw.clone();
            if let Some(lods) = self.render_lods.get(id) {
                let cut = lods.select_lod_cut(position, fov, viewport_height as f32, 0.8);
                if !cut.is_empty() {
                    render.indices = cut
                        .into_iter()
                        .flat_map(|id| {
                            let meshlet = &lods.nodes[id as usize].meshlet;
                            meshlet.triangles.iter().flat_map(|triangle| {
                                triangle.map(|index| meshlet.vertices[index as usize])
                            })
                        })
                        .collect();
                }
            }
            (render, *material)
        })
    }
}

/// Cook an origin-centred preview through the player’s regular RockForge draw path.
pub fn cook_rock_preview_draw(
    recipe: &RockRecipe,
) -> Result<(HardwareDrawItem3D, LiveRockMaterial), String> {
    let id = NodeId::new(1, 1).expect("nonzero generation");
    let binding = RockRecipeBinding {
        recipe: recipe.clone(),
    };
    let EditorCommand::InsertNode { node } =
        binding.insert_command(id, "RockForge preview".into())?
    else {
        unreachable!("RockForge inserts a typed scene node");
    };
    cook_node(&node, recipe)
}

fn cook_node(
    node: &IrNode,
    recipe: &RockRecipe,
) -> Result<(HardwareDrawItem3D, LiveRockMaterial), String> {
    let material = RockMaterial::from_recipe(recipe);
    let position = extract_vec3_prop(node, "position").unwrap_or(Vec3::ZERO);
    let scale = extract_vec3_prop(node, "scale").unwrap_or(Vec3::ONE);
    let rotation = match node.properties.get("rotation") {
        Some(IrValue::Quat(value)) => {
            let rotation = Quat::from_array(*value);
            if !rotation.is_finite() || rotation.length_squared() <= 1e-8 {
                return Err("RockForge node rotation must be finite and nonzero".into());
            }
            rotation.normalize()
        }
        Some(IrValue::Vec3([x, y, z])) if x.is_finite() && y.is_finite() && z.is_finite() => {
            Quat::from_euler(EulerRot::XYZ, *x, *y, *z)
        }
        Some(_) => {
            return Err("RockForge node rotation must use a quaternion or Euler radians".into());
        }
        _ => Quat::IDENTITY,
    };
    if !position.is_finite() || !scale.is_finite() || scale.abs().min_element() < 1e-6 {
        return Err("RockForge node position and nonzero scale must be finite".into());
    }
    let mirrored = scale.x.signum() * scale.y.signum() * scale.z.signum() < 0.0;
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for piece in cook_rock_asset_preview(recipe)? {
        let start = vertices.len() as u32;
        for vertex in &piece.mesh.vertices {
            let local = vertex.position + piece.world_offset;
            let masks = RockMaterialMasks::from(vertex);
            let surface = material.sample(local, masks);
            vertices.push(HardwareVertex3D {
                position: (position + rotation * (local * scale)).to_array(),
                normal: (rotation * (vertex.normal / scale))
                    .normalize_or(Vec3::Y)
                    .to_array(),
                color: [surface.albedo[0], surface.albedo[1], surface.albedo[2], 1.0],
                uv: [local.x, local.z],
                joints: masks.packed(),
                weights: local.extend(1.0).to_array(),
            });
        }
        for triangle in piece.mesh.indices.chunks_exact(3) {
            let [a, b, c] = [triangle[0], triangle[1], triangle[2]].map(|index| start + index);
            indices.extend_from_slice(&if mirrored { [a, c, b] } else { [a, b, c] });
        }
    }
    if indices.is_empty()
        || vertices
            .iter()
            .any(|vertex| !Vec3::from_array(vertex.position).is_finite())
    {
        return Err("RockForge recipe returned empty or invalid world geometry".into());
    }
    let roughness = material.roughness;
    Ok((
        HardwareDrawItem3D {
            vertices,
            indices,
            model_matrix: Mat4::IDENTITY,
            albedo_color: [1.0; 4],
            roughness,
            metallic: 0.0,
            emission: [0.0; 3],
            skin_palette_index: None,
            cast_shadows: extract_bool_prop(node, "cast_shadows").unwrap_or(true),
        },
        material.live(),
    ))
}

fn install_collider(
    physics: &mut RapierSpace3D,
    id: NodeId,
    draw: &HardwareDrawItem3D,
) -> Result<(), String> {
    let vertices = draw
        .vertices
        .iter()
        .map(|v| Vec3::from_array(v.position))
        .collect();
    let indices = draw
        .indices
        .chunks_exact(3)
        .map(|tri| [tri[0], tri[1], tri[2]])
        .collect();
    physics.add_rigid_body(
        id,
        &RigidBodyConfig3D {
            body_type: BodyType::Fixed,
            mass: 0.0,
            ..Default::default()
        },
    );
    if physics
        .add_collider(
            id,
            ShapeConfig3D::TriMesh { vertices, indices },
            0.75,
            0.0,
            1,
            1,
        )
        .is_none()
    {
        physics.remove_rigid_body(id);
        return Err("Rapier declined the committed RockForge triangle mesh".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_ir::{
        EditorCommand,
        rock_recipe::{RockAttributeSplat, RockFormation, RockRecipe, RockSplatTarget},
    };

    #[test]
    fn rockforge_splat_draw_uses_the_resident_window_pipeline() {
        let mut scene = IrScene::new("Live attribute splat");
        let id = NodeId::new(1, 1).unwrap();
        RockRecipeBinding {
            recipe: RockRecipe {
                attribute_splats: vec![RockAttributeSplat {
                    target: RockSplatTarget::Moisture,
                    center_m: [0.0, 0.1, 0.30],
                    sigma_m: [0.4, 0.2, 0.5],
                    strength: 1.0,
                }],
                ..RockRecipe::default()
            },
        }
        .insert_command(id, "Wet rock".into())
        .unwrap()
        .apply(&mut scene)
        .unwrap();
        let floor = NodeId::new(2, 1).unwrap();
        scene.nodes.insert(
            floor,
            super::super::create_ir_node(floor, "Floor", "StaticBody3D"),
        );
        let mut player = super::super::PlayerRuntime::new(scene);
        if player.has_rockforge_draws() {
            player
                .render_rockforge_window(96, 72, true)
                .expect("resident MatSynth RockForge draw");
        }
    }

    #[test]
    fn rockforge_dense_draw_selects_fewer_triangles_at_distance_without_changing_support() {
        let id = NodeId::new(1, 1).unwrap();
        let mut recipe = RockRecipe::preset(RockFormation::BlockyGranite, 2.2, 1.3, 92);
        recipe.subdivisions = 28;
        let mut scene = IrScene::new("Rock cluster cut");
        RockRecipeBinding { recipe }
            .insert_command(id, "Rock".into())
            .unwrap()
            .apply(&mut scene)
            .unwrap();
        let mut physics = RapierSpace3D::new();
        let rocks = RockScene::load(&scene, &mut physics, &BTreeSet::new());
        assert!(rocks.diagnostics.is_empty());
        assert!(rocks.render_lods.contains_key(&id));
        let near = PerspectiveCamera3D::new(Vec3::new(0.0, 1.0, 1.5), 60.0, 1.0);
        let far = PerspectiveCamera3D::new(Vec3::new(0.0, 30.0, 1000.0), 60.0, 1.0);
        let near_draw = rocks.draws_for_view(&near, 1440).next().unwrap().0;
        let far_draw = rocks.draws_for_view(&far, 1440).next().unwrap().0;
        assert!(far_draw.indices.len() < near_draw.indices.len());
        assert!(
            far_draw
                .indices
                .iter()
                .all(|&i| (i as usize) < far_draw.vertices.len())
        );
        let support = &rocks.draws[&id].0;
        assert_eq!(support.indices.len(), 12 * 28 * 28 * 3);
        physics.step(1.0 / 60.0);
        let hit = physics
            .direct_state()
            .intersect_ray(Vec3::Y * 2.0, Vec3::NEG_Y * 2.0, 1, &[]);
        assert_eq!(hit.and_then(|h| h.body_id), Some(id));
    }

    #[test]
    fn rockforge_gravel_patches_render_without_a_collider_unless_authored() {
        let mut scene = IrScene::new("Gravel contact policy");
        let binding = RockRecipeBinding {
            recipe: RockRecipe {
                output: RockOutput::GravelPatch,
                fracture_count: Some(4),
                ..RockRecipe::preset(RockFormation::CrushedGravel, 1.0, 0.1, 52)
            },
        };
        let id = NodeId::new(1, 1).unwrap();
        binding
            .insert_command(id, "Gravel shoulder".into())
            .unwrap()
            .apply(&mut scene)
            .unwrap();
        let mut physics = RapierSpace3D::new();
        assert_eq!(
            RockScene::load(&scene, &mut physics, &BTreeSet::new())
                .draws
                .len(),
            1
        );
        assert!(physics.remove_rigid_body(id).is_none());
        scene
            .nodes
            .get_mut(&id)
            .unwrap()
            .properties
            .insert("collision_enabled".into(), IrValue::Bool(true));
        assert_eq!(
            RockScene::load(&scene, &mut physics, &BTreeSet::new())
                .draws
                .len(),
            1
        );
        assert!(physics.remove_rigid_body(id).is_some());
    }

    #[test]
    fn committed_scene_rock_uses_the_same_transformed_mesh_for_drawing_and_contact() {
        let id = NodeId::new(1, 1).unwrap();
        let binding = RockRecipeBinding {
            recipe: RockRecipe::preset(RockFormation::LayeredSandstone, 2.0, 2.0, 24),
        };
        let EditorCommand::InsertNode { mut node } =
            binding.insert_command(id, "Bank stone".into()).unwrap()
        else {
            unreachable!("insert_command must create a node");
        };
        node.properties
            .insert("position".into(), IrValue::Vec3([5.0, 0.0, 1.0]));
        node.properties
            .insert("scale".into(), IrValue::Vec3([1.0, 1.4, 0.7]));
        let mut scene = IrScene::new("Rock fixture");
        scene.nodes.insert(id, node);
        let mut physics = RapierSpace3D::new();
        let rocks = RockScene::load(&scene, &mut physics, &BTreeSet::new());
        assert!(rocks.diagnostics.is_empty(), "{:?}", rocks.diagnostics);
        assert_eq!(rocks.draws.len(), 1);
        physics.step(1.0 / 60.0);
        let draw = &rocks.draws[&id].0;
        let high = draw
            .indices
            .chunks_exact(3)
            .map(|triangle| {
                triangle
                    .iter()
                    .map(|&i| Vec3::from_array(draw.vertices[i as usize].position))
                    .sum::<Vec3>()
                    / 3.0
            })
            .max_by(|a, b| a.y.total_cmp(&b.y))
            .unwrap();
        let result = physics
            .direct_state()
            .intersect_ray(high + Vec3::Y * 2.0, high - Vec3::Y * 2.0, 1, &[])
            .unwrap();
        assert_eq!(result.body_id, Some(id));
        assert!((result.point.y - high.y).abs() < 0.01);
    }
}
