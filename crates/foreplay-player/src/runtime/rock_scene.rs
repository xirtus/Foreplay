// SPDX-License-Identifier: MPL-2.0
//! Cook saved RockForge assets once at player load and share the result between drawing and collision.

use std::collections::{BTreeMap, BTreeSet};

use bevy_math::{EulerRot, Mat4, Quat, Vec3};
use foreplay_ir::{
    IrNode, IrScene, IrValue, NodeId,
    rock_recipe::{
        ROCK_RECIPE_CLASS, ROCK_RECIPE_PROPERTY, RockOutput, RockRecipe, RockRecipeBinding,
    },
};
use foreplay_physics::{BodyType, RapierSpace3D, RigidBodyConfig3D, ShapeConfig3D};
use foreplay_render::{
    HardwareDrawItem3D, HardwareVertex3D, PerspectiveCamera3D,
    meshlet::{MeshletDag, build_meshlet_dag},
    rays_house::causal_matsynth::rock_material::{RockMaterial, RockMaterialMasks},
    weather_surface::history::{VertexFinish, vertex_pitch},
};
use foreplay_terrain::rockforge::cook_rock_asset_preview;

use super::{extract_bool_prop, extract_vec3_prop};

#[derive(Debug, Default)]
pub(super) struct RockScene {
    pub draws: BTreeMap<NodeId, HardwareDrawItem3D>,
    render_lods: BTreeMap<NodeId, MeshletDag>,
    last_slide: Option<(NodeId, Vec3)>,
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
            match cook_node(node, &binding.recipe).and_then(|draw| {
                let collision_enabled = extract_bool_prop(node, "collision_enabled")
                    .unwrap_or(binding.recipe.output != RockOutput::GravelPatch);
                if collision_enabled {
                    install_collider(physics, id, &draw)?;
                }
                Ok(draw)
            }) {
                Ok(draw) => {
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
                    rocks.draws.insert(id, draw);
                }
                Err(error) => rocks.diagnostics.push(format!("{}: {error}", node.name)),
            }
        }
        rocks
    }

    /// Integrate tangential travel only across consecutive hits on the same
    /// static stone. Repeated telemetry on idle frames contributes no wear.
    pub(super) fn record_slide(
        &mut self,
        scene: &mut IrScene,
        contact: Option<(NodeId, Vec3, Vec3)>,
        dt: f32,
    ) {
        let old = self.last_slide.take();
        let Some((id, at, n)) = contact else { return };
        if !at.is_finite() || !dt.is_finite() || dt <= 0.0 || dt > 0.25 {
            return;
        }
        let Some(normal) = n.try_normalize() else {
            return;
        };
        self.last_slide = Some((id, at));
        let Some((previous, from)) = old else { return };
        let delta = at - from;
        if previous != id || delta.length() > (dt * 12.0).min(1.0) {
            return;
        }
        let meters = (delta - normal * delta.dot(normal)).length();
        if meters < 0.0001 {
            return;
        }
        let Some(draw) = self.draws.get_mut(&id) else {
            return;
        };
        let Some(node) = scene.nodes.get_mut(&id) else {
            return;
        };
        let mut h = super::surface_history(node);
        let [wet, _, _, old_polish] = h.channels();
        // Tuned 50 m travel scale. Compose by remaining unpolished area.
        h.record(wet, 0.0, 0.0, -(-meters / 50.0).exp_m1());
        if super::write_surface_history(node, h) {
            draw.roughness = (draw.roughness - 0.19 * (h.channels()[3] - old_polish)).max(0.035);
        }
    }

    /// Both cooks commit world-space vertices. Bake on the visual copy only,
    /// before any camera-dependent meshlet cuts.
    pub(super) fn bake_contact(&self, receivers: &mut [HardwareDrawItem3D]) {
        if receivers.is_empty() {
            return;
        }
        let points = self
            .draws
            .values()
            .filter(|draw| draw.cast_shadows)
            .flat_map(|draw| draw.vertices.iter().map(|v| Vec3::from_array(v.position)));
        let Some(casters) = foreplay_render::weather_surface::history::ContactCasters::bake(points)
        else {
            return;
        };
        for draw in receivers
            .iter_mut()
            .filter(|d| d.model_matrix == Mat4::IDENTITY)
        {
            for v in &mut draw.vertices {
                let ao =
                    casters.visibility(Vec3::from_array(v.position), Vec3::from_array(v.normal));
                for c in &mut v.color[..3] {
                    *c *= ao;
                }
            }
        }
    }

    /// Keep the finest committed support for Rapier and choose only a visual cut per camera.
    pub fn draws_for_view(
        &self,
        camera: &PerspectiveCamera3D,
        viewport_height: u32,
    ) -> impl Iterator<Item = HardwareDrawItem3D> + '_ {
        let position = camera.position;
        let fov = camera.fov_y_radians;
        self.draws.iter().map(move |(id, draw)| {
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
            render
        })
    }
}

fn cook_node(node: &IrNode, recipe: &RockRecipe) -> Result<HardwareDrawItem3D, String> {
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
    let mut roughness_sum = 0.0;
    let history = super::surface_history(node);
    for piece in cook_rock_asset_preview(recipe)? {
        let start = vertices.len() as u32;
        let pitch = vertex_pitch(piece.mesh.vertices.len(), &piece.mesh.indices, |i| {
            piece.mesh.vertices[i].position
        });
        for (vertex, spacing) in piece.mesh.vertices.iter().zip(pitch) {
            let local = vertex.position + piece.world_offset;
            let surface = material.sample_filtered(local, RockMaterialMasks::from(vertex), spacing);
            let finish = history.finish(
                local,
                spacing,
                VertexFinish {
                    color: surface.albedo,
                    normal: vertex.normal,
                    roughness: surface.roughness,
                },
                surface.ao,
                surface.height_gradient,
            );
            roughness_sum += finish.roughness;
            vertices.push(HardwareVertex3D {
                position: (position + rotation * (local * scale)).to_array(),
                normal: (rotation * (finish.normal / scale))
                    .normalize_or(Vec3::Y)
                    .to_array(),
                color: [finish.color[0], finish.color[1], finish.color[2], 1.0],
                uv: [local.x, local.z],
                ..Default::default()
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
    let roughness = roughness_sum / vertices.len() as f32;
    Ok(HardwareDrawItem3D {
        vertices,
        indices,
        model_matrix: Mat4::IDENTITY,
        albedo_color: [1.0; 4],
        roughness,
        metallic: 0.0,
        emission: [0.0; 3],
        skin_palette_index: None,
        cast_shadows: extract_bool_prop(node, "cast_shadows").unwrap_or(true),
    })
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
        rock_recipe::{RockFormation, RockRecipe},
    };

    #[test]
    fn slide_polish_survives_reload_without_replaying_stationary_contacts() {
        let id = NodeId::new(1, 1).unwrap();
        let mut scene = IrScene::new("Wear");
        RockRecipeBinding {
            recipe: RockRecipe::default(),
        }
        .insert_command(id, "Stone".into())
        .unwrap()
        .apply(&mut scene)
        .unwrap();
        let mut rocks = RockScene::default();
        rocks.draws.insert(
            id,
            HardwareDrawItem3D::new_cube(1.0, Mat4::IDENTITY, [1.0; 4], 0.5, 0.0),
        );
        let hit = |x| Some((id, Vec3::X * x, Vec3::Y));
        rocks.record_slide(&mut scene, hit(0.0), 0.02);
        rocks.record_slide(&mut scene, hit(0.1), 0.02);
        let worn = rocks.draws[&id].roughness;
        assert!(worn < 0.5);
        rocks.record_slide(&mut scene, hit(0.1), 0.02);
        rocks.record_slide(&mut scene, hit(4.0), 0.02);
        assert_eq!(worn, rocks.draws[&id].roughness);
        let saved = IrScene::from_fscn_str(&scene.to_fscn_string()).unwrap();
        assert!(super::super::surface_history(&saved.nodes[&id]).channels()[3] > 0.0);
    }

    #[test]
    fn contact_uses_only_shadow_casting_geometry() {
        let mut rocks = RockScene::default();
        let id = NodeId::new(1, 1).unwrap();
        let mut caster = HardwareDrawItem3D::new_cube(1.0, Mat4::IDENTITY, [1.0; 4], 0.5, 0.0);
        caster.vertices.truncate(1);
        caster.vertices[0].position = [0.0, 0.08, 0.0];
        caster.cast_shadows = false;
        let mut receiver = caster.clone();
        receiver.vertices[0].position = [0.0; 3];
        receiver.vertices[0].normal = [0.0, 1.0, 0.0];
        receiver.vertices[0].color = [1.0; 4];
        rocks.draws.insert(id, caster);
        rocks.bake_contact(std::slice::from_mut(&mut receiver));
        assert_eq!(receiver.vertices[0].color, [1.0; 4]);
        rocks.draws.get_mut(&id).unwrap().cast_shadows = true;
        rocks.bake_contact(std::slice::from_mut(&mut receiver));
        assert!(receiver.vertices[0].color[0] < 1.0);
        assert_eq!(receiver.vertices[0].color[3], 1.0);
        assert_eq!(receiver.vertices[0].position, [0.0; 3]);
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
        let near_draw = rocks.draws_for_view(&near, 1440).next().unwrap();
        let far_draw = rocks.draws_for_view(&far, 1440).next().unwrap();
        assert!(far_draw.indices.len() < near_draw.indices.len());
        assert!(
            far_draw
                .indices
                .iter()
                .all(|&i| (i as usize) < far_draw.vertices.len())
        );
        let support = &rocks.draws[&id];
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
        let draw = &rocks.draws[&id];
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
