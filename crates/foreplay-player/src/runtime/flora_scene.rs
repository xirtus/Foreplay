//! Cook a saved WorldForge Flora specimen through the shared geometry path.

use bevy_math::{Mat4, Quat, Vec3};
use foreplay_flora::hornbeam::{HornbeamLod, HornbeamSurface, grow_hornbeam};
use foreplay_ir::flora_recipe::{FLORA_RECIPE_PROPERTY, FLORA_TREE_CLASS, FloraRecipe};
use foreplay_ir::{IrScene, IrValue, NodeId};
use foreplay_render::weather_surface::history::{SurfaceHistory, VertexFinish, vertex_pitch};
use foreplay_render::{HardwareDrawItem3D, HardwareVertex3D};
use std::collections::BTreeMap;

#[derive(Default)]
pub(super) struct FloraScene {
    entries: BTreeMap<NodeId, FloraDraw>,
}

struct FloraDraw {
    source: IrValue,
    history: SurfaceHistory,
    item: Option<HardwareDrawItem3D>,
}

impl FloraScene {
    pub(super) fn draws(&mut self, scene: &IrScene) -> Vec<HardwareDrawItem3D> {
        self.entries.retain(|id, _| {
            scene.nodes.get(id).is_some_and(|node| {
                is_flora(node) && node.properties.contains_key(FLORA_RECIPE_PROPERTY)
            })
        });
        let mut draws = Vec::new();
        for node in scene.nodes.values().filter(|node| is_flora(node)) {
            let Some(source) = node.properties.get(FLORA_RECIPE_PROPERTY) else {
                continue;
            };
            let draw = self
                .entries
                .entry(node.id)
                .or_insert_with(|| build(node, source));
            if draw.source != *source || draw.history != super::surface_history(node) {
                *draw = build(node, source);
            }
            if let Some(mut item) = draw.item.clone() {
                let position = super::extract_vec3_prop(node, "position").unwrap_or(Vec3::ZERO);
                let scale = super::extract_vec3_prop(node, "scale").unwrap_or(Vec3::ONE);
                let rotation = match node.properties.get("rotation") {
                    Some(IrValue::Quat(rotation)) => {
                        let rotation = Quat::from_array(*rotation);
                        if rotation.is_finite() && rotation.length_squared() > 1e-8 {
                            rotation.normalize()
                        } else {
                            Quat::IDENTITY
                        }
                    }
                    _ => Quat::IDENTITY,
                };
                item.model_matrix =
                    Mat4::from_scale_rotation_translation(scale, rotation, position);
                item.cast_shadows = super::extract_bool_prop(node, "cast_shadows").unwrap_or(true);
                draws.push(item);
            }
        }
        draws
    }
}

pub(super) fn is_flora(node: &foreplay_ir::IrNode) -> bool {
    node.class_name == FLORA_TREE_CLASS
}

fn build(node: &foreplay_ir::IrNode, source: &IrValue) -> FloraDraw {
    let history = super::surface_history(node);
    let item = match FloraRecipe::from_value(source).and_then(|recipe| {
        grow_hornbeam(&recipe)
            .map(|tree| (tree.mesh(HornbeamLod::Middle), recipe))
            .map_err(|error| error.to_string())
    }) {
        Ok((mut mesh, recipe)) => {
            // Only the trunk and branches receive the bark treatment. Keep
            // lamina transmission, vein colors and both faces unchanged.
            let spacing = vertex_pitch(mesh.vertices.len(), &mesh.indices, |i| {
                Vec3::from_array(mesh.vertices[i].position)
            });
            let mut roughness = 0.0;
            for (v, pitch) in mesh.vertices.iter_mut().zip(spacing) {
                if v.surface != HornbeamSurface::Bark {
                    roughness += 0.65;
                    continue;
                }
                let p = Vec3::from_array(v.position);
                let root = (1.0 - p.y.max(0.0) / (recipe.height_m * 0.06)).clamp(0.0, 1.0);
                let age = recipe.maturity * (1.0 - v.wind_weight.clamp(0.0, 1.0));
                let mut bark = history;
                bark.deposit(age * (1.0 - recipe.aridity) * (0.18 + 0.48 * root));
                let finish = bark.finish(
                    p,
                    pitch,
                    VertexFinish {
                        color: v.color,
                        normal: Vec3::from_array(v.normal),
                        roughness: 0.68,
                    },
                    1.0 - 0.72 * root * root,
                    Vec3::ZERO,
                );
                v.color = finish.color;
                roughness += finish.roughness;
            }
            let roughness = roughness / mesh.vertices.len().max(1) as f32;
            mesh.add_lamina_backfaces();
            Some(HardwareDrawItem3D {
                vertices: mesh
                    .vertices
                    .into_iter()
                    .map(|vertex| {
                        let [r, g, b] = vertex.preview_color();
                        HardwareVertex3D {
                            position: vertex.position,
                            normal: vertex.normal,
                            uv: vertex.uv,
                            color: [r, g, b, 1.0],
                            ..Default::default()
                        }
                    })
                    .collect(),
                indices: mesh.indices,
                model_matrix: Mat4::IDENTITY,
                albedo_color: [1.0; 4],
                roughness,
                metallic: 0.0,
                emission: [0.0; 3],
                skin_palette_index: None,
                cast_shadows: true,
            })
        }
        Err(error) => {
            eprintln!("Foreplay Flora node {}: {error}", node.name);
            None
        }
    };
    FloraDraw {
        source: source.clone(),
        history,
        item,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_ir::EditorCommand;

    #[test]
    fn surface_channels_round_trip_and_refuse_mistyped_properties() {
        let id = NodeId::new(1, 1).unwrap();
        let mut node = super::super::create_ir_node(id, "Hornbeam", FLORA_TREE_CLASS);
        node.properties
            .insert("position".into(), IrValue::Vec3([3.0, 2.0, 1.0]));
        let history = SurfaceHistory::new(0.25, 0.5, 0.125, 0.75);
        assert!(super::super::write_surface_history(&mut node, history));
        let mut scene = IrScene::default();
        EditorCommand::InsertNode { node }
            .apply(&mut scene)
            .unwrap();
        let mut saved = IrScene::from_fscn_str(&scene.to_fscn_string()).unwrap();
        let node = saved.nodes.get_mut(&id).unwrap();
        assert_eq!(super::super::surface_history(node), history);
        assert_eq!(node.properties["position"], IrValue::Vec3([3.0, 2.0, 1.0]));
        node.properties
            .insert("surface_stain".into(), IrValue::Bool(true));
        let before = node.properties.clone();
        assert!(!super::super::write_surface_history(
            node,
            SurfaceHistory::default()
        ));
        assert_eq!(before, node.properties);
    }

    #[test]
    fn saved_flora_tree_draws_geometry_and_refreshes_after_edit() {
        let id = NodeId::new(1, 1).unwrap();
        let mut node = super::super::create_ir_node(id, "Hornbeam", FLORA_TREE_CLASS);
        let recipe = FloraRecipe {
            height_m: 4.2,
            crown_radius_m: 2.5,
            ..FloraRecipe::default()
        };
        node.properties
            .insert(FLORA_RECIPE_PROPERTY.into(), recipe.to_value().unwrap());
        node.properties
            .insert("position".into(), IrValue::Vec3([1.0, 0.0, 2.0]));
        let mut scene = IrScene::default();
        EditorCommand::InsertNode { node }
            .apply(&mut scene)
            .unwrap();
        let mut scene = IrScene::from_fscn_str(&scene.to_fscn_string()).unwrap();
        let mut flora = FloraScene::default();
        let initial = flora.draws(&scene);
        assert_eq!(initial.len(), 1);
        assert!(initial[0].indices.len() > 36);
        assert_eq!(
            initial[0].model_matrix.transform_point3(Vec3::ZERO),
            Vec3::new(1.0, 0.0, 2.0)
        );
        scene
            .nodes
            .get_mut(&id)
            .unwrap()
            .properties
            .insert("surface_scorch".into(), IrValue::F64(0.9));
        let scorched = flora.draws(&scene);
        assert_eq!(initial[0].indices, scorched[0].indices);
        assert!(
            initial[0]
                .vertices
                .iter()
                .zip(&scorched[0].vertices)
                .all(|(a, b)| a.position == b.position)
        );
        assert!(
            initial[0]
                .vertices
                .iter()
                .zip(&scorched[0].vertices)
                .any(|(a, b)| a.color != b.color)
        );
        FloraRecipe {
            seed: 773,
            ..recipe
        }
        .update_command(&scene.nodes[&id])
        .unwrap()
        .apply(&mut scene)
        .unwrap();
        let edited = flora.draws(&scene);
        assert_eq!(edited.len(), 1);
        assert_ne!(
            initial[0].vertices[12].position,
            edited[0].vertices[12].position
        );
    }
}
