// SPDX-License-Identifier: MPL-2.0
//! Cooked understory chains and their shared native foliage pose palette.

use std::collections::BTreeMap;

use bevy_math::{Quat, Vec3};
use foreplay_ir::flora_patch::{FloraPatchKind, FloraPatchRecipe};

use crate::{
    flowers::{FlowerLod, FlowerOrgan, FlowerRecipe, FlowerSpecies, FlowerWind, grow_flower},
    grass::{GrassLod, GrassPatch, GrassPose, GrassSpecies, GrassVertex},
    hornbeam::{HornbeamWindBinding, HornbeamWindPose, gust_load},
    plant_lod::PlantSurfaceVertex,
};

const STATIONS: usize = 5;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PatchVertex {
    pub surface: PlantSurfaceVertex,
    pub binding: HornbeamWindBinding,
    pub uv: [f32; 2],
    pub plant_id: u32,
    pub organ_id: u32,
    pub is_petal: bool,
}

#[derive(Clone, Debug)]
struct PlantChain {
    stations: [Vec3; STATIONS],
    compliance: f32,
    flex: f32,
}

#[derive(Default, Debug)]
pub struct FloraPatchMesh {
    pub vertices: Vec<PatchVertex>,
    pub indices: Vec<u32>,
    pub grass_triangles: usize,
    pub flower_triangles: usize,
    rig: FloraPatchRig,
}

#[derive(Default, Debug, Clone)]
pub struct FloraPatchRig {
    chains: Vec<PlantChain>,
}

impl FloraPatchRig {
    #[must_use]
    pub fn joint_count(&self) -> usize {
        self.chains.len() * STATIONS
    }

    /// Append to the palette after the tree's transforms. All root stations are
    /// identity transforms. Parent poses advance the next inextensible span.
    pub fn append_pose(&self, wind: Vec3, time: f32, poses: &mut Vec<HornbeamWindPose>) {
        let direction = wind.normalize_or_zero();
        let strength = (wind.length() / 0.78).clamp(0.0, 2.0);
        for chain in &self.chains {
            let phase = chain.stations[0].dot(Vec3::new(0.42, 0.09, 0.26));
            let mut rotation = Quat::IDENTITY;
            let mut center = chain.stations[0];
            poses.push(HornbeamWindPose::from_pivot(rotation, center, center));
            for (i, span) in chain.stations.windows(2).enumerate() {
                let step = span[1] - span[0];
                let axis = step.normalize_or(Vec3::Y).cross(direction);
                let height = (i + 1) as f32 / (STATIONS - 1) as f32;
                let load = gust_load(
                    time - 0.14 * height,
                    phase + height * 0.22,
                    chain.compliance,
                );
                let angle = (load
                    * step.length()
                    * (0.85 + 0.98 * height)
                    * chain.flex
                    * chain.compliance
                    * strength
                    * axis.length())
                .clamp(-0.30, 0.30);
                let half = Quat::from_axis_angle(axis.normalize_or(Vec3::Z), angle * 0.5);
                center += rotation * (half * step);
                rotation = (rotation * half * half).normalize();
                poses.push(HornbeamWindPose::from_pivot(rotation, span[1], center));
            }
        }
    }
}

impl FloraPatchMesh {
    #[must_use]
    pub fn into_rig(self) -> FloraPatchRig {
        self.rig
    }

    fn add_chain(&mut self, stations: [Vec3; STATIONS], compliance: f32, flex: f32) -> u32 {
        let start = self.rig.joint_count() as u32;
        self.rig.chains.push(PlantChain {
            stations,
            compliance,
            flex,
        });
        start
    }
}

fn binding(start: u32, t: f32) -> HornbeamWindBinding {
    let along = t.clamp(0.0, 1.0) * (STATIONS - 1) as f32;
    let span = (along as u32).min((STATIONS - 2) as u32);
    HornbeamWindBinding {
        joints: [start + span, start + span + 1],
        weight: along - span as f32,
    }
}

fn grass_center(vertices: &[&GrassVertex], t: f32, scale: f32) -> Vec3 {
    let distance = |v: &&GrassVertex| (v.uv[1] - t).abs();
    let nearest = vertices.iter().map(distance).fold(f32::INFINITY, f32::min);
    let mut points = 0;
    let center = vertices
        .iter()
        .filter(|v| distance(v) <= nearest + 0.0001)
        .map(|v| {
            points += 1;
            Vec3::from(v.position)
        })
        .sum::<Vec3>();
    center * (scale / points.max(1) as f32)
}

/// The editor and the native player call the same rest-pose cook. Plant IDs
/// come from the saved patch and blade IDs from the grass grower.
#[must_use]
pub fn cook_flora_patch(recipe: &FloraPatchRecipe, origin: Vec3) -> FloraPatchMesh {
    let mut out = FloraPatchMesh::default();
    for plant in &recipe.members {
        let root = origin + Vec3::from(plant.offset_m);
        let base = out.vertices.len() as u32;
        match plant.kind {
            FloraPatchKind::RedFescue => {
                let grass = GrassPatch::grow(GrassSpecies::RedFescue, plant.seed);
                let mesh = grass.mesh(GrassLod::Near, GrassPose::default());
                let mut blades = BTreeMap::<u32, Vec<&GrassVertex>>::new();
                for v in &mesh.vertices {
                    blades.entry(v.blade_id).or_default().push(v);
                }
                let chains: BTreeMap<_, _> = blades
                    .into_iter()
                    .map(|(id, verts)| {
                        let points = std::array::from_fn(|i| {
                            root + grass_center(
                                &verts,
                                i as f32 / (STATIONS - 1) as f32,
                                plant.scale,
                            )
                        });
                        (id, out.add_chain(points, 1.0, plant.flex))
                    })
                    .collect();
                out.vertices
                    .extend(mesh.vertices.into_iter().map(|v| PatchVertex {
                        surface: PlantSurfaceVertex {
                            position: (root + Vec3::from(v.position) * plant.scale).to_array(),
                            normal: v.normal,
                            color: v.color,
                            transmission: v.translucency,
                        },
                        binding: binding(chains[&v.blade_id], v.uv[1]),
                        uv: v.uv,
                        plant_id: plant.id,
                        organ_id: v.blade_id,
                        is_petal: false,
                    }));
                out.grass_triangles += mesh.indices.len() / 3;
                out.indices
                    .extend(mesh.indices.into_iter().map(|i| i + base));
            }
            FloraPatchKind::WildGeranium => {
                let flower = grow_flower(&FlowerRecipe {
                    scale: plant.scale,
                    ..FlowerRecipe::new(FlowerSpecies::WildGeranium, plant.seed)
                });
                let mesh = flower.mesh(FlowerLod::Mid, FlowerWind::still());
                let Some((_, top)) = mesh.bounds() else {
                    continue;
                };
                let height = top.y.max(0.05);
                let points = std::array::from_fn(|i| {
                    root + Vec3::Y * height * i as f32 / (STATIONS - 1) as f32
                });
                let chain = out.add_chain(points, 0.75, plant.flex);
                out.flower_triangles += mesh.indices.len() / 3;
                out.indices
                    .extend(mesh.indices.into_iter().map(|i| i + base));
                out.vertices
                    .extend(mesh.vertices.into_iter().map(|v| PatchVertex {
                        surface: PlantSurfaceVertex {
                            position: (root + v.position).to_array(),
                            normal: v.normal.to_array(),
                            color: v.color,
                            transmission: v.transmission,
                        },
                        binding: binding(chain, v.position.y / height),
                        uv: v.uv,
                        plant_id: plant.id,
                        organ_id: v.organ as u32,
                        is_petal: v.organ == FlowerOrgan::Petal,
                    }));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hornbeam::{HornbeamLod, grow_hornbeam};
    use foreplay_ir::{
        flora_patch::{FloraLeafEdit, FloraPatchPlant},
        flora_recipe::FloraRecipe,
    };

    #[test]
    fn shared_pose_keeps_every_chain_root_and_stable_member_ids() {
        let recipe = FloraPatchRecipe::new(vec![
            FloraPatchPlant {
                id: 41,
                kind: FloraPatchKind::RedFescue,
                seed: 283,
                offset_m: [0.1, 0.0, 0.2],
                scale: 1.0,
                flex: 1.0,
            },
            FloraPatchPlant {
                id: 53,
                kind: FloraPatchKind::WildGeranium,
                seed: 91,
                offset_m: [0.3, 0.0, 0.0],
                scale: 1.0,
                flex: 1.0,
            },
        ])
        .unwrap();
        let cook = cook_flora_patch(&recipe, Vec3::ZERO);
        let copy = cook_flora_patch(&recipe, Vec3::ZERO);
        assert_eq!(cook.vertices, copy.vertices);
        assert_eq!(cook.indices, copy.indices);
        assert!(cook.grass_triangles > 0 && cook.flower_triangles > 0);
        let base = [HornbeamWindPose::from_pivot(Quat::IDENTITY, Vec3::ZERO, Vec3::ZERO); 2];
        let mut still = base.to_vec();
        let mut gust = base.to_vec();
        cook.rig.append_pose(Vec3::ZERO, 0.0, &mut still);
        cook.rig
            .append_pose(Vec3::new(0.65, 0.12, 0.35), 1.67, &mut gust);
        assert_eq!(&gust[..2], &base);
        assert!(
            still[2..]
                .iter()
                .zip(&gust[2..])
                .step_by(STATIONS)
                .all(|(a, b)| a == b)
        );
        assert_ne!(still, gust);
        assert_eq!(gust.len(), cook.rig.joint_count() + 2);
    }

    #[test]
    fn leaf_edit_is_replayed_before_tessellation_and_rejects_a_new_seed() {
        let recipe = FloraRecipe::rainline_hero();
        let mut tree = grow_hornbeam(&recipe).unwrap();
        let index = (0..tree.leaves.len())
            .find(|&i| tree.is_hero_leaf(i))
            .unwrap();
        let anchor = tree.leaf_anchor(index).unwrap();
        let initial = tree.leaf_mesh(index).unwrap();
        let edit = FloraLeafEdit {
            anchor,
            cup_delta: 0.21,
            twist_delta_rad: 0.14,
        };
        assert_eq!(tree.apply_leaf_edit(edit).unwrap(), index);
        let expected = tree.leaf_mesh(index).unwrap();
        assert_ne!(expected, initial);
        let _ = tree.mesh(HornbeamLod::Far);
        let mut fresh = grow_hornbeam(&recipe).unwrap();
        assert_eq!(fresh.apply_leaf_edit(edit).unwrap(), index);
        assert_eq!(fresh.leaf_mesh(index).unwrap(), expected);
        let mut compatible_recook = grow_hornbeam(&FloraRecipe {
            leaf_cup: 0.32,
            ..recipe
        })
        .unwrap();
        let before = compatible_recook.leaves[index].cup;
        assert_eq!(compatible_recook.apply_leaf_edit(edit).unwrap(), index);
        assert!((compatible_recook.leaves[index].cup - before - edit.cup_delta).abs() < 0.0001);

        let mut new_seed = grow_hornbeam(&FloraRecipe {
            seed: recipe.seed.wrapping_add(1),
            ..recipe
        })
        .unwrap();
        assert!(new_seed.apply_leaf_edit(edit).is_err());
    }
}
