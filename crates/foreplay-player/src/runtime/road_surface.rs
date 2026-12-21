// SPDX-License-Identifier: MPL-2.0
//! Native player meshes and Rapier support from authored terrain and road cooks.

use std::collections::{BTreeMap, BTreeSet};

use crate::road_neptune::{RoadNeptuneGridSnapshot, RoadNeptuneReceiver};
use bevy_math::{Mat4, Vec2, Vec3};
use foreplay_core::rock_forge::RockBedding;
use foreplay_ir::{
    IrNode, IrScene, IrValue, NodeId,
    road::{
        ROAD_CLASS, ROAD_CROSSING_CLASS, ROAD_MARKINGS_PROPERTY, ROAD_NEPTUNE_STATE_PROPERTY,
        RoadCrossingSpec, RoadMaterial, RoadTerrain,
    },
    rock_recipe::{RockRecipe, RockRecipeBinding},
    terrain_recipe::{
        ROCK_TERRAIN_GEOLOGY_PROPERTY, TERRAIN_RECIPE_CLASS, TerrainFeature, TerrainRecipe,
        TerrainRecipeBinding, TerrainRockCaveBindings,
    },
};
use foreplay_physics::{BodyType, RapierSpace3D, RigidBodyConfig3D, ShapeConfig3D};
use foreplay_render::rays_house::causal_matsynth::rock_material::{
    RockMaterial, RockMaterialMasks,
};
use foreplay_render::{HardwareDrawItem3D, HardwareVertex3D};
use foreplay_terrain::{
    field::RoadsideField,
    roads::{
        authored::RoadPatchMesh,
        crossing::{CookedRoadCrossing, RoadCrossingError, cook_scene_crossing},
        scene::{SceneRoad, cook_scene_roads, read_surface_checkpoint},
        surface_state::RoadSurfaceState,
    },
    roadside::RoadsideEcologyOutput,
    rockforge::{
        carve_bound_terrain_tiles, group_bound_caves, roads_permit_cave_opening,
        terrain_permits_cave_opening,
    },
};

#[derive(Default)]
pub(super) struct RoadScene {
    pub(super) draws: Vec<HardwareDrawItem3D>,
    pub(super) diagnostics: Vec<String>,
    pub(super) cave_sources: BTreeSet<NodeId>,
    pub(super) cave_support_triangles: BTreeMap<NodeId, usize>,
    receivers: Vec<RoadNeptuneReceiver>,
}

struct CookedTile {
    binding: BoundTile,
    owner: NodeId,
    mesh: RoadPatchMesh,
    mask: RoadsideField,
    ecology: RoadsideEcologyOutput,
    materials: Vec<Option<(RoadMaterial, f32)>>,
    crossings: Vec<(NodeId, Result<CookedRoadCrossing, RoadCrossingError>)>,
    lane_paint: Vec<HardwareDrawItem3D>,
    checkpoint: Option<RoadSurfaceState>,
    receiver: Option<RoadNeptuneReceiver>,
    cave_geology: Vec<TerrainRockPaint>,
    cave_installed: bool,
}

struct BoundTile {
    terrain: RoadTerrain,
    roads: Vec<SceneRoad>,
    crossings: Vec<(NodeId, RoadCrossingSpec)>,
    recipe: Option<NodeId>,
    terrain_recipe: Option<TerrainRecipe>,
    caves: TerrainRockCaveBindings,
    geology: Vec<TerrainRockPaint>,
}

impl BoundTile {
    fn permits_cave_opening(&self, point: Vec2) -> bool {
        self.terrain_recipe
            .as_ref()
            .is_none_or(|recipe| terrain_permits_cave_opening(recipe, point))
            && roads_permit_cave_opening(
                self.roads.iter().map(|road| &road.spec),
                self.crossings.iter().map(|(_, crossing)| crossing),
                point,
            )
    }
}

struct TerrainRockPaint {
    bedding: RockBedding,
    material: RockMaterial,
    path: Vec<Vec2>,
    half_width_m: f32,
    bounds_min: Vec2,
    bounds_max: Vec2,
}

impl TerrainRockPaint {
    fn new(recipe: &RockRecipe, points_m: &[[f32; 3]], half_width_m: f32) -> Self {
        let path: Vec<_> = points_m
            .iter()
            .map(|point| Vec2::new(point[0], point[2]))
            .collect();
        let bounds_min = path
            .iter()
            .copied()
            .fold(Vec2::splat(f32::INFINITY), Vec2::min)
            - Vec2::splat(half_width_m);
        let bounds_max = path
            .iter()
            .copied()
            .fold(Vec2::splat(f32::NEG_INFINITY), Vec2::max)
            + Vec2::splat(half_width_m);
        Self {
            bedding: RockBedding::from_recipe(recipe),
            material: RockMaterial::from_recipe(recipe),
            path,
            half_width_m,
            bounds_min,
            bounds_max,
        }
    }

    fn from_terrain_binding(
        node: &IrNode,
        binding: &TerrainRecipeBinding,
    ) -> Result<Vec<Self>, String> {
        let Some(value) = node.properties.get(ROCK_TERRAIN_GEOLOGY_PROPERTY) else {
            return Ok(Vec::new());
        };
        let IrValue::Map(geology) = value else {
            return Err("invalid RockForge terrain geology".into());
        };
        let mut paint = Vec::new();
        for feature in &binding.recipe.features {
            let Some(value) = geology.get(feature.id()) else {
                continue;
            };
            let (points_m, half_width_m) = match feature {
                TerrainFeature::Ridge {
                    points_m,
                    half_width_m,
                    ..
                }
                | TerrainFeature::RockBreak {
                    points_m,
                    half_width_m,
                    ..
                } => (points_m, *half_width_m),
                _ => continue,
            };
            let RockRecipeBinding { recipe } = RockRecipeBinding::from_value(value)?;
            paint.push(Self::new(&recipe, points_m, half_width_m));
        }
        Ok(paint)
    }

    fn weight(&self, point: Vec2) -> f32 {
        if !point.cmpge(self.bounds_min).all() || !point.cmple(self.bounds_max).all() {
            return 0.0;
        }
        let distance_squared = self
            .path
            .windows(2)
            .map(|edge| {
                let span = edge[1] - edge[0];
                let t =
                    (span.dot(point - edge[0]) / span.length_squared().max(1e-10)).clamp(0.0, 1.0);
                (edge[0] + span * t).distance_squared(point)
            })
            .fold(f32::INFINITY, f32::min);
        let t = (1.0 - distance_squared.sqrt() / self.half_width_m).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }

    fn color(&self, position: Vec3, normal: Vec3, wetness: f32) -> Vec3 {
        let strata = self.bedding.sample(position);
        Vec3::from_array(
            self.material
                .sample(
                    position,
                    RockMaterialMasks {
                        mineral: strata,
                        strata,
                        deposition: normal.y.clamp(0.0, 1.0) * 0.45,
                        crevice_ao: 0.75 + strata * 0.25,
                        fracture_age: 0.65,
                        moisture: wetness,
                        erosion: 1.0 - strata,
                    },
                )
                .albedo,
        )
    }
}

impl RoadScene {
    pub(super) fn load(scene: &IrScene, physics: &mut RapierSpace3D) -> Self {
        let mut loaded = Self::default();
        let mut tiles: Vec<BoundTile> = Vec::new();
        for node in scene
            .nodes
            .values()
            .filter(|node| matches!(node.class_name.as_str(), ROAD_CLASS | ROAD_CROSSING_CLASS))
        {
            let terrain = match RoadTerrain::from_node(node) {
                Ok(Some(terrain)) => terrain,
                Ok(None) => {
                    loaded.diagnostics.push(format!(
                        "{}: road requires a base terrain binding",
                        node.name
                    ));
                    continue;
                }
                Err(error) => {
                    loaded.diagnostics.push(format!("{}: {error}", node.name));
                    continue;
                }
            };
            let tile_index =
                if let Some(index) = tiles.iter().position(|tile| tile.terrain == terrain) {
                    index
                } else if tiles
                    .iter()
                    .any(|tile| tile.terrain.overlaps_interior(&terrain))
                {
                    loaded.diagnostics.push(format!(
                        "{}: overlapping base terrain tiles must share the same terrain binding",
                        node.name,
                    ));
                    continue;
                } else {
                    tiles.push(BoundTile {
                        terrain,
                        roads: Vec::new(),
                        crossings: Vec::new(),
                        recipe: None,
                        terrain_recipe: None,
                        caves: TerrainRockCaveBindings::default(),
                        geology: Vec::new(),
                    });
                    tiles.len() - 1
                };
            let tile = &mut tiles[tile_index];
            if node.class_name == ROAD_CLASS {
                match SceneRoad::from_node(node) {
                    Ok(road) => tile.roads.push(road),
                    Err(error) => loaded.diagnostics.push(format!("{}: {error}", node.name)),
                }
            } else {
                match RoadCrossingSpec::from_node(node) {
                    Ok(crossing) => tile.crossings.push((node.id, crossing)),
                    Err(error) => loaded.diagnostics.push(format!("{}: {error}", node.name)),
                }
            }
        }

        for node in scene
            .nodes
            .values()
            .filter(|node| node.class_name == TERRAIN_RECIPE_CLASS)
        {
            let binding = match TerrainRecipeBinding::from_node(node) {
                Ok(binding) => binding,
                Err(error) => {
                    loaded.diagnostics.push(format!("{}: {error}", node.name));
                    continue;
                }
            };
            let geology = match TerrainRockPaint::from_terrain_binding(node, &binding) {
                Ok(geology) => geology,
                Err(error) => {
                    loaded.diagnostics.push(format!("{}: {error}", node.name));
                    Vec::new()
                }
            };
            let caves = match TerrainRockCaveBindings::from_node(node) {
                Ok(caves) => caves,
                Err(error) => {
                    loaded.diagnostics.push(format!("{}: {error}", node.name));
                    TerrainRockCaveBindings::default()
                }
            };
            let terrain_recipe = Some(binding.recipe);
            let terrain = binding.terrain;
            if let Some(tile) = tiles.iter_mut().find(|tile| tile.terrain == terrain) {
                if tile.recipe.is_some() {
                    loaded
                        .diagnostics
                        .push(format!("{}: terrain already has a recipe owner", node.name));
                } else {
                    tile.recipe = Some(node.id);
                    tile.terrain_recipe = terrain_recipe;
                    tile.caves = caves;
                    tile.geology = geology;
                }
            } else if tiles
                .iter()
                .any(|tile| tile.terrain.overlaps_interior(&terrain))
            {
                loaded.diagnostics.push(format!(
                    "{}: cooked terrain overlaps a different terrain binding",
                    node.name
                ));
            } else {
                tiles.push(BoundTile {
                    terrain,
                    roads: Vec::new(),
                    crossings: Vec::new(),
                    recipe: Some(node.id),
                    terrain_recipe,
                    caves,
                    geology,
                });
            }
        }

        let scene_indices: std::collections::BTreeSet<_> =
            scene.nodes.keys().map(|id| id.index).collect();
        let mut spare_indices = (1..=u32::MAX)
            .rev()
            .filter(|index| !scene_indices.contains(index));
        let mut cooked = Vec::with_capacity(tiles.len());
        for tile in tiles {
            if tile.roads.is_empty() && tile.crossings.is_empty() && tile.recipe.is_none() {
                continue;
            }
            let owner = tile
                .roads
                .first()
                .map(|road| road.id)
                .or(tile.recipe)
                .or_else(|| spare_indices.next().and_then(|index| NodeId::new(index, 1)));
            let Some(owner) = owner else {
                loaded
                    .diagnostics
                    .push("could not allocate a separate terrain support ID".into());
                continue;
            };
            let checkpoint = tile.roads.iter().try_fold(None, |found, road| {
                let node = &scene.nodes[&road.id];
                match read_surface_checkpoint(node)? {
                    Some(state) if tile.roads.len() == 1 => Ok(Some((node, state))),
                    Some(_) => Err(
                        "a tile with persistent surface state supports one authored road"
                            .to_string(),
                    ),
                    None => Ok(found),
                }
            });
            let checkpoint = match checkpoint {
                Ok(checkpoint) => checkpoint,
                Err(error) => {
                    loaded
                        .diagnostics
                        .push(format!("road tile {owner:?}: {error}"));
                    continue;
                }
            };
            let receiver = checkpoint.as_ref().and_then(|(node, _)| {
                let saved = node.properties.get(ROAD_NEPTUNE_STATE_PROPERTY)?;
                let restored = match saved {
                    IrValue::String(json) => serde_json::from_str::<RoadNeptuneGridSnapshot>(json)
                        .map_err(|error| error.to_string())
                        .and_then(RoadNeptuneReceiver::restore),
                    _ => Err("invalid Neptune receiver checkpoint".into()),
                };
                match restored {
                    Ok(receiver) => Some(receiver),
                    Err(error) => {
                        loaded.diagnostics.push(format!("{}: {error}", node.name));
                        None
                    }
                }
            });
            let result = cook_scene_roads(&tile.terrain, &tile.roads).and_then(|base| {
                let network = match &checkpoint {
                    Some((_, state)) => state
                        .deformed_network(&base)
                        .map_err(|error| error.to_string())?,
                    None => base,
                };
                let mut materials = vec![None; (tile.terrain.width * tile.terrain.height) as usize];
                for (patch, material) in network
                    .patches
                    .iter()
                    .zip(network.patch_materials.iter().copied())
                {
                    let [x, z] = patch.cell;
                    let pitch_m = tile.terrain.cell_size_m / patch.subdivisions as f32;
                    materials[(z * tile.terrain.width + x) as usize] = Some((material, pitch_m));
                }
                let crossings = tile
                    .crossings
                    .iter()
                    .map(|(id, spec)| (*id, cook_scene_crossing(&tile.terrain, &network, spec)))
                    .collect::<Vec<_>>();
                let lane_paint = tile
                    .roads
                    .iter()
                    .zip(&network.centerlines)
                    .filter_map(|(road, centerline)| {
                        if road.spec.material != RoadMaterial::Asphalt {
                            return None;
                        }
                        let IrValue::String(rules) = scene.nodes[&road.id]
                            .properties
                            .get(ROAD_MARKINGS_PROPERTY)?
                        else {
                            return None;
                        };
                        let rules: Vec<foreplay_terrain::roads::road_family::RoadMarking> =
                            serde_json::from_str(rules).ok()?;
                        super::road_visuals::build_lane_paint(centerline, &rules, |point| {
                            network.sample_height(point)
                        })
                    })
                    .collect::<Vec<_>>();
                Ok((
                    network.surface_mesh(),
                    network.roadside,
                    network.ecology,
                    materials,
                    crossings,
                    lane_paint,
                ))
            });
            match result {
                Ok((mesh, mask, ecology, materials, crossings, lane_paint)) => {
                    cooked.push(CookedTile {
                        binding: tile,
                        owner,
                        mesh,
                        mask,
                        ecology,
                        materials,
                        crossings,
                        lane_paint,
                        checkpoint: checkpoint.map(|(_, state)| state),
                        receiver,
                        cave_geology: Vec::new(),
                        cave_installed: false,
                    })
                }
                Err(error) => loaded
                    .diagnostics
                    .push(format!("road tile {owner:?}: {error}")),
            }
        }
        loaded.install_cave_groups(&mut cooked, physics);
        for tile in cooked {
            if !tile.cave_installed && !install_collider(physics, tile.owner, &tile.mesh) {
                loaded.diagnostics.push(format!(
                    "road tile {:?}: failed to install support mesh",
                    tile.owner
                ));
                continue;
            }
            let first_material = tile
                .binding
                .roads
                .first()
                .map_or(RoadMaterial::Dirt, |road| road.spec.material);
            let surface = make_draw(
                &tile.mesh,
                &tile.binding.terrain,
                &tile.mask,
                first_material,
                &tile.materials,
                tile.checkpoint.as_ref(),
                &tile.binding.geology,
                &tile.cave_geology,
            );
            if tile.cave_installed {
                loaded
                    .cave_support_triangles
                    .insert(tile.owner, surface.indices.len() / 3);
            }
            if let Some(receiver) = tile.receiver {
                loaded.receivers.push(receiver);
            }
            loaded.draws.push(surface);
            loaded.draws.extend(tile.lane_paint);
            loaded
                .draws
                .extend(super::road_visuals::build(&tile.ecology));
            for (id, crossing) in tile.crossings {
                match crossing {
                    Ok(crossing) => loaded.install_crossing(physics, id, &crossing),
                    Err(error) => loaded.diagnostics.push(format!("crossing {id:?}: {error}")),
                }
            }
        }
        loaded
    }

    fn install_cave_groups(&mut self, tiles: &mut [CookedTile], physics: &mut RapierSpace3D) {
        let mut accepted: Vec<_> = tiles
            .iter()
            .enumerate()
            .filter_map(|(index, tile)| tile.binding.recipe.map(|_| index))
            .collect();
        accepted.sort_by_key(|&index| tiles[index].binding.recipe);
        let terrains: Vec<_> = accepted
            .iter()
            .map(|&index| &tiles[index].binding.terrain)
            .collect();
        let bindings = accepted.iter().enumerate().flat_map(|(anchor, &index)| {
            tiles[index]
                .binding
                .caves
                .caves
                .iter()
                .map(move |(&id, recipe)| (anchor, id, recipe))
        });
        let (groups, errors) = group_bound_caves(&terrains, bindings);
        for (anchor, source, error) in errors {
            self.diagnostics.push(format!(
                "terrain {:?}, cave {source:?}: {error}",
                tiles[accepted[anchor]].owner
            ));
        }
        let groups: Vec<_> = groups
            .into_iter()
            .map(|group| {
                let (sources, recipes): (Vec<_>, Vec<_>) = group
                    .caves
                    .into_iter()
                    .map(|(id, recipe)| (id, recipe.clone()))
                    .unzip();
                let members: Vec<_> = group
                    .tiles
                    .into_iter()
                    .map(|index| accepted[index])
                    .collect();
                (members, sources, recipes)
            })
            .collect();

        for (members, sources, caves) in groups {
            let base: Vec<_> = members.iter().map(|&index| &tiles[index].mesh).collect();
            let carved = match carve_bound_terrain_tiles(&base, &caves, |point| {
                members
                    .iter()
                    .all(|&index| tiles[index].binding.permits_cave_opening(point))
            }) {
                Ok(carved) if carved.len() == members.len() => carved,
                Ok(_) => {
                    self.diagnostics.push(format!(
                        "RockForge cave group {sources:?}: incomplete support meshes"
                    ));
                    continue;
                }
                Err(error) => {
                    self.diagnostics
                        .push(format!("RockForge cave group {sources:?}: {error}"));
                    continue;
                }
            };
            let mut installed = Vec::with_capacity(members.len());
            for (&index, mesh) in members.iter().zip(&carved) {
                let owner = tiles[index].owner;
                if !install_collider(physics, owner, mesh) {
                    break;
                }
                installed.push(owner);
            }
            if installed.len() != members.len() {
                for owner in installed {
                    physics.remove_rigid_body(owner);
                }
                self.diagnostics.push(format!(
                    "RockForge cave group {sources:?}: Rapier declined a support tile"
                ));
                continue;
            }
            for (index, mesh) in members.into_iter().zip(carved) {
                let tile = &mut tiles[index];
                tile.mesh = mesh;
                tile.cave_installed = true;
                tile.cave_geology = caves
                    .iter()
                    .flat_map(|cave| {
                        cave.passages.iter().map(move |passage| {
                            TerrainRockPaint::new(
                                cave,
                                &passage.waypoints_m,
                                passage.half_width_m + 1.2,
                            )
                        })
                    })
                    .collect();
            }
            self.cave_sources.extend(sources);
        }
    }

    pub(super) fn water_depth_at(&self, xz: Vec2) -> Option<f32> {
        if !xz.is_finite() {
            return None;
        }
        self.receivers.iter().find_map(|receiver| {
            let grid = receiver.grid();
            let point = ((xz - grid.origin_xz) / grid.cell_size).floor();
            if point.min_element() < 0.0
                || point.x >= grid.width as f32
                || point.y >= grid.height as f32
            {
                return None;
            }
            Some(grid.water_depth[point.y as usize * grid.width + point.x as usize])
        })
    }

    fn install_crossing(
        &mut self,
        physics: &mut RapierSpace3D,
        id: NodeId,
        crossing: &CookedRoadCrossing,
    ) {
        if let Some(mesh) = crossing.deck_mesh() {
            let draw = make_deck_draw(mesh);
            if install_collider(physics, id, mesh) {
                self.draws.push(draw);
            } else {
                self.diagnostics.push(format!(
                    "crossing {id:?}: failed to install independent deck support"
                ));
            }
        }
    }
}

fn make_draw(
    mesh: &RoadPatchMesh,
    terrain: &RoadTerrain,
    mask: &RoadsideField,
    material: RoadMaterial,
    patch_materials: &[Option<(RoadMaterial, f32)>],
    checkpoint: Option<&RoadSurfaceState>,
    geology: &[TerrainRockPaint],
    cave_geology: &[TerrainRockPaint],
) -> HardwareDrawItem3D {
    let roughness = surface_roughness(material);
    let verge = Vec3::new(0.32, 0.38, 0.23);
    let origin = Vec2::from_array(terrain.origin_xz_m);
    let extent = Vec2::from_array(terrain.bounds_max_xz_m()) - origin;
    let vertices = mesh
        .positions_m
        .iter()
        .copied()
        .zip(mesh_normals(mesh))
        .map(|(position, normal)| {
            let xz = Vec2::new(position[0], position[2]);
            let uv = (xz - origin) / extent;
            let region = mask.sample_bilinear_uv(uv.x, uv.y);
            let grid = (xz - origin) / terrain.cell_size_m;
            let cell = grid.floor().as_uvec2();
            let cell_x = cell.x.min(terrain.width - 2);
            let cell_z = cell.y.min(terrain.height - 2);
            let (material, pitch_m) = patch_materials
                .get((cell_z * terrain.width + cell_x) as usize)
                .copied()
                .flatten()
                .unwrap_or((material, terrain.cell_size_m));
            let blend = region.zone_blend.clamp(0.0, 1.0);
            let wetness = checkpoint.map_or(0.0, |state| state.wetness_at(xz));
            let normal = normal.normalize_or(Vec3::Y);
            let mut terrain_color = verge;
            if blend > 0.0 {
                if let Some((layer, weight)) = geology
                    .iter()
                    .map(|layer| (layer, layer.weight(xz)))
                    .filter(|(_, weight)| *weight > 0.0)
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                {
                    let exposed = (1.0 - normal.y).clamp(0.0, 1.0);
                    terrain_color = verge.lerp(
                        layer.color(Vec3::from_array(position), normal, wetness),
                        weight * (0.24 + exposed * 0.76),
                    );
                }
            }
            let mut color = if blend >= 1.0 {
                terrain_color
            } else {
                let albedo = super::road_visuals::surface_albedo(material, xz, pitch_m);
                (albedo * (1.0 - wetness * 0.29)).lerp(terrain_color, blend)
            };
            if !cave_geology.is_empty() {
                let index = (cell_z * terrain.width + cell_x) as usize;
                let next = index + terrain.width as usize;
                let t =
                    (grid - Vec2::new(cell_x as f32, cell_z as f32)).clamp(Vec2::ZERO, Vec2::ONE);
                let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
                let height = lerp(
                    lerp(terrain.heights_m[index], terrain.heights_m[index + 1], t.x),
                    lerp(terrain.heights_m[next], terrain.heights_m[next + 1], t.x),
                    t.y,
                );
                if (normal.y < 0.35 || position[1] < height - 0.15)
                    && let Some((layer, weight)) = cave_geology
                        .iter()
                        .map(|layer| (layer, layer.weight(xz)))
                        .filter(|(_, weight)| *weight > 0.0)
                        .max_by(|a, b| a.1.total_cmp(&b.1))
                {
                    color = color.lerp(
                        layer.color(Vec3::from_array(position), normal, wetness.max(0.28)),
                        (weight * 3.5).min(1.0),
                    );
                }
            }
            HardwareVertex3D {
                position,
                normal: normal.to_array(),
                uv: xz.to_array(),
                color: color.extend(1.0).to_array(),
                ..HardwareVertex3D::default()
            }
        })
        .collect();
    HardwareDrawItem3D {
        vertices,
        indices: mesh.triangle_indices.clone(),
        model_matrix: Mat4::IDENTITY,
        albedo_color: [1.0; 4],
        roughness,
        metallic: 0.0,
        emission: [0.0; 3],
        skin_palette_index: None,
        cast_shadows: true,
    }
}

fn mesh_normals(mesh: &RoadPatchMesh) -> Vec<Vec3> {
    let mut normals = vec![Vec3::ZERO; mesh.positions_m.len()];
    for triangle in mesh.triangle_indices.chunks_exact(3) {
        let [a, b, c] = [
            triangle[0] as usize,
            triangle[1] as usize,
            triangle[2] as usize,
        ];
        let normal = (Vec3::from_array(mesh.positions_m[b])
            - Vec3::from_array(mesh.positions_m[a]))
        .cross(Vec3::from_array(mesh.positions_m[c]) - Vec3::from_array(mesh.positions_m[a]));
        for index in [a, b, c] {
            normals[index] += normal;
        }
    }
    normals
}

fn make_deck_draw(mesh: &RoadPatchMesh) -> HardwareDrawItem3D {
    let vertices = mesh
        .positions_m
        .iter()
        .copied()
        .zip(mesh_normals(mesh))
        .map(|(position, normal)| HardwareVertex3D {
            position,
            normal: normal.normalize_or(Vec3::Y).to_array(),
            uv: [position[0], position[2]],
            ..HardwareVertex3D::default()
        })
        .collect();
    HardwareDrawItem3D {
        vertices,
        indices: mesh.triangle_indices.clone(),
        model_matrix: Mat4::IDENTITY,
        albedo_color: [0.31, 0.26, 0.21, 1.0],
        roughness: 0.83,
        metallic: 0.0,
        emission: [0.0; 3],
        skin_palette_index: None,
        cast_shadows: true,
    }
}

fn surface_roughness(material: RoadMaterial) -> f32 {
    match material {
        RoadMaterial::Dirt => 0.92,
        RoadMaterial::Gravel => 0.88,
        RoadMaterial::Cobblestone => 0.82,
        RoadMaterial::CrackedConcrete => 0.78,
        RoadMaterial::Asphalt => 0.83,
    }
}

fn install_collider(space: &mut RapierSpace3D, id: NodeId, mesh: &RoadPatchMesh) -> bool {
    if mesh.triangle_indices.is_empty()
        || !mesh.triangle_indices.len().is_multiple_of(3)
        || mesh
            .triangle_indices
            .iter()
            .any(|&index| index as usize >= mesh.positions_m.len())
        || mesh
            .positions_m
            .iter()
            .flatten()
            .any(|coordinate| !coordinate.is_finite())
    {
        return false;
    }
    let vertices = mesh
        .positions_m
        .iter()
        .copied()
        .map(Vec3::from_array)
        .collect();
    let indices = mesh
        .triangle_indices
        .chunks_exact(3)
        .map(|tri| [tri[0], tri[1], tri[2]])
        .collect();
    space.add_rigid_body(
        id,
        &RigidBodyConfig3D {
            body_type: BodyType::Fixed,
            mass: 0.0,
            ..RigidBodyConfig3D::default()
        },
    );
    let handle = space.add_collider(
        id,
        ShapeConfig3D::TriMesh { vertices, indices },
        0.7,
        0.0,
        1,
        1,
    );
    if handle
        .and_then(|handle| space.colliders.get(handle))
        .is_some_and(|collider| collider.shape().as_trimesh().is_some())
    {
        true
    } else {
        space.remove_rigid_body(id);
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_ir::{
        EditorCommand,
        road::{ROAD_TERRAIN_PROPERTY, RoadSpec},
    };
    use foreplay_terrain::roads::authored::cook_bound_road;

    #[test]
    fn rockforge_bound_terrain_opening_draws_and_walks_on_one_support_mesh() {
        use foreplay_ir::rock_recipe::{RockFormation, RockOutput, RockPassageSpec, RockRecipe};
        use foreplay_physics::{CharacterBody3D, Collider3D};

        let terrain_id = NodeId::new(41, 1).unwrap();
        let source_id = NodeId::new(42, 2).unwrap();
        let width = 31;
        let height = 21;
        let terrain = RoadTerrain {
            width,
            height,
            origin_xz_m: [-7.5, -5.0],
            cell_size_m: 0.5,
            heights_m: (0..height)
                .flat_map(|_| {
                    (0..width).map(|x| {
                        let x = x as f32 * 0.5 - 7.5;
                        (3.8 - x.abs()).clamp(0.0, 1.1) * (2.7 / 1.1)
                    })
                })
                .collect(),
        };
        let binding = TerrainRecipeBinding {
            recipe: TerrainRecipe {
                features: vec![TerrainFeature::ProtectedPad {
                    id: "keep-north-lane".into(),
                    center_xz_m: [0.0, 3.5],
                    radius_m: 0.8,
                    elevation_m: 2.7,
                }],
                ..Default::default()
            },
            source: terrain.clone(),
            residual_m: None,
            terrain,
        };
        let EditorCommand::InsertNode { mut node } =
            binding.insert_command(terrain_id, "Ridge".into()).unwrap()
        else {
            unreachable!();
        };
        let mut recipe = RockRecipe::preset(RockFormation::Limestone, 9.0, 4.0, 14);
        recipe.output = RockOutput::Tunnel;
        recipe.passages = vec![RockPassageSpec {
            waypoints_m: vec![[-5.1, 0.10, 0.0], [5.1, 0.10, 0.0]],
            half_width_m: 0.92,
            headroom_m: 1.9,
            vault_rise_m: 0.20,
            flat_floor_allowance_m: 0.10,
        }];
        let committed = TerrainRockCaveBindings {
            caves: [(source_id, recipe.clone())].into(),
        };
        let EditorCommand::SetProperty {
            key,
            new_value: Some(value),
            ..
        } = committed.update_command(&node).unwrap()
        else {
            unreachable!();
        };
        node.properties.insert(key, value);
        let EditorCommand::InsertNode { node: cave } = (RockRecipeBinding { recipe })
            .insert_command(source_id, "Limestone tunnel".into())
            .unwrap()
        else {
            unreachable!();
        };
        let mut scene = IrScene::new("Bound cave");
        scene.nodes.extend([(terrain_id, node), (source_id, cave)]);
        let mut physics = RapierSpace3D::new();
        let road_scene = RoadScene::load(&scene, &mut physics);
        assert!(
            road_scene.diagnostics.is_empty(),
            "{:?}",
            road_scene.diagnostics
        );
        assert_eq!(road_scene.cave_sources, [source_id].into());
        assert_eq!(road_scene.draws.len(), 1);
        let standalone = super::super::rock_scene::RockScene::load(
            &scene,
            &mut physics,
            &road_scene.cave_sources,
        );
        assert!(standalone.draws.is_empty());
        assert!(physics.get_body_position(source_id).is_none());
        physics.step(1.0 / 60.0);
        let ray_floor = |x, z| {
            let result = physics
                .direct_state()
                .intersect_ray(Vec3::new(x, 1.55, z), Vec3::new(x, -0.5, z), 1, &[])
                .unwrap();
            assert_eq!(result.body_id, Some(terrain_id));
            result.point.y
        };
        assert!(ray_floor(0.0, 0.0).abs() < 0.04);
        assert!(ray_floor(-3.25, 0.0).abs() < 0.04);
        assert!(ray_floor(-3.25, 2.0) > 1.0);
        let draw = &road_scene.draws[0];
        assert!(
            draw.vertices
                .iter()
                .any(|v| v.position[1] < 0.1 && v.position[0].abs() < 1.0)
        );
        let dt = 1.0 / 60.0;
        let mut avatar = CharacterBody3D::new(
            NodeId::new(70, 1).unwrap(),
            Vec3::new(-4.4, 0.79, 0.0),
            Collider3D::Sphere { radius: 0.28 },
        )
        .with_shape(ShapeConfig3D::CapsuleY {
            half_height: 0.49,
            radius: 0.28,
        });
        for direction in [1.0, -1.0] {
            for _ in 0..216 {
                avatar.velocity = Vec3::new(direction * 2.5, -0.45, 0.0);
                avatar.move_and_slide_rapier(dt, &mut physics);
                assert!(avatar.position.z.abs() < 0.15, "{:?}", avatar.position);
                assert!(
                    (0.60..=1.05).contains(&avatar.position.y),
                    "{:?}",
                    avatar.position
                );
            }
            assert!(
                avatar.position.x * direction > 4.10,
                "{:?}",
                avatar.position
            );
        }
    }

    #[test]
    fn rockforge_terrain_colors_the_same_accepted_mesh_used_for_contact() {
        use foreplay_ir::rock_recipe::{RockOutput, RockRecipe};
        use foreplay_ir::terrain_recipe::{TerrainFeature, TerrainRecipe};
        use foreplay_terrain::terrain_recipe::cook_terrain_recipe;

        let id = NodeId::new(1, 1).unwrap();
        let source = RoadTerrain {
            width: 25,
            height: 25,
            origin_xz_m: [-12.0, -12.0],
            cell_size_m: 1.0,
            heights_m: (0..25)
                .flat_map(|z| (0..25).map(move |_| z as f32 * 0.25))
                .collect(),
        };
        let recipe = TerrainRecipe {
            features: vec![TerrainFeature::Ridge {
                id: "ridge".into(),
                points_m: vec![[-4.0, 3.0, 0.0], [4.0, 3.0, 0.0]],
                half_width_m: 3.0,
                height_m: 0.45,
            }],
            max_delta_m: 0.75,
            max_added_grade: 0.18,
            ..TerrainRecipe::default()
        };
        let terrain = cook_terrain_recipe(&source, &recipe).unwrap().terrain;
        let mut scene = IrScene::new("Terrain recipe support");
        TerrainRecipeBinding {
            recipe,
            source,
            terrain: terrain.clone(),
            residual_m: None,
        }
        .insert_command(id, "Cliff hillside".into())
        .unwrap()
        .apply(&mut scene)
        .unwrap();
        let base = RoadScene::load(&scene, &mut RapierSpace3D::with_gravity(Vec3::NEG_Y * 9.81));
        let rock_binding = RockRecipeBinding {
            recipe: RockRecipe {
                output: RockOutput::Mountain,
                diameter_m: 6.0,
                height_m: 0.45,
                ..RockRecipe::default()
            },
        };
        scene.nodes.get_mut(&id).unwrap().properties.insert(
            ROCK_TERRAIN_GEOLOGY_PROPERTY.into(),
            IrValue::Map(std::collections::BTreeMap::from([(
                "ridge".into(),
                rock_binding.to_value().unwrap(),
            )])),
        );
        let scene = IrScene::from_fscn_str(&scene.to_fscn_string()).unwrap();
        let mut space = RapierSpace3D::with_gravity(Vec3::new(0.0, -9.81, 0.0));
        let loaded = RoadScene::load(&scene, &mut space);
        assert!(loaded.diagnostics.is_empty(), "{:?}", loaded.diagnostics);
        assert_eq!(loaded.draws.len(), 1);
        let expected = cook_scene_roads(&terrain, &[]).unwrap().surface_mesh();
        assert_eq!(loaded.draws[0].indices, expected.triangle_indices);
        let positions_and_colors = loaded.draws[0].vertices.iter().zip(&base.draws[0].vertices);
        let mut colored = false;
        for (painted, plain) in positions_and_colors {
            assert_eq!(painted.position, plain.position);
            if painted.position[2].abs() >= 3.0 {
                assert_eq!(painted.color, plain.color);
            } else {
                colored |= painted.color != plain.color;
            }
        }
        assert!(colored);
        space.step(1.0 / 60.0);
        let hit = space
            .direct_state()
            .intersect_ray(Vec3::new(0.0, 8.0, 0.0), Vec3::ZERO, 1, &[])
            .unwrap();
        assert_eq!(hit.body_id, Some(id));
        assert!((hit.point.y - terrain.heights_m[12 * 25 + 12]).abs() < 0.001);
        assert!(hit.point.y > 3.0);
    }

    #[test]
    fn saved_crossings_install_deck_separately_from_ford_bed() {
        use foreplay_ir::road::RoadCrossingKind;
        let terrain = RoadTerrain {
            width: 31,
            height: 31,
            origin_xz_m: [-15.0, -15.0],
            cell_size_m: 1.0,
            heights_m: vec![0.0; 31 * 31],
        };
        let bridge_id = NodeId::new(1, 1).unwrap();
        let ford_id = NodeId::new(2, 1).unwrap();
        let mut scene = IrScene::new("Independent crossing supports");
        RoadCrossingSpec {
            start_m: [-7.0, 2.0, 0.0],
            end_m: [7.0, 2.0, 0.0],
            half_width_m: 2.0,
            kind: RoadCrossingKind::Bridge { thickness_m: 0.35 },
        }
        .insert_command(bridge_id, "Deck".into(), &terrain)
        .unwrap()
        .apply(&mut scene)
        .unwrap();
        RoadCrossingSpec {
            start_m: [-7.0, 0.0, 7.0],
            end_m: [7.0, 0.0, 7.0],
            half_width_m: 2.0,
            kind: RoadCrossingKind::Ford,
        }
        .insert_command(ford_id, "Ford".into(), &terrain)
        .unwrap()
        .apply(&mut scene)
        .unwrap();
        let scene = IrScene::from_fscn_str(&scene.to_fscn_string()).unwrap();
        let mut physics = RapierSpace3D::with_gravity(Vec3::new(0.0, -9.81, 0.0));
        let loaded = RoadScene::load(&scene, &mut physics);
        assert!(loaded.diagnostics.is_empty(), "{:?}", loaded.diagnostics);
        assert_eq!(loaded.draws.len(), 2);
        physics.step(1.0 / 60.0);
        let state = physics.direct_state();
        let above = state
            .intersect_ray(Vec3::new(0.0, 4.0, 0.0), Vec3::new(0.0, -1.0, 0.0), 1, &[])
            .unwrap();
        let below = state
            .intersect_ray(Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, -1.0, 0.0), 1, &[])
            .unwrap();
        let ford = state
            .intersect_ray(Vec3::new(0.0, 1.0, 7.0), Vec3::new(0.0, -1.0, 7.0), 1, &[])
            .unwrap();
        assert_eq!(above.body_id, Some(bridge_id));
        assert_eq!(above.point.y, 2.0);
        assert_ne!(below.body_id, above.body_id);
        assert_eq!(ford.body_id, below.body_id);
        assert_eq!(below.point.y, 0.0);
        assert_eq!(ford.point.y, 0.0);
    }

    #[test]
    fn saved_road_render_and_collider_match_refined_support() {
        let id = NodeId::new(1, 1).unwrap();
        let terrain = RoadTerrain {
            width: 33,
            height: 33,
            origin_xz_m: [-16.0, -16.0],
            cell_size_m: 1.0,
            heights_m: vec![0.0; 33 * 33],
        };
        let spec = RoadSpec {
            points_m: vec![[-6.0, 0.0, 0.0], [0.0, 0.0, 0.0], [6.0, 0.0, 0.0]],
            ..RoadSpec::default()
        };
        let EditorCommand::InsertNode { mut node } = spec
            .insert_command(id, "Logging road".into(), None)
            .unwrap()
        else {
            panic!("road creation must insert a scene node")
        };
        node.properties
            .insert(ROAD_TERRAIN_PROPERTY.into(), terrain.to_value().unwrap());
        let mut scene = IrScene::new("Native road");
        EditorCommand::InsertNode { node }
            .apply(&mut scene)
            .unwrap();
        let scene = IrScene::from_fscn_str(&scene.to_fscn_string()).unwrap();
        let road = cook_bound_road(&terrain, &spec).unwrap();
        let mut space = RapierSpace3D::with_gravity(Vec3::new(0.0, -9.81, 0.0));
        let loaded = RoadScene::load(&scene, &mut space);
        assert!(loaded.diagnostics.is_empty(), "{:?}", loaded.diagnostics);
        assert!(!loaded.draws.is_empty());
        let expected_mesh = road.surface_mesh();
        assert_eq!(loaded.draws[0].indices, expected_mesh.triangle_indices);
        assert_eq!(
            loaded.draws[0].vertices.len(),
            expected_mesh.positions_m.len()
        );
        space.step(1.0 / 60.0);
        for z in [-0.85, 0.0, 0.85, 2.7, 6.0] {
            let expected = road.sample_height(Vec2::new(0.1, z)).unwrap();
            let hit = space
                .direct_state()
                .intersect_ray(Vec3::new(0.1, 3.0, z), Vec3::new(0.1, -3.0, z), 1, &[])
                .expect("road collider below ray");
            assert!(
                (hit.point.y - expected).abs() < 0.001,
                "{z}: {} vs {expected}",
                hit.point.y
            );
        }

        use foreplay_physics::{VehicleBody3D, VehicleInput3D, WheelProbeKind};
        let start_x = -1.4;
        let start_z = 1.2;
        let start_height = road.sample_height(Vec2::new(start_x, start_z)).unwrap();
        let mut car = VehicleBody3D::new_four_wheel_sedan(
            NodeId::new(2, 1).unwrap(),
            Vec3::new(start_x, start_height + 0.78, start_z),
            WheelProbeKind::Raycast,
        );
        car.rotation = bevy_math::Quat::from_rotation_y(-0.30);
        car.linear_velocity = car.rotation * Vec3::new(0.0, 0.0, -2.1);
        car.spawn_in_space(&mut space);
        let mut contact_count = 0;
        let mut compression_min = f32::INFINITY;
        let mut compression_max = 0.0_f32;
        let mut contact_z_min = f32::INFINITY;
        let mut contact_z_max = f32::NEG_INFINITY;
        for _ in 0..360 {
            car.step(
                1.0 / 120.0,
                VehicleInput3D {
                    throttle: 0.16,
                    ..Default::default()
                },
                &mut space,
            );
            for wheel in &car.wheels {
                let state = &wheel.state;
                if state.contact_body != Some(id) {
                    continue;
                }
                let point = state.contact_point;
                let expected = road.sample_height(Vec2::new(point.x, point.z)).unwrap();
                assert!((point.y - expected).abs() < 0.001, "{point:?}: {expected}");
                assert!(state.suspension_force.is_finite() && state.slip_ratio.is_finite());
                contact_count += 1;
                contact_z_min = contact_z_min.min(point.z);
                contact_z_max = contact_z_max.max(point.z);
                compression_min = compression_min.min(state.compression);
                compression_max = compression_max.max(state.compression);
            }
        }
        assert!(
            contact_count > 120,
            "wheel contacts were lost: {contact_count}"
        );
        assert!(
            contact_z_min < -0.9 && contact_z_max > 0.9,
            "wheel probes did not cross both treads: {contact_z_min:.2} to {contact_z_max:.2}"
        );
        assert!(
            compression_max - compression_min > 0.01,
            "suspension did not respond"
        );
        println!(
            "Native road crossing: {contact_count} wheel contacts; compression {compression_min:.3}–{compression_max:.3} m; Z {contact_z_min:.2}–{contact_z_max:.2} m"
        );
    }
}
