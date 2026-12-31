// SPDX-License-Identifier: MPL-2.0
//! Rainline's two-tile RockForge passage and its staged render and collision products.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

use bevy_math::{Vec2, Vec3, Vec3Swizzles};
use foreplay_ir::{
    NodeId,
    road::RoadTerrain,
    rock_recipe::{RockFormation, RockOutput, RockPassageSpec, RockRecipe},
    terrain_recipe::{
        TerrainFeature, TerrainRecipe, TerrainRecipeBinding, TerrainRockCaveBindings,
    },
};
use foreplay_physics::{
    BodyType, CharacterBody3D, Collider3D, RapierSpace3D, RigidBodyConfig3D, ShapeConfig3D,
};
use foreplay_render::rays_house::causal_matsynth::rock_material::{
    RockMaterial, RockMaterialMasks,
};
use foreplay_terrain::{
    roads::authored::RoadPatchMesh,
    rockforge::{group_bound_caves, preview_bound_cave_group_in_scene},
};

use super::{Mesh, Vertex, ground::surface_vertex, river_surface};

mod navigation;
mod scene;
pub(super) use navigation::{CaveNavPath, CaveNavigation};
pub(super) use scene::{graph_proof_scene, split_proof_scene};

const PATCH_MIN: Vec2 = Vec2::new(3.0, 39.0);
const PATCH_MAX: Vec2 = Vec2::new(19.0, 47.0);
const SEAM_X: f32 = 11.0;
const CELL_M: f32 = 0.5;
const SAMPLES: u32 = 17;
const HEADROOM_M: f32 = 2.2;
const FLOOR_ALLOWANCE_M: f32 = 0.04;
const EYE_HEIGHT_M: f32 = 1.68;
const CAPSULE_HALF_HEIGHT_M: f32 = 0.49;
const CAPSULE_RADIUS_M: f32 = 0.28;
const EYE_OFFSET_M: f32 = EYE_HEIGHT_M - CAPSULE_HALF_HEIGHT_M - CAPSULE_RADIUS_M;
const WEST: NodeId = NodeId::new(801, 1).unwrap();
const EAST: NodeId = NodeId::new(802, 1).unwrap();
const SOURCE: NodeId = NodeId::new(803, 1).unwrap();
const WALKER: NodeId = NodeId::new(804, 1).unwrap();

#[derive(Clone, Copy, Debug)]
pub struct CaveSupport {
    pub position: Vec3,
    pub normal: Vec3,
    pub owner: NodeId,
}

#[derive(Clone, Copy, Debug)]
pub struct CaveTraverse {
    pub support_triangles: [usize; 2],
    pub seam_floor_m: [f32; 2],
    pub seam_headroom_m: [f32; 2],
    pub completed_x_m: [f32; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum CaveEndpoint {
    Start,
    End,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct CaveEndpointId {
    pub source: NodeId,
    pub passage: usize,
    pub endpoint: CaveEndpoint,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CaveEndpointState {
    pub id: CaveEndpointId,
    pub position: Vec3,
    pub surface_open: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CaveEndpointEdit {
    pub id: CaveEndpointId,
    pub xz: Vec2,
}

#[derive(Clone)]
pub struct CavePassage {
    pub source: NodeId,
    pub index: usize,
    pub route: Vec<Vec3>,
    pub half_width_m: f32,
    pub headroom_m: f32,
    pub vault_rise_m: f32,
    pub flat_floor_allowance_m: f32,
}

#[derive(Clone)]
enum CaveHost {
    Demo(Arc<[TerrainRecipeBinding; 2]>),
    Authored(Arc<scene::SceneCaveHost>),
}

struct CaveCollision {
    space: RapierSpace3D,
    walker: CharacterBody3D,
}

struct TileSurface<'a> {
    id: NodeId,
    terrain: &'a TerrainRecipeBinding,
    patch: &'a RoadPatchMesh,
    material: &'a RockRecipe,
}

/// All consumers share the accepted terrain cook and one selected portal.
#[derive(Clone)]
pub struct LiveCave {
    host: CaveHost,
    recipes: Arc<BTreeMap<NodeId, RockRecipe>>,
    passages: Vec<CavePassage>,
    selection: CaveEndpointId,
    endpoints: Arc<[CaveEndpointState]>,
    patches: Arc<[[Vec2; 2]]>,
    mesh: Arc<Mesh>,
    support_triangles: Arc<BTreeMap<NodeId, usize>>,
    physics: Arc<Mutex<CaveCollision>>,
}

impl LiveCave {
    pub const HALF_WIDTH_M: f32 = 1.04;
    pub const INLET_XZ: Vec2 = Vec2::new(16.75, 43.0);
    pub const EDIT_OFFSET_XZ: Vec2 = Vec2::new(0.0, 1.12);

    pub const fn original_xz() -> Vec2 {
        Vec2::new(4.62, 42.90)
    }

    pub fn build() -> Result<Self, String> {
        let host = Arc::new([host_tile(PATCH_MIN.x), host_tile(SEAM_X)]);
        Self::cook(host, Self::original_xz())
    }

    pub fn is_scene(&self) -> bool {
        matches!(&self.host, CaveHost::Authored(_))
    }

    pub fn edited_to(&self, outlet_xz: Vec2) -> Result<Self, String> {
        match &self.host {
            CaveHost::Demo(host) => {
                if !(4.48..=4.76).contains(&outlet_xz.x)
                    || !(Self::original_xz().y..=Self::original_xz().y + Self::EDIT_OFFSET_XZ.y)
                        .contains(&outlet_xz.y)
                {
                    return Err(
                        "Rainline cave outlet is outside the editable east-bank ledge".into(),
                    );
                }
                Self::cook(Arc::clone(host), outlet_xz)
            }
            CaveHost::Authored(host) => self.edit_authored(Arc::clone(host), outlet_xz),
        }
    }

    pub fn mesh(&self) -> &Mesh {
        &self.mesh
    }

    pub fn recipe(&self) -> &RockRecipe {
        &self.recipes[&self.selection.source]
    }

    pub fn source_id(&self) -> NodeId {
        self.selection.source
    }

    pub fn passage_index(&self) -> usize {
        self.selection.passage
    }

    pub fn endpoint(&self) -> CaveEndpoint {
        self.selection.endpoint
    }

    pub fn selected_endpoint(&self) -> CaveEndpointId {
        self.selection
    }

    pub fn endpoints(&self) -> &[CaveEndpointState] {
        &self.endpoints
    }

    pub fn endpoint_state(&self, id: CaveEndpointId) -> Option<CaveEndpointState> {
        let index = self
            .endpoints
            .binary_search_by_key(&id, |state| state.id)
            .ok()?;
        Some(self.endpoints[index])
    }

    /// Selection changes the active route view and keeps the live geometry,
    /// contact cache, and accepted edits shared with the current revision.
    pub fn select_endpoint(&self, id: CaveEndpointId) -> Result<Self, String> {
        if self.endpoint_state(id).is_none() {
            return Err("unknown authored RockForge cave endpoint".into());
        }
        let mut selected = self.clone();
        if id != self.selection {
            selected.selection = id;
            selected.passages = passage_views(&self.recipes, id);
        }
        Ok(selected)
    }

    pub fn shares_geometry(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.mesh, &other.mesh) && Arc::ptr_eq(&self.physics, &other.physics)
    }

    pub fn accepted_recipes(&self) -> impl Iterator<Item = (NodeId, &RockRecipe)> {
        self.recipes.iter().map(|(&id, recipe)| (id, recipe))
    }

    pub fn passages(&self) -> &[CavePassage] {
        &self.passages
    }

    fn selected_passage(&self) -> &CavePassage {
        self.passages
            .iter()
            .find(|passage| {
                passage.source == self.selection.source && passage.index == self.selection.passage
            })
            .expect("the selected cave passage was validated before cooking")
    }

    pub fn route(&self) -> &[Vec3] {
        &self.selected_passage().route
    }

    pub fn half_width_m(&self) -> f32 {
        self.selected_passage().half_width_m
    }

    pub fn portal(&self) -> Vec3 {
        *self.route().last().expect("portal route has an endpoint")
    }

    pub fn patches(&self) -> &[[Vec2; 2]] {
        &self.patches
    }

    pub fn overlay_bounds(&self) -> [Vec2; 2] {
        self.patches.iter().fold(
            [Vec2::splat(f32::INFINITY), Vec2::splat(f32::NEG_INFINITY)],
            |[low, high], patch| [low.min(patch[0]), high.max(patch[1])],
        )
    }

    pub fn contains_point(&self, point: Vec2) -> bool {
        self.patches
            .iter()
            .any(|[low, high]| point.cmpge(*low).all() && point.cmple(*high).all())
    }

    pub fn support_below(&self, from: Vec3) -> Option<CaveSupport> {
        if !from.is_finite() || from.y <= -256.0 || !self.contains_point(from.xz()) {
            return None;
        }
        let physics = self.physics.lock().ok()?;
        cast(&physics.space, from, from.with_y(-256.0))
    }

    pub fn top_support(&self, xz: Vec2) -> Option<CaveSupport> {
        self.support_below(Vec3::new(xz.x, 257.0, xz.y))
    }

    pub fn ceiling_above(&self, point: Vec3) -> Option<f32> {
        if !point.is_finite() || point.y >= 257.0 || !self.contains_point(point.xz()) {
            return None;
        }
        let physics = self.physics.lock().ok()?;
        cast(&physics.space, point, point.with_y(257.0)).map(|roof| roof.position.y)
    }

    pub fn overlaps_player(&self, eye: Vec3) -> bool {
        let Some(top) = self.top_support(eye.xz()) else {
            return false;
        };
        // The centre ray can see open floor while a moving wall touches the
        // capsule's side. Shrink the query slightly to allow resting contact.
        let center = eye - Vec3::Y * EYE_OFFSET_M;
        let Ok(physics) = self.physics.lock() else {
            return true;
        };
        let shape = ShapeConfig3D::CapsuleY {
            half_height: CAPSULE_HALF_HEIGHT_M,
            radius: CAPSULE_RADIUS_M - 0.025,
        }
        .to_shared_shape();
        let dispatcher = physics.space.narrow_phase.query_dispatcher();
        if physics.space.colliders.iter().any(|(_, collider)| {
            let mut pose = *collider.position();
            pose.translation.x = center.x;
            pose.translation.y = center.y;
            pose.translation.z = center.z;
            let relative = collider.position().inv_mul(&pose);
            dispatcher
                .intersection_test(&relative, collider.shape(), shape.as_ref())
                .is_ok_and(|hit| hit.intersecting)
        }) {
            return true;
        }

        // An open terrain trimesh has surfaces only. Closing the entire
        // cavity around the capsule can put it inside the hill with no contact.
        let feet_y = eye.y - EYE_HEIGHT_M;
        top.position.y > feet_y + 0.05
            && (top.position.y < eye.y + 0.04 || !self.capsule_in_passage(eye))
    }

    fn capsule_in_passage(&self, eye: Vec3) -> bool {
        let feet_y = eye.y - EYE_HEIGHT_M;
        self.passages.iter().any(|passage| {
            passage.route.windows(2).any(|pair| {
                let span = pair[1].xz() - pair[0].xz();
                let t =
                    ((eye.xz() - pair[0].xz()).dot(span) / span.length_squared()).clamp(0.0, 1.0);
                let center = pair[0].lerp(pair[1], t);
                let lateral = eye.xz().distance(center.xz());
                let floor = center.y - passage.flat_floor_allowance_m;
                let ceiling = center.y + passage.headroom_m + passage.vault_rise_m;
                lateral + CAPSULE_RADIUS_M <= passage.half_width_m + 0.04
                    && feet_y >= floor - 0.12
                    && eye.y - 0.14 <= ceiling + 0.08
            })
        })
    }

    /// A standing pose on the open portion of this portal that would be
    /// enclosed by the candidate. Used by the live publication replay.
    pub fn edit_overlap_witness(&self, candidate: &Self) -> Option<Vec3> {
        let span = self.route()[self.route().len() - 2].xz() - self.portal().xz();
        let along = span.normalize();
        let across = Vec2::new(-along.y, along.x);
        for station in 0..=32 {
            for side in -24..=24 {
                let xz = self.portal().xz()
                    + along * (station as f32 * span.length() / 32.0)
                    + across * side as f32 * self.half_width_m() / 16.0;
                let (Some(before), Some(after)) = (self.top_support(xz), candidate.top_support(xz))
                else {
                    continue;
                };
                let eye = before.position + Vec3::Y * (EYE_HEIGHT_M + 0.02);
                if after.position.y > before.position.y + 0.09
                    && !self.overlaps_player(eye)
                    && candidate.overlaps_player(eye)
                {
                    return Some(eye);
                }
            }
        }
        None
    }

    /// Walk the active cave with the engine's normal capsule controller. Only
    /// callers inside or entering this patch use this collision space.
    pub fn step_player(&self, eye: Vec3, displacement: Vec3, dt: f32) -> Vec3 {
        if !(0.0001..=0.10).contains(&dt) || !eye.is_finite() || !displacement.is_finite() {
            return eye;
        }
        let Ok(mut physics) = self.physics.lock() else {
            return eye;
        };
        let CaveCollision { space, walker } = &mut *physics;
        walker.position = eye - Vec3::Y * EYE_OFFSET_M;
        step_capsule(walker, space, displacement, dt);
        walker.position + Vec3::Y * EYE_OFFSET_M
    }

    pub fn verify_traverse(&self) -> Result<CaveTraverse, String> {
        let mut physics = self.physics.lock().map_err(|error| error.to_string())?;
        if self.is_scene() {
            return self.verify_authored_traverse(&mut physics.space);
        }
        let route = self.route();
        let seam = [-0.18, 0.18].map(|offset| Vec2::new(SEAM_X + offset, route[1].z));
        let mut seam_floor_m = [0.0; 2];
        let mut seam_headroom_m = [0.0; 2];
        for (i, point) in seam.into_iter().enumerate() {
            let origin = Vec3::new(point.x, route[1].y + 1.05, point.y);
            let floor = cast(&physics.space, origin, origin - Vec3::Y * 2.0)
                .ok_or("cave seam has no Rapier floor")?;
            let roof = cast(&physics.space, origin, origin + Vec3::Y * 2.0)
                .ok_or("cave seam has no Rapier ceiling")?;
            let owner = [WEST, EAST][i];
            if floor.owner != owner || roof.owner != owner {
                return Err("cave seam Rapier collider ownership changed".into());
            }
            seam_floor_m[i] = floor.position.y;
            seam_headroom_m[i] = roof.position.y - floor.position.y;
        }
        if (seam_floor_m[0] - seam_floor_m[1]).abs() > 0.12
            || seam_headroom_m.into_iter().any(|height| height < 1.85)
        {
            return Err("cave seam does not provide continuous capsule clearance".into());
        }

        let first = route[0].lerp(route[1], 0.08);
        let last = route[3].lerp(route[2], 0.12);
        let floor = cast(
            &physics.space,
            first + Vec3::Y * 0.75,
            first - Vec3::Y * 0.45,
        )
        .ok_or("cave high inlet has no support")?;
        let mut body = new_walker(floor.position + Vec3::Y * (EYE_HEIGHT_M - EYE_OFFSET_M + 0.02));
        let mut completed_x_m = [0.0; 2];
        for (index, waypoints) in [[route[1], route[2], last], [route[2], route[1], first]]
            .into_iter()
            .enumerate()
        {
            for waypoint in waypoints {
                walk_to(&mut body, &mut physics.space, waypoint)?;
            }
            completed_x_m[index] = body.position.x;
        }
        Ok(CaveTraverse {
            support_triangles: [self.support_triangles[&WEST], self.support_triangles[&EAST]],
            seam_floor_m,
            seam_headroom_m,
            completed_x_m,
        })
    }

    fn cook(host: Arc<[TerrainRecipeBinding; 2]>, outlet_xz: Vec2) -> Result<Self, String> {
        let inlet = Self::INLET_XZ;
        let route = [
            Vec3::new(inlet.x, host_height(inlet) + 0.03, inlet.y),
            Vec3::new(11.0, 1.00, 43.0),
            Vec3::new(8.5, 0.70, 43.0),
            Vec3::new(outlet_xz.x, river_surface(outlet_xz.y) - 0.05, outlet_xz.y),
        ];
        let mut recipe = RockRecipe::preset(RockFormation::Limestone, 14.0, 4.5, 0xe793_4612);
        recipe.output = RockOutput::Tunnel;
        recipe.bedding_strike_deg = 29.0;
        recipe.bedding_dip_deg = -12.0;
        recipe.passages = vec![RockPassageSpec {
            waypoints_m: route.iter().map(|point| point.to_array()).collect(),
            half_width_m: Self::HALF_WIDTH_M,
            headroom_m: HEADROOM_M,
            vault_rise_m: 0.22,
            flat_floor_allowance_m: FLOOR_ALLOWANCE_M,
        }];
        let anchor = TerrainRockCaveBindings {
            caves: BTreeMap::from([(SOURCE, recipe)]),
        };
        let terrains = host.each_ref().map(|tile| &tile.terrain);
        let (groups, errors) = group_bound_caves(
            &terrains,
            anchor
                .caves
                .iter()
                .map(|(&source, recipe)| (0, source, recipe)),
        );
        let [group] = groups.as_slice() else {
            return Err(format!(
                "Rainline cave needs one shared support group: {errors:?}"
            ));
        };
        if group.tiles != [0, 1] || !errors.is_empty() {
            return Err("Rainline cave must cross both accepted tiles".into());
        }
        let recipe = &anchor.caves[&SOURCE];
        let patches = preview_bound_cave_group_in_scene(
            &[&host[0], &host[1]],
            std::slice::from_ref(recipe),
            [],
        )?;
        let [west, east] = patches.as_slice() else {
            return Err("Rainline cave cook returned incomplete support".into());
        };
        let surfaces = [
            TileSurface {
                id: WEST,
                terrain: &host[0],
                patch: west,
                material: recipe,
            },
            TileSurface {
                id: EAST,
                terrain: &host[1],
                patch: east,
                material: recipe,
            },
        ];
        let products = cook_products(&surfaces)?;
        Ok(Self::finished(
            CaveHost::Demo(host),
            CaveEndpointId {
                source: SOURCE,
                passage: 0,
                endpoint: CaveEndpoint::End,
            },
            anchor.caves,
            vec![[PATCH_MIN, PATCH_MAX]],
            products,
        ))
    }

    fn finished(
        host: CaveHost,
        selection: CaveEndpointId,
        recipes: BTreeMap<NodeId, RockRecipe>,
        patches: Vec<[Vec2; 2]>,
        products: CaveProducts,
    ) -> Self {
        let passages = passage_views(&recipes, selection);
        let mut cave = Self {
            host,
            recipes: Arc::new(recipes),
            passages,
            selection,
            endpoints: Arc::from([]),
            patches: patches.into(),
            mesh: Arc::new(products.mesh),
            support_triangles: Arc::new(products.support_triangles),
            physics: Arc::new(Mutex::new(products.physics)),
        };
        cave.endpoints = cave.snapshot_endpoints();
        cave
    }

    fn snapshot_endpoints(&self) -> Arc<[CaveEndpointState]> {
        self.recipes
            .iter()
            .flat_map(|(&source, recipe)| {
                recipe
                    .passages
                    .iter()
                    .enumerate()
                    .flat_map(move |(passage, spec)| {
                        [CaveEndpoint::Start, CaveEndpoint::End]
                            .into_iter()
                            .filter_map(move |endpoint| {
                                let id = CaveEndpointId {
                                    source,
                                    passage,
                                    endpoint,
                                };
                                if !self.is_scene() && id != self.selection {
                                    return None;
                                }
                                let position = Vec3::from_array(
                                    spec.waypoints_m[endpoint.waypoint(spec.waypoints_m.len())],
                                );
                                let range = position.y - spec.flat_floor_allowance_m - 0.2
                                    ..=position.y + 0.2;
                                let surface_open = self
                                    .top_support(position.xz())
                                    .is_some_and(|support| range.contains(&support.position.y));
                                Some(CaveEndpointState {
                                    id,
                                    position,
                                    surface_open,
                                })
                            })
                    })
            })
            .collect()
    }
}

impl CaveEndpoint {
    fn waypoint(self, count: usize) -> usize {
        match self {
            Self::Start => 0,
            Self::End => count - 1,
        }
    }
}

fn passage_views(
    recipes: &BTreeMap<NodeId, RockRecipe>,
    selection: CaveEndpointId,
) -> Vec<CavePassage> {
    recipes
        .iter()
        .flat_map(|(&source, recipe)| {
            recipe
                .passages
                .iter()
                .enumerate()
                .map(move |(index, passage)| {
                    let mut route: Vec<_> = passage
                        .waypoints_m
                        .iter()
                        .copied()
                        .map(Vec3::from_array)
                        .collect();
                    if source == selection.source
                        && index == selection.passage
                        && selection.endpoint == CaveEndpoint::Start
                    {
                        route.reverse();
                    }
                    CavePassage {
                        source,
                        index,
                        route,
                        half_width_m: passage.half_width_m,
                        headroom_m: passage.headroom_m,
                        vault_rise_m: passage.vault_rise_m,
                        flat_floor_allowance_m: passage.flat_floor_allowance_m,
                    }
                })
        })
        .collect()
}

struct CaveProducts {
    mesh: Mesh,
    support_triangles: BTreeMap<NodeId, usize>,
    physics: CaveCollision,
}

fn cook_products(surfaces: &[TileSurface<'_>]) -> Result<CaveProducts, String> {
    let mesh = render_patch(surfaces);
    mesh.validate()?;
    let mut space = RapierSpace3D::new();
    let mut support_triangles = BTreeMap::new();
    for surface in surfaces {
        install_tile(&mut space, surface.id, surface.patch)?;
        support_triangles.insert(surface.id, surface.patch.triangle_indices.len() / 3);
    }
    space.step(1.0 / 60.0);
    Ok(CaveProducts {
        mesh,
        support_triangles,
        physics: CaveCollision {
            space,
            walker: new_walker(Vec3::ZERO),
        },
    })
}

fn smooth(v: f32) -> f32 {
    let t = v.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn mound_height(xz: Vec2) -> f32 {
    let across = 1.0 - smooth(((xz.y - 43.35).abs() - 1.40) / 1.92);
    let ridge = smooth((xz.x - 6.75) / 2.60) * smooth((15.95 - xz.x) / 1.85);
    3.65 * ridge * across
}

fn host_height(xz: Vec2) -> f32 {
    let natural = surface_vertex(xz.x, xz.y).position[1];
    let shore = smooth((xz.x - PATCH_MIN.x) / 1.15) * smooth((7.40 - xz.x) / 1.75);
    let along = 1.0 - smooth(((xz.y - 43.45).abs() - 1.26) / 1.72);
    let levelling = (river_surface(xz.y) - 0.08 - natural).max(0.0) * shore * along;
    natural + levelling + mound_height(xz)
}

fn host_tile(min_x: f32) -> TerrainRecipeBinding {
    let terrain = RoadTerrain {
        width: SAMPLES,
        height: SAMPLES,
        origin_xz_m: [min_x, PATCH_MIN.y],
        cell_size_m: CELL_M,
        heights_m: (0..SAMPLES)
            .flat_map(|z| {
                (0..SAMPLES).map(move |x| {
                    host_height(Vec2::new(
                        min_x + x as f32 * CELL_M,
                        PATCH_MIN.y + z as f32 * CELL_M,
                    ))
                })
            })
            .collect(),
    };
    TerrainRecipeBinding {
        recipe: TerrainRecipe {
            features: vec![TerrainFeature::ProtectedPad {
                id: "rainline-cave-outer-bank".into(),
                center_xz_m: [min_x + 0.55, PATCH_MIN.y + 0.55],
                radius_m: 0.22,
                elevation_m: 0.0,
            }],
            ..TerrainRecipe::default()
        },
        source: terrain.clone(),
        terrain,
        residual_m: None,
    }
}

fn cast(space: &RapierSpace3D, from: Vec3, to: Vec3) -> Option<CaveSupport> {
    let hit = space.direct_state().intersect_ray(from, to, 1, &[])?;
    Some(CaveSupport {
        position: hit.point,
        normal: hit.normal,
        owner: hit.body_id?,
    })
}

fn install_tile(
    space: &mut RapierSpace3D,
    owner: NodeId,
    patch: &RoadPatchMesh,
) -> Result<(), String> {
    space.add_rigid_body(
        owner,
        &RigidBodyConfig3D {
            body_type: BodyType::Fixed,
            ..Default::default()
        },
    );
    let collider = space.add_collider(
        owner,
        ShapeConfig3D::TriMesh {
            vertices: patch
                .positions_m
                .iter()
                .copied()
                .map(Vec3::from_array)
                .collect(),
            indices: patch
                .triangle_indices
                .chunks_exact(3)
                .map(|tri| [tri[0], tri[1], tri[2]])
                .collect(),
        },
        0.0,
        0.8,
        1,
        1,
    );
    if !collider
        .and_then(|handle| space.colliders.get(handle))
        .is_some_and(|collider| collider.shape().as_trimesh().is_some())
    {
        return Err("Rainline Rapier declined a RockForge support tile".into());
    }
    Ok(())
}

fn new_walker(center: Vec3) -> CharacterBody3D {
    let mut walker = CharacterBody3D::new(
        WALKER,
        center,
        Collider3D::Sphere {
            radius: CAPSULE_RADIUS_M,
        },
    )
    .with_shape(ShapeConfig3D::CapsuleY {
        half_height: CAPSULE_HALF_HEIGHT_M,
        radius: CAPSULE_RADIUS_M,
    });
    walker.floor_snap_length = 0.23;
    walker
}

fn step_capsule(
    body: &mut CharacterBody3D,
    space: &mut RapierSpace3D,
    displacement: Vec3,
    dt: f32,
) {
    body.velocity = displacement / dt - Vec3::Y * 1.15;
    body.move_and_slide_rapier(dt, space);
}

fn walk_to(
    body: &mut CharacterBody3D,
    space: &mut RapierSpace3D,
    waypoint: Vec3,
) -> Result<(), String> {
    const DT: f32 = 1.0 / 60.0;
    for _ in 0..580 {
        let delta = waypoint.xz() - body.position.xz();
        if delta.length() < 0.07 {
            return Ok(());
        }
        let motion = delta.normalize() * 1.90 * DT;
        step_capsule(body, space, Vec3::new(motion.x, 0.0, motion.y), DT);
    }
    Err(format!(
        "cave capsule stopped at {:?} before {:?}",
        body.position, waypoint
    ))
}

fn sample_host(tile: &RoadTerrain, p: Vec2) -> f32 {
    let local = (p - Vec2::from_array(tile.origin_xz_m)) / tile.cell_size_m;
    let width = tile.width as usize;
    let x = (local.x.max(0.0) as usize).min(width - 2);
    let z = (local.y.max(0.0) as usize).min(tile.height as usize - 2);
    let u = (local.x - x as f32).clamp(0.0, 1.0);
    let v = (local.y - z as f32).clamp(0.0, 1.0);
    let i = z * width + x;
    let [a, b, c, d] = [i, i + 1, i + width, i + width + 1].map(|index| tile.heights_m[index]);
    if u + v <= 1.0 {
        a * (1.0 - u - v) + b * u + c * v
    } else {
        b * (1.0 - v) + c * (1.0 - u) + d * (u + v - 1.0)
    }
}

fn render_patch(surfaces: &[TileSurface<'_>]) -> Mesh {
    fn key(point: [f32; 3]) -> [u32; 3] {
        point.map(|value| if value == 0.0 { 0 } else { value.to_bits() })
    }
    let mut normals = HashMap::<[u32; 3], Vec3>::new();
    for tile in surfaces {
        let patch = tile.patch;
        for face in patch.triangle_indices.chunks_exact(3) {
            let corners = [face[0], face[1], face[2]].map(|i| patch.positions_m[i as usize]);
            let [a, b, c] = corners.map(Vec3::from_array);
            let normal = (b - a).cross(c - a);
            for corner in corners {
                *normals.entry(key(corner)).or_default() += normal;
            }
        }
    }
    let mut mesh = Mesh::default();
    for tile in surfaces {
        let patch = tile.patch;
        let material = RockMaterial::from_recipe(tile.material);
        let base = mesh.vertices.len() as u32;
        mesh.vertices
            .extend(patch.positions_m.iter().map(|&position| {
                let p = Vec3::from_array(position);
                let normal = normals
                    .get(&key(position))
                    .copied()
                    .unwrap_or(Vec3::Y)
                    .normalize_or(Vec3::Y);
                let host = sample_host(&tile.terrain.terrain, p.xz());
                if p.y > host - 0.07 {
                    let mut surface = surface_vertex(p.x, p.z);
                    if (p.y - surface.position[1]).abs() < 0.09 {
                        surface.position = position;
                        return surface;
                    }
                }
                let strata = (p.y * 12.9 + p.x * 1.73 + p.z * 0.39).sin() * 0.5 + 0.5;
                let sample = material.sample(
                    p,
                    RockMaterialMasks {
                        mineral: 0.55,
                        strata,
                        deposition: normal.y.max(0.0) * 0.24,
                        crevice_ao: if p.y < host - 0.5 { 0.65 } else { 0.90 },
                        fracture_age: 0.81,
                        moisture: (0.78 - (p.y - river_surface(p.z)) * 0.18).clamp(0.10, 0.85),
                        erosion: 0.3,
                    },
                );
                Vertex::new(p, normal, sample.albedo, 1)
            }));
        mesh.indices
            .extend(patch.triangle_indices.iter().map(|index| base + index));
    }
    mesh
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cave_outlet_moves_without_replacing_its_inlet_or_tile_boundary() {
        let original = LiveCave::build().unwrap();
        let destination = LiveCave::original_xz() + LiveCave::EDIT_OFFSET_XZ;
        let edited = original.edited_to(destination).unwrap();
        assert_eq!(edited.portal().xz(), destination);
        assert_eq!(edited.route()[..3], original.route()[..3]);
        assert_eq!(edited.recipes.len(), 1);
        assert_eq!(
            edited.recipe().passages[0].waypoints_m,
            edited
                .route()
                .iter()
                .map(|point| point.to_array())
                .collect::<Vec<_>>()
        );
        assert!(original.edited_to(Vec2::splat(f32::NAN)).is_err());
        assert!(original.edited_to(destination + Vec2::Y).is_err());
        assert_ne!(original.mesh().vertices.len(), 0);
        assert_ne!(
            bytemuck::cast_slice::<_, u8>(&original.mesh().vertices),
            bytemuck::cast_slice::<_, u8>(&edited.mesh().vertices)
        );
        let restored = edited.edited_to(LiveCave::original_xz()).unwrap();
        assert_eq!(restored.mesh().indices, original.mesh().indices);
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(&restored.mesh().vertices),
            bytemuck::cast_slice::<_, u8>(&original.mesh().vertices)
        );
        for x in 0..=(PATCH_MAX.x - PATCH_MIN.x) as u32 * 2 {
            for z in [PATCH_MIN.y, PATCH_MAX.y] {
                let x = PATCH_MIN.x + x as f32 * CELL_M;
                let support = edited.top_support(Vec2::new(x, z)).unwrap();
                assert!((support.position.y - surface_vertex(x, z).position[1]).abs() < 0.0001);
            }
        }
        for z in 0..=(PATCH_MAX.y - PATCH_MIN.y) as u32 * 2 {
            for x in [PATCH_MIN.x, PATCH_MAX.x] {
                let z = PATCH_MIN.y + z as f32 * CELL_M;
                let support = edited.top_support(Vec2::new(x, z)).unwrap();
                assert!((support.position.y - surface_vertex(x, z).position[1]).abs() < 0.0001);
            }
        }
    }

    #[test]
    fn cave_capsule_crosses_the_seam_in_both_directions_after_portal_edit() {
        let original = LiveCave::build().unwrap();
        let edited = original
            .edited_to(LiveCave::original_xz() + LiveCave::EDIT_OFFSET_XZ)
            .unwrap();
        for cave in [&original, &edited] {
            let receipt = cave.verify_traverse().unwrap();
            assert!(
                receipt
                    .support_triangles
                    .into_iter()
                    .all(|triangles| triangles > 300)
            );
            assert!(receipt.completed_x_m[0] < SEAM_X && receipt.completed_x_m[1] > SEAM_X);
            let seam = cave.route()[1];
            let eye = seam + Vec3::Y * (EYE_HEIGHT_M - FLOOR_ALLOWANCE_M + 0.02);
            assert!(!cave.overlaps_player(eye));
            assert!(cave.overlaps_player(eye + Vec3::Z * 1.27));
        }
        let old_only = original.edit_overlap_witness(&edited).unwrap();
        let new_only = edited.edit_overlap_witness(&original).unwrap();
        assert!(!original.overlaps_player(old_only) && edited.overlaps_player(old_only));
        assert!(!edited.overlaps_player(new_only) && original.overlaps_player(new_only));
    }

    #[test]
    fn cave_capsule_enters_and_leaves_the_original_terrain_boundary() {
        let cave = LiveCave::build().unwrap();
        let start = Vec2::new(15.25, PATCH_MIN.y - 0.025);
        let floor = crate::rainline::road::ground_height(start.x, start.y);
        let mut eye = Vec3::new(start.x, floor + EYE_HEIGHT_M, start.y);
        const DT: f32 = 1.0 / 60.0;
        let motion = Vec3::Z * 0.035;
        for _ in 0..10 {
            eye = cave.step_player(eye, motion, DT);
        }
        assert!(eye.z > PATCH_MIN.y + 0.21);
        let inside = cave.support_below(eye).unwrap();
        assert!((eye.y - EYE_HEIGHT_M - inside.position.y).abs() < 0.09);
        for _ in 0..10 {
            eye = cave.step_player(eye, -motion, DT);
        }
        assert!(eye.z < PATCH_MIN.y);
        let outside = crate::rainline::road::ground_height(eye.x, eye.z);
        assert!((eye.y - EYE_HEIGHT_M - outside).abs() < 0.12);
    }
}
