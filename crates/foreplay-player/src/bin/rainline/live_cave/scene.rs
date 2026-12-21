// SPDX-License-Identifier: MPL-2.0
//! Accepted FSCN cave-graph overlays for Rainline's native player.

use foreplay_ir::{
    IrScene,
    road::{ROAD_CLASS, ROAD_CROSSING_CLASS},
    rock_recipe::RockRecipeBinding,
    terrain_recipe::TERRAIN_RECIPE_CLASS,
};
use foreplay_terrain::rockforge::preview_bound_cave_in_scene;

use super::*;

const SHEET_ORIGIN: Vec2 = Vec2::new(-49.0, -68.0);
const SHEET_CELLS: [i32; 2] = [196, 268];
const MAX_OVERLAY_TILES: usize = 64;
const MAX_OVERLAY_TRIANGLES: usize = 800_000;

struct SceneTile {
    id: NodeId,
    binding: TerrainRecipeBinding,
    cells: [[i32; 2]; 2],
}

pub(super) struct SceneCaveHost {
    tiles: Vec<SceneTile>,
    anchors: BTreeMap<NodeId, usize>,
    nodes: Vec<foreplay_ir::IrNode>,
    occupancy: Vec<Option<usize>>,
    baseline: BTreeMap<NodeId, RockRecipe>,
}

impl LiveCave {
    pub fn from_scene(
        scene: &IrScene,
        source: NodeId,
        passage: usize,
        endpoint: CaveEndpoint,
    ) -> Result<Self, String> {
        let selection = CaveEndpointId {
            source,
            passage,
            endpoint,
        };
        let (host, recipes) = SceneCaveHost::read(scene)?;
        if !recipes
            .get(&source)
            .is_some_and(|recipe| recipe.passages.get(passage).is_some())
        {
            return Err(
                "selected RockForge source and passage are not accepted in this FSCN scene".into(),
            );
        }
        Self::cook_authored(Arc::new(host), selection, recipes)
    }

    pub(super) fn edit_authored(
        &self,
        host: Arc<SceneCaveHost>,
        outlet_xz: Vec2,
    ) -> Result<Self, String> {
        self.prepare_endpoint_edits(
            host,
            self.recipes.as_ref().clone(),
            &[CaveEndpointEdit {
                id: self.selection,
                xz: outlet_xz,
            }],
            true,
        )
    }

    /// Deterministic overrides relative to the accepted scene, in endpoint
    /// inventory order. The fixed Y coordinates remain author-owned.
    pub fn endpoint_edits(&self) -> Vec<CaveEndpointEdit> {
        self.endpoints
            .iter()
            .filter_map(|state| {
                let original = match &self.host {
                    CaveHost::Demo(_) => Self::original_xz(),
                    CaveHost::Authored(host) => {
                        let route =
                            &host.baseline[&state.id.source].passages[state.id.passage].waypoints_m;
                        let original = route[state.id.endpoint.waypoint(route.len())];
                        Vec2::new(original[0], original[2])
                    }
                };
                let xz = state.position.xz();
                (xz != original).then_some(CaveEndpointEdit { id: state.id, xz })
            })
            .collect()
    }

    /// Restore one complete checkpoint's sparse overrides against its source
    /// FSCN, independent of edits made after that checkpoint.
    pub fn restore_endpoints(&self, edits: &[CaveEndpointEdit]) -> Result<Self, String> {
        match &self.host {
            CaveHost::Demo(_) => match edits {
                [] => self.edited_to(Self::original_xz()),
                [edit] if edit.id == self.selection => self.edited_to(edit.xz),
                _ => Err("unsupported endpoint overrides for the Rainline demo cave".into()),
            },
            CaveHost::Authored(host) => {
                self.prepare_endpoint_edits(Arc::clone(host), host.baseline.clone(), edits, false)
            }
        }
    }

    fn prepare_endpoint_edits(
        &self,
        host: Arc<SceneCaveHost>,
        mut recipes: BTreeMap<NodeId, RockRecipe>,
        edits: &[CaveEndpointEdit],
        preserve_current_openings: bool,
    ) -> Result<Self, String> {
        let mut moved = BTreeMap::new();
        for &CaveEndpointEdit { id, xz } in edits {
            let current = self
                .endpoint_state(id)
                .ok_or("unknown authored RockForge cave endpoint")?;
            if !xz.is_finite() || !self.contains_point(xz) {
                return Err("authored cave portal leaves the accepted terrain overlay".into());
            }
            if moved
                .insert(id, preserve_current_openings && current.surface_open)
                .is_some()
            {
                return Err("duplicate authored cave endpoint override".into());
            }
            let route = &mut recipes
                .get_mut(&id.source)
                .expect("validated authored cave")
                .passages[id.passage]
                .waypoints_m;
            let index = id.endpoint.waypoint(route.len());
            route[index][0] = xz.x;
            route[index][2] = xz.y;
        }
        if &recipes == self.recipes.as_ref() {
            return Ok(self.clone());
        }
        let candidate = Self::cook_authored(host, self.selection, recipes)?;
        for (id, was_open) in moved {
            if was_open
                && !candidate
                    .endpoint_state(id)
                    .is_some_and(|state| state.surface_open)
            {
                return Err(
                    "edited cave portal must retain its opening at the terrain surface".into(),
                );
            }
        }
        Ok(candidate)
    }

    fn cook_authored(
        host: Arc<SceneCaveHost>,
        selection: CaveEndpointId,
        recipes: BTreeMap<NodeId, RockRecipe>,
    ) -> Result<Self, String> {
        let terrains: Vec<_> = host
            .tiles
            .iter()
            .map(|tile| &tile.binding.terrain)
            .collect();
        let (groups, errors) = group_bound_caves(
            &terrains,
            recipes
                .iter()
                .map(|(&source, recipe)| (host.anchors[&source], source, recipe)),
        );
        if let Some((_, source, error)) = errors.first() {
            return Err(format!("FSCN RockForge source {source:?}: {error}"));
        }
        let mut membership: Vec<_> = (groups.len()..groups.len() + host.tiles.len()).collect();
        for (group_index, group) in groups.iter().enumerate() {
            for &tile in &group.tiles {
                membership[tile] = group_index;
            }
        }

        let mut by_tile = BTreeMap::new();
        let mut triangles = 0_usize;
        let mut accept = |index, patch: RoadPatchMesh, material| {
            triangles += patch.triangle_indices.len() / 3;
            if triangles > MAX_OVERLAY_TRIANGLES {
                return Err(
                    "Rainline FSCN cave overlay exceeds the live triangle budget".to_owned(),
                );
            }
            host.check_cooked_boundary(index, &membership, &patch)?;
            by_tile.insert(index, (patch, material));
            Ok(())
        };
        let mut carved = vec![false; host.tiles.len()];
        for group in groups {
            let group_tiles: Vec<_> = group
                .tiles
                .iter()
                .map(|&index| &host.tiles[index].binding)
                .collect();
            let material = *group.caves.keys().next().expect("bound group has a cave");
            let caves: Vec<_> = group.caves.into_values().cloned().collect();
            let meshes = preview_bound_cave_group_in_scene(&group_tiles, &caves, &host.nodes)?;
            for (index, patch) in group.tiles.into_iter().zip(meshes) {
                accept(index, patch, material)?;
                carved[index] = true;
            }
        }
        let base_material = *recipes
            .keys()
            .next()
            .expect("authored cave has an accepted recipe");
        for (index, tile) in host.tiles.iter().enumerate() {
            if !carved[index] {
                let restore = preview_bound_cave_in_scene(&tile.binding, &[], &host.nodes)?;
                accept(index, restore, base_material)?;
            }
        }
        let surfaces: Vec<_> = by_tile
            .iter()
            .map(|(&index, (patch, material))| TileSurface {
                id: host.tiles[index].id,
                terrain: &host.tiles[index].binding,
                patch,
                material: &recipes[material],
            })
            .collect();
        let products = cook_products(&surfaces)?;
        let patches = host.tiles.iter().map(SceneTile::bounds).collect();
        Ok(Self::finished(
            CaveHost::Authored(host),
            selection,
            recipes,
            patches,
            products,
        ))
    }

    pub(super) fn verify_authored_traverse(
        &self,
        space: &mut RapierSpace3D,
    ) -> Result<CaveTraverse, String> {
        let route = self.route();
        let passage = self.selected_passage();
        let clearance = |position: Vec3| -> Option<(CaveSupport, CaveSupport)> {
            let eye = position + Vec3::Y * (passage.headroom_m * 0.5);
            let floor = cast(
                space,
                eye,
                position - Vec3::Y * (passage.flat_floor_allowance_m + 0.4),
            )?;
            let roof = cast(
                space,
                eye,
                eye + Vec3::Y * (passage.headroom_m + passage.vault_rise_m),
            )?;
            Some((floor, roof))
        };
        let mut seam = None;
        for pair in route.windows(2) {
            let horizontal = (pair[1] - pair[0]).xz().length();
            let samples = (horizontal / 0.12).ceil().clamp(2.0, 1500.0) as usize;
            let mut previous: Option<(CaveSupport, CaveSupport)> = None;
            for step in 0..=samples {
                let position = pair[0].lerp(pair[1], step as f32 / samples as f32);
                let next = clearance(position);
                if let (Some((a, a_roof)), Some((b, b_roof))) = (previous, next)
                    && a.owner != b.owner
                    && a.owner == a_roof.owner
                    && b.owner == b_roof.owner
                    && (a.position.y - b.position.y).abs() < 0.12
                    && a_roof.position.y - a.position.y >= 1.85
                    && b_roof.position.y - b.position.y >= 1.85
                {
                    seam = Some([(a, a_roof), (b, b_roof)]);
                    break;
                }
                previous = next;
            }
            if seam.is_some() {
                break;
            }
        }
        let seam =
            seam.ok_or("authored passage has no walkable covered seam on the selected route")?;
        let first = route[0].lerp(route[1], 0.08);
        let last = route[route.len() - 1].lerp(route[route.len() - 2], 0.12);
        let first_floor = cast(
            space,
            first + Vec3::Y * passage.headroom_m * 0.5,
            first - Vec3::Y * (passage.flat_floor_allowance_m + 0.45),
        )
        .ok_or("authored passage inlet has no support")?;
        let mut body =
            new_walker(first_floor.position + Vec3::Y * (EYE_HEIGHT_M - EYE_OFFSET_M + 0.02));
        let middle = &route[1..route.len() - 1];
        for &point in middle.iter().chain([&last]) {
            walk_to(&mut body, space, point)?;
        }
        let finished = body.position.x;
        for &point in middle.iter().rev().chain([&first]) {
            walk_to(&mut body, space, point)?;
        }
        Ok(CaveTraverse {
            support_triangles: seam.map(|(floor, _)| self.support_triangles[&floor.owner]),
            seam_floor_m: seam.map(|(floor, _)| floor.position.y),
            seam_headroom_m: seam.map(|(floor, roof)| roof.position.y - floor.position.y),
            completed_x_m: [finished, body.position.x],
        })
    }
}

fn cell_index(x: i32, z: i32) -> Option<usize> {
    if !(0..SHEET_CELLS[0]).contains(&x) || !(0..SHEET_CELLS[1]).contains(&z) {
        return None;
    }
    Some((z * SHEET_CELLS[0] + x) as usize)
}

fn sheet_cells(xz: Vec2) -> Result<[i32; 2], String> {
    let raw = (xz - SHEET_ORIGIN) / CELL_M;
    let snapped = raw.round();
    if !raw.is_finite()
        || !raw.cmpge(Vec2::ZERO).all()
        || !raw
            .cmple(Vec2::new(SHEET_CELLS[0] as f32, SHEET_CELLS[1] as f32))
            .all()
        || xz != SHEET_ORIGIN + CELL_M * snapped
    {
        return Err("FSCN cave tiles must align to Rainline's 0.5 m terrain sheet".into());
    }
    Ok(snapped.to_array().map(|value| value as i32))
}

impl SceneTile {
    fn bounds(&self) -> [Vec2; 2] {
        self.cells
            .map(|[x, z]| SHEET_ORIGIN + CELL_M * Vec2::new(x as f32, z as f32))
    }
}

impl SceneCaveHost {
    fn read(scene: &IrScene) -> Result<(Self, BTreeMap<NodeId, RockRecipe>), String> {
        let tile_nodes: Vec<_> = scene
            .nodes
            .values()
            .filter(|node| node.class_name == TERRAIN_RECIPE_CLASS)
            .collect();
        if tile_nodes.is_empty() || tile_nodes.len() > MAX_OVERLAY_TILES {
            return Err("Rainline FSCN requires 1–64 accepted terrain overlay tiles".into());
        }
        let mut host = Self {
            tiles: Vec::with_capacity(tile_nodes.len()),
            anchors: BTreeMap::new(),
            nodes: scene
                .nodes
                .values()
                .filter(|node| matches!(node.class_name.as_str(), ROAD_CLASS | ROAD_CROSSING_CLASS))
                .cloned()
                .collect(),
            occupancy: vec![None; (SHEET_CELLS[0] * SHEET_CELLS[1]) as usize],
            baseline: BTreeMap::new(),
        };
        let mut recipes = BTreeMap::new();
        for node in tile_nodes {
            let binding = TerrainRecipeBinding::from_node(node)?;
            let terrain = &binding.terrain;
            if terrain.cell_size_m != CELL_M
                || terrain
                    .heights_m
                    .iter()
                    .any(|&height| !(-250.0..=250.0).contains(&height))
            {
                return Err(
                    "FSCN cave overlay requires 0.5 m spacing and heights within ±250 m".into(),
                );
            }
            let low = sheet_cells(Vec2::from_array(terrain.origin_xz_m))?;
            let high = sheet_cells(Vec2::from_array(terrain.bounds_max_xz_m()))?;
            for z in low[1]..high[1] {
                for x in low[0]..high[0] {
                    let occupied =
                        &mut host.occupancy[cell_index(x, z).expect("validated sheet bounds")];
                    if occupied.replace(host.tiles.len()).is_some() {
                        return Err("FSCN cave overlay tiles overlap in Rainline".into());
                    }
                }
            }
            for (source, recipe) in TerrainRockCaveBindings::from_node(node)?.caves {
                let source_node = scene.nodes.get(&source).ok_or_else(|| {
                    format!("FSCN accepted cave refers to missing RockForge source {source:?}")
                })?;
                RockRecipeBinding::from_node(source_node)?;
                if host.anchors.insert(source, host.tiles.len()).is_some() {
                    return Err(format!(
                        "FSCN RockForge source {source:?} has more than one terrain owner"
                    ));
                }
                recipes.insert(source, recipe);
            }
            host.tiles.push(SceneTile {
                id: node.id,
                binding,
                cells: [low, high],
            });
        }
        let mut seams = BTreeMap::new();
        for tile in &host.tiles {
            host.check_tile_boundary(tile, &mut seams)?;
        }
        host.baseline = recipes.clone();
        Ok((host, recipes))
    }

    fn owner(&self, x: i32, z: i32) -> Option<usize> {
        self.occupancy[cell_index(x, z)?]
    }

    fn check_tile_boundary(
        &self,
        tile: &SceneTile,
        seams: &mut BTreeMap<[i32; 2], f32>,
    ) -> Result<(), String> {
        let [[x0, z0], [x1, z1]] = tile.cells;
        let width = tile.binding.terrain.width as usize;
        let mut check = |x, z| {
            let i = (z - z0) as usize * width + (x - x0) as usize;
            let point = SHEET_ORIGIN + CELL_M * Vec2::new(x as f32, z as f32);
            let height = tile.binding.terrain.heights_m[i];
            if seams
                .insert([x, z], height)
                .is_some_and(|neighbor| neighbor != height)
            {
                return Err(format!(
                    "FSCN cave terrain tiles disagree at their shared seam at {point:?}"
                ));
            }
            if self.corner_owners(x, z).contains(&None)
                && (height - surface_vertex(point.x, point.y).position[1]).abs() > 0.0001
            {
                return Err(format!(
                    "FSCN overlay exterior differs from Rainline terrain at {point:?}"
                ));
            }
            Ok(())
        };
        for x in x0..=x1 {
            for z in [z0, z1] {
                check(x, z)?;
            }
        }
        for z in z0..=z1 {
            for x in [x0, x1] {
                check(x, z)?;
            }
        }
        Ok(())
    }

    fn corner_owners(&self, x: i32, z: i32) -> [Option<usize>; 4] {
        [(x - 1, z - 1), (x, z - 1), (x - 1, z), (x, z)].map(|(x, z)| self.owner(x, z))
    }

    fn check_cooked_boundary(
        &self,
        tile: usize,
        membership: &[usize],
        mesh: &RoadPatchMesh,
    ) -> Result<(), String> {
        for &[x, y, z] in &mesh.positions_m {
            let local = (Vec2::new(x, z) - SHEET_ORIGIN) / CELL_M;
            let grid = local.round();
            let ix = grid.x as i32;
            let iz = grid.y as i32;
            let on_x = (local.x - grid.x).abs() < 1e-5;
            let on_z = (local.y - grid.y).abs() < 1e-5;
            let baseline = |x, z| surface_vertex(x, z).position[1];
            let outside_group = |owners: &[Option<usize>]| {
                owners
                    .iter()
                    .flatten()
                    .any(|&index| membership[index] != membership[tile])
            };
            let raw = || sample_host(&self.tiles[tile].binding.terrain, Vec2::new(x, z));
            let expected = if on_x && on_z {
                let owners = self.corner_owners(ix, iz);
                if owners.contains(&None) {
                    Some(baseline(x, z))
                } else {
                    outside_group(&owners).then(raw)
                }
            } else if on_x && !on_z {
                let cell_z = local.y.floor() as i32;
                let owners = [self.owner(ix - 1, cell_z), self.owner(ix, cell_z)];
                if owners.contains(&None) {
                    let z0 = SHEET_ORIGIN.y + cell_z as f32 * CELL_M;
                    let v = local.y.fract();
                    Some(baseline(x, z0) * (1.0 - v) + baseline(x, z0 + CELL_M) * v)
                } else {
                    outside_group(&owners).then(raw)
                }
            } else if on_z && !on_x {
                let cell_x = local.x.floor() as i32;
                let owners = [self.owner(cell_x, iz - 1), self.owner(cell_x, iz)];
                if owners.contains(&None) {
                    let x0 = SHEET_ORIGIN.x + cell_x as f32 * CELL_M;
                    let u = local.x.fract();
                    Some(baseline(x0, z) * (1.0 - u) + baseline(x0 + CELL_M, z) * u)
                } else {
                    outside_group(&owners).then(raw)
                }
            } else {
                None
            };
            if expected.is_some_and(|height| (y - height).abs() > 0.00025) {
                return Err("FSCN cave or road changes a protected Rainline terrain seam".into());
            }
        }
        Ok(())
    }
}

/// A portable authored three-tile graph with two overlapping routes at
/// different elevations. The caller can save it through Foreplay's FSCN codec.
pub(crate) fn graph_proof_scene() -> Result<(IrScene, NodeId, Vec2), String> {
    let mut scene = IrScene::new("Rainline authored RockForge graph");
    let ids = [811, 812, 813].map(|id| NodeId::new(id, 1).unwrap());
    let source = NodeId::new(814, 1).unwrap();
    let mut bindings = Vec::new();
    for ((left, right), id) in [(3.0, 9.0), (9.0, 14.0), (14.0, 19.0)].into_iter().zip(ids) {
        let mut tile = host_tile(left);
        tile.terrain.width = ((right - left) / CELL_M) as u32 + 1;
        tile.terrain.heights_m = (0..tile.terrain.height)
            .flat_map(|z| {
                (0..tile.terrain.width).map(move |x| {
                    let p = Vec2::new(left + x as f32 * CELL_M, PATCH_MIN.y + z as f32 * CELL_M);
                    host_height(p) + mound_height(p) * (2.50 / 3.65)
                })
            })
            .collect();
        tile.source = tile.terrain.clone();
        tile.insert_command(id, format!("Rainline terrain {left}–{right} m"))?
            .apply(&mut scene)
            .map_err(|error| error.to_string())?;
        bindings.push(tile);
    }
    let inlet = LiveCave::INLET_XZ;
    let outlet = LiveCave::original_xz();
    let upper_in = Vec2::new(15.02, 43.0);
    let upper_out = Vec2::new(8.12, 43.15);
    let floor = |tile: usize, xz: Vec2| sample_host(&bindings[tile].terrain, xz) + 0.018;
    let mut recipe = RockRecipe::preset(RockFormation::Limestone, 15.0, 6.8, 0xe793_4612);
    recipe.output = RockOutput::Tunnel;
    recipe.passages = vec![
        RockPassageSpec {
            waypoints_m: vec![
                [inlet.x, floor(2, inlet), inlet.y],
                [11.0, 1.0, 43.0],
                [8.5, 0.70, 43.0],
                [outlet.x, river_surface(outlet.y) - 0.05, outlet.y],
            ],
            half_width_m: LiveCave::HALF_WIDTH_M,
            headroom_m: HEADROOM_M,
            vault_rise_m: 0.22,
            flat_floor_allowance_m: FLOOR_ALLOWANCE_M,
        },
        RockPassageSpec {
            waypoints_m: vec![
                [upper_in.x, floor(2, upper_in), upper_in.y],
                [11.0, 4.17, 43.05],
                [upper_out.x, floor(0, upper_out), upper_out.y],
            ],
            half_width_m: 0.68,
            headroom_m: 1.95,
            vault_rise_m: 0.16,
            flat_floor_allowance_m: FLOOR_ALLOWANCE_M,
        },
    ];
    RockRecipeBinding {
        recipe: recipe.clone(),
    }
    .insert_command(source, "Stacked limestone passage".into())?
    .apply(&mut scene)
    .map_err(|error| error.to_string())?;
    let binding = TerrainRockCaveBindings {
        caves: BTreeMap::from([(source, recipe)]),
    };
    binding
        .update_command(&scene.nodes[&ids[0]])?
        .apply(&mut scene)
        .map_err(|error| error.to_string())?;
    Ok((scene, source, outlet + LiveCave::EDIT_OFFSET_XZ))
}

/// Three physically joined routes for a lowered, two-way hydraulic junction.
/// Endpoint order is donor then receivers, with an exact shared 3D position.
pub(crate) fn split_proof_scene() -> Result<(IrScene, NodeId), String> {
    let (mut scene, source, _) = graph_proof_scene()?;
    let anchor = NodeId::new(811, 1).unwrap();
    let mut accepted = TerrainRockCaveBindings::from_node(&scene.nodes[&anchor])?;
    let recipe = accepted
        .caves
        .get_mut(&source)
        .expect("proof source is accepted");
    let high_portal = recipe.passages[0].waypoints_m[0];
    let junction = [8.8, 0.74, 43.0];
    let west = LiveCave::original_xz();
    let east = Vec2::new(4.62, 44.58);
    let outfall = |point: Vec2| [point.x, river_surface(point.y) - 0.05, point.y];
    let donor = RockPassageSpec {
        waypoints_m: vec![high_portal, [11.8, 1.06, 43.0], junction],
        half_width_m: 0.98,
        headroom_m: 1.88,
        vault_rise_m: 0.06,
        flat_floor_allowance_m: FLOOR_ALLOWANCE_M,
    };
    let receiver = |via, outlet, width| RockPassageSpec {
        waypoints_m: vec![junction, via, outfall(outlet)],
        half_width_m: width,
        headroom_m: 1.88,
        vault_rise_m: 0.07,
        flat_floor_allowance_m: FLOOR_ALLOWANCE_M,
    };
    recipe.passages = vec![
        donor,
        receiver([7.1, 0.56, 42.86], west, 0.96),
        receiver([7.1, 0.52, 44.27], east, 0.76),
    ];
    let source_recipe = RockRecipeBinding {
        recipe: recipe.clone(),
    };
    source_recipe
        .update_command(&scene.nodes[&source])?
        .apply(&mut scene)
        .map_err(|error| error.to_string())?;
    accepted
        .update_command(&scene.nodes[&anchor])?
        .apply(&mut scene)
        .map_err(|error| error.to_string())?;
    Ok((scene, source))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn authored_cave_moves_one_saved_endpoint_across_real_tile_geometry() {
        let (scene, source, destination) = graph_proof_scene().unwrap();
        let loaded = IrScene::from_fscn_str(&scene.to_fscn_string()).unwrap();
        let original = LiveCave::from_scene(&loaded, source, 0, CaveEndpoint::End).unwrap();
        assert_eq!(original.patches().len(), 3);
        assert_eq!(original.passages().len(), 2);
        assert_eq!(original.source_id(), source);
        assert_eq!(original.passage_index(), 0);
        assert_eq!(original.endpoint(), CaveEndpoint::End);
        assert!(original.is_scene());
        let edited = original.edited_to(destination).unwrap();
        assert_eq!(edited.portal().xz(), destination);
        assert_eq!(edited.portal().y, original.portal().y);
        assert_eq!(edited.route()[..3], original.route()[..3]);
        assert_eq!(edited.passages()[1].route, original.passages()[1].route);
        assert_eq!(
            edited.top_support(Vec2::new(18.7, 45.5)).unwrap().owner,
            NodeId::new(813, 1).unwrap()
        );
        for cave in [&original, &edited] {
            let proof = cave.verify_traverse().unwrap();
            assert!(proof.completed_x_m[0] < 6.0);
            assert!(proof.completed_x_m[1] > 15.0);
        }
        let upper = LiveCave::from_scene(&loaded, source, 1, CaveEndpoint::Start).unwrap();
        assert_eq!(upper.portal(), original.passages()[1].route[0]);
        assert_eq!(upper.route()[0], original.passages()[1].route[2]);
        assert!(original.edited_to(Vec2::new(16.0, 48.0)).is_err());
        assert!(LiveCave::from_scene(&loaded, source, 2, CaveEndpoint::End).is_err());
    }

    #[test]
    fn authored_overlay_containment_excludes_gaps_and_rejects_exterior_steps() {
        let (mut scene, source, _) = graph_proof_scene().unwrap();
        let isolated = host_tile(21.0);
        let id = NodeId::new(821, 1).unwrap();
        isolated
            .insert_command(id, "Separate terrain overlay".into())
            .unwrap()
            .apply(&mut scene)
            .unwrap();
        let cave = LiveCave::from_scene(&scene, source, 0, CaveEndpoint::End).unwrap();
        assert!(cave.contains_point(Vec2::new(22.0, 43.0)));
        assert!(!cave.contains_point(Vec2::new(20.0, 43.0)));
        assert!(cave.top_support(Vec2::new(20.0, 43.0)).is_none());
        let mut raised = isolated;
        raised.source.heights_m[0] += 0.25;
        raised.terrain.heights_m[0] += 0.25;
        raised
            .update_command(&scene.nodes[&id])
            .unwrap()
            .apply(&mut scene)
            .unwrap();
        assert!(
            LiveCave::from_scene(&scene, source, 0, CaveEndpoint::End)
                .err()
                .unwrap()
                .contains("overlay exterior differs")
        );
    }

    #[test]
    fn authored_overlay_rejects_a_shared_edge_mismatch_outside_the_cave_group() {
        let (mut scene, _, _) = graph_proof_scene().unwrap();
        let mut neighbor = host_tile(19.0);
        let id = NodeId::new(822, 1).unwrap();
        neighbor
            .insert_command(id, "Connected terrain without a cave".into())
            .unwrap()
            .apply(&mut scene)
            .unwrap();
        assert!(SceneCaveHost::read(&scene).is_ok());

        let seam = 8 * SAMPLES as usize;
        neighbor.source.heights_m[seam] += 0.25;
        neighbor.terrain.heights_m[seam] += 0.25;
        neighbor
            .update_command(&scene.nodes[&id])
            .unwrap()
            .apply(&mut scene)
            .unwrap();
        assert!(
            SceneCaveHost::read(&scene)
                .err()
                .unwrap()
                .contains("shared seam")
        );
    }

    #[test]
    fn selecting_other_endpoints_reuses_support_and_restores_sparse_edits_from_baseline() {
        let (scene, source, destination) = graph_proof_scene().unwrap();
        let original = LiveCave::from_scene(&scene, source, 0, CaveEndpoint::End).unwrap();
        let lower = original.selected_endpoint();
        let upper = CaveEndpointId {
            source,
            passage: 1,
            endpoint: CaveEndpoint::Start,
        };
        assert_eq!(original.endpoints().len(), 4);
        assert!(
            original
                .endpoints()
                .windows(2)
                .all(|pair| pair[0].id < pair[1].id)
        );
        assert!(original.endpoint_state(lower).unwrap().surface_open);
        assert!(original.endpoint_state(upper).unwrap().surface_open);
        let moved = original.edited_to(destination).unwrap();
        let earlier_edits = moved.endpoint_edits();
        assert_eq!(
            earlier_edits,
            [CaveEndpointEdit {
                id: lower,
                xz: destination
            }]
        );

        let selected = moved.select_endpoint(upper).unwrap();
        assert!(moved.shares_geometry(&selected));
        assert_eq!(selected.endpoints(), moved.endpoints());
        assert_eq!(
            selected.portal(),
            moved.endpoint_state(upper).unwrap().position
        );
        assert_eq!(selected.route()[0], moved.passages()[1].route[2]);
        let upper_destination = selected.portal().xz() + Vec2::Y * 0.11;
        let both = selected.edited_to(upper_destination).unwrap();
        assert_eq!(
            both.endpoint_state(lower).unwrap().position.xz(),
            destination
        );
        assert_eq!(
            both.endpoint_edits(),
            [
                CaveEndpointEdit {
                    id: lower,
                    xz: destination
                },
                CaveEndpointEdit {
                    id: upper,
                    xz: upper_destination
                },
            ]
        );
        let switched_back = both.select_endpoint(lower).unwrap();
        assert!(both.shares_geometry(&switched_back));
        assert_eq!(switched_back.portal().xz(), destination);
        let restored = both.restore_endpoints(&earlier_edits).unwrap();
        assert_eq!(restored.selected_endpoint(), upper);
        assert_eq!(restored.endpoint_edits(), earlier_edits);
        assert_eq!(
            restored.portal(),
            original.endpoint_state(upper).unwrap().position
        );
        assert!(both.restore_endpoints(&[earlier_edits[0]; 2]).is_err());
        assert!(
            both.restore_endpoints(&[])
                .unwrap()
                .endpoint_edits()
                .is_empty()
        );
    }

    #[test]
    fn split_graph_preserves_one_enclosed_junction_and_two_open_receivers() {
        let (scene, source) = split_proof_scene().unwrap();
        let cave = LiveCave::from_scene(&scene, source, 1, CaveEndpoint::End).unwrap();
        let donor = CaveEndpointId {
            source,
            passage: 0,
            endpoint: CaveEndpoint::End,
        };
        let junction = cave.endpoint_state(donor).unwrap();
        assert!(!junction.surface_open);
        assert_eq!(cave.passages()[1].route[0], junction.position);
        assert_eq!(cave.passages()[2].route[0], junction.position);
        let donor_selected = cave.select_endpoint(donor).unwrap();
        assert!(cave.shares_geometry(&donor_selected));
        let roof = cave.ceiling_above(Vec3::new(11.0, 2.0, 43.0)).unwrap();
        assert!((2.80..3.04).contains(&roof), "{roof}");
        assert!(
            cave.endpoint_state(cave.selected_endpoint())
                .unwrap()
                .surface_open
        );
        let other = CaveEndpointId {
            source,
            passage: 2,
            endpoint: CaveEndpoint::End,
        };
        assert!(cave.endpoint_state(other).unwrap().surface_open);
    }
}
