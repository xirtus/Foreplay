// SPDX-License-Identifier: MPL-2.0
//! Carve authored passages through the installed terrain mesh.

use std::collections::{HashMap, HashSet};

use bevy_math::{Vec2, Vec3};
use foreplay_core::sdf_caves::SdfField;
use foreplay_ir::{
    IrNode,
    road::{ROAD_CLASS, ROAD_CROSSING_CLASS, RoadCrossingSpec, RoadSpec, RoadTerrain},
    rock_recipe::RockRecipe,
    terrain_recipe::{TerrainRecipe, TerrainRecipeBinding},
};

use super::RockCaveField;
use crate::roads::{
    authored::RoadPatchMesh,
    scene::{SceneRoad, cook_scene_roads, read_surface_checkpoint},
    surface_state::RoadSurfaceState,
};

const MAX_PRISMS: usize = 3_000_000;
const MAX_SUPPORT_MESH_ELEMENTS: usize = 3_000_000;
const MAX_PASSAGE_DISTANCE_EVALUATIONS: usize = 48_000_000;
const MAX_CAVE_TILES: usize = 32;
const TILE_PADDING_M: f32 = 0.31;

/// A protected pad reserves its top surface. The subsurface may still be carved.
pub fn terrain_permits_cave_opening(recipe: &TerrainRecipe, xz: Vec2) -> bool {
    recipe
        .features
        .iter()
        .all(|feature| !feature.protects_surface(xz.to_array(), 0.18))
}

pub fn preview_bound_cave(
    binding: &TerrainRecipeBinding,
    caves: &[RockRecipe],
) -> Result<RoadPatchMesh, String> {
    preview_bound_cave_on_roads(binding, caves, &[], &[], None)
}

/// Cook a world-space cave preview with the roads and checkpoints installed on this tile.
pub fn preview_bound_cave_in_scene<'a>(
    terrain: &TerrainRecipeBinding,
    caves: &[RockRecipe],
    nodes: impl IntoIterator<Item = &'a IrNode>,
) -> Result<RoadPatchMesh, String> {
    let inputs = scene_cave_inputs(terrain, nodes)?;
    preview_bound_cave_on_roads(
        terrain,
        caves,
        &inputs.roads,
        &inputs.crossings,
        inputs.checkpoint.as_ref(),
    )
}

/// Cook one connected group from the same terrain and Causeway inputs used by
/// scene load. Returns every member in input order, or an error without a
/// partial result. Pass the members returned by [`cave_tile_group`] or
/// [`crate::rockforge::group_bound_caves`].
pub fn preview_bound_cave_group_in_scene<'a>(
    terrains: &[&TerrainRecipeBinding],
    caves: &[RockRecipe],
    nodes: impl IntoIterator<Item = &'a IrNode>,
) -> Result<Vec<RoadPatchMesh>, String> {
    if terrains.is_empty() || terrains.len() > MAX_CAVE_TILES {
        return Err("invalid RockForge cave terrain tile group".into());
    }
    let nodes: Vec<_> = nodes.into_iter().collect();
    let mut surfaces = Vec::with_capacity(terrains.len());
    let mut inputs = Vec::with_capacity(terrains.len());
    for terrain in terrains {
        let tile = scene_cave_inputs(terrain, nodes.iter().copied())?;
        let surface = cook_surface(terrain, &tile.roads, tile.checkpoint.as_ref())?;
        check_support_budget(surfaces.iter().chain([&surface]))?;
        surfaces.push(surface);
        inputs.push(tile);
    }
    let meshes: Vec<_> = surfaces.iter().collect();
    carve_bound_terrain_tiles(&meshes, caves, |xz| {
        terrains.iter().zip(&inputs).all(|(terrain, inputs)| {
            terrain_permits_cave_opening(&terrain.recipe, xz)
                && roads_permit_cave_opening(
                    inputs.roads.iter().map(|road| &road.spec),
                    &inputs.crossings,
                    xz,
                )
        })
    })
}

struct SceneCaveInputs {
    roads: Vec<SceneRoad>,
    crossings: Vec<RoadCrossingSpec>,
    checkpoint: Option<RoadSurfaceState>,
}

fn scene_cave_inputs<'a>(
    terrain: &TerrainRecipeBinding,
    nodes: impl IntoIterator<Item = &'a IrNode>,
) -> Result<SceneCaveInputs, String> {
    let mut roads = Vec::new();
    let mut crossings = Vec::new();
    let mut checkpoint = None;
    for node in nodes
        .into_iter()
        .filter(|node| matches!(node.class_name.as_str(), ROAD_CLASS | ROAD_CROSSING_CLASS))
    {
        if !RoadTerrain::from_node(node)
            .is_ok_and(|binding| binding.as_ref() == Some(&terrain.terrain))
        {
            continue;
        }
        if node.class_name == ROAD_CLASS {
            roads.push(SceneRoad::from_node(node)?);
            if let Some(state) = read_surface_checkpoint(node)?
                && checkpoint.replace(state).is_some()
            {
                return Err(
                    "terrain cave preview supports one road surface checkpoint per tile".into(),
                );
            }
        } else {
            crossings.push(RoadCrossingSpec::from_node(node)?);
        }
    }
    Ok(SceneCaveInputs {
        roads,
        crossings,
        checkpoint,
    })
}

pub fn preview_bound_cave_on_roads(
    binding: &TerrainRecipeBinding,
    caves: &[RockRecipe],
    roads: &[SceneRoad],
    crossings: &[RoadCrossingSpec],
    checkpoint: Option<&RoadSurfaceState>,
) -> Result<RoadPatchMesh, String> {
    let surface = cook_surface(binding, roads, checkpoint)?;
    carve_bound_terrain_surface(&surface, caves, |xz| {
        terrain_permits_cave_opening(&binding.recipe, xz)
            && roads_permit_cave_opening(roads.iter().map(|road| &road.spec), crossings, xz)
    })
}

fn cook_surface(
    binding: &TerrainRecipeBinding,
    roads: &[SceneRoad],
    checkpoint: Option<&RoadSurfaceState>,
) -> Result<RoadPatchMesh, String> {
    binding.validate()?;
    let base = cook_scene_roads(&binding.terrain, roads)?;
    let network = match checkpoint {
        Some(state) if roads.len() == 1 => {
            state.deformed_network(&base).map_err(|e| e.to_string())?
        }
        Some(_) => {
            return Err("a tile with persistent surface state supports one authored road".into());
        }
        None => base,
    };
    Ok(network.surface_mesh())
}

/// Keep vehicle surfaces and crossing approaches intact while allowing a
/// passage to travel underneath an unbroken road deck.
pub fn roads_permit_cave_opening<'a>(
    roads: impl IntoIterator<Item = &'a RoadSpec>,
    crossings: impl IntoIterator<Item = &'a RoadCrossingSpec>,
    point: Vec2,
) -> bool {
    let clear_of = |path: &[[f32; 3]], width: f32| {
        let safe_distance = width + 0.18;
        path.windows(2).all(|pair| {
            let a = Vec2::new(pair[0][0], pair[0][2]);
            let b = Vec2::new(pair[1][0], pair[1][2]);
            let span = b - a;
            let t = (span.dot(point - a) / span.length_squared().max(1e-10)).clamp(0.0, 1.0);
            point.distance_squared(a + span * t) > safe_distance * safe_distance
        })
    };
    roads
        .into_iter()
        .all(|road| clear_of(&road.points_m, road.half_width_m + road.shoulder_m))
        && crossings
            .into_iter()
            .all(|crossing| clear_of(&[crossing.start_m, crossing.end_m], crossing.half_width_m))
}

struct SolidTerrain;

impl SdfField for SolidTerrain {
    fn sample(&self, _point: Vec3) -> f32 {
        -1.0
    }
}

#[derive(Clone, Copy)]
struct Bounds {
    min: Vec2,
    max: Vec2,
}

impl Bounds {
    fn empty() -> Self {
        Self {
            min: Vec2::splat(f32::INFINITY),
            max: Vec2::splat(f32::NEG_INFINITY),
        }
    }

    fn add(&mut self, p: Vec2) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }

    fn intersects(self, other: Self) -> bool {
        self.min.cmple(other.max).all() && self.max.cmpge(other.min).all()
    }

    fn contains(self, other: Self) -> bool {
        self.min.cmple(other.min).all() && self.max.cmpge(other.max).all()
    }

    fn overlaps_interior(self, other: Self) -> bool {
        self.min.cmplt(other.max).all() && self.max.cmpgt(other.min).all()
    }
}

#[derive(Clone, Copy)]
struct PassageFootprint {
    a: Vec2,
    b: Vec2,
    radius: f32,
}

impl PassageFootprint {
    fn bounds(self) -> Bounds {
        let margin = Vec2::splat(self.radius);
        Bounds {
            min: self.a.min(self.b) - margin,
            max: self.a.max(self.b) + margin,
        }
    }

    fn intersects(self, area: Bounds) -> bool {
        if !self.bounds().intersects(area) {
            return false;
        }
        let span = self.b - self.a;
        let mut enter: f32 = 0.0;
        let mut exit: f32 = 1.0;
        for axis in 0..2 {
            if span[axis].abs() <= 1e-8 {
                if !(area.min[axis]..=area.max[axis]).contains(&self.a[axis]) {
                    enter = 2.0;
                    break;
                }
                continue;
            }
            let t0 = (area.min[axis] - self.a[axis]) / span[axis];
            let t1 = (area.max[axis] - self.a[axis]) / span[axis];
            enter = enter.max(t0.min(t1));
            exit = exit.min(t0.max(t1));
        }
        if enter <= exit {
            return true;
        }
        let radius2 = self.radius * self.radius;
        if [self.a, self.b]
            .iter()
            .any(|p| p.distance_squared(p.clamp(area.min, area.max)) < radius2)
        {
            return true;
        }
        [
            area.min,
            area.max,
            Vec2::new(area.min.x, area.max.y),
            Vec2::new(area.max.x, area.min.y),
        ]
        .into_iter()
        .any(|p| {
            let t = (span.dot(p - self.a) / span.length_squared()).clamp(0.0, 1.0);
            p.distance_squared(self.a + span * t) < radius2
        })
    }
}

fn passage_footprints(caves: &[RockRecipe]) -> Result<Vec<PassageFootprint>, String> {
    if caves.len() > 16 {
        return Err("too many RockForge passages in one terrain group".into());
    }
    let mut footprints = Vec::new();
    for recipe in caves {
        let field = checked_cave_field(recipe)?;
        let expansion = field.weathering * field.weather_scale_m.min(4.0);
        for passage in &field.passages {
            let radius = passage.half_width_m + expansion + TILE_PADDING_M;
            footprints.extend(passage.waypoints.windows(2).map(|edge| PassageFootprint {
                a: xz(edge[0]),
                b: xz(edge[1]),
                radius,
            }));
        }
    }
    Ok(footprints)
}

fn checked_cave_field(recipe: &RockRecipe) -> Result<RockCaveField<SolidTerrain>, String> {
    recipe.validate()?;
    RockCaveField::from_recipe(SolidTerrain, recipe)
}

#[derive(Clone, Copy)]
struct TileSeam {
    axis: usize,
    plane: f32,
    lo: f32,
    hi: f32,
}

fn shared_seam(a: Bounds, b: Bounds) -> Option<TileSeam> {
    for axis in 0..2 {
        let other = 1 - axis;
        let lo = a.min[other].max(b.min[other]);
        let hi = a.max[other].min(b.max[other]);
        if lo >= hi {
            continue;
        }
        if a.max[axis] == b.min[axis] || b.max[axis] == a.min[axis] {
            return Some(TileSeam {
                axis,
                plane: a.max[axis].min(b.max[axis]),
                lo,
                hi,
            });
        }
    }
    None
}

fn check_tile_union(tiles: &[Bounds], footprints: &[PassageFootprint]) -> Result<(), String> {
    for (i, &tile) in tiles.iter().enumerate() {
        if tiles[..i]
            .iter()
            .any(|&other| tile.overlaps_interior(other))
        {
            return Err("RockForge cave terrain tiles overlap".into());
        }
    }
    let mut connected = vec![false; tiles.len()];
    connected[0] = true;
    let mut pending = vec![0];
    while let Some(i) = pending.pop() {
        for (other, &tile) in tiles.iter().enumerate() {
            if !connected[other] && shared_seam(tiles[i], tile).is_some() {
                connected[other] = true;
                pending.push(other);
            }
        }
    }
    if connected.contains(&false) {
        return Err("RockForge cave terrain tiles must share a connected edge".into());
    }

    // Classify the tile union's empty rectangles once for the group. Every
    // passage segment can then test the same gaps without rebuilding the grid.
    let axes = std::array::from_fn::<_, 2, _>(|axis| {
        let mut coordinates: Vec<_> = tiles
            .iter()
            .flat_map(|tile| [tile.min[axis], tile.max[axis]])
            .collect();
        coordinates.sort_unstable_by(f32::total_cmp);
        coordinates.dedup();
        coordinates
    });
    let bounds = Bounds {
        min: Vec2::new(axes[0][0], axes[1][0]),
        max: Vec2::new(axes[0][axes[0].len() - 1], axes[1][axes[1].len() - 1]),
    };
    let mut gaps = Vec::new();
    for horizontal in axes[0].windows(2) {
        for vertical in axes[1].windows(2) {
            let cell = Bounds {
                min: Vec2::new(horizontal[0], vertical[0]),
                max: Vec2::new(horizontal[1], vertical[1]),
            };
            if !tiles.iter().any(|tile| tile.contains(cell)) {
                gaps.push(cell);
            }
        }
    }
    if footprints.iter().any(|footprint| {
        !bounds.contains(footprint.bounds()) || gaps.iter().any(|&cell| footprint.intersects(cell))
    }) {
        return Err("RockForge passage crosses an uncovered terrain gap or tile boundary".into());
    }
    Ok(())
}

/// Resolve the accepted terrain tiles covering the padded cave passage.
/// The anchor is the only result when it contains the entire route.
pub fn cave_tile_group(
    terrains: &[&RoadTerrain],
    anchor: usize,
    caves: &[RockRecipe],
) -> Result<Vec<usize>, String> {
    let source = terrains
        .get(anchor)
        .ok_or("unknown RockForge anchor terrain tile")?;
    source.validate()?;
    let bounds_of = |terrain: &RoadTerrain| Bounds {
        min: Vec2::from_array(terrain.origin_xz_m),
        max: Vec2::from_array(terrain.bounds_max_xz_m()),
    };
    let anchor_bounds = bounds_of(source);
    let footprints = passage_footprints(caves)?;
    if footprints
        .iter()
        .all(|footprint| anchor_bounds.contains(footprint.bounds()))
    {
        return Ok(vec![anchor]);
    }
    if !footprints
        .iter()
        .any(|footprint| footprint.intersects(anchor_bounds))
    {
        return Err("RockForge passage does not reach its anchor terrain tile".into());
    }
    let mut members = Vec::new();
    let mut tiles = Vec::new();
    for (index, &terrain) in terrains.iter().enumerate() {
        let tile = bounds_of(terrain);
        if !footprints
            .iter()
            .any(|footprint| footprint.intersects(tile))
        {
            continue;
        }
        terrain.validate()?;
        if terrain.cell_size_m != source.cell_size_m {
            return Err("RockForge cave terrain tiles require the same cell spacing".into());
        }
        let offset = (tile.min - anchor_bounds.min) / source.cell_size_m;
        if (offset - offset.round()).abs().max_element() > 1e-3 {
            return Err("RockForge cave terrain tiles require aligned sample coordinates".into());
        }
        members.push(index);
        tiles.push(tile);
        if members.len() > MAX_CAVE_TILES {
            return Err("RockForge passage exceeds the terrain tile group budget".into());
        }
    }
    check_tile_union(&tiles, &footprints)?;
    Ok(members)
}

struct Volume {
    field: RockCaveField<SolidTerrain>,
    bounds: Bounds,
    segments: usize,
}

fn xz(point: Vec3) -> Vec2 {
    Vec2::new(point.x, point.z)
}

fn bounds(points: [Vec3; 3]) -> Bounds {
    let mut bounds = Bounds::empty();
    for point in points {
        bounds.add(xz(point));
    }
    bounds
}

/// Replace exposed triangles and derive cave walls from independent vertical
/// prisms under those exact triangles. The top and the prism share scalar
/// samples and intersection points, so the rim cannot leave a support cap.
pub fn carve_bound_terrain_surface(
    mesh: &RoadPatchMesh,
    caves: &[RockRecipe],
    permits_opening: impl Fn(Vec2) -> bool,
) -> Result<RoadPatchMesh, String> {
    if caves.is_empty() {
        return Ok(mesh.clone());
    }
    carve_welded_surface(mesh, caves, permits_opening, &[]).map(|(mesh, _)| mesh)
}

fn surface_bounds(mesh: &RoadPatchMesh) -> Result<Bounds, String> {
    if mesh.positions_m.is_empty()
        || mesh.triangle_indices.is_empty()
        || !mesh.triangle_indices.len().is_multiple_of(3)
        || mesh
            .triangle_indices
            .iter()
            .any(|&index| index as usize >= mesh.positions_m.len())
        || mesh.positions_m.iter().flatten().any(|v| !v.is_finite())
    {
        return Err("invalid RockForge bound terrain surface".into());
    }
    let mut terrain_bounds = Bounds::empty();
    for &[x, _, z] in &mesh.positions_m {
        terrain_bounds.add(Vec2::new(x, z));
    }
    if !terrain_bounds.min.cmplt(terrain_bounds.max).all() {
        return Err("RockForge terrain surface requires a nonzero XZ extent".into());
    }
    Ok(terrain_bounds)
}

fn check_support_budget<'a>(
    meshes: impl IntoIterator<Item = &'a RoadPatchMesh>,
) -> Result<(), String> {
    let mut vertices = 0_usize;
    let mut triangles = 0_usize;
    for mesh in meshes {
        vertices = vertices.saturating_add(mesh.positions_m.len());
        triangles = triangles.saturating_add(mesh.triangle_indices.len() / 3);
    }
    if vertices > MAX_SUPPORT_MESH_ELEMENTS || triangles > MAX_SUPPORT_MESH_ELEMENTS {
        return Err("RockForge cave terrain group exceeds the support mesh budget".into());
    }
    Ok(())
}

fn seam_edges(mesh: &RoadPatchMesh, seam: TileSeam) -> Result<HashSet<[[u32; 3]; 2]>, String> {
    let mut edges = HashSet::new();
    let mut intervals = Vec::new();
    let other = 1 - seam.axis;
    for triangle in mesh.triangle_indices.chunks_exact(3) {
        for [a, b] in [
            [triangle[0], triangle[1]],
            [triangle[1], triangle[2]],
            [triangle[2], triangle[0]],
        ] {
            let [a, b] = [a, b].map(|id| Vec3::from_array(mesh.positions_m[id as usize]));
            let [pa, pb] = [xz(a), xz(b)];
            if pa[seam.axis] != seam.plane || pb[seam.axis] != seam.plane {
                continue;
            }
            let low = pa[other].min(pb[other]);
            let high = pa[other].max(pb[other]);
            if low >= seam.hi || high <= seam.lo || low == high {
                continue;
            }
            let mut edge = [point_key(a), point_key(b)];
            edge.sort_unstable();
            if low < seam.lo || high > seam.hi || !edges.insert(edge) {
                return Err("RockForge cave terrain seam topology is incompatible".into());
            }
            intervals.push([low, high]);
        }
    }
    intervals.sort_unstable_by(|a, b| a[0].total_cmp(&b[0]));
    let mut cursor = seam.lo;
    for [low, high] in intervals {
        if low != cursor {
            return Err("RockForge cave terrain seam has unmatched edge segments".into());
        }
        cursor = high;
    }
    if cursor != seam.hi {
        return Err("RockForge cave terrain seam has unmatched edge segments".into());
    }
    Ok(edges)
}

/// Cook neighboring tiles on one welded support surface, then return each
/// triangle to the source tile whose terrain prism produced it.
pub fn carve_bound_terrain_tiles(
    meshes: &[&RoadPatchMesh],
    caves: &[RockRecipe],
    permits_opening: impl Fn(Vec2) -> bool,
) -> Result<Vec<RoadPatchMesh>, String> {
    if meshes.is_empty() || meshes.len() > MAX_CAVE_TILES {
        return Err("invalid RockForge cave terrain tile group".into());
    }
    check_support_budget(meshes.iter().copied())?;
    if caves.is_empty() {
        return Ok(meshes.iter().map(|mesh| (*mesh).clone()).collect());
    }
    if let [mesh] = meshes {
        return carve_bound_terrain_surface(mesh, caves, permits_opening).map(|mesh| vec![mesh]);
    }
    let tiles = meshes
        .iter()
        .map(|mesh| surface_bounds(mesh))
        .collect::<Result<Vec<_>, _>>()?;
    let footprints = passage_footprints(caves)?;
    check_tile_union(&tiles, &footprints)?;
    for (i, &tile) in tiles.iter().enumerate() {
        for (j, &other) in tiles[..i].iter().enumerate() {
            if let Some(seam) = shared_seam(tile, other)
                && seam_edges(meshes[i], seam)? != seam_edges(meshes[j], seam)?
            {
                return Err(
                    "RockForge cave terrain seam has mismatched heights or refinement".into(),
                );
            }
        }
    }

    let mut welded = Builder::new(&RoadPatchMesh {
        positions_m: Vec::new(),
        triangle_indices: Vec::new(),
    });
    let mut tile_starts = Vec::new();
    for mesh in meshes {
        tile_starts.push(welded.mesh.triangle_indices.len() / 3);
        let vertices: Vec<_> = mesh
            .positions_m
            .iter()
            .map(|p| welded.vertex(Vec3::from_array(*p)))
            .collect();
        welded.mesh.triangle_indices.extend(
            mesh.triangle_indices
                .iter()
                .map(|&id| vertices[id as usize]),
        );
    }
    let (carved, ranges) =
        carve_welded_surface(&welded.mesh, caves, permits_opening, &tile_starts)?;
    let split = ranges
        .windows(2)
        .map(|range| {
            let mut local = Builder::new(&RoadPatchMesh {
                positions_m: Vec::new(),
                triangle_indices: Vec::new(),
            });
            for &id in &carved.triangle_indices[range[0]..range[1]] {
                let local_id = local.vertex(Vec3::from_array(carved.positions_m[id as usize]));
                local.mesh.triangle_indices.push(local_id);
            }
            local.mesh
        })
        .collect();
    Ok(split)
}

fn carve_welded_surface(
    mesh: &RoadPatchMesh,
    caves: &[RockRecipe],
    permits_opening: impl Fn(Vec2) -> bool,
    tile_starts: &[usize],
) -> Result<(RoadPatchMesh, Vec<usize>), String> {
    if caves.len() > 16 {
        return Err("invalid RockForge bound cave count".into());
    }
    check_support_budget([mesh])?;
    let terrain_bounds = surface_bounds(mesh)?;
    let mut min_floor = f32::INFINITY;
    let mut pitch: f32 = 0.30;
    let mut volumes = Vec::with_capacity(caves.len());
    for recipe in caves {
        let field = checked_cave_field(recipe)?;
        let expansion = field.weathering * field.weather_scale_m.min(4.0);
        let mut area = Bounds::empty();
        for passage in &field.passages {
            let radius = Vec2::splat(passage.half_width_m + expansion + TILE_PADDING_M);
            pitch = pitch
                .min(passage.half_width_m * 0.40)
                .min(passage.headroom_m * 0.30);
            for &waypoint in &passage.waypoints {
                area.add(xz(waypoint) - radius);
                area.add(xz(waypoint) + radius);
                min_floor = min_floor.min(waypoint.y - passage.flat_floor_allowance_m);
            }
        }
        if !terrain_bounds.contains(area) {
            return Err("RockForge passage must fit within the selected terrain support".into());
        }
        let segments = field
            .passages
            .iter()
            .map(|passage| passage.waypoints.len() - 1)
            .sum();
        volumes.push(Volume {
            field,
            bounds: area,
            segments,
        });
    }
    pitch = pitch.max(0.045);
    let point = |id: u32| Vec3::from_array(mesh.positions_m[id as usize]);
    let triangles = || {
        mesh.triangle_indices
            .chunks_exact(3)
            .map(|tri| [tri[0], tri[1], tri[2]])
    };
    let mut candidates = Vec::new();
    let mut max_height = f32::NEG_INFINITY;
    let mut max_edge: f32 = 0.0;
    let mut edges = HashSet::new();
    let mut segment_visits = 0_usize;
    for (n, triangle) in triangles().enumerate() {
        let points = triangle.map(point);
        let area = bounds(points);
        let segments: usize = volumes
            .iter()
            .filter(|volume| volume.bounds.intersects(area))
            .map(|volume| volume.segments)
            .sum();
        if segments == 0 {
            continue;
        }
        segment_visits = segment_visits.saturating_add(segments);
        for [a, b] in [[0, 1], [1, 2], [2, 0]] {
            max_edge = max_edge.max(xz(points[a]).distance(xz(points[b])));
            edges.insert(edge_key(triangle[a], triangle[b]));
        }
        for p in points {
            max_height = max_height.max(p.y);
        }
        candidates.push(n);
    }
    let bottom = min_floor - pitch * 1.5;
    let divisions = (max_edge / pitch).ceil().max(1.0) as usize;
    let layers = ((max_height - bottom) / pitch).ceil().max(1.0) as usize;
    let prism_count = candidates
        .len()
        .saturating_mul(divisions)
        .saturating_mul(divisions)
        .saturating_mul(layers);
    if divisions > 32 || layers > 256 || prism_count > MAX_PRISMS {
        return Err("RockForge passage exceeds the bounded terrain carve budget".into());
    }
    let samples_per_triangle = (divisions + 1) * (divisions + 2) / 2;
    let sample_count = samples_per_triangle * (layers + 2);
    if segment_visits.saturating_mul(sample_count) > MAX_PASSAGE_DISTANCE_EVALUATIONS {
        return Err("RockForge passage complexity exceeds the terrain distance budget".into());
    }
    let mut result = Builder::new(mesh);
    let mut open = vec![false; volumes.len()];
    let mut visible_faces = 0;
    let mut pending = candidates.into_iter().peekable();
    let mut tile_cuts = tile_starts.iter().copied().peekable();
    let mut ranges = Vec::with_capacity(tile_starts.len() + 1);
    for (n, triangle) in triangles().enumerate() {
        if tile_cuts.next_if_eq(&n).is_some() {
            ranges.push(result.mesh.triangle_indices.len());
        }
        if pending.peek() != Some(&n) {
            stitch_unchanged_triangle(&mut result, triangle, divisions, &edges);
            continue;
        }
        pending.next();
        // Put shared source edges in a canonical interpolation order.
        let mut order = triangle;
        order.sort_unstable();
        let base = order.map(point);
        let winding = (point(triangle[1]) - point(triangle[0]))
            .cross(point(triangle[2]) - point(triangle[0]));
        let local_bounds = bounds(base);
        let local_volumes: Vec<_> = volumes
            .iter()
            .enumerate()
            .filter(|(_, volume)| volume.bounds.intersects(local_bounds))
            .collect();
        let sample = |p| Sample {
            p,
            d: local_volumes
                .iter()
                .map(|(_, v)| v.field.void_distance(p))
                .fold(f32::INFINITY, f32::min),
        };
        let mut columns = Vec::with_capacity((divisions + 1) * (divisions + 2) / 2);
        let mut row = Vec::with_capacity(divisions + 1);
        for z in 0..=divisions {
            row.push(columns.len());
            for x in 0..=divisions - z {
                let p = weighted(base, [divisions - x - z, x, z], divisions);
                let mut depth = Vec::with_capacity(layers + 1);
                let mut within = false;
                for &(index, volume) in &local_volumes {
                    if volume.field.void_distance(p) < 0.0 {
                        open[index] = true;
                        within = true;
                    }
                }
                if within && !permits_opening(xz(p)) {
                    return Err(format!(
                        "RockForge opening would cut a protected terrain or road surface at ({:.2}, {:.2}) m",
                        p.x, p.z,
                    ));
                }
                for layer in 0..=layers {
                    let mut q = p;
                    q.y += (bottom.min(p.y - pitch) - p.y) * (layer as f32 / layers as f32);
                    depth.push(sample(q));
                }
                columns.push(depth);
            }
        }
        for z in 0..divisions {
            for x in 0..divisions - z {
                let left = row[z] + x;
                let right = left + 1;
                let next = row[z + 1] + x;
                let mut emit = |indices: [usize; 3]| -> Result<(), String> {
                    let mut tri = indices.map(|column| columns[column][0]);
                    if (tri[1].p - tri[0].p)
                        .cross(tri[2].p - tri[0].p)
                        .dot(winding)
                        < 0.0
                    {
                        tri.swap(1, 2);
                    }
                    visible_faces += clip_surface(&mut result, tri, &permits_opening)?;
                    let mut indices = indices;
                    indices.sort_unstable_by_key(|&column| point_key(columns[column][0].p));
                    for layer in 0..layers {
                        let upper = indices.map(|column| columns[column][layer]);
                        let lower = indices.map(|column| columns[column][layer + 1]);
                        if [upper, lower]
                            .into_iter()
                            .flatten()
                            .all(|point| point.d >= 0.0)
                            || [upper, lower]
                                .into_iter()
                                .flatten()
                                .all(|point| point.d < 0.0)
                        {
                            continue;
                        }
                        for tet in [
                            [lower[0], lower[1], lower[2], upper[2]],
                            [lower[0], lower[1], upper[1], upper[2]],
                            [lower[0], upper[0], upper[1], upper[2]],
                        ] {
                            result.tet(tet);
                        }
                    }
                    Ok(())
                };
                emit([left, right, next])?;
                if x + z + 1 < divisions {
                    emit([right, next + 1, next])?;
                }
            }
        }
    }
    if open.contains(&false) || visible_faces == 0 || result.wall_faces == 0 {
        return Err(
            "RockForge route needs an exposed portal and a portion below the terrain surface"
                .into(),
        );
    }
    ranges.push(result.mesh.triangle_indices.len());
    Ok((result.mesh, ranges))
}

#[derive(Clone, Copy)]
struct Sample {
    p: Vec3,
    d: f32,
}

fn point_key(p: Vec3) -> [u32; 3] {
    p.to_array().map(|n| if n == 0.0 { 0 } else { n.to_bits() })
}

fn crossing(a: Sample, b: Sample) -> Vec3 {
    let (a, b) = if point_key(a.p) <= point_key(b.p) {
        (a, b)
    } else {
        (b, a)
    };
    if a.d == 0.0 {
        return a.p;
    }
    if b.d == 0.0 {
        return b.p;
    }
    a.p.lerp(b.p, (a.d / (a.d - b.d)).clamp(0.0, 1.0))
}

fn edge_key(a: u32, b: u32) -> [u32; 2] {
    [a.min(b), a.max(b)]
}

fn weighted(points: [Vec3; 3], weights: [usize; 3], divisions: usize) -> Vec3 {
    if let Some(index) = weights.iter().position(|&weight| weight == divisions) {
        return points[index];
    }
    points
        .into_iter()
        .zip(weights)
        .filter(|(_, w)| *w != 0)
        .map(|(p, weight)| p * weight as f32)
        .sum::<Vec3>()
        / divisions as f32
}

fn stitch_unchanged_triangle(
    result: &mut Builder,
    tri: [u32; 3],
    divisions: usize,
    split_edges: &HashSet<[u32; 2]>,
) {
    let edges = [[tri[0], tri[1]], [tri[1], tri[2]], [tri[2], tri[0]]];
    if divisions == 1
        || !edges
            .iter()
            .any(|&[a, b]| split_edges.contains(&edge_key(a, b)))
    {
        result.mesh.triangle_indices.extend(tri);
        return;
    }
    let mut ring = Vec::with_capacity(3 * divisions);
    for [a, b] in edges {
        let pa = result.point(a);
        let pb = result.point(b);
        ring.push(a);
        if split_edges.contains(&edge_key(a, b)) {
            for step in 1..divisions {
                let (points, weights) = if a < b {
                    ([pa, pb, Vec3::ZERO], [divisions - step, step, 0])
                } else {
                    ([pb, pa, Vec3::ZERO], [step, divisions - step, 0])
                };
                ring.push(result.vertex(weighted(points, weights, divisions)));
            }
        }
    }
    let center = result.vertex(
        tri.map(|index| result.point(index))
            .into_iter()
            .sum::<Vec3>()
            / 3.0,
    );
    for (&a, &b) in ring.iter().zip(ring.iter().cycle().skip(1)) {
        result
            .mesh
            .triangle_indices
            .extend_from_slice(&[center, a, b]);
    }
}

fn clip_surface(
    result: &mut Builder,
    tri: [Sample; 3],
    permits_opening: &impl Fn(Vec2) -> bool,
) -> Result<usize, String> {
    let mut polygon = Vec::with_capacity(4);
    let mut open = false;
    for [a, b] in [[0, 1], [1, 2], [2, 0]] {
        let [a, b] = [tri[a], tri[b]];
        if a.d >= 0.0 {
            polygon.push(a.p);
        } else {
            open = true;
        }
        if (a.d < 0.0) != (b.d < 0.0) {
            let rim = crossing(a, b);
            if !permits_opening(xz(rim)) {
                return Err(
                    "RockForge portal rim would cut a protected terrain or road surface".into(),
                );
            }
            polygon.push(rim);
        }
    }
    for i in 1..polygon.len().saturating_sub(1) {
        result.triangle([polygon[0], polygon[i], polygon[i + 1]], None);
    }
    Ok(usize::from(open))
}

struct Builder {
    mesh: RoadPatchMesh,
    vertices: HashMap<[u32; 3], u32>,
    wall_faces: usize,
}

impl Builder {
    fn new(mesh: &RoadPatchMesh) -> Self {
        let vertices = mesh
            .positions_m
            .iter()
            .enumerate()
            .map(|(i, p)| (point_key(Vec3::from_array(*p)), i as u32))
            .collect();
        Self {
            mesh: RoadPatchMesh {
                positions_m: mesh.positions_m.clone(),
                triangle_indices: Vec::new(),
            },
            vertices,
            wall_faces: 0,
        }
    }

    fn point(&self, index: u32) -> Vec3 {
        Vec3::from_array(self.mesh.positions_m[index as usize])
    }

    fn vertex(&mut self, point: Vec3) -> u32 {
        *self.vertices.entry(point_key(point)).or_insert_with(|| {
            let index = self.mesh.positions_m.len() as u32;
            self.mesh.positions_m.push(point.to_array());
            index
        })
    }

    fn triangle(&mut self, mut tri: [Vec3; 3], into_void: Option<Vec3>) {
        let normal = (tri[1] - tri[0]).cross(tri[2] - tri[0]);
        if normal.length_squared() <= 1e-18 {
            return;
        }
        if let Some(outward) = into_void {
            self.wall_faces += 1;
            if normal.dot(outward) < 0.0 {
                tri.swap(1, 2);
            }
        }
        let ids = tri.map(|p| self.vertex(p));
        self.mesh.triangle_indices.extend(ids);
    }

    fn tet(&mut self, tet: [Sample; 4]) {
        let mut solid = [0; 4];
        let mut air = [0; 4];
        let [mut solids, mut airs] = [0, 0];
        for (i, sample) in tet.iter().enumerate() {
            if sample.d < 0.0 {
                air[airs] = i;
                airs += 1;
            } else {
                solid[solids] = i;
                solids += 1;
            }
        }
        if solids == 0 || airs == 0 {
            return;
        }
        let average =
            |ids: &[usize]| ids.iter().map(|&i| tet[i].p).sum::<Vec3>() / ids.len() as f32;
        let outward = Some(average(&air[..airs]) - average(&solid[..solids]));
        if solids == 1 {
            let points = [air[0], air[1], air[2]].map(|i| crossing(tet[solid[0]], tet[i]));
            self.triangle(points, outward);
        } else if airs == 1 {
            let points = [solid[0], solid[1], solid[2]].map(|i| crossing(tet[air[0]], tet[i]));
            self.triangle(points, outward);
        } else {
            let a = crossing(tet[solid[0]], tet[air[0]]);
            let b = crossing(tet[solid[1]], tet[air[0]]);
            let c = crossing(tet[solid[1]], tet[air[1]]);
            let d = crossing(tet[solid[0]], tet[air[1]]);
            self.triangle([a, b, c], outward);
            self.triangle([a, c, d], outward);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_ir::{
        EditorCommand, NodeId,
        road::{RoadCrossingKind, RoadTerrain},
        rock_recipe::{RockFormation, RockOutput, RockPassageSpec},
        terrain_recipe::TerrainFeature,
    };

    fn ridge_tile(origin_x: f32) -> RoadTerrain {
        RoadTerrain {
            width: 13,
            height: 17,
            origin_xz_m: [origin_x, -4.0],
            cell_size_m: 0.5,
            heights_m: (0..17)
                .flat_map(|_| {
                    (0..13)
                        .map(|x| (3.5 - (origin_x + x as f32 * 0.5).abs()).clamp(0.0, 1.2) * 2.25)
                })
                .collect(),
        }
    }

    fn ridge_tunnel() -> RockRecipe {
        let mut cave = RockRecipe::preset(RockFormation::Limestone, 9.0, 3.4, 51);
        cave.output = RockOutput::Tunnel;
        cave.passages = vec![RockPassageSpec {
            waypoints_m: vec![[-4.0, 0.073, 0.1], [4.0, 0.073, 0.1]],
            half_width_m: 0.74,
            headroom_m: 1.8,
            vault_rise_m: 0.19,
            flat_floor_allowance_m: 0.11,
        }];
        cave
    }

    fn seam_winding(mesh: &RoadPatchMesh, axis: usize) -> HashMap<[[u32; 3]; 2], i32> {
        let mut edges = HashMap::<[[u32; 3]; 2], i32>::new();
        for triangle in mesh.triangle_indices.chunks_exact(3) {
            for [a, b] in [
                [triangle[0], triangle[1]],
                [triangle[1], triangle[2]],
                [triangle[2], triangle[0]],
            ] {
                let [a, b] = [a, b].map(|id| mesh.positions_m[id as usize]);
                if a[axis] != 0.0 || b[axis] != 0.0 {
                    continue;
                }
                let [pa, pb] = [a, b].map(Vec3::from_array).map(point_key);
                let (key, wind) = if pa < pb {
                    ([pa, pb], 1)
                } else {
                    ([pb, pa], -1)
                };
                *edges.entry(key).or_default() += wind;
            }
        }
        edges.retain(|_, wind| *wind != 0);
        edges
    }

    #[test]
    fn rockforge_bound_cave_matches_and_owns_a_cross_tile_seam() {
        let [left, right] = [ridge_tile(-6.0), ridge_tile(0.0)];
        let caves = [ridge_tunnel()];
        assert_eq!(
            cave_tile_group(&[&right, &left], 1, &caves).unwrap(),
            [0, 1]
        );
        let mut anchor_only = caves.clone();
        anchor_only[0].passages[0].waypoints_m[1][0] = -1.5;
        assert_eq!(
            cave_tile_group(&[&right, &left], 1, &anchor_only).unwrap(),
            [1]
        );

        let meshes =
            [&left, &right].map(|tile| cook_scene_roads(tile, &[]).unwrap().surface_mesh());
        let made = carve_bound_terrain_tiles(&[&meshes[0], &meshes[1]], &caves, |_| true).unwrap();
        assert_eq!(made.len(), 2);
        assert_eq!(
            made,
            carve_bound_terrain_tiles(&[&meshes[0], &meshes[1]], &caves, |_| true).unwrap()
        );
        assert!(made[0].positions_m.iter().all(|p| p[0] <= 0.0));
        assert!(made[1].positions_m.iter().all(|p| p[0] >= 0.0));
        let seam = [&made[0], &made[1]].map(|mesh| seam_winding(mesh, 0));
        assert_eq!(seam[0].len(), seam[1].len());
        assert!(seam[0].len() > 20);
        assert!(seam[0].iter().all(|(edge, winding)| {
            winding.abs() == 1 && seam[1].get(edge) == Some(&-*winding)
        }));
        assert!(seam[0].keys().any(|edge| f32::from_bits(edge[0][1]) < 0.0));

        let mut mismatched = meshes[1].clone();
        for point in &mut mismatched.positions_m {
            if point[0] == 0.0 {
                point[1] += 0.05;
            }
        }
        assert!(
            carve_bound_terrain_tiles(&[&meshes[0], &mismatched], &caves, |_| true)
                .unwrap_err()
                .contains("mismatched heights")
        );
    }

    #[test]
    fn rockforge_bound_cave_welds_all_four_tiles_at_a_corner() {
        let terrains = [(-6.0, -8.0), (0.0, -8.0), (-6.0, 0.0), (0.0, 0.0)].map(|(x, z)| {
            let mut tile = ridge_tile(x);
            tile.origin_xz_m[1] = z;
            tile
        });
        let mut cave = ridge_tunnel();
        cave.passages[0].waypoints_m[0][2] = -3.2;
        cave.passages[0].waypoints_m[1][2] = 3.2;
        let caves = [cave];
        assert_eq!(
            cave_tile_group(&terrains.each_ref(), 0, &caves).unwrap(),
            [0, 1, 2, 3]
        );
        assert!(
            cave_tile_group(&[&terrains[0], &terrains[1], &terrains[3]], 0, &caves)
                .unwrap_err()
                .contains("uncovered")
        );
        let meshes = terrains.map(|tile| cook_scene_roads(&tile, &[]).unwrap().surface_mesh());
        let carved = carve_bound_terrain_tiles(&meshes.each_ref(), &caves, |_| true).unwrap();
        for (a, b, axis) in [(0, 1, 0), (2, 3, 0), (0, 2, 2), (1, 3, 2)] {
            let left = seam_winding(&carved[a], axis);
            let right = seam_winding(&carved[b], axis);
            assert!(
                left.keys().any(|edge| f32::from_bits(edge[0][1]) < 0.0),
                "seam {a}→{b} must contain the underground route"
            );
            assert_eq!(left.len(), right.len());
            assert!(left.iter().all(|(edge, winding)| {
                winding.abs() == 1 && right.get(edge) == Some(&-*winding)
            }));
        }
    }

    #[test]
    fn rockforge_bound_cave_rejects_invalid_and_oversized_work() {
        let tile = ridge_tile(-6.0);
        let mut out_of_range = ridge_tunnel();
        out_of_range.passages[0].waypoints_m[1][0] = f32::MAX;
        assert!(
            cave_tile_group(&[&tile], 0, &[out_of_range])
                .unwrap_err()
                .contains("passage waypoint")
        );

        let meshes = [ridge_tile(-6.0), ridge_tile(0.0)]
            .map(|tile| cook_scene_roads(&tile, &[]).unwrap().surface_mesh());
        let mut complex = ridge_tunnel();
        let mut passage = complex.passages.remove(0);
        passage.waypoints_m = (0..64)
            .map(|i| [-4.0 + i as f32 * 8.0 / 63.0, 0.073, 0.1])
            .collect();
        complex.passages = vec![passage; 16];
        let caves = vec![complex; 16];
        assert!(
            carve_bound_terrain_tiles(&meshes.each_ref(), &caves, |_| true)
                .unwrap_err()
                .contains("distance budget")
        );

        let large_mesh = RoadPatchMesh {
            positions_m: vec![[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
            triangle_indices: [0, 1, 2].repeat(MAX_SUPPORT_MESH_ELEMENTS / MAX_CAVE_TILES + 1),
        };
        let repeated = [&large_mesh; MAX_CAVE_TILES];
        assert!(
            carve_bound_terrain_tiles(&repeated, &[ridge_tunnel()], |_| true)
                .unwrap_err()
                .contains("support mesh budget")
        );
    }

    #[test]
    fn rockforge_bound_cave_refuses_missing_footprint_coverage() {
        let left = ridge_tile(-6.0);
        let mut right = ridge_tile(0.0);
        right.origin_xz_m[1] += 2.0;
        let mut cave = ridge_tunnel();
        cave.passages[0]
            .waypoints_m
            .iter_mut()
            .for_each(|point| point[2] = -2.4);
        assert!(
            cave_tile_group(&[&left, &right], 0, &[cave])
                .unwrap_err()
                .contains("uncovered")
        );
        let mut overlapping = ridge_tile(0.0);
        overlapping.origin_xz_m[0] = -0.5;
        assert!(
            cave_tile_group(&[&left, &overlapping], 0, &[ridge_tunnel()])
                .unwrap_err()
                .contains("overlap")
        );
    }

    #[test]
    fn rockforge_bound_cave_groups_transitive_tiles_and_reports_duplicate_owners() {
        let tiles = [ridge_tile(-6.0), ridge_tile(0.0), ridge_tile(6.0)];
        let terrains = tiles.each_ref();
        let first = ridge_tunnel();
        let mut second = first.clone();
        for waypoint in &mut second.passages[0].waypoints_m {
            waypoint[0] += 6.0;
        }
        let first_id = NodeId::new(10, 1).unwrap();
        let second_id = NodeId::new(11, 1).unwrap();
        let (groups, errors) = crate::rockforge::group_bound_caves(
            &terrains,
            [(2, second_id, &second), (0, first_id, &first)],
        );
        assert!(errors.is_empty());
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].tiles, [0, 1, 2]);
        assert_eq!(
            groups[0].caves.keys().copied().collect::<Vec<_>>(),
            [first_id, second_id]
        );

        let (groups, errors) = crate::rockforge::group_bound_caves(
            &terrains,
            [(0, first_id, &first), (1, first_id, &first)],
        );
        assert_eq!(groups[0].caves.len(), 1);
        assert!(matches!(
            errors.as_slice(),
            [(1, id, error)] if *id == first_id && error.contains("more than one terrain owner")
        ));
    }

    #[test]
    fn rockforge_bound_cave_scene_preview_protects_a_crossing_on_the_neighbor() {
        let binding = |origin_x| {
            let terrain = ridge_tile(origin_x);
            TerrainRecipeBinding {
                recipe: TerrainRecipe {
                    features: vec![TerrainFeature::ProtectedPad {
                        id: "unchanged-hillside".into(),
                        center_xz_m: [origin_x + 1.0, 2.7],
                        radius_m: 0.4,
                        elevation_m: 0.0,
                    }],
                    ..TerrainRecipe::default()
                },
                source: terrain.clone(),
                terrain,
                residual_m: None,
            }
        };
        let [left, right] = [binding(-6.0), binding(0.0)];
        let caves = [ridge_tunnel()];
        let terrains = [&left, &right];
        let crossing = |x, name: &str| {
            let EditorCommand::InsertNode { node } = (RoadCrossingSpec {
                start_m: [x, 3.2, -1.7],
                end_m: [x, 3.2, 1.7],
                half_width_m: 0.65,
                kind: RoadCrossingKind::Bridge { thickness_m: 0.2 },
            })
            .insert_command(NodeId::new(20, 1).unwrap(), name.into(), &right.terrain)
            .unwrap() else {
                unreachable!("crossing command inserts a scene node")
            };
            node
        };

        let enclosed = crossing(0.5, "Bridge over enclosed cave");
        let untouched = preview_bound_cave_group_in_scene(&terrains, &caves, []).unwrap();
        assert_eq!(
            preview_bound_cave_group_in_scene(&terrains, &caves, [&enclosed]).unwrap(),
            untouched
        );
        let portal = crossing(3.9, "Bridge reserves the portal surface");
        assert!(
            preview_bound_cave_group_in_scene(&terrains, &caves, [&portal])
                .unwrap_err()
                .contains("protected terrain or road")
        );
        assert_eq!(
            preview_bound_cave_group_in_scene(&[&right], &[], [&portal]).unwrap(),
            [preview_bound_cave_in_scene(&right, &[], [&portal]).unwrap()]
        );
    }

    #[test]
    fn rockforge_bound_cave_stitches_its_rim_and_respects_protected_surface() {
        let terrain = RoadTerrain {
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
        let mesh = cook_scene_roads(&terrain, &[]).unwrap().surface_mesh();
        let mut cave = RockRecipe::preset(RockFormation::Limestone, 9.0, 3.4, 51);
        cave.output = RockOutput::Tunnel;
        cave.passages = vec![RockPassageSpec {
            waypoints_m: vec![[-4.0, 0.073, 0.1], [4.0, 0.073, 0.1]],
            half_width_m: 0.74,
            headroom_m: 1.8,
            vault_rise_m: 0.19,
            flat_floor_allowance_m: 0.11,
        }];
        let caves = &[cave.clone()];
        let made = carve_bound_terrain_surface(&mesh, caves, |_| true).unwrap();
        let again = carve_bound_terrain_surface(&mesh, caves, |_| true).unwrap();
        assert_eq!(made, again);
        let mut edges = HashMap::<[u32; 2], (u32, i32)>::new();
        for tri in made.triangle_indices.chunks_exact(3) {
            for [a, b] in [[tri[0], tri[1]], [tri[1], tri[2]], [tri[2], tri[0]]] {
                let (count, winding) = edges.entry(edge_key(a, b)).or_default();
                *count += 1;
                *winding += if a < b { 1 } else { -1 };
            }
        }
        let is_outer_rim = |ids: [u32; 2]| {
            let [a, b] = ids.map(|id| made.positions_m[id as usize]);
            (a[0] == b[0] && a[0].abs() == 6.0) || (a[2] == b[2] && a[2].abs() == 4.0)
        };
        let unexpected: Vec<_> = edges
            .into_iter()
            .filter(|(ids, stats)| !is_outer_rim(*ids) && *stats != (2, 0))
            .take(5)
            .collect();
        assert!(
            unexpected.is_empty(),
            "unpaired internal edges: {:?}",
            unexpected
                .iter()
                .map(|(ids, stats)| { (ids.map(|id| made.positions_m[id as usize]), stats) })
                .collect::<Vec<_>>()
        );
        let denied = carve_bound_terrain_surface(&mesh, caves, |point| {
            point.distance_squared(Vec2::new(-3.5, 0.1)) > 0.7 * 0.7
        });
        assert!(denied.unwrap_err().contains("protected"));
        cave.passages[0]
            .waypoints_m
            .iter_mut()
            .for_each(|point| point[1] -= 5.0);
        assert!(
            carve_bound_terrain_surface(&mesh, &[cave], |_| true)
                .unwrap_err()
                .contains("exposed portal")
        );
    }
}
