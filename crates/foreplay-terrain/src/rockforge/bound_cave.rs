// SPDX-License-Identifier: MPL-2.0
//! Carve authored passages through the installed terrain mesh.

use std::collections::{HashMap, HashSet};

use bevy_math::{Vec2, Vec3};
use foreplay_core::sdf_caves::SdfField;
use foreplay_ir::{
    road::{RoadCrossingSpec, RoadSpec},
    rock_recipe::RockRecipe,
    terrain_recipe::{TerrainFeature, TerrainRecipe, TerrainRecipeBinding},
};

use super::RockCaveField;
use crate::roads::{
    authored::RoadPatchMesh,
    scene::{SceneRoad, cook_scene_roads},
    surface_state::RoadSurfaceState,
};

const MAX_PRISMS: usize = 3_000_000;

/// A protected pad reserves its top surface. The subsurface may still be carved.
pub fn terrain_permits_cave_opening(recipe: &TerrainRecipe, xz: Vec2) -> bool {
    recipe.features.iter().all(|feature| match feature {
        TerrainFeature::ProtectedPad {
            center_xz_m,
            radius_m,
            ..
        } => xz.distance_squared(Vec2::from_array(*center_xz_m)) > (radius_m + 0.18).powi(2),
        _ => true,
    })
}

pub fn preview_bound_cave(
    binding: &TerrainRecipeBinding,
    caves: &[RockRecipe],
) -> Result<RoadPatchMesh, String> {
    preview_bound_cave_on_roads(binding, caves, &[], &[], None)
}

pub fn preview_bound_cave_on_roads(
    binding: &TerrainRecipeBinding,
    caves: &[RockRecipe],
    roads: &[SceneRoad],
    crossings: &[RoadCrossingSpec],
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
    carve_bound_terrain_surface(&network.surface_mesh(), caves, |xz| {
        terrain_permits_cave_opening(&binding.recipe, xz)
            && roads_permit_cave_opening(roads.iter().map(|road| &road.spec), crossings, xz)
    })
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
}

struct Volume {
    field: RockCaveField<SolidTerrain>,
    bounds: Bounds,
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
    if caves.len() > 16
        || mesh.positions_m.is_empty()
        || !mesh.triangle_indices.len().is_multiple_of(3)
        || mesh
            .triangle_indices
            .iter()
            .any(|&index| index as usize >= mesh.positions_m.len())
        || mesh.positions_m.iter().flatten().any(|v| !v.is_finite())
    {
        return Err("invalid RockForge bound terrain surface or cave count".into());
    }
    let mut terrain_bounds = Bounds::empty();
    for &[x, _, z] in &mesh.positions_m {
        terrain_bounds.add(Vec2::new(x, z));
    }
    let mut min_floor = f32::INFINITY;
    let mut pitch: f32 = 0.30;
    let mut volumes = Vec::with_capacity(caves.len());
    for recipe in caves {
        let field = RockCaveField::from_recipe(SolidTerrain, recipe)?;
        let expansion = field.weathering * field.weather_scale_m.min(4.0);
        let mut area = Bounds::empty();
        for passage in &field.passages {
            let radius = Vec2::splat(passage.half_width_m + expansion + 0.31);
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
            return Err("RockForge passage must fit within the selected terrain tile".into());
        }
        volumes.push(Volume {
            field,
            bounds: area,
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
    for (n, triangle) in triangles().enumerate() {
        let points = triangle.map(point);
        if !volumes
            .iter()
            .any(|volume| volume.bounds.intersects(bounds(points)))
        {
            continue;
        }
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
    let mut result = Builder::new(mesh);
    let mut open = vec![false; volumes.len()];
    let mut visible_faces = 0;
    let mut pending = candidates.into_iter().peekable();
    for (n, triangle) in triangles().enumerate() {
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
                    return Err(
                        "RockForge opening would cut a protected terrain or road surface".into(),
                    );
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
    Ok(result.mesh)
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
        road::RoadTerrain,
        rock_recipe::{RockFormation, RockOutput, RockPassageSpec},
    };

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
