// SPDX-License-Identifier: MPL-2.0
//! Planting for the native Fernbank Causeway reach. It uses the cooked support
//! for the managed verge and the river's surveyed alignment for riverbank habitat.

use std::sync::OnceLock;

use bevy_math::{Quat, Vec2, Vec3, Vec3Swizzles};
use foreplay_flora::{grow::grow, omm::leaf_sdf_cpu, species::FERN, splat::oct_decode_cpu};

use super::{
    FloraAnchors, IslandGeometry, IslandVertex, IslandWorld, MAT_FOLIAGE_PINE, Rng,
    distance_to_polyline_xz, fbm2, has_clearance,
};
use crate::fernbank_island::{
    assets::load_coastal_pachira,
    paved_causeway::{APRON, EDGE, FIRST_KNOT, LAST_KNOT, SupportId},
};

const MOWN_CLEARANCE_M: f32 = 1.55;
const CONSERVATIVE_TERRAIN_CLEARANCE_M: f32 = 0.15;
const TREE_LIMIT: usize = 7;
const COLONY_LIMIT: usize = 30;
const TRIANGLE_LIMIT: usize = 300_000;

fn coarse_corridor(world: &IslandWorld, point: Vec2) -> f32 {
    if world.paved.is_none() {
        return f32::INFINITY;
    }
    let centerline = &world.road_spline()[FIRST_KNOT..=LAST_KNOT];
    let start = centerline[0].x.min(centerline[centerline.len() - 1].x);
    let end = centerline[0].x.max(centerline[centerline.len() - 1].x);
    if !(start - 31.0..=end + 31.0).contains(&point.x) || !(-229.0..=-132.0).contains(&point.y) {
        return f32::INFINITY;
    }
    distance_to_polyline_xz(centerline, point)
}

pub(super) fn in_corridor(world: &IslandWorld, point: Vec2) -> bool {
    coarse_corridor(world, point) < 27.0
}

pub(super) fn inside_mown_verge(world: &IslandWorld, point: Vec2) -> bool {
    let coarse = coarse_corridor(world, point);
    if coarse > APRON + 0.5 {
        return false;
    }
    world
        .paved
        .as_ref()
        .and_then(|road| road.support_at(point))
        .map_or(coarse <= EDGE + MOWN_CLEARANCE_M, |hit| {
            hit.offset.abs() <= EDGE + MOWN_CLEARANCE_M
        })
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Site {
    root: Vec3,
    normal: Vec3,
    scale: f32,
    yaw: f32,
    wetness: f32,
    terrain_rooted: bool,
}

#[derive(Default, PartialEq, Debug)]
struct Planting {
    canopy: Vec<Site>,
    ferns: Vec<Site>,
}

fn sample_site(world: &IslandWorld, point: Vec2, yaw: f32, scale: f32) -> Option<Site> {
    if !in_corridor(world, point) || inside_mown_verge(world, point) {
        return None;
    }
    let hit = world.paved.as_ref()?.support_at(point);
    if hit.is_some_and(|sample| sample.id == SupportId::BridgeDeck) {
        return None;
    }
    let (height, normal) = hit
        .map(|sample| (sample.point.y, sample.normal))
        .unwrap_or_else(|| {
            (
                world.terrain_height(point.x, point.y),
                world.terrain_normal(point.x, point.y),
            )
        });
    // Keep stems on the graded, dry and walkable part of the bank.
    if !(2.15..11.0).contains(&height) || normal.y < 0.78 {
        return None;
    }
    let root = Vec3::new(point.x, height, point.y);
    let water = world.sample_fluid(root, 0.0);
    if water.height + 0.18 > height {
        return None;
    }
    let distance_to_river = distance_to_polyline_xz(world.river_spline(), point);
    let river_wet = ((20.0 - distance_to_river) / 10.0).clamp(0.0, 1.0);
    let shore_wet = ((4.8 - height) / 2.6).clamp(0.0, 1.0);
    let wetness = (0.08 + river_wet * 0.28 + shore_wet * 0.24).min(0.60);

    Some(Site {
        root,
        normal,
        scale,
        yaw,
        wetness,
        terrain_rooted: hit.is_none(),
    })
}

fn plant(world: &IslandWorld) -> Planting {
    let Some(road) = &world.paved else {
        return Planting::default();
    };
    let mut planting = Planting::default();
    let mut occupied = Vec::with_capacity(TREE_LIMIT + COLONY_LIMIT);
    let mut rng = Rng::new(world.seed ^ 0xCA05_E07A_F10A_6A40);

    // Scout along station rather than planting uniform rows parallel to traffic.
    let stations: Vec<_> = road.sections.iter().step_by(23).collect();
    for (i, station) in stations.iter().enumerate() {
        for side in if i % 2 == 0 { [1.0, -1.0] } else { [-1.0, 1.0] } {
            let lateral = Vec2::new(station.tangent.y, -station.tangent.x) * side;
            let point = station.center.xz()
                + lateral * rng.range(12.4, 24.0)
                + station.tangent * rng.range(-2.8, 2.8);
            if planting.canopy.len() >= TREE_LIMIT
                || !has_clearance(&occupied, point, 4.55)
                || coarse_corridor(world, point) < 11.0
                || distance_to_polyline_xz(world.river_spline(), point) < 11.5
            {
                continue;
            }
            let scale = rng.range(1.06, 1.54);
            if let Some(site) =
                sample_site(world, point, rng.range(0.0, std::f32::consts::TAU), scale)
                && site.normal.y >= 0.86
            {
                occupied.push((point, 4.55));
                planting.canopy.push(site);
            }
        }
    }

    // Ferns favor the shallow drainage side of the road and sheltered clusters.
    let mut undergrowth = Vec::with_capacity(COLONY_LIMIT);
    for (i, station) in road.sections.iter().step_by(12).enumerate() {
        let lateral = Vec2::new(station.tangent.y, -station.tangent.x);
        for side in if i % 2 == 0 { [1.0, -1.0] } else { [-1.0, 1.0] } {
            if planting.ferns.len() >= COLONY_LIMIT {
                return planting;
            }
            let point = station.center.xz()
                + lateral * side * rng.range(6.4, 16.2)
                + station.tangent * rng.range(-1.6, 1.6);
            let scale = rng.range(0.55, 1.22);
            if !has_clearance(&undergrowth, point, 0.82) {
                continue;
            }
            let Some(site) =
                sample_site(world, point, rng.range(0.0, std::f32::consts::TAU), scale)
            else {
                continue;
            };
            let habitat = fbm2(point * 0.074 + Vec2::new(1.5, -7.0), 3) + site.wetness * 0.47;
            if habitat < 0.44 {
                continue;
            }
            undergrowth.push((point, 0.82));
            planting.ferns.push(site);
        }
    }
    planting
}

type Mesh = (Vec<IslandVertex>, Vec<u32>);

fn broadleaf_meshes() -> &'static [Option<Mesh>; 2] {
    static BROADLEAF: OnceLock<[Option<Mesh>; 2]> = OnceLock::new();
    BROADLEAF.get_or_init(|| [load_coastal_pachira("_c"), load_coastal_pachira("_d")])
}

pub(super) fn replace_legacy_palm(world: &IslandWorld, point: Vec2) -> bool {
    in_corridor(world, point) && broadleaf_meshes().iter().any(Option::is_some)
}

pub(super) fn build_coastal_planting(world: &IslandWorld, geometry: &mut IslandGeometry) {
    build_anchored_coastal_planting(world, geometry, &mut FloraAnchors::default());
}

pub(super) fn build_anchored_coastal_planting(
    world: &IslandWorld,
    geometry: &mut IslandGeometry,
    anchors: &mut FloraAnchors,
) {
    if world.paved.is_none() {
        return;
    }
    static FERN_MESHES: OnceLock<[Mesh; 3]> = OnceLock::new();
    let ferns = FERN_MESHES.get_or_init(|| [fern(607), fern(619), fern(631)]);
    let planting = plant(world);
    let initial_triangles = geometry.solid_indices.len() / 3;
    let mut append = |mesh: &Mesh, site: Site, settle: f32| {
        if geometry.solid_indices.len() / 3 - initial_triangles + mesh.1.len() / 3 > TRIANGLE_LIMIT
        {
            return;
        }
        let rotation = Quat::from_rotation_y(site.yaw);
        let root = site.root - Vec3::Y * settle;
        let base = geometry.solid_vertices.len() as u32;
        geometry.solid_vertices.extend(mesh.0.iter().map(|vertex| {
            let mut vertex = *vertex;
            vertex.position =
                (root + rotation * Vec3::from_array(vertex.position) * site.scale).to_array();
            vertex.normal = (rotation * Vec3::from_array(vertex.normal)).to_array();
            if vertex.material_id == MAT_FOLIAGE_PINE {
                vertex.wetness = site.wetness;
            }
            vertex
        }));
        geometry
            .solid_indices
            .extend(mesh.1.iter().map(|index| base + *index));
        if site.terrain_rooted {
            anchors.record(geometry, base as usize, site.root.xz(), site.root.y);
        }
    };

    let broadleaf = broadleaf_meshes();
    for (index, site) in planting.canopy.into_iter().enumerate() {
        if let Some(tree) = broadleaf[index % broadleaf.len()]
            .as_ref()
            .or_else(|| broadleaf.iter().find_map(Option::as_ref))
        {
            append(tree, site, CONSERVATIVE_TERRAIN_CLEARANCE_M);
        }
    }
    for (index, site) in planting.ferns.into_iter().enumerate() {
        append(&ferns[index % ferns.len()], site, 0.055);
    }
}

/// Clip the original Flora fern's signed outline to real blade triangles.
/// The native island's opaque plant path can shadow this without rectangular
/// frond cards or a separate opacity pass.
fn fern(seed: u64) -> Mesh {
    let fern = grow(&FERN, seed);
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for leaf in fern.leaves {
        let origin = Vec3::from_array(leaf.pos);
        let normal = oct_decode_cpu(leaf.normal);
        let axis = oct_decode_cpu(leaf.axis);
        let tangent = axis.cross(normal).normalize_or_zero();
        let aspect = ((leaf.wind >> 16) & 255) as f32 / 127.0;
        let occlusion = (0.54 + 0.46 * ((leaf.rank_ao >> 16) & 255) as f32 / 255.0).min(1.0);
        let tint = ((leaf.rank_ao >> 24) & 255) as f32 / 255.0;
        let color = [
            (104.0 + tint * 40.0) as u8,
            (124.0 + tint * 64.0) as u8,
            62,
            255,
        ];
        let mut emit = |triangle: [Vec2; 3]| {
            let mut clipped = [Vec2::ZERO; 4];
            let mut count = 0usize;
            let values = triangle.map(|uv| leaf_sdf_cpu(FERN.leaf, uv.to_array(), aspect));
            for i in 0..3 {
                let j = (i + 1) % 3;
                let inside = values[i] <= 0.0;
                if inside {
                    clipped[count] = triangle[i];
                    count += 1;
                }
                if inside != (values[j] <= 0.0) {
                    let t = values[i] / (values[i] - values[j]);
                    clipped[count] = triangle[i].lerp(triangle[j], t);
                    count += 1;
                }
            }
            if count < 3 {
                return;
            }
            let base = vertices.len() as u32;
            vertices.extend(clipped[..count].iter().map(|uv| {
                let bend = normal * (uv.y * (1.0 - uv.y) * 0.14 - uv.x * uv.x * 0.038);
                let position =
                    origin + (axis * uv.y + tangent * (uv.x * aspect * 0.60) + bend) * leaf.size;
                IslandVertex::new(
                    position,
                    normal,
                    MAT_FOLIAGE_PINE,
                    Vec2::new(uv.x * 0.5 + 0.5, uv.y),
                    0.1,
                    occlusion,
                    color,
                )
            }));
            for index in 1..count as u32 - 1 {
                indices.extend([base, base + index, base + index + 1]);
            }
        };
        for y in 0..27 {
            for x in 0..8 {
                let uv = |x, y| Vec2::new(x as f32 * 0.25 - 1.0, y as f32 / 27.0);
                let [a, b, c, d] = [uv(x, y), uv(x + 1, y), uv(x, y + 1), uv(x + 1, y + 1)];
                emit([a, b, c]);
                emit([b, d, c]);
            }
        }
    }
    (vertices, indices)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fernbank_island::types::ISLAND_SEED;

    #[test]
    fn coastal_flora_keeps_the_clear_zone_and_meets_its_geometry_budget() {
        let legacy = IslandWorld::new(ISLAND_SEED);
        assert_eq!(plant(&legacy), Planting::default());
        let world = legacy.with_paved_causeway().unwrap();
        let placement = plant(&world);
        assert_eq!(placement, plant(&world));
        assert!(placement.canopy.len() >= 4, "{placement:?}");
        assert!(placement.ferns.len() >= 8, "{placement:?}");
        let counts = (placement.canopy.len(), placement.ferns.len());
        for site in placement.canopy.into_iter().chain(placement.ferns) {
            assert!(in_corridor(&world, site.root.xz()));
            assert!(!inside_mown_verge(&world, site.root.xz()));
            assert!(site.root.is_finite() && site.normal.y >= 0.78);
        }
        let mut geometry = IslandGeometry::default();
        build_coastal_planting(&world, &mut geometry);
        let triangles = geometry.solid_indices.len() / 3;
        let mounted_variants = broadleaf_meshes().iter().flatten().count();
        assert!((1_000..=TRIANGLE_LIMIT).contains(&triangles));
        assert!(
            geometry
                .solid_indices
                .iter()
                .all(|&idx| (idx as usize) < geometry.solid_vertices.len())
        );
        assert!(
            geometry
                .solid_vertices
                .iter()
                .all(|v| Vec3::from_array(v.position).is_finite())
        );
        if mounted_variants > 0 {
            assert!(geometry.solid_vertices.iter().any(|vertex| {
                vertex.material_id == crate::fernbank_island::types::MAT_MOUNTED_VEHICLE
                    && vertex.tint_pack.to_le_bytes()[0] != 255
            }));
        }
        println!(
            "Coastal planting: {} canopy sites, {} fern sites, {} mounted variants, {} triangles",
            counts.0, counts.1, mounted_variants, triangles
        );
    }
}
