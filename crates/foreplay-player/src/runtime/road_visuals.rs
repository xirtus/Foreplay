// SPDX-License-Identifier: MPL-2.0

//! Native static verge meshes for the authored road's accepted scatter.

use std::sync::OnceLock;

use bevy_math::{Mat4, Quat, Vec2, Vec3};
use foreplay_core::rock_forge::{RockForgeMesh, cook_rock_recipe};
use foreplay_core::seed_tree_pcg::SeedTreeRng;
use foreplay_flora::{grow, species};
use foreplay_ir::road::RoadMaterial;
use foreplay_ir::rock_recipe::{RockFormation, RockRecipe};
use foreplay_matsynth::{ground, masonry, material::Material};
use foreplay_render::{HardwareDrawItem3D, HardwareVertex3D};
use foreplay_terrain::ScatterPoint;
use foreplay_terrain::roads::{
    GradedRoadPolyline,
    road_family::{MarkingPattern, Paint, RoadMarking},
};
use foreplay_terrain::roadside::{RoadsideEcologyOutput, RoadsideScatterKind};

const MAX_ROCKS: usize = 384;
const MAX_PLANTS: usize = 384;
const MAX_PLANT_VERTICES: usize = 128_000;
const FOLIAGE_VARIANTS: usize = 4;
const ROCK_VARIANTS: usize = 8;

struct AlbedoBake {
    mips: Vec<Vec<Vec3>>,
    tile_size_m: f32,
    base_side: usize,
}

impl AlbedoBake {
    fn new(material: RoadMaterial) -> Self {
        const SIDE: usize = 256;
        const SEED: u64 = 64;
        let baked: Material = match material {
            RoadMaterial::Dirt => {
                let mut soil = ground::gravel(SEED);
                soil.falls.truncate(2);
                soil.falls[1].per_m2 *= 0.16;
                soil.bed_relief *= 0.65;
                ground::grow(&soil, SIDE)
            }
            RoadMaterial::Gravel => ground::grow(&ground::gravel(SEED), SIDE),
            RoadMaterial::Cobblestone => masonry::grow(&masonry::cobble(SEED), SIDE),
            RoadMaterial::CrackedConcrete => {
                let slabs = masonry::MasonryParams {
                    courses: 3.0,
                    joint_d: 0.004,
                    dome: 0.0008,
                    stone: [[0.30, 0.28, 0.25], [0.26, 0.25, 0.23], [0.33, 0.31, 0.28]],
                    mortar: [0.11, 0.105, 0.09],
                    ..masonry::setts(SEED)
                };
                masonry::grow(&slabs, SIDE)
            }
            RoadMaterial::Asphalt => masonry::grow(&masonry::asphalt(SEED), SIDE),
        };
        let mut mips: Vec<Vec<Vec3>> =
            vec![baked.albedo.into_iter().map(Vec3::from_array).collect()];
        let mut side = baked.n;
        while side > 1 {
            let previous = mips.last().expect("base albedo available");
            let next = side / 2;
            let mut reduced = Vec::with_capacity(next * next);
            for z in 0..next {
                for x in 0..next {
                    let i = (z * side + x) * 2;
                    reduced.push(
                        (previous[i]
                            + previous[i + 1]
                            + previous[i + side]
                            + previous[i + side + 1])
                            * 0.25,
                    );
                }
            }
            mips.push(reduced);
            side = next;
        }
        Self {
            mips,
            tile_size_m: baked.size_m,
            base_side: baked.n,
        }
    }

    fn sample_mip(&self, uv: Vec2, level: usize) -> Vec3 {
        let side = self.base_side >> level;
        let mask = side - 1;
        let grid = uv * side as f32 - Vec2::splat(0.5);
        let cell = grid.floor();
        let fraction = grid - cell;
        let x = cell.x as i32 as usize & mask;
        let z = cell.y as i32 as usize & mask;
        let x1 = (x + 1) & mask;
        let z1 = (z + 1) & mask;
        let pixels = &self.mips[level];
        pixels[z * side + x]
            .lerp(pixels[z * side + x1], fraction.x)
            .lerp(
                pixels[z1 * side + x].lerp(pixels[z1 * side + x1], fraction.x),
                fraction.y,
            )
    }
}

/// Sample the linear MatSynth albedo with a footprint tied to the support pitch.
pub(super) fn surface_albedo(material: RoadMaterial, xz: Vec2, sample_pitch_m: f32) -> Vec3 {
    static BAKES: [OnceLock<AlbedoBake>; 5] = [const { OnceLock::new() }; 5];
    let slot = match material {
        RoadMaterial::Dirt => 0,
        RoadMaterial::Gravel => 1,
        RoadMaterial::Cobblestone => 2,
        RoadMaterial::CrackedConcrete => 3,
        RoadMaterial::Asphalt => 4,
    };
    let baked = BAKES[slot].get_or_init(|| AlbedoBake::new(material));
    let max_level = baked.mips.len() - 1;
    if !xz.is_finite() || !sample_pitch_m.is_finite() {
        return baked.mips[max_level][0];
    }
    let uv = xz / baked.tile_size_m;
    let uv = uv - uv.floor();
    let texels = sample_pitch_m * baked.base_side as f32 / baked.tile_size_m;
    let lod = texels.max(1.0).log2().min(max_level as f32);
    let level = lod as usize;
    let coarse = (level + 1).min(max_level);
    baked
        .sample_mip(uv, level)
        .lerp(baked.sample_mip(uv, coarse), lod.fract())
}

#[derive(Default)]
struct Batch {
    vertices: Vec<HardwareVertex3D>,
    indices: Vec<u32>,
}

impl Batch {
    fn vertex(&mut self, position: Vec3, normal: Vec3, color: Vec3) {
        self.vertices.push(HardwareVertex3D {
            position: position.to_array(),
            normal: normal.to_array(),
            color: [color.x, color.y, color.z, 1.0],
            ..Default::default()
        });
    }

    fn blade(&mut self, base: Vec3, elbow: Vec3, tip: Vec3, half_width: Vec3, color: Vec3) {
        let normal = half_width.cross(elbow - base).normalize_or(Vec3::Y);
        for facing in [true, false] {
            let face = if facing { normal } else { -normal };
            let index = self.vertices.len() as u32;
            self.vertex(base, face, color * 0.44);
            self.vertex(elbow + half_width, face, color);
            self.vertex(elbow - half_width, face, color * 0.84);
            self.vertex(tip, face, color * 1.08);
            if facing {
                self.indices
                    .extend([index, index + 1, index + 2, index + 2, index + 1, index + 3]);
            } else {
                self.indices
                    .extend([index, index + 2, index + 1, index + 2, index + 3, index + 1]);
            }
        }
    }

    fn finish(self, roughness: f32, cast_shadows: bool) -> Option<HardwareDrawItem3D> {
        (!self.indices.is_empty()).then_some(HardwareDrawItem3D {
            vertices: self.vertices,
            indices: self.indices,
            model_matrix: Mat4::IDENTITY,
            albedo_color: [1.0; 4],
            roughness,
            metallic: 0.0,
            emission: [0.0; 3],
            skin_palette_index: None,
            cast_shadows,
        })
    }
}

/// Draw thin paint ribbons sampled on installed road support. This does not
/// supply physical collision. Station intervals retain exact dash phase.
pub(super) fn build_lane_paint(
    road: &GradedRoadPolyline,
    rules: &[RoadMarking],
    sample_height: impl Fn(Vec2) -> Option<f32>,
) -> Option<HardwareDrawItem3D> {
    fn offset_at(road: &GradedRoadPolyline, s: f32, offset: f32) -> Vec2 {
        let stations = &road.stations;
        let index = stations
            .partition_point(|point| point.arc_length < s)
            .saturating_sub(1)
            .min(stations.len() - 2);
        let a = stations[index];
        let b = stations[index + 1];
        let section = (b.position - a.position).normalize_or(a.tangent);
        let t = ((s - a.arc_length) / (b.arc_length - a.arc_length).max(1e-6)).clamp(0.0, 1.0);
        a.position.lerp(b.position, t) + section.perp() * offset
    }

    if road.stations.len() < 2 || road.total_length <= 0.0 || rules.len() > 16 {
        return None;
    }
    let mut batch = Batch::default();
    for &marking in rules {
        if !marking.offset_m.is_finite()
            || !(0.04..=0.40).contains(&marking.width_m)
            || marking.offset_m.abs() + 0.5 * marking.width_m
                > road.profile.roadway_half_width + 0.001
        {
            continue;
        }
        let (dash, repeat) = match marking.pattern {
            MarkingPattern::Solid => (road.total_length, road.total_length),
            MarkingPattern::Dashed { dash_m, gap_m }
                if (0.6..=48.0).contains(&dash_m) && (0.5..=48.0).contains(&gap_m) =>
            {
                (dash_m, dash_m + gap_m)
            }
            _ => continue,
        };
        let color = match marking.paint {
            Paint::White => Vec3::new(0.74, 0.76, 0.73),
            Paint::Yellow => Vec3::new(0.79, 0.56, 0.065),
        };
        let edge = |station: f32, side: f32| {
            let p = offset_at(
                road,
                station,
                marking.offset_m + side * 0.5 * marking.width_m,
            );
            sample_height(p).map(|height| Vec3::new(p.x, height + 0.003, p.y))
        };
        let repeats = (road.total_length / repeat).ceil() as u32;
        for interval in 0..repeats {
            let start = interval as f32 * repeat;
            let end = (start + dash).min(road.total_length);
            let spans = ((end - start) / 0.24).ceil().max(1.0) as u32;
            let mut previous: Option<u32> = None;
            for i in 0..=spans {
                let station = start + (end - start) * (i as f32 / spans as f32);
                let (Some(left), Some(right)) = (edge(station, -1.0), edge(station, 1.0)) else {
                    previous = None;
                    continue;
                };
                let index = batch.vertices.len() as u32;
                batch.vertex(left, Vec3::Y, color);
                batch.vertex(right, Vec3::Y, color);
                if let Some(prior) = previous {
                    batch
                        .indices
                        .extend([prior, prior + 1, index, prior + 1, index + 1, index]);
                }
                previous = Some(index);
            }
        }
    }
    batch.finish(0.69, false)
}

/// Build at most two static PBR batches. Consume only accepted scatter candidates.
pub(super) fn build(output: &RoadsideEcologyOutput) -> Vec<HardwareDrawItem3D> {
    let mut stone_candidates = Vec::new();
    let mut plant_candidates = Vec::new();
    for point in &output.scatter_points {
        if !point.position.is_finite()
            || !point.normal.is_finite()
            || !point.scale.is_finite()
            || point.scale <= 0.0
            || !point.yaw_rad.is_finite()
        {
            continue;
        }
        let Some(kind) = RoadsideScatterKind::from_kind_id(point.kind_id) else {
            continue;
        };
        let candidates = match kind {
            RoadsideScatterKind::CutTalusBoulder | RoadsideScatterKind::FillRiprapShrub => {
                &mut stone_candidates
            }
            RoadsideScatterKind::CrackWeed
            | RoadsideScatterKind::DitchReedFern
            | RoadsideScatterKind::EcotoneUnderstory => &mut plant_candidates,
            RoadsideScatterKind::WildernessTree => continue,
        };
        let x = (point.position.x * 100.0).round() as i32 as u32;
        let z = (point.position.z * 100.0).round() as i32 as u32;
        let anchor = (u64::from(x) << 32 | u64::from(z))
            .wrapping_add(u64::from(point.kind_id).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let seed = SeedTreeRng::from_seed(anchor).next_u64();
        candidates.push((seed, kind, point));
    }
    // Prioritize by anchored seed so long roads do not spend their budget on the first tile.
    stone_candidates.sort_unstable_by_key(|(seed, _, _)| *seed);
    plant_candidates.sort_unstable_by_key(|(seed, _, _)| *seed);
    let mut stone = Batch::default();
    for (seed, kind, point) in stone_candidates.into_iter().take(MAX_ROCKS) {
        append_stone(&mut stone, kind, point, seed);
    }
    let mut plants = Batch::default();
    let mut ferns: [Option<grow::TreeModel>; FOLIAGE_VARIANTS] = Default::default();
    let mut shrubs: [Option<grow::TreeModel>; FOLIAGE_VARIANTS] = Default::default();
    let shrub = species::Species {
        height: (0.60, 0.85),
        points: 110,
        step: 0.075,
        twig: 0.003,
        leaf_len: 0.075,
        leaf_density: 18.0,
        ..species::HAZEL
    };
    for (seed, kind, point) in plant_candidates.into_iter().take(MAX_PLANTS) {
        let index = seed as usize % FOLIAGE_VARIANTS;
        match kind {
            RoadsideScatterKind::CrackWeed => append_grass(&mut plants, point, seed),
            RoadsideScatterKind::DitchReedFern => {
                let model = ferns[index]
                    .get_or_insert_with(|| grow::grow(&species::FERN, 1703 + index as u64));
                append_flora(&mut plants, point, model, &species::FERN, 0.62);
            }
            RoadsideScatterKind::EcotoneUnderstory => {
                let model =
                    shrubs[index].get_or_insert_with(|| grow::grow(&shrub, 9049 + index as u64));
                append_flora(&mut plants, point, model, &shrub, 0.87);
            }
            _ => {}
        }
    }
    [stone.finish(0.91, true), plants.finish(0.84, false)]
        .into_iter()
        .flatten()
        .collect()
}

fn roadside_rock(talus: bool, seed: u64) -> Option<&'static RockForgeMesh> {
    static VARIANTS: OnceLock<[[Option<RockForgeMesh>; ROCK_VARIANTS]; 2]> = OnceLock::new();
    let variants = VARIANTS.get_or_init(|| {
        [
            RockFormation::CrushedGravel,
            RockFormation::LayeredSandstone,
        ]
        .map(|formation| {
            std::array::from_fn(|variant| {
                let mut recipe = RockRecipe::preset(formation, 2.0, 2.0, 694 + variant as u64);
                recipe.subdivisions = 4;
                cook_rock_recipe(&recipe)
                    .ok()?
                    .pop()
                    .map(|piece| piece.mesh)
            })
        })
    });
    variants[usize::from(talus)][seed as usize % ROCK_VARIANTS].as_ref()
}

fn append_stone(batch: &mut Batch, kind: RoadsideScatterKind, point: &ScatterPoint, seed: u64) {
    let mut rng = SeedTreeRng::from_seed(seed);
    let talus = kind == RoadsideScatterKind::CutTalusBoulder;
    let scale = point.scale.clamp(0.05, 2.0);
    let radius = scale
        * if talus {
            rng.range_f32(0.12, 0.30)
        } else {
            rng.range_f32(0.085, 0.22)
        };
    let height = radius * rng.range_f32(0.42, 0.83);
    let Some(rock) = roadside_rock(talus, rng.next_u64()) else {
        return;
    };
    let up = point.normal.lerp(Vec3::Y, 0.24).normalize_or(Vec3::Y);
    let tilt = Quat::from_rotation_arc(Vec3::Y, up) * Quat::from_rotation_y(point.yaw_rad);
    let (low, high) = rock
        .vertices
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(low, high), vertex| {
            (low.min(vertex.position.y), high.max(vertex.position.y))
        });
    let contact = low + (high - low) * 0.31;
    let anchor = point.position - up * height * contact;
    let extent = Vec3::new(radius, height, radius);
    let base = batch.vertices.len() as u32;
    let color = Vec3::new(0.21, 0.171, 0.122) * rng.range_f32(0.79, 1.17);
    for vertex in &rock.vertices {
        let dusty_tone = color
            * (0.79 + vertex.mineral * 0.35 + vertex.deposition * 0.12)
            * if vertex.position.y < 0.0 { 0.68 } else { 1.0 };
        batch.vertex(
            anchor + tilt * (vertex.position * extent),
            (tilt * (vertex.normal / extent)).normalize_or(up),
            dusty_tone,
        );
    }
    batch.indices.extend(rock.indices.iter().map(|i| i + base));
}

fn append_grass(batch: &mut Batch, point: &ScatterPoint, seed: u64) {
    const BLADES: usize = 8;
    if batch.vertices.len() + BLADES * 8 > MAX_PLANT_VERTICES {
        return;
    }
    let mut rng = SeedTreeRng::from_seed(seed);
    let scale = point.scale.clamp(0.05, 2.0);
    let color = Vec3::new(0.18, 0.25, 0.074) * rng.range_f32(0.72, 1.08);
    for i in 0..BLADES {
        let angle = point.yaw_rad + i as f32 * 2.4 + rng.range_f32(-0.17, 0.17);
        let radial = Vec3::new(angle.cos(), 0.0, angle.sin());
        let sideways = Vec3::Y.cross(radial);
        let base = point.position + radial * rng.range_f32(0.01, 0.06) * scale - Vec3::Y * 0.017;
        let height = rng.range_f32(0.12, 0.32) * scale;
        let elbow = base + (Vec3::Y * 0.49 + radial * 0.18) * height;
        let tip = base + (Vec3::Y * 0.76 + radial * 0.63) * height;
        batch.blade(
            base,
            elbow,
            tip,
            sideways * rng.range_f32(0.01, 0.025) * scale,
            color * rng.range_f32(0.81, 1.19),
        );
    }
}

fn append_flora(
    batch: &mut Batch,
    point: &ScatterPoint,
    model: &grow::TreeModel,
    recipe: &species::Species,
    footprint_scale: f32,
) {
    let leaf_count = model.leaves.len().min(120);
    if batch.vertices.len() + model.bark.len() + leaf_count * 8 > MAX_PLANT_VERTICES {
        return;
    }
    let scale = point.scale.clamp(0.05, 2.0) * footprint_scale;
    let rotation = Quat::from_rotation_y(point.yaw_rad);
    let anchor = point.position - Vec3::Y * 0.018;
    let base = batch.vertices.len() as u32;
    let bark_color = Vec3::from_array(recipe.bark);
    for vertex in &model.bark {
        batch.vertex(
            anchor + rotation * (Vec3::from_array(vertex.pos) * scale),
            rotation * oct_normal(vertex.normal),
            bark_color,
        );
    }
    batch
        .indices
        .extend(model.bark_index.iter().map(|index| base + index));

    let color = Vec3::from_array(recipe.leaf_summer);
    for leaf in model.leaves.iter().take(leaf_count) {
        let base = anchor + rotation * (Vec3::from_array(leaf.pos) * scale);
        let axis = rotation * oct_normal(leaf.axis);
        let face = rotation * oct_normal(leaf.normal);
        let side = face.cross(axis).normalize_or(Vec3::X);
        let length = leaf.size * scale;
        let aspect = ((leaf.wind >> 16) & 255) as f32 / 127.0;
        let tint = ((leaf.rank_ao >> 24) & 255) as f32 / 255.0;
        batch.blade(
            base,
            base + axis * length * 0.44,
            base + (axis - face * 0.12) * length,
            side * (length * aspect * 0.5),
            color * (0.82 + tint * 0.32),
        );
    }
}

fn oct_normal(packed: u32) -> Vec3 {
    let x = (packed as i16 as f32 / 32767.0).max(-1.0);
    let z = ((packed >> 16) as i16 as f32 / 32767.0).max(-1.0);
    let y = 1.0 - x.abs() - z.abs();
    let n = if y < 0.0 {
        Vec3::new(
            (1.0 - z.abs()) * x.signum(),
            y,
            (1.0 - x.abs()) * z.signum(),
        )
    } else {
        Vec3::new(x, y, z)
    };
    n.normalize_or(Vec3::Y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn authored_paint_uses_metric_dashes_and_samples_each_edge_on_road_support() {
        use foreplay_terrain::{
            HeightField,
            roads::{RoadSpline, RoadWidthProfile, refit_road_elevation},
        };
        let terrain = HeightField::new(40, 36, Vec2::splat(-15.0), 1.0).unwrap();
        let spline = RoadSpline::new(
            vec![Vec2::ZERO, Vec2::new(9.0, 0.0)],
            RoadWidthProfile::default(),
        );
        let road = refit_road_elevation(&spline, &terrain, 0.12, 0.02);
        let draw = build_lane_paint(
            &road,
            &[RoadMarking {
                width_m: 0.12,
                offset_m: 0.0,
                paint: Paint::Yellow,
                pattern: MarkingPattern::Dashed {
                    dash_m: 2.0,
                    gap_m: 3.0,
                },
            }],
            |point| Some(point.x * 0.025 + point.y * 0.02),
        )
        .unwrap();
        assert!(!draw.cast_shadows);
        for vertex in &draw.vertices {
            let [x, y, z] = vertex.position;
            assert!((0.0..=2.0).contains(&x) || (5.0..=7.0).contains(&x), "{x}");
            assert!((z.abs() - 0.06).abs() < 1e-6);
            assert!((y - (x * 0.025 + z * 0.02 + 0.003)).abs() < 1e-6);
        }
        for triangle in draw.indices.chunks_exact(3) {
            let [a, b, c] = [triangle[0], triangle[1], triangle[2]]
                .map(|index| Vec3::from_array(draw.vertices[index as usize].position));
            assert!((b - a).cross(c - a).y > 0.0);
            assert!((b.x - a.x).abs() < 0.25 && (c.x - a.x).abs() < 0.25);
        }
    }

    #[test]
    fn surface_albedo_repeats_in_world_metres_and_filters_to_tile_average() {
        let material = RoadMaterial::Gravel;
        let xz = Vec2::new(-5.123, 7.741);
        let precise = surface_albedo(material, xz, 0.01);
        let repeated = surface_albedo(material, xz + Vec2::new(2.0, -2.0), 0.01);
        assert!(precise.abs_diff_eq(repeated, 1e-5));
        let coarse = surface_albedo(material, xz, 4.0);
        assert_eq!(
            coarse,
            surface_albedo(material, xz + Vec2::splat(0.41), 4.0)
        );
        assert!(precise.is_finite() && coarse.is_finite());
        assert!(precise.distance(coarse) > 0.001);
    }

    #[test]
    fn generated_roadside_meshes_are_stable_finite_and_seated_at_species_anchors() {
        let kinds = [
            RoadsideScatterKind::CutTalusBoulder,
            RoadsideScatterKind::FillRiprapShrub,
            RoadsideScatterKind::CrackWeed,
            RoadsideScatterKind::DitchReedFern,
            RoadsideScatterKind::EcotoneUnderstory,
            RoadsideScatterKind::WildernessTree,
        ];
        let ecology = RoadsideEcologyOutput {
            scatter_points: kinds
                .into_iter()
                .enumerate()
                .map(|(i, kind)| ScatterPoint {
                    position: Vec3::new(i as f32 * 6.0, 2.0, 9.0),
                    normal: Vec3::new(0.22, 1.0, 0.0).normalize(),
                    scale: 1.0,
                    yaw_rad: 0.4,
                    kind_id: kind.kind_id(),
                    density_weight: 1.0,
                })
                .collect(),
            ..Default::default()
        };
        let draws = build(&ecology);
        assert_eq!(draws, build(&ecology));
        assert_eq!(draws.len(), 2);
        for (i, point) in ecology.scatter_points.iter().enumerate() {
            let vertices = draws
                .iter()
                .flat_map(|draw| draw.vertices.iter())
                .filter(|v| (v.position[0] - point.position.x).abs() < 1.5)
                .collect::<Vec<_>>();
            if i == 5 {
                assert!(vertices.is_empty());
            } else {
                assert!(
                    vertices
                        .iter()
                        .any(|vertex| vertex.position[1] > point.position.y)
                );
                assert!(
                    vertices
                        .iter()
                        .any(|vertex| vertex.position[1] < point.position.y)
                );
            }
        }
        for draw in &draws {
            assert_eq!(draw.model_matrix, Mat4::IDENTITY);
            assert_eq!(draw.indices.len() % 3, 0);
            assert!(
                draw.indices
                    .iter()
                    .all(|&i| (i as usize) < draw.vertices.len())
            );
            assert!(draw.vertices.iter().all(|vertex| {
                Vec3::from_array(vertex.position).is_finite()
                    && Vec3::from_array(vertex.normal).is_normalized()
                    && vertex.color.into_iter().all(|v| v.is_finite())
            }));
        }
        assert!(build(&RoadsideEcologyOutput::default()).is_empty());
    }

    #[test]
    fn verge_budget_keeps_anchors_near_both_ends_of_a_long_road() {
        let count = MAX_PLANTS + 128;
        let ecology = RoadsideEcologyOutput {
            scatter_points: (0..count)
                .map(|i| ScatterPoint {
                    position: Vec3::new(i as f32, 0.0, 2.5),
                    normal: Vec3::Y,
                    scale: 0.6,
                    yaw_rad: 0.0,
                    kind_id: RoadsideScatterKind::CrackWeed.kind_id(),
                    density_weight: 0.6,
                })
                .collect(),
            ..Default::default()
        };
        let draws = build(&ecology);
        assert_eq!(draws.len(), 1);
        let vertices = &draws[0].vertices;
        assert_eq!(vertices.len(), MAX_PLANTS * 8 * 8);
        assert!(vertices.iter().any(|v| v.position[0] < 10.0));
        assert!(vertices.iter().any(|v| v.position[0] > count as f32 - 10.0));
    }
}
