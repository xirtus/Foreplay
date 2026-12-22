// SPDX-License-Identifier: MPL-2.0

//! Surf Cove's intertidal bedrock and detached fragments. The stage's
//! existing RockForge obstacle cook remains the Neptune collision proxy
//! while the visible cook adds finer bedding, weathering and fragments.

use std::{collections::HashMap, sync::OnceLock};

use bevy_math::{Quat, Vec2, Vec3};
use foreplay_core::rock_forge::{FracturedRockPiece, cook_rock_recipe};
use foreplay_ir::rock_recipe::{
    RockFormation, RockRecipe, RockSilhouette, RockWeathering, RockWeatheringKind,
};
use foreplay_player::rock_water::RockWaterMesh;

use super::rocky_shore_sim::bed_height;
use super::types::{IslandVertex, SURF_COVE_POS};

const INTERTIDAL_ROCK: u32 = 20;
/// Smoothing passes that round the cooked edges over about two mesh cells.
const WEAR_PASSES: usize = 7;

#[derive(Clone, Copy)]
struct Crag {
    shape: RockSilhouette,
    x: f32,
    z: f32,
    diameter: f32,
    crest: f32,
    foot: f32,
    turn: f32,
}

// Preserve the surveyed centres, nominal heights and legacy proxy recipes so
// the incident wave and overtopping receipts remain comparable.
const CRAGS: [Crag; 10] = [
    Crag::new(
        RockSilhouette::CliffKit,
        [-6.5, -5.7],
        4.85,
        2.25,
        -0.55,
        0.22,
    ),
    Crag::new(
        RockSilhouette::JointBlock,
        [1.8, -4.8],
        2.20,
        0.38,
        -0.54,
        -0.20,
    ),
    Crag::new(
        RockSilhouette::JointBlock,
        [5.8, -7.8],
        3.05,
        1.12,
        -0.80,
        0.37,
    ),
    Crag::new(
        RockSilhouette::UprightShard,
        [-3.7, -5.0],
        1.28,
        0.55,
        -0.31,
        -0.24,
    ),
    Crag::new(
        RockSilhouette::JointBlock,
        [8.1, -8.5],
        1.42,
        0.79,
        -0.86,
        -0.16,
    ),
    Crag::new(
        RockSilhouette::FlatCobble,
        [-7.7, -3.6],
        1.24,
        0.35,
        -0.39,
        0.04,
    ),
    Crag::new(
        RockSilhouette::FlatCobble,
        [-4.4, -2.9],
        0.82,
        0.24,
        -0.31,
        0.62,
    ),
    Crag::new(
        RockSilhouette::FlatCobble,
        [3.0, -3.3],
        0.92,
        0.27,
        -0.42,
        -0.35,
    ),
    Crag::new(
        RockSilhouette::JointBlock,
        [-13.0, -12.7],
        4.10,
        1.51,
        -1.32,
        -0.02,
    ),
    Crag::new(
        RockSilhouette::JointBlock,
        [14.0, -13.9],
        4.50,
        1.40,
        -1.58,
        0.44,
    ),
];

impl Crag {
    const fn new(
        shape: RockSilhouette,
        at: [f32; 2],
        diameter: f32,
        crest: f32,
        foot: f32,
        turn: f32,
    ) -> Self {
        Self {
            shape,
            x: at[0],
            z: at[1],
            diameter,
            crest,
            foot,
            turn,
        }
    }

    fn buried(self) -> Self {
        Self {
            foot: self
                .foot
                .min(bed_height(self.x, self.z) - 0.24 - 0.075 * self.diameter),
            ..self
        }
    }

    fn proxy_recipe(self, id: u64) -> RockRecipe {
        let mut recipe = RockRecipe::silhouette_preset(self.shape, 3703 + id * 197);
        recipe.diameter_m = self.diameter;
        recipe.height_m = self.crest - self.foot;
        recipe.subdivisions = if self.diameter > 2.0 { 24 } else { 14 };
        recipe.geology_origin_m = [self.x, 0.0, self.z];
        recipe.bedding_strike_deg = 24.0;
        recipe.bedding_dip_deg = 21.0;
        recipe.structure.joint_azimuth_deg = 56.0;
        recipe.structure.joint_dip_deg = 73.0;
        recipe
    }

    fn transform(self) -> Quat {
        Quat::from_rotation_y(self.turn) * Quat::from_rotation_z(0.16 - self.turn * 0.38)
    }
}

#[derive(Clone)]
pub(super) struct Rock {
    pub id: u64,
    pub vertices: Vec<IslandVertex>,
    pub indices: Vec<u32>,
    proxy_positions: Vec<Vec3>,
    proxy_indices: Vec<u32>,
}

impl Rock {
    pub(super) fn stamp(&self) -> RockWaterMesh<'_> {
        RockWaterMesh {
            id: self.id,
            positions: &self.proxy_positions,
            indices: &self.proxy_indices,
        }
    }
}

pub(super) fn cook_rocks() -> Result<Vec<Rock>, String> {
    // Fixed scene recipes are independent of device, camera, tide and save.
    // Restore still gets an owned render mesh for its dynamic wetness.
    static COVE_ROCKS: OnceLock<Result<Vec<Rock>, String>> = OnceLock::new();
    COVE_ROCKS.get_or_init(cook_uncached).clone()
}

fn cook_uncached() -> Result<Vec<Rock>, String> {
    let mut rocks = Vec::with_capacity(CRAGS.len());
    for (index, survey) in CRAGS.into_iter().enumerate() {
        let id = index as u64 + 1;
        let crag = survey.buried();
        let proxy = cook_rock_recipe(&crag.proxy_recipe(id))
            .map_err(|error| format!("RockForge obstacle {id}: {error:?}"))?;
        let transform = crag.transform();
        let (proxy_positions, proxy_indices) = cook_obstacle(crag, &proxy, transform);
        let exposed = cook_rock_recipe(&bedrock_recipe(crag, id))
            .map_err(|error| format!("RockForge intertidal bedrock {id}: {error:?}"))?;
        let mut rock = Rock {
            id,
            vertices: Vec::new(),
            indices: Vec::new(),
            proxy_positions,
            proxy_indices,
        };
        // Match the footprint and height of the approved obstacle. Visually
        // fit the new shape within it before cutting centimeter-scale relief.
        let (lo, hi) = bounds(rock.proxy_positions.iter().copied());
        let lean = if index == 0 {
            -0.21
        } else {
            0.08 + 0.10 * crag.turn
        };
        let exposed_frame = Quat::from_rotation_x(0.08 + 0.12 * crag.turn)
            * Quat::from_rotation_z(lean)
            * transform;
        append_render(&mut rock, &exposed, exposed_frame, lo, hi, 1.0);
        append_apron(&mut rock, crag, index)?;
        rocks.push(rock);
    }
    Ok(rocks)
}

fn bedrock_recipe(crag: Crag, id: u64) -> RockRecipe {
    let mut recipe = crag.proxy_recipe(id);
    recipe.formation = if id == 2 || id == 10 {
        RockFormation::BlockyGranite
    } else {
        RockFormation::Gneiss
    };
    // The low detached pieces fractured from this shore; they are worn on
    // their shoulders but retain planar fracture faces.
    if crag.shape == RockSilhouette::FlatCobble {
        recipe.silhouette = RockSilhouette::JointBlock;
    }
    recipe.roundness = Some(if crag.diameter > 2.0 { 0.035 } else { 0.13 });
    recipe.subdivisions = if id == 1 {
        38
    } else if crag.diameter > 2.0 {
        30
    } else {
        18
    };
    recipe.bedding_strike_deg = 26.0;
    recipe.bedding_dip_deg = 19.0;
    recipe.strata_spacing_m = Some(0.28);
    recipe.fracture_count = Some(if crag.diameter > 2.0 { 11 } else { 6 });
    recipe.structure.fold_amplitude_m = Some(0.045);
    recipe.weathering_seed = Some(0x434f_5645);
    recipe.weathering = vec![
        RockWeathering {
            kind: RockWeatheringKind::RiverAbrasion,
            intensity: 0.26,
            feature_scale_m: 0.17,
            azimuth_deg: -90.0,
            height_range_m: Some([-0.65, 0.07]),
            ..RockWeathering::default()
        },
        RockWeathering {
            kind: RockWeatheringKind::Salt,
            intensity: 0.53,
            feature_scale_m: 0.054,
            azimuth_deg: -83.0,
            elevation_deg: 24.0,
            ..RockWeathering::default()
        },
        RockWeathering {
            kind: RockWeatheringKind::Oxidation,
            intensity: 0.38,
            feature_scale_m: 0.33,
            azimuth_deg: -55.0,
            ..RockWeathering::default()
        },
        RockWeathering {
            kind: RockWeatheringKind::Lichen,
            intensity: 0.29,
            feature_scale_m: 0.15,
            azimuth_deg: -70.0,
            height_range_m: Some([0.09, 2.1]),
            ..RockWeathering::default()
        },
    ];
    recipe
}

fn cook_obstacle(crag: Crag, pieces: &[FracturedRockPiece], frame: Quat) -> (Vec<Vec3>, Vec<u32>) {
    let (lo, hi) = transformed_bounds(pieces, frame);
    let vertical = (crag.crest - crag.foot) / (hi.y - lo.y).max(0.001);
    let mut positions = Vec::new();
    let mut indices = Vec::new();
    for piece in pieces {
        let first = positions.len() as u32;
        for vertex in &piece.mesh.vertices {
            let mut p = frame * (vertex.position + piece.world_offset);
            p += Vec3::new(crag.x, 0.0, crag.z);
            p.y = crag.foot + (p.y - lo.y) * vertical;
            positions.push(p);
        }
        indices.extend(piece.mesh.indices.iter().map(|&index| index + first));
    }
    (positions, indices)
}

fn append_render(
    out: &mut Rock,
    pieces: &[FracturedRockPiece],
    frame: Quat,
    lo: Vec3,
    hi: Vec3,
    scale: f32,
) {
    let worn: Vec<_> = pieces
        .iter()
        .map(|piece| {
            let positions: Vec<Vec3> = piece
                .mesh
                .vertices
                .iter()
                .map(|vertex| frame * (vertex.position + piece.world_offset))
                .collect();
            wear_smooth(&positions, &piece.mesh.indices)
        })
        .collect();
    let (source_lo, source_hi) = bounds(worn.iter().flat_map(|(p, _)| p.iter().copied()));
    let stretch = (hi - lo) / (source_hi - source_lo).max(Vec3::splat(0.001));
    for (piece, (positions, normals)) in pieces.iter().zip(&worn) {
        let first = out.vertices.len() as u32;
        for (at, vertex) in piece.mesh.vertices.iter().enumerate() {
            let point = lo + (positions[at] - source_lo) * stretch;
            let flat = (normals[at] / stretch).normalize_or(Vec3::Y);
            let cut = rock_relief(point) * scale;
            let local = (point + flat * cut).clamp(lo, hi);
            let h = 0.05;
            let difference = |axis: Vec3| {
                (rock_relief(point + h * axis) - rock_relief(point - h * axis)) * (0.5 / h)
            };
            let gradient = Vec3::new(
                difference(Vec3::X),
                difference(Vec3::Y),
                difference(Vec3::Z),
            ) * scale;
            let normal = (flat - gradient + flat * gradient.dot(flat)).normalize_or(flat);
            let trough = (1.0 - vertex.crevice_ao).clamp(0.0, 1.0);
            let mineral = 0.60 * vertex.mineral + 0.40 * vertex.strata;
            let porosity = (0.68 * vertex.moisture + 0.49 * trough + 0.07).clamp(0.0, 1.0);
            let salt = (vertex.deposition * 1.5 - 0.04).clamp(0.0, 0.24);
            let carrier = 197.0 + 49.0 * mineral + 27.0 * salt - 27.0 * trough;
            let rust = vertex.deposition * (0.48 + 0.40 * vertex.strata);
            let rgb = [
                (carrier + 26.0 * rust).clamp(0.0, 255.0) as u8,
                (carrier + 6.0 * rust).clamp(0.0, 255.0) as u8,
                (carrier - 27.0 * rust).clamp(0.0, 255.0) as u8,
                255,
            ];
            let ao = (0.64 + 0.35 * vertex.crevice_ao + cut * 2.1).clamp(0.48, 1.0);
            out.vertices.push(IslandVertex::new(
                local + SURF_COVE_POS,
                normal,
                INTERTIDAL_ROCK,
                Vec2::new(mineral, porosity),
                0.0,
                ao,
                rgb,
            ));
        }
        out.indices
            .extend(piece.mesh.indices.iter().map(|&index| index + first));
    }
}

/// Wave-worn shape of a cooked piece. The cook leaves razor edges that a mesh
/// of 10 to 15 cm triangles can only draw as a saw blade, while sea-worn
/// granite is rounded over decimetres. Coincident vertices move together, so
/// hard-edge splits never open; returns positions and their smooth normals.
fn wear_smooth(positions: &[Vec3], indices: &[u32]) -> (Vec<Vec3>, Vec<Vec3>) {
    let mut ids = HashMap::new();
    let mut welded: Vec<Vec3> = Vec::new();
    let weld: Vec<usize> = positions
        .iter()
        .map(|p| {
            let key = (*p * 2000.0).round().as_ivec3().to_array();
            *ids.entry(key).or_insert_with(|| {
                welded.push(*p);
                welded.len() - 1
            })
        })
        .collect();
    let faces: Vec<[usize; 3]> = indices
        .chunks_exact(3)
        .map(|f| [weld[f[0] as usize], weld[f[1] as usize], weld[f[2] as usize]])
        .filter(|f| f[0] != f[1] && f[1] != f[2] && f[2] != f[0])
        .collect();
    for _ in 0..WEAR_PASSES {
        let mut sum = vec![(Vec3::ZERO, 0.0_f32); welded.len()];
        for f in &faces {
            for k in 0..3 {
                let next = f[(k + 1) % 3];
                sum[f[k]].0 += welded[next];
                sum[f[k]].1 += 1.0;
                sum[next].0 += welded[f[k]];
                sum[next].1 += 1.0;
            }
        }
        for (p, (total, count)) in welded.iter_mut().zip(sum) {
            if count > 0.0 {
                *p = p.lerp(total / count, 0.5);
            }
        }
    }
    let mut normals = vec![Vec3::ZERO; welded.len()];
    for f in &faces {
        let area = (welded[f[1]] - welded[f[0]]).cross(welded[f[2]] - welded[f[0]]);
        for &corner in f {
            normals[corner] += area;
        }
    }
    (
        weld.iter().map(|&at| welded[at]).collect(),
        weld.iter()
            .map(|&at| normals[at].normalize_or(Vec3::Y))
            .collect(),
    )
}

/// Broad weathering hollows and swells, no wavelength shorter than about four
/// mesh cells. Joints, cracks and grain are drawn per pixel in the shader.
fn rock_relief(point: Vec3) -> f32 {
    let along = point.x * 0.44 + point.z * 0.89;
    let across = point.x * 0.85 - point.z * 0.52;
    let broad = (along * 2.3 - point.y * 1.8).sin() * (across * 1.9 + point.y * 2.6 + 0.7).sin();
    let mid = (across * 4.7 + (along * 2.1).sin()).sin() * (point.y * 5.1 - along * 3.3).sin();
    0.026 * broad + 0.010 * mid
}

fn append_apron(rock: &mut Rock, crag: Crag, index: usize) -> Result<(), String> {
    if !matches!(index, 0 | 2 | 8 | 9) {
        return Ok(());
    }
    // Small splinters come off a broad shoulder on its sheltered side.
    // They are decorative geometry and inherit wetting from the parent
    // crag without contributing to the obstacle stamp.
    let side = if index == 2 || index == 8 { -1.0 } else { 1.0 };
    for (chip, (ratio, lee, diameter, height)) in [
        (0.52, 0.24, 0.68, 0.30),
        (0.64, 0.50, 0.46, 0.19),
        (0.54, 0.90, 0.37, 0.16),
        (0.70, 0.73, 0.30, 0.13),
        (0.77, 0.87, 0.18, 0.085),
    ]
    .into_iter()
    .enumerate()
    {
        let x = crag.x + crag.diameter * side * ratio;
        let z = crag.z + crag.diameter * lee * 0.34;
        let base = bed_height(x, z);
        let chip_crag = Crag::new(
            RockSilhouette::JointBlock,
            [x, z],
            diameter,
            base + height * 0.72,
            base - height * 0.28,
            crag.turn + side * (0.12 + 0.14 * chip as f32),
        );
        let mut recipe = bedrock_recipe(chip_crag, rock.id);
        recipe.seed += 187 * chip as u64;
        recipe.subdivisions = 10;
        recipe.roundness = Some(0.095);
        let pieces = cook_rock_recipe(&recipe)
            .map_err(|error| format!("RockForge rock {} chip {chip}: {error:?}", rock.id))?;
        let lo = Vec3::new(x - diameter * 0.48, chip_crag.foot, z - diameter * 0.39);
        let hi = Vec3::new(x + diameter * 0.48, chip_crag.crest, z + diameter * 0.39);
        append_render(rock, &pieces, chip_crag.transform(), lo, hi, 0.38);
    }
    Ok(())
}

fn transformed_bounds(pieces: &[FracturedRockPiece], frame: Quat) -> (Vec3, Vec3) {
    bounds(pieces.iter().flat_map(|piece| {
        piece
            .mesh
            .vertices
            .iter()
            .map(move |vertex| frame * (vertex.position + piece.world_offset))
    }))
}

fn bounds(points: impl Iterator<Item = Vec3>) -> (Vec3, Vec3) {
    points.fold(
        (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
        |(lo, hi), point| (lo.min(point), hi.max(point)),
    )
}
