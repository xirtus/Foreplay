// SPDX-License-Identifier: MPL-2.0
//! Landforms that follow from the rock underneath.
//!
//! A valley wall is not one slope. Strong beds stand up as cliffs, weak beds
//! lie back as aprons, and broken rock collects at the foot of each cliff.
//! This module builds that profile directly from a tilted, folded stack of
//! beds instead of adding noise to a smooth hill:
//!
//! - [`bedrock`]: uneven beds with dip, folds, hardness and tone.
//! - [`carve`]: a drainage network cut to a base level, then walls laid back
//!   to the angle each bed can hold, then scree in metres.
//! - [`masks`]: openness, concavity, facing, and a combined feature mask.
//! - [`shape`]: terraces and fold-free distortion that keep layers registered.
//! - [`jump`]: dirt jumps shaped to a rider's speed.
//! - [`route`]: roads and trails cut into the land, and the water they turn.
//! - [`paths`]: tracks, bike trails, animal trails and climbs worn into it.
//! - [`ground`]: colour and roughness from those layers.
//! - [`map`]: all of it in one call. Every new map starts here.
//!
//! Every length is in metres and every angle in degrees, so a recipe gives the
//! same landscape at any grid resolution.

pub mod bedrock;
pub mod carve;
pub mod ground;
pub mod jump;
pub mod map;
pub mod masks;
pub mod paths;
pub mod route;
pub mod shape;
pub mod succession;
pub mod tyres;
pub mod wear;

pub use bedrock::{Bed, Bedrock, BedrockConfig};
pub use carve::{CarveConfig, CarveOutput, carve_bedrock};
pub use ground::{GroundConfig, GroundLayers, GroundLook, GroundOutput, paint_ground};
pub use jump::{JumpLine, PlacedJump};
pub use map::{GameMap, MapConfig, MapPlace};
pub use masks::{FeatureMaskConfig, concavity_mask, facing_mask, feature_mask, openness_mask};
pub use paths::{LandPath, Ledge, PathKind, PathNetwork};
pub use route::{
    FormedRoute, LandRoute, RouteCarveConfig, RouteCarveOutput, RouteShaping, RouteStation,
    WaterCrossing, carve_with_routes,
};
pub use tyres::{Rider, Tyres};
pub use wear::{WearAt, Worn, wear};
pub use shape::{DistortConfig, TerraceConfig, TerraceOutput, distort_field, terrace};

use crate::{
    MaskField, Result, TerrainChunkOutput, TerrainError, TerrainNodeKind, noise::gradient_2d,
};

/// Run one landform node of a [`crate::TerrainGraph`].
pub(crate) fn apply_node(
    kind: &TerrainNodeKind,
    input: &TerrainChunkOutput,
    resolution: u32,
) -> Result<TerrainChunkOutput> {
    let mut out = input.resample_to(resolution)?;
    match kind {
        TerrainNodeKind::CarveBedrock(config) => {
            let carved = carve_bedrock(&out.heightfield, config)?;
            out.heightfield = carved.height;
            for mask in [
                carved.scree_m,
                carved.soil_m,
                carved.hardness,
                carved.bed_tone,
                carved.channel,
                carved.cut_m,
            ] {
                out.insert_mask(mask)?;
            }
        }
        TerrainNodeKind::CarveWithRoutes(config) => {
            let formed = carve_with_routes(&out.heightfield, config)?;
            let land = formed.land;
            out.heightfield = land.height;
            for mask in [
                land.scree_m,
                land.soil_m,
                land.hardness,
                land.bed_tone,
                land.channel,
                land.cut_m,
                formed.footprint,
                formed.compaction,
                formed.fill_m,
                formed.washed,
                formed.trodden,
            ] {
                out.insert_mask(mask)?;
            }
        }
        TerrainNodeKind::Terrace(config) => {
            let cut = terrace(&out.heightfield, config)?;
            out.heightfield = cut.height;
            out.insert_mask(cut.bench)?;
            out.insert_mask(cut.riser)?;
        }
        TerrainNodeKind::Distort(config) => {
            let masks: Vec<&MaskField> = out.masks.values().collect();
            let (height, masks) = distort_field(&out.heightfield, &masks, config)?;
            out.heightfield = height;
            for mask in masks {
                out.insert_mask(mask)?;
            }
        }
        TerrainNodeKind::FeatureMask(config) => {
            out.insert_mask(feature_mask(&out.heightfield, config)?)?;
        }
        TerrainNodeKind::PaintGround(config) => {
            let layers = GroundLayers {
                soil_m: out.masks.get("soil_m"),
                bed_tone: out.masks.get("bed_tone"),
                hardness: out.masks.get("hardness"),
                scree_m: out.masks.get("scree_m"),
                channel: out.masks.get("channel"),
                road: out.masks.get("road_footprint"),
                compaction: out.masks.get("road_compaction"),
                washed: out.masks.get("road_washed"),
                trodden: out.masks.get("path_trodden"),
            };
            let paint = paint_ground(&out.heightfield, layers, config)?;
            for (axis, name) in ["ground_r", "ground_g", "ground_b"].into_iter().enumerate() {
                let data = paint.albedo.iter().map(|c| c[axis]).collect();
                out.insert_mask(MaskField::from_f32(name, resolution, resolution, data)?)?;
            }
            for mask in [
                paint.roughness,
                paint.rock,
                paint.grass,
                paint.trees,
                paint.snow,
                paint.openness,
                paint.moisture,
                paint.sunlight,
                paint.nutrients,
                paint.debris,
                paint.weathering,

            ] {
                out.insert_mask(mask)?;
            }
        }
        _ => {
            return Err(TerrainError::BackendExecution("not a landform node".into()));
        }
    }
    Ok(out)
}

/// Zero-centred gradient fractal in roughly `-1..=1`. `period_m` is the widest wave.
pub(crate) fn fractal(x: f32, z: f32, period_m: f32, octaves: u32, seed: u32) -> f32 {
    let (mut frequency, mut gain) = (1.0 / period_m.max(1e-3), 1.0_f32);
    let (mut sum, mut total) = (0.0_f32, 0.0_f32);
    for octave in 0..octaves {
        // Each octave is turned so lattice directions never line up.
        let (s, c) = libm::sincosf(0.65 + octave as f32 * 1.17);
        let (u, v) = (x * c - z * s, x * s + z * c);
        sum += gain
            * gradient_2d(
                u * frequency + 17.3 * octave as f32,
                v * frequency - 9.1 * octave as f32,
                seed.wrapping_add(octave.wrapping_mul(0x9E37_79B9)),
            );
        total += gain;
        frequency *= 2.03;
        gain *= 0.5;
    }
    if total > 0.0 { sum / total } else { 0.0 }
}

pub(crate) fn smoothstep(low: f32, high: f32, x: f32) -> f32 {
    let t = ((x - low) / (high - low).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Fill `out` row by row on all cores. Every row depends only on its index, so
/// the result does not depend on the number of threads.
pub(crate) fn fill_rows<T: Send>(width: usize, out: &mut [T], f: impl Fn(usize, &mut [T]) + Sync) {
    let height = out.len() / width.max(1);
    let workers = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(height.max(1));
    if workers <= 1 || out.len() < 4096 {
        out.chunks_exact_mut(width)
            .enumerate()
            .for_each(|(z, row)| f(z, row));
        return;
    }
    let rows = height.div_ceil(workers);
    std::thread::scope(|scope| {
        for (block, chunk) in out.chunks_mut(rows * width).enumerate() {
            let f = &f;
            scope.spawn(move || {
                for (z, row) in chunk.chunks_exact_mut(width).enumerate() {
                    f(block * rows + z, row);
                }
            });
        }
    });
}

/// A number that changes with the code of this module. A game that keeps its
/// grown land in a file names the file after it.
#[must_use]
pub fn cook_id() -> u64 {
    let code: &[&[u8]] = &[
        include_bytes!("landform.rs"),
        include_bytes!("landform/bedrock.rs"),
        include_bytes!("landform/carve.rs"),
        include_bytes!("landform/jump.rs"),
        include_bytes!("landform/map.rs"),
        include_bytes!("landform/ground.rs"),
        include_bytes!("landform/masks.rs"),
        include_bytes!("landform/paths.rs"),
        include_bytes!("landform/route.rs"),
        include_bytes!("landform/shape.rs"),
        include_bytes!("landform/wear.rs"),
        include_bytes!("noise.rs"),
        include_bytes!("roads.rs"),
    ];
    code.iter()
        .flat_map(|f| f.iter())
        .fold(0xcbf2_9ce4_8422_2325, |h, b| {
            (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3)
        })
}
