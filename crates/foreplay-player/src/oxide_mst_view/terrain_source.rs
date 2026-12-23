// SPDX-License-Identifier: MPL-2.0
//! Export the mounted Timber Camp terrain support as a bounded authoring source.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;

use bevy_math::{Vec2, Vec3};
use foreplay_ir::road::RoadTerrain;
use foreplay_terrain::{
    HeightField,
    interchange::{HeightfieldObjMetadata, write_heightfield_obj},
    roads::support::triangle_height,
};
use serde::Serialize;

use super::{
    Heightfield, MstMapId, OxideArchive, OxideCollisionWorld, find_oxide_mst_archive_dir,
    mrsdaisy_road,
};

// Verified shore, cabin and 601 garage reach. Integer-metre edges align the
// exported lattice with the mounted base grid and every refined road knot.
const ORIGIN_XZ_M: [f32; 2] = [4.0, 84.0];
const SIDE_SAMPLES: u32 = 465;
const PITCH_M: f32 = 0.125;
const SOURCE_FILE: &str = "oxide-timber-camp-source.json";
const MEADOW_SOURCE_FILE: &str = "oxide-timber-camp-meadow-source.json";
const OBJ_FILE: &str = "oxide-timber-camp-source.obj";
const REPORT_FILE: &str = "oxide-timber-camp-source-report.json";

#[derive(Debug, Serialize)]
struct Witness {
    name: &'static str,
    xz_m: [f32; 2],
    native_terrain_y_m: f32,
    native_visible_terrain_y_m: f32,
    native_combined_collision_y_m: f32,
    native_surface_kind: String,
    placed_support_above_terrain_m: f32,
    source_triangle_y_m: f32,
}

#[derive(Debug, Default, Serialize)]
struct SurfaceComparison {
    sample_count: usize,
    refined_road_sample_count: usize,
    source_vs_native_terrain_max_m: f32,
    source_vs_native_visible_terrain_max_m: f32,
    source_vs_native_refined_road_max_m: f32,
}

#[derive(Debug, Serialize)]
struct SourceReport {
    archive: String,
    map: &'static str,
    mounted_heightfield_file: String,
    source_file: &'static str,
    meadow_source_file: &'static str,
    obj_file: &'static str,
    obj: HeightfieldObjMetadata,
    native_base_pitch_xz_m: [f32; 2],
    native_water_level_m: f32,
    comparison: SurfaceComparison,
    witnesses: Vec<Witness>,
}

pub(crate) fn export(directory: &Path) -> Result<(), String> {
    let archive_dir =
        find_oxide_mst_archive_dir().ok_or("Could not locate the mounted Oxide scene")?;
    let island = MstMapId::MstProIsland;
    let mut archive = OxideArchive::load_scene_from_dir(&archive_dir)?;
    // The terrain cache construction includes the production bank shaping and
    // 601 road-fit stages, like the field sent to both rendering and physics.
    let mounted = archive.get_or_load_heightfield(island)?;
    archive.preload_meshes(island, true);
    let map = archive
        .maps
        .get(island.json_key())
        .ok_or("mounted Oxide island map is missing")?;
    let collision = OxideCollisionWorld::from_map(map, Arc::clone(&mounted), &archive.fpm_cache);
    let (source, sampled) = sample_source(&collision)?;
    let (comparison, witnesses) = compare_source(&collision, &sampled)?;

    fs::create_dir_all(directory)
        .map_err(|err| format!("create {}: {err}", directory.display()))?;
    write_json(&directory.join(SOURCE_FILE), &source)?;
    write_json(
        &directory.join(MEADOW_SOURCE_FILE),
        &meadow_source(&source)?,
    )?;
    let obj_path = directory.join(OBJ_FILE);
    let out =
        File::create(&obj_path).map_err(|err| format!("create {}: {err}", obj_path.display()))?;
    let obj = write_heightfield_obj(&sampled, out)
        .map_err(|err| format!("write {}: {err}", obj_path.display()))?;
    let sample_count = sampled.data.len();
    let report = SourceReport {
        archive: archive_dir.display().to_string(),
        map: island.json_key(),
        mounted_heightfield_file: map.landscape.file.clone(),
        source_file: SOURCE_FILE,
        meadow_source_file: MEADOW_SOURCE_FILE,
        obj_file: OBJ_FILE,
        obj,
        native_base_pitch_xz_m: [mounted.step_x, mounted.step_z],
        native_water_level_m: collision.water_level_y,
        comparison,
        witnesses,
    };
    write_json(&directory.join(REPORT_FILE), &report)?;
    println!(
        "Exported {sample_count} mounted Timber Camp terrain samples to {}",
        directory.display()
    );
    Ok(())
}

fn write_json(path: &Path, value: &impl Serialize) -> Result<(), String> {
    let file = File::create(path).map_err(|err| format!("create {}: {err}", path.display()))?;
    let mut output = BufWriter::new(file);
    serde_json::to_writer(&mut output, value)
        .map_err(|err| format!("write {}: {err}", path.display()))?;
    output
        .flush()
        .map_err(|err| format!("write {}: {err}", path.display()))
}

fn sample_source(collision: &OxideCollisionWorld) -> Result<(RoadTerrain, HeightField), String> {
    let origin = Vec2::from_array(ORIGIN_XZ_M);
    let mut sampled = HeightField::new(SIDE_SAMPLES, SIDE_SAMPLES, origin, PITCH_M)
        .map_err(|err| err.to_string())?;
    for z in 0..sampled.height {
        for x in 0..sampled.width {
            let point = sampled.cell_world_pos(x, z);
            let height = collision
                .heightfield
                .sample_height(point.x, point.y)
                .ok_or_else(|| format!("mounted Oxide terrain does not cover {point:?}"))?;
            sampled.data[(z * sampled.width + x) as usize] = height;
        }
    }
    let source = RoadTerrain {
        width: sampled.width,
        height: sampled.height,
        origin_xz_m: sampled.bounds_min.to_array(),
        cell_size_m: sampled.cell_size,
        heights_m: sampled.data.clone(),
    };
    source.validate()?;
    Ok((source, sampled))
}

fn meadow_source(source: &RoadTerrain) -> Result<RoadTerrain, String> {
    // Exact subset around the dry meadow witnesses rather than a second terrain sample.
    let (start_x, end_x) = (144, 288);
    let (start_z, end_z) = (272, 400);
    let width = end_x - start_x + 1;
    let height = end_z - start_z + 1;
    let mut heights_m = Vec::with_capacity((width * height) as usize);
    for z in start_z..=end_z {
        let row = z * source.width;
        heights_m.extend_from_slice(
            &source.heights_m[(row + start_x) as usize..=(row + end_x) as usize],
        );
    }
    let tile = RoadTerrain {
        width,
        height,
        origin_xz_m: [22.0, 118.0],
        cell_size_m: source.cell_size_m,
        heights_m,
    };
    tile.validate()?;
    Ok(tile)
}

fn compare_source(
    collision: &OxideCollisionWorld,
    sampled: &HeightField,
) -> Result<(SurfaceComparison, Vec<Witness>), String> {
    let native = &collision.heightfield;
    let mut comparison = SurfaceComparison::default();
    for z in (0..sampled.height - 1).step_by(4) {
        for x in (0..sampled.width - 1).step_by(4) {
            for (u, v) in [(0.33, 0.61), (0.71, 0.54)] {
                let point = sampled.cell_world_pos(x, z) + sampled.cell_size * Vec2::new(u, v);
                let terrain = native
                    .sample_height(point.x, point.y)
                    .expect("inside sampled tile");
                let (visible, refined) = visible_height(native, point);
                let source = source_height(sampled, point);
                let terrain_error = (source - terrain).abs();
                comparison.sample_count += 1;
                comparison.source_vs_native_terrain_max_m =
                    comparison.source_vs_native_terrain_max_m.max(terrain_error);
                comparison.source_vs_native_visible_terrain_max_m = comparison
                    .source_vs_native_visible_terrain_max_m
                    .max((source - visible).abs());
                if refined {
                    comparison.refined_road_sample_count += 1;
                    comparison.source_vs_native_refined_road_max_m = comparison
                        .source_vs_native_refined_road_max_m
                        .max(terrain_error);
                }
            }
        }
    }

    let garage = mrsdaisy_road::garage_spawn(collision)
        .ok_or("mounted Timber Camp 601 garage support is unavailable")?
        .0;
    let positions = [
        ("bank waterline", [10.8, 94.5]),
        ("camp shoreline rock", [28.16, 101.68]),
        ("crafting cabin approach", [11.2, 120.0]),
        ("Timber Camp 601 garage", [garage.x, garage.z]),
        ("raised Timber Camp farm foundation", [33.0, 115.8]),
        ("meadow above Timber Camp farm", [32.0, 123.5]),
        ("meadow downslope above Timber Camp farm", [28.5, 123.5]),
    ];
    let witnesses = positions
        .into_iter()
        .map(|(name, xz_m)| {
            let p = Vec2::from_array(xz_m);
            if p.cmplt(sampled.bounds_min).any() || p.cmpgt(sampled.bounds_max()).any() {
                return Err(format!("mounted witness {name} is outside the source tile"));
            }
            let terrain = native
                .sample_height(p.x, p.y)
                .ok_or("mounted witness lacks terrain")?;
            let combined = collision
                .ground_height_at(p.x, p.y, f32::INFINITY, f32::NEG_INFINITY)
                .ok_or("mounted witness lacks collision")?;
            let surface = collision.ground_surface_at(
                Vec3::new(p.x, combined, p.y),
                MstMapId::MstProIsland,
                false,
                &[],
            );
            Ok(Witness {
                name,
                xz_m,
                native_terrain_y_m: terrain,
                native_visible_terrain_y_m: visible_height(native, p).0,
                native_combined_collision_y_m: combined,
                native_surface_kind: format!("{surface:?}"),
                placed_support_above_terrain_m: (combined - terrain).max(0.0),
                source_triangle_y_m: source_height(sampled, p),
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok((comparison, witnesses))
}

/// Reconstruct the current terrain mesh triangles used by `build_mesh(1, true, ...)`.
/// The ordinary support query outside the fitted road uses bilinear interpolation.
fn visible_height(field: &Heightfield, point: Vec2) -> (f32, bool) {
    let fx = (point.x - field.origin.x) / field.step_x;
    let fz = (point.y - field.origin.z) / field.step_z;
    let x = (fx.floor() as usize).min(field.width - 2);
    let z = (fz.floor() as usize).min(field.height - 2);
    let u = fx - x as f32;
    let v = fz - z as f32;
    if let Some(tile) = field
        .road_detail
        .as_ref()
        .and_then(|detail| detail.tile(x, z))
    {
        return (tile.sample_height(u, v), true);
    }
    (
        triangle_height(
            [
                field.height_at_grid(x, z),
                field.height_at_grid(x + 1, z),
                field.height_at_grid(x, z + 1),
                field.height_at_grid(x + 1, z + 1),
            ],
            u,
            v,
        ),
        false,
    )
}

fn source_height(field: &HeightField, point: Vec2) -> f32 {
    let cell = (point - field.bounds_min) / field.cell_size;
    let x = (cell.x.floor() as u32).min(field.width - 2);
    let z = (cell.y.floor() as u32).min(field.height - 2);
    let i = (z * field.width + x) as usize;
    let width = field.width as usize;
    triangle_height(
        [
            field.data[i],
            field.data[i + 1],
            field.data[i + width],
            field.data[i + width + 1],
        ],
        cell.x - x as f32,
        cell.y - z as f32,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mounted_oxide_terrain_source_preserves_real_shore_and_601_support() {
        let archive_dir = find_oxide_mst_archive_dir().expect("mounted Oxide scene");
        let island = MstMapId::MstProIsland;
        let mut archive = OxideArchive::load_scene_from_dir(&archive_dir).unwrap();
        let mounted = archive.get_or_load_heightfield(island).unwrap();
        archive.preload_meshes(island, true);
        let collision = OxideCollisionWorld::from_map(
            &archive.maps[island.json_key()],
            mounted,
            &archive.fpm_cache,
        );
        let (source, field) = sample_source(&collision).unwrap();
        source.validate().unwrap();
        assert_eq!(source.heights_m, field.data);
        for [x, z] in [[0, 0], [128, 312], [400, 408], [464, 464]] {
            let p = field.cell_world_pos(x, z);
            let native = collision.heightfield.sample_height(p.x, p.y).unwrap();
            assert_eq!(native.to_bits(), field.get(x, z).unwrap().to_bits());
        }

        let (comparison, witnesses) = compare_source(&collision, &field).unwrap();
        assert!(comparison.sample_count > 25_000);
        assert!(comparison.refined_road_sample_count > 200);
        assert!(
            comparison.source_vs_native_refined_road_max_m < 0.000_1,
            "{comparison:?}"
        );
        assert_eq!(witnesses.len(), 7);
        assert!(
            witnesses[4].placed_support_above_terrain_m > 0.3,
            "raised farm support must stay distinct from terrain: {witnesses:?}"
        );
        assert!(witnesses[3].native_terrain_y_m > collision.water_level_y + 2.0);
        for meadow in &witnesses[5..] {
            assert!(meadow.placed_support_above_terrain_m < 0.02, "{meadow:?}");
            assert!(meadow.native_terrain_y_m > collision.water_level_y + 2.0);
        }
        let meadow = meadow_source(&source).unwrap();
        assert_eq!([meadow.width, meadow.height], [145, 129]);
        assert_eq!(meadow.origin_xz_m, [22.0, 118.0]);
        assert_eq!(meadow.heights_m[0], source.heights_m[272 * 465 + 144]);
        println!("{comparison:?} {witnesses:?}");
    }
}
