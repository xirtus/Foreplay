// SPDX-License-Identifier: MPL-2.0
//! Matched geometry and CPU timings through the native portable Player path.

use std::{
    collections::BTreeMap,
    fs::{self, OpenOptions},
    io::Write,
    path::Path,
    time::Instant,
};

use bevy_math::Vec3;
use foreplay_assets::fernbank_cook::sha256_hex;
use foreplay_ir::{IrNode, IrValue, NodeId};
use foreplay_player::portable_persona::PersonaClipPreview;
use serde::{Deserialize, Serialize};
use serde_json::json;

#[derive(Deserialize)]
struct Driver {
    tick: u32,
    anchor_y_m: f32,
    indenter_x_m: f32,
}

#[derive(Deserialize)]
struct Fixture {
    schema: String,
    sample_hz: u32,
    rest_points_m: Vec<[f32; 3]>,
    driver: Vec<Driver>,
}

#[derive(Deserialize)]
struct Cage {
    rest_points_m: Vec<[f32; 3]>,
    tetrahedra: Vec<[usize; 4]>,
    pinned_points: Vec<usize>,
}

#[derive(Deserialize)]
struct Grid {
    cells_per_axis: usize,
    canonical_probe_ids: Vec<usize>,
}

#[derive(Default)]
struct GeometryStats {
    volume_drifts_percent: Vec<f64>,
    max_tet_errors_percent: Vec<f64>,
    contact_penetrations_mm: Vec<f64>,
    pin_error_max_mm: f32,
    min_tet_volume_ratio: Option<f64>,
    inverted_tet_samples: usize,
}

fn signed_volume(points: &[Vec3], corners: [usize; 4]) -> f64 {
    let [a, b, c, d] = corners.map(|i| points[i].as_dvec3());
    (b - a).dot((c - a).cross(d - a)) / 6.0
}

impl GeometryStats {
    fn observe(
        &mut self,
        points: &[Vec3],
        cage: &Cage,
        rest_volumes: &[f64],
        rest_volume: f64,
        driver: &Driver,
    ) {
        let mut total = 0.0;
        let mut max_error = 0.0_f64;
        for (&tetrahedron, &rest) in cage.tetrahedra.iter().zip(rest_volumes) {
            let current = signed_volume(points, tetrahedron);
            let ratio = current / rest;
            total += current;
            max_error = max_error.max((ratio - 1.0).abs());
            if ratio <= 0.0 {
                self.inverted_tet_samples += 1;
            }
            self.min_tet_volume_ratio = Some(
                self.min_tet_volume_ratio
                    .map_or(ratio, |minimum| minimum.min(ratio)),
            );
        }
        self.volume_drifts_percent
            .push((total / rest_volume - 1.0).abs() * 100.0);
        self.max_tet_errors_percent.push(max_error * 100.0);
        for &index in &cage.pinned_points {
            self.pin_error_max_mm = self
                .pin_error_max_mm
                .max(1000.0 * points[index].distance(Vec3::from_array(cage.rest_points_m[index])));
        }
        if (240..=420).contains(&driver.tick) {
            let penetration = points
                .iter()
                .map(|point| point.x - driver.indenter_x_m)
                .fold(0.0_f32, f32::max);
            self.contact_penetrations_mm
                .push(1000.0 * f64::from(penetration));
        }
    }

    fn report(self) -> serde_json::Value {
        let largest = |samples: &[f64]| samples.iter().copied().max_by(f64::total_cmp);
        json!({
            "volume_drift_max_percent": largest(&self.volume_drifts_percent),
            "volume_drift_p95_percent": percentile(self.volume_drifts_percent, 95),
            "max_tet_volume_error_p95_percent": percentile(self.max_tet_errors_percent, 95),
            "contact_penetration_max_mm": largest(&self.contact_penetrations_mm),
            "contact_penetration_p99_mm": percentile(self.contact_penetrations_mm, 99),
            "pin_error_max_mm": self.pin_error_max_mm,
            "minimum_tet_volume_ratio": self.min_tet_volume_ratio,
            "inverted_tet_samples": self.inverted_tet_samples,
        })
    }
}

fn percentile(mut values: Vec<f64>, rank: usize) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f64::total_cmp);
    Some(values[(values.len() * rank).div_ceil(100) - 1])
}

#[derive(Serialize)]
struct Sample {
    tick: u32,
    points_m: Vec<[f32; 3]>,
}

#[derive(Serialize)]
struct Timing {
    p50_ms: f64,
    p95_ms: f64,
}

impl Timing {
    fn measure(mut values: Vec<f64>) -> Self {
        values.sort_by(f64::total_cmp);
        Self {
            p50_ms: values[(values.len() - 1) * 50 / 100],
            p95_ms: values[(values.len() - 1) * 95 / 100],
        }
    }
}

fn write_json(path: &Path, value: impl Serialize) -> Result<(), Box<dyn std::error::Error>> {
    let mut file = OpenOptions::new().create_new(true).write(true).open(path)?;
    serde_json::to_writer(&mut file, &value)?;
    file.write_all(b"\n")?;
    Ok(())
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    const USAGE: &str = "usage: persona_tissue_benchmark FIXTURE.json PROFILED.glb NEW_REPORT_DIR [ACTORS [--close-up-actors COUNT]]";
    let [fixture_path, asset, output, allocation @ ..] =
        &std::env::args_os().skip(1).collect::<Vec<_>>()[..]
    else {
        return Err(USAGE.into());
    };
    let count = |argument: &std::ffi::OsStr| -> Result<usize, Box<dyn std::error::Error>> {
        Ok(argument
            .to_str()
            .ok_or("actor count must be UTF-8")?
            .parse::<usize>()?)
    };
    let (actor_count, selected_close_ups) = match allocation {
        [] => (1, None),
        [actors] => (count(actors)?, None),
        [actors, flag, close_ups] if flag == "--close-up-actors" => {
            (count(actors)?, Some(count(close_ups)?))
        }
        _ => return Err(USAGE.into()),
    };
    if !(1..=64).contains(&actor_count) {
        return Err("actor count must be from 1 to 64".into());
    }
    if selected_close_ups.is_some_and(|number| number > actor_count) {
        return Err("close-up actor count cannot exceed the total actor count".into());
    }
    let (fixture_path, asset, output) =
        (Path::new(fixture_path), Path::new(asset), Path::new(output));
    let fixture_bytes = fs::read(fixture_path)?;
    let fixture: Fixture = serde_json::from_slice(&fixture_bytes)?;
    if fixture.schema != "foreplay.persona.tissue-fixture/1"
        || fixture.sample_hz != 120
        || fixture.driver.len() < 2
        || fixture.rest_points_m.len() < 4
        || fixture
            .driver
            .iter()
            .enumerate()
            .any(|(i, driver)| i != driver.tick as usize)
    {
        return Err("expected a matched 120 Hz fixture with ordered ticks".into());
    }
    let digest = sha256_hex(&fixture_bytes);
    let bytes = fs::read(asset)?;
    let gltf = foreplay_assets::parse_gltf_from_slice_checked(&bytes)?;
    let extras = gltf
        .as_json()
        .extras
        .as_ref()
        .ok_or("missing fixture receipt in GLB")?;
    let extras: serde_json::Value = serde_json::from_str(extras.get())?;
    if extras["tissue_fixture_sha256"].as_str() != Some(digest.as_str()) {
        return Err("fixture digest differs from the GLB receipt".into());
    }
    let region = &extras["foreplay_secondary_motion"]["regions"][0];
    let cage: Cage = serde_json::from_value(region["close_up"].clone())?;
    let grid: Option<Grid> = extras
        .get("tissue_grid")
        .map(|value| serde_json::from_value(value.clone()))
        .transpose()?;
    let probe_ids: Vec<usize> = grid.as_ref().map_or_else(
        || (0..fixture.rest_points_m.len()).collect(),
        |grid| grid.canonical_probe_ids.clone(),
    );
    if probe_ids.len() != fixture.rest_points_m.len()
        || probe_ids
            .iter()
            .zip(&fixture.rest_points_m)
            .any(|(&id, &expected)| {
                cage.rest_points_m.get(id).is_none_or(|&point| {
                    Vec3::from_array(point).distance(Vec3::from_array(expected)) > 1e-6
                })
            })
    {
        return Err("GLB probe IDs do not match the canonical fixture".into());
    }
    let rest_points: Vec<_> = cage
        .rest_points_m
        .iter()
        .copied()
        .map(Vec3::from_array)
        .collect();
    if cage.tetrahedra.is_empty()
        || cage
            .tetrahedra
            .iter()
            .flatten()
            .any(|&id| id >= rest_points.len())
        || cage.pinned_points.iter().any(|&id| id >= rest_points.len())
    {
        return Err("cage has invalid topology or pins".into());
    }
    let rest_volumes: Vec<_> = cage
        .tetrahedra
        .iter()
        .map(|&tet| signed_volume(&rest_points, tet))
        .collect();
    if rest_volumes
        .iter()
        .any(|&volume| !volume.is_finite() || volume <= 0.0)
    {
        return Err("cage needs positive signed rest volumes".into());
    }
    let rest_volume: f64 = rest_volumes.iter().sum();
    let asset_digest = sha256_hex(&bytes);
    let mut results = BTreeMap::new();
    fs::create_dir(output)?;
    let allocations = selected_close_ups.map_or_else(
        || vec![("spring", 0), ("tetrahedral", actor_count)],
        |close_ups| vec![("mixed", close_ups)],
    );
    for (label, close_ups) in allocations {
        let geometry_actors = if selected_close_ups.is_some() {
            close_ups
        } else {
            if close_ups == 0 {
                actor_count
            } else {
                close_ups
            }
        };
        let nodes = ["auto", "spring"].map(|mode| IrNode {
            id: NodeId::new(1, 1).expect("a nonzero generation"),
            name: "Matched tissue fixture".into(),
            class_name: "MeshInstance3D".into(),
            parent: None,
            instance_scene: None,
            properties: [
                (
                    "persona_clip".into(),
                    IrValue::String("Matched tissue fixture".into()),
                ),
                ("persona_clip_loop".into(), IrValue::Bool(false)),
                (
                    "persona_tissue_quality".into(),
                    IrValue::String(mode.into()),
                ),
            ]
            .into(),
            groups: Vec::new(),
        });
        let node = |actor| &nodes[usize::from(actor >= close_ups)];
        let mut previews = (0..actor_count)
            .map(|actor| PersonaClipPreview::open(None, asset, node(actor)))
            .collect::<Result<Vec<_>, _>>()?;
        let first = previews[0].frame(node(0))?;
        if first.meshes.len() != 2 || first.meshes[0].0.vertices.len() != cage.rest_points_m.len() {
            return Err("matched GLB needs the cage vertices and a separate garment".into());
        }
        let vertices = &first.meshes[0].0.vertices;
        let size = |ys: &[f32]| {
            ys.iter().copied().fold(f32::NEG_INFINITY, f32::max)
                - ys.iter().copied().fold(f32::INFINITY, f32::min)
        };
        let source_scale = size(&cage.rest_points_m.iter().map(|p| p[1]).collect::<Vec<_>>())
            / size(&vertices.iter().map(|v| v.position[1]).collect::<Vec<_>>());
        let center = Vec3::from_array(cage.rest_points_m[0])
            - source_scale * Vec3::from_array(vertices[0].position);
        let in_source = |point| Vec3::from_array(point) * source_scale + center;
        if !source_scale.is_finite()
            || source_scale <= 0.0
            || vertices
                .iter()
                .zip(&cage.rest_points_m)
                .any(|(vertex, &expected)| {
                    in_source(vertex.position).distance(Vec3::from_array(expected)) > 1e-6
                })
        {
            return Err("GLB cage vertex order or neutral pose differs from the fixture".into());
        }
        if previews
            .iter()
            .enumerate()
            .any(|(actor, preview)| (actor < close_ups) == preview.tissue_metrics().is_empty())
        {
            return Err("Player did not select the requested tissue solver".into());
        }
        let mut samples = Vec::new();
        let mut advance_ms = Vec::new();
        let mut draw_ms = Vec::new();
        let mut garment_error_m = 0.0_f32;
        let mut max_clearance_violation_m = 0.0_f32;
        let mut geometry = GeometryStats::default();
        for driver in &fixture.driver {
            if driver.tick != 0 {
                let started = Instant::now();
                for preview in &mut previews {
                    preview.advance(1.0 / fixture.sample_hz as f32);
                }
                advance_ms.push(started.elapsed().as_secs_f64() * 1000.0);
            }
            let started = Instant::now();
            let frames = previews
                .iter()
                .enumerate()
                .map(|(actor, preview)| preview.frame(node(actor)))
                .collect::<Result<Vec<_>, _>>()?;
            if driver.tick != 0 {
                draw_ms.push(started.elapsed().as_secs_f64() * 1000.0);
            }
            let anchor = Vec3::Y * driver.anchor_y_m;
            for (actor, frame) in frames.iter().enumerate() {
                if actor == 0 || actor < geometry_actors {
                    let positions: Vec<_> = frame.meshes[0]
                        .0
                        .vertices
                        .iter()
                        .map(|vertex| in_source(vertex.position) - anchor)
                        .collect();
                    if positions.iter().any(|point| !point.is_finite()) {
                        return Err("non-finite cage vertex in Player output".into());
                    }
                    if actor == 0 {
                        samples.push(Sample {
                            tick: driver.tick,
                            points_m: probe_ids
                                .iter()
                                .map(|&id| positions[id].to_array())
                                .collect(),
                        });
                    }
                    if actor < geometry_actors {
                        geometry.observe(&positions, &cage, &rest_volumes, rest_volume, driver);
                    }
                }
                garment_error_m = garment_error_m.max(
                    (in_source(frame.meshes[1].0.vertices[0].position).x - driver.indenter_x_m)
                        .abs(),
                );
                for metrics in previews[actor].tissue_metrics() {
                    max_clearance_violation_m =
                        max_clearance_violation_m.max(metrics.max_clearance_violation_m);
                }
            }
        }
        if garment_error_m > 1e-5 {
            return Err(format!("garment driver diverged by {garment_error_m} m").into());
        }
        let capture = json!({
            "schema": "foreplay.persona.tissue-capture/1",
            "fixture_sha256": digest,
            "method": "foreplay",
            "sample_hz": fixture.sample_hz,
            "space": "anchor-local XYZ metres",
            "provenance": {
                "software": "Foreplay portable Player",
                "version": env!("CARGO_PKG_VERSION"),
                "solver": if close_ups == 0 { "spring" } else { "tetrahedral" },
                "asset_sha256": asset_digest,
                "actor_count": actor_count,
                "close_up_actors": close_ups,
                "cage_points": cage.rest_points_m.len(),
                "tetrahedra": cage.tetrahedra.len(),
                "cells_per_axis": grid.as_ref().map(|grid| grid.cells_per_axis),
                "debug_assertions": cfg!(debug_assertions),
            },
            "samples": samples,
        });
        write_json(&output.join(format!("{label}.json")), capture)?;
        let all_final_metrics: Vec<_> = previews
            .iter()
            .flat_map(PersonaClipPreview::tissue_metrics)
            .collect();
        let combined_ms = advance_ms
            .iter()
            .zip(&draw_ms)
            .map(|(advance, draw)| advance + draw)
            .collect();
        results.insert(
            label,
            json!({
                "advance": Timing::measure(advance_ms),
                "draw": Timing::measure(draw_ms),
                "combined_cpu": Timing::measure(combined_ms),
                "close_up_actors": close_ups,
                "spring_actors": actor_count - close_ups,
                "geometry_actors": geometry_actors,
                "garment_driver_error_max_m": garment_error_m,
                "max_clearance_violation_m": max_clearance_violation_m,
                "geometry": (geometry_actors > 0).then(|| geometry.report()),
                "final_cages": previews[0].tissue_metrics(),
                "all_actor_counters": {
                    "inversion_rollbacks": all_final_metrics.iter().map(|item| item.inversion_rollbacks).sum::<u64>(),
                    "displacement_rollbacks": all_final_metrics.iter().map(|item| item.displacement_rollbacks).sum::<u64>(),
                    "failed_ticks": all_final_metrics.iter().map(|item| item.failed_ticks).sum::<u64>(),
                    "unsatisfied_contact_ticks": all_final_metrics.iter().map(|item| item.unsatisfied_contact_ticks).sum::<u64>(),
                },
            }),
        );
    }
    write_json(
        &output.join("timings.json"),
        json!({
            "fixture_sha256": digest,
            "asset_sha256": asset_digest,
            "actors": actor_count,
            "cage_points": cage.rest_points_m.len(),
            "tetrahedra": cage.tetrahedra.len(),
            "cells_per_axis": grid.as_ref().map(|grid| grid.cells_per_axis),
            "tissue_config": region["close_up"]["config"],
            "timed_ticks_per_variant": fixture.driver.len() - 1,
            "timings": results,
        }),
    )?;
    println!("{}", output.display());
    Ok(())
}

fn main() -> std::process::ExitCode {
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            std::process::ExitCode::FAILURE
        }
    }
}
