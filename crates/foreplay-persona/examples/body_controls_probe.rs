// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Measure the canonical body controls on a real rest-pose GLB.
//!
//! Usage:
//! `cargo run -p foreplay-persona --release --example body_controls_probe -- <MHR Full Body Starter.glb> [report.json]`
//!
//! This reads ONLY the POSITION accessor of the first mesh primitive. It is an
//! evidence probe, not an importer: no asset is shipped, and the report says
//! which reference measurements the probe assumed. The MHR v1.2.2 starter is
//! Apache-2.0; keep the license with the asset.

use std::env;
use std::fs;
use std::path::Path;
use std::str::FromStr;

use foreplay_persona::body_controls::{
    BodyControlBase, BodyControlId, BodyControlRegistry, BodyControlState, BodyControlSymmetry,
    evaluate_body_controls,
};
use foreplay_persona::body_mhr::BodyMeasurements;

fn read_u32(bytes: &[u8], at: usize) -> Result<u32, String> {
    let slice = bytes
        .get(at..at + 4)
        .ok_or_else(|| "GLB header is truncated".to_owned())?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Reads the first VEC3 FLOAT POSITION accessor from a binary glTF 2.0 file.
fn read_glb_positions(path: &Path) -> Result<(Vec<[f32; 3]>, serde_json::Value), String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if bytes.len() < 20 || &bytes[0..4] != b"glTF" {
        return Err("not a binary glTF (magic != glTF)".to_owned());
    }
    let version = read_u32(&bytes, 4)?;
    if version != 2 {
        return Err(format!("unsupported glTF version {version}"));
    }
    let json_len = read_u32(&bytes, 12)? as usize;
    let json_type = read_u32(&bytes, 16)?;
    if json_type != 0x4E4F_534A {
        return Err("first GLB chunk is not JSON".to_owned());
    }
    let json_end = 20 + json_len;
    let json: serde_json::Value = serde_json::from_slice(
        bytes
            .get(20..json_end)
            .ok_or_else(|| "GLB JSON chunk exceeds file".to_owned())?,
    )
    .map_err(|e| format!("GLB JSON: {e}"))?;
    let bin_start = json_end + 8;
    if bin_start > bytes.len() {
        return Err("GLB has no binary chunk".to_owned());
    }
    let bin_type = read_u32(&bytes, json_end + 4)?;
    if bin_type != 0x004E_4942 {
        return Err("second GLB chunk is not BIN".to_owned());
    }

    let primitive = json["meshes"]
        .get(0)
        .and_then(|m| m["primitives"].get(0))
        .ok_or_else(|| "GLB has no first mesh primitive".to_owned())?;
    let accessor_index = primitive["attributes"]["POSITION"]
        .as_u64()
        .ok_or_else(|| "first primitive has no POSITION accessor".to_owned())?
        as usize;
    let accessor = json["accessors"]
        .get(accessor_index)
        .ok_or_else(|| "POSITION accessor missing".to_owned())?;
    if accessor["componentType"].as_u64() != Some(5126) || accessor["type"].as_str() != Some("VEC3")
    {
        return Err("POSITION accessor is not FLOAT VEC3".to_owned());
    }
    let count = accessor["count"]
        .as_u64()
        .ok_or_else(|| "POSITION accessor has no count".to_owned())? as usize;
    let view_index = accessor["bufferView"]
        .as_u64()
        .ok_or_else(|| "POSITION accessor has no bufferView".to_owned())?
        as usize;
    let view = json["bufferViews"]
        .get(view_index)
        .ok_or_else(|| "POSITION bufferView missing".to_owned())?;
    let view_offset = view["byteOffset"].as_u64().unwrap_or(0) as usize;
    let accessor_offset = accessor["byteOffset"].as_u64().unwrap_or(0) as usize;
    let stride = view["byteStride"]
        .as_u64()
        .map(|value| value as usize)
        .unwrap_or(12);
    let start = bin_start + view_offset + accessor_offset;
    let mut positions = Vec::with_capacity(count);
    for index in 0..count {
        let at = start + index * stride;
        let slice = bytes
            .get(at..at + 12)
            .ok_or_else(|| format!("POSITION accessor truncated at vertex {index}"))?;
        positions.push([
            f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]),
            f32::from_le_bytes([slice[4], slice[5], slice[6], slice[7]]),
            f32::from_le_bytes([slice[8], slice[9], slice[10], slice[11]]),
        ]);
    }
    Ok((positions, json))
}

fn main() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    let path = args
        .get(1)
        .ok_or_else(|| "usage: body_controls_probe <rest-pose.glb> [report.json]".to_owned())?;
    let (positions, json) = read_glb_positions(Path::new(path))?;
    let vertices: Vec<bevy_math::Vec3> = positions
        .iter()
        .map(|p| bevy_math::Vec3::new(p[0], p[1], p[2]))
        .collect();
    let min_y = positions.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
    let max_y = positions
        .iter()
        .map(|p| p[1])
        .fold(f32::NEG_INFINITY, f32::max);
    let max_abs_x = positions.iter().map(|p| p[0].abs()).fold(0.0_f32, f32::max);
    let mesh_name = json["meshes"][0]["name"]
        .as_str()
        .unwrap_or("mesh")
        .to_owned();

    println!(
        "body_controls_probe mesh={mesh_name} vertices={} bounds_y=[{min_y:.3}, {max_y:.3}] max_abs_x={max_abs_x:.3}",
        vertices.len()
    );
    println!(
        "reference measurements: BodyMeasurements::default() ({:?})",
        BodyMeasurements::default()
    );
    println!(
        "registry: {} controls ({} groups)",
        BodyControlRegistry::len(),
        foreplay_persona::body_controls::BodyControlGroup::ALL.len()
    );

    let base = BodyControlBase::new(vertices.clone(), BodyMeasurements::default());
    let neutral = BodyControlState::default();
    let neutral_evaluation = evaluate_body_controls(&base, &neutral)
        .map_err(|e| format!("neutral evaluation failed: {e}"))?;
    println!(
        "neutral: moved={} max_mm={:.6}",
        neutral_evaluation.moved_vertices,
        neutral_evaluation.max_displacement_m * 1000.0
    );
    let absolute = neutral.to_measurements(&base);
    let round_trip =
        foreplay_persona::body_controls::BodyControlState::from_measurements(&base, &absolute)
            .map_err(|e| format!("measurement converter roundtrip failed: {e}"))?;
    println!(
        "absolute measurement table: {} entries; default->absolute->offset roundtrip={}",
        absolute.len(),
        round_trip == neutral
    );

    #[derive(serde::Serialize)]
    struct Row {
        name: String,
        group: String,
        value: f32,
        unit: String,
        moved: usize,
        max_mm: f32,
        mean_mm: f32,
    }

    let mut rows = Vec::new();
    let mut failures = Vec::new();
    for id in BodyControlId::ALL {
        if *id == BodyControlId::AgeSkinElasticity {
            continue; // dermal, not a geometry field
        }
        let spec = id.spec();
        let value = if (spec.default - spec.max).abs() < 1e-9 {
            spec.min
        } else {
            spec.max
        };
        let mut state = BodyControlState::default();
        state
            .set(*id, value)
            .map_err(|e| format!("{} cannot be set: {e}", spec.name))?;
        let evaluation = evaluate_body_controls(&base, &state)
            .map_err(|e| format!("{} evaluation: {e}", spec.name))?;
        let mean_mm = if vertices.is_empty() {
            0.0
        } else {
            let sum: f32 = evaluation
                .vertices
                .iter()
                .zip(&vertices)
                .map(|(after, before)| (*after - *before).length())
                .sum();
            sum / vertices.len() as f32 * 1000.0
        };
        let row = Row {
            name: spec.name.to_owned(),
            group: spec.group.label().to_owned(),
            value,
            unit: spec.unit.symbol().to_owned(),
            moved: evaluation.moved_vertices,
            max_mm: evaluation.max_displacement_m * 1000.0,
            mean_mm,
        };
        if row.moved == 0 || row.max_mm < 0.01 {
            failures.push(format!("{} @ {value} ({:?})", spec.name, spec.group));
        }
        rows.push(row);
    }

    rows.sort_by(|a, b| {
        b.max_mm
            .partial_cmp(&a.max_mm)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    for row in rows.iter().take(20) {
        println!(
            "{:<28} {:<11} value={:<8} moved={:<6} max={:8.3} mm mean={:7.4} mm",
            row.name, row.group, row.value, row.moved, row.max_mm, row.mean_mm
        );
    }
    println!(
        "... {} more rows in the JSON report",
        rows.len().saturating_sub(20)
    );
    println!(
        "geometric controls: {} evaluated, {} silent/no-op: {:?}",
        rows.len(),
        failures.len(),
        failures
    );
    let min_moved = rows.iter().map(|row| row.moved).min().unwrap_or(0);
    println!(
        "coverage: min moved vertices={min_moved}; max delta={:.3} mm; min delta={:.4} mm",
        rows.first().map(|row| row.max_mm).unwrap_or(0.0),
        rows.iter()
            .map(|row| row.max_mm)
            .fold(f32::INFINITY, f32::min)
    );

    // Asymmetry smoke test on the real mesh.
    let mut independent = BodyControlState::default();
    independent
        .set_symmetry(BodyControlSymmetry::Independent)
        .map_err(|e| format!("{e}"))?;
    independent
        .set(BodyControlId::BreastLeftProjection, 20.0)
        .map_err(|e| format!("{e}"))?;
    let asym = evaluate_body_controls(&base, &independent).map_err(|e| format!("{e}"))?;
    let right_moved = vertices
        .iter()
        .zip(&asym.vertices)
        .filter(|(before, after)| before.x > 0.0 && (**after - **before).length() > 1e-6)
        .count();
    let left_moved = vertices
        .iter()
        .zip(&asym.vertices)
        .filter(|(before, after)| before.x < 0.0 && (**after - **before).length() > 1e-6)
        .count();
    println!(
        "asymmetry: breast.left.projection=20 -> moved left={left_moved} right={right_moved} max={:.3} mm",
        asym.max_displacement_m * 1000.0
    );

    let report = serde_json::json!({
        "mesh_name": mesh_name,
        "vertices": vertices.len(),
        "bounds_y_m": [min_y, max_y],
        "max_abs_x_m": max_abs_x,
        "reference_measurements": "BodyMeasurements::default()",
        "registry_control_count": BodyControlRegistry::len(),
        "absolute_measurement_count": absolute.len(),
        "absolute_offset_roundtrip": round_trip == neutral,
        "geometric_controls_evaluated": rows.len(),
        "silent_or_noop": failures,
        "neutral_moved": neutral_evaluation.moved_vertices,
        "asymmetry_left_moved": left_moved,
        "asymmetry_right_moved": right_moved,
        "rows": rows,
    });
    if let Some(output) = args.get(2) {
        fs::write(
            output,
            serde_json::to_string_pretty(&report).map_err(|e| format!("{e}"))?,
        )
        .map_err(|e| format!("write {output}: {e}"))?;
        println!("report written to {output}");
    }

    // Also exercise name parsing once, so the example links the FromStr path.
    let _ = BodyControlId::from_str("age.years").map_err(|e| format!("{e}"))?;
    if failures.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "{} controls produced no geometry on this mesh",
            failures.len()
        ))
    }
}
