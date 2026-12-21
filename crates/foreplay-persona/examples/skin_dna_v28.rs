// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Pose DNA 2.8 geometry through the clean-room evaluator + skinning bridge.
//!
//! ```sh
//! cargo run --locked -p foreplay-persona --example skin_dna_v28 -- \
//!   port_mounts/persona-mc-tina-dna/SKM_Face_DNA.dna --lod 0 --pose jaw-open
//! ```
//!
//! Pose presets mirror `scripts/persona_riglogic_mesh.cpp`: neutral, blink,
//! smile and jaw-open. `--pose deterministic` fills raw controls with the
//! deterministic values used by the body evaluator oracle test so a derived
//! OpenRigLogic body probe can be compared on the same input.
//! `--write-obj <path>` writes the skinned LOD vertices in the mesh exporter's
//! preview basis (x flipped, metres) for comparison.

use std::env;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::process::ExitCode;

use foreplay_persona::dna_v28::DnaV28Document;
use foreplay_persona::dna_v28_eval::DnaV28Evaluator;
use foreplay_persona::dna_v28_skin::{skin_dna_v28, to_preview_meters};

fn fnv1a64(values: &[f32]) -> u64 {
    let mut hash = 14_695_981_039_346_656_037_u64;
    for value in values {
        for byte in value.to_bits().to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(1_099_511_628_211);
        }
    }
    hash
}

fn pose_value(pose: &str, name: &str) -> Result<f32, String> {
    match pose {
        "neutral" => Ok(0.0),
        "blink" => Ok(
            if name.ends_with(".eyeBlinkL") || name.ends_with(".eyeBlinkR") {
                1.0
            } else {
                0.0
            },
        ),
        "smile" => Ok(if name.ends_with(".mouthCornerPullL") {
            0.82
        } else if name.ends_with(".mouthCornerPullR") {
            0.76
        } else if name.ends_with(".jawOpen") {
            0.16
        } else {
            0.0
        }),
        "jaw-open" => Ok(if name.ends_with(".jawOpen") {
            0.77
        } else {
            0.0
        }),
        other => Err(format!("unknown pose {other}")),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(path) = args.first() else {
        eprintln!(
            "usage: skin_dna_v28 <file.dna> [--lod N] [--pose neutral|blink|smile|jaw-open] [--write-obj PATH]"
        );
        return ExitCode::from(2);
    };
    let mut pose = "neutral".to_string();
    let mut lod = 0_u16;
    let mut write_obj: Option<String> = None;
    let mut write_positions_bin: Option<String> = None;
    let mut write_joints_bin: Option<String> = None;
    let mut index = 1;
    while index < args.len() {
        match args[index].as_str() {
            "--pose" if index + 1 < args.len() => {
                pose = args[index + 1].clone();
                index += 2;
            }
            "--lod" if index + 1 < args.len() => {
                lod = match args[index + 1].parse() {
                    Ok(value) => value,
                    Err(error) => {
                        eprintln!("invalid LOD: {error}");
                        return ExitCode::from(2);
                    }
                };
                index += 2;
            }
            "--write-obj" if index + 1 < args.len() => {
                write_obj = Some(args[index + 1].clone());
                index += 2;
            }
            "--write-positions-bin" if index + 1 < args.len() => {
                write_positions_bin = Some(args[index + 1].clone());
                index += 2;
            }
            "--write-joints-bin" if index + 1 < args.len() => {
                write_joints_bin = Some(args[index + 1].clone());
                index += 2;
            }
            other => {
                eprintln!("unknown argument: {other}");
                return ExitCode::from(2);
            }
        }
    }
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) => {
            eprintln!("cannot read {path}: {error}");
            return ExitCode::FAILURE;
        }
    };
    let document = match DnaV28Document::parse(&bytes) {
        Ok(document) => document,
        Err(error) => {
            eprintln!("cannot decode {path}: {error}");
            return ExitCode::FAILURE;
        }
    };
    let mut raw = vec![0.0_f32; document.definition.raw_control_names.len()];
    for (index, name) in document.definition.raw_control_names.iter().enumerate() {
        raw[index] = if pose == "deterministic" {
            let value = ((index as u64).wrapping_mul(2_654_435_761) >> 16) & 0xFFFF;
            value as f32 / 65_535.0
        } else {
            match pose_value(&pose, name) {
                Ok(value) => value,
                Err(error) => {
                    eprintln!("{error}");
                    return ExitCode::from(2);
                }
            }
        };
    }
    let evaluator = match DnaV28Evaluator::new(&document) {
        Ok(evaluator) => evaluator,
        Err(error) => {
            eprintln!("cannot build evaluator: {error}");
            return ExitCode::FAILURE;
        }
    };
    let evaluation = match evaluator.evaluate_lod(&raw, lod) {
        Ok(evaluation) => evaluation,
        Err(error) => {
            eprintln!("cannot evaluate: {error}");
            return ExitCode::FAILURE;
        }
    };
    let skinned = match skin_dna_v28(&document, Some(&evaluation), lod) {
        Ok(skinned) => skinned,
        Err(error) => {
            eprintln!("cannot skin: {error}");
            return ExitCode::FAILURE;
        }
    };
    let mut flat_positions = Vec::new();
    let mut preview_positions = Vec::new();
    for mesh in &skinned.meshes {
        for position in &mesh.positions {
            flat_positions.extend_from_slice(position);
        }
        for position in to_preview_meters(&document, &mesh.positions) {
            preview_positions.extend_from_slice(&position);
        }
    }
    println!(
        "evaluation.rbf_fnv1a64=0x{:016x}",
        fnv1a64(&evaluation.rbf_values)
    );
    println!(
        "evaluation.psd_fnv1a64=0x{:016x}",
        fnv1a64(&evaluation.psd_values)
    );
    if let Some(outputs) = &evaluation.joint_outputs {
        println!(
            "evaluation.joints_nonzero={}",
            outputs.iter().filter(|value| value.abs() > 1e-6).count()
        );
        println!("evaluation.joints_fnv1a64=0x{:016x}", fnv1a64(outputs));
        if let Some(bin_path) = &write_joints_bin {
            let mut bytes = Vec::with_capacity(outputs.len() * 4);
            for value in outputs {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            if let Err(error) = std::fs::write(bin_path, bytes) {
                eprintln!("cannot write {bin_path}: {error}");
                return ExitCode::FAILURE;
            }
        }
    }
    println!("file={path}");
    println!("lod={lod}");
    println!("pose={pose}");
    println!("skinned.meshes={}", skinned.meshes.len());
    println!("skinned.positions={}", flat_positions.len() / 3);
    println!(
        "skinned.positions_fnv1a64=0x{:016x}",
        fnv1a64(&flat_positions)
    );
    let unit_scale = if document.descriptor.translation_unit == 0 {
        0.01_f32
    } else {
        1.0_f32
    };
    let scaled_positions: Vec<f32> = flat_positions
        .iter()
        .map(|value| value * unit_scale)
        .collect();
    println!(
        "skinned.scaled_raw_positions_fnv1a64=0x{:016x}",
        fnv1a64(&scaled_positions)
    );
    println!(
        "skinned.preview_positions_fnv1a64=0x{:016x}",
        fnv1a64(&preview_positions)
    );
    let mut minimum = [f32::INFINITY; 3];
    let mut maximum = [f32::NEG_INFINITY; 3];
    for position in flat_positions.chunks_exact(3) {
        for axis in 0..3 {
            minimum[axis] = minimum[axis].min(position[axis]);
            maximum[axis] = maximum[axis].max(position[axis]);
        }
    }
    println!("skinned.bounds_min={minimum:?}");
    println!("skinned.bounds_max={maximum:?}");
    if let Some(bin_path) = &write_positions_bin {
        let mut bytes = Vec::with_capacity(flat_positions.len() * 4);
        for value in &flat_positions {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        if let Err(error) = std::fs::write(bin_path, bytes) {
            eprintln!("cannot write {bin_path}: {error}");
            return ExitCode::FAILURE;
        }
    }
    if let Some(obj_path) = &write_obj {
        let file = match File::create(obj_path) {
            Ok(file) => file,
            Err(error) => {
                eprintln!("cannot create {obj_path}: {error}");
                return ExitCode::FAILURE;
            }
        };
        let mut writer = BufWriter::new(file);
        let mut offset = 1_u32;
        let mut mesh_position_cursor = 0_usize;
        for mesh in &skinned.meshes {
            let geometry =
                &document.geometry.as_ref().unwrap().meshes[usize::from(mesh.mesh_index)];
            if let Err(error) = writeln!(
                writer,
                "o {}",
                document.definition.mesh_names[usize::from(mesh.mesh_index)]
            ) {
                eprintln!("cannot write {obj_path}: {error}");
                return ExitCode::FAILURE;
            }
            let preview = to_preview_meters(&document, &mesh.positions);
            for position in &preview {
                if let Err(error) =
                    writeln!(writer, "v {} {} {}", position[0], position[1], position[2])
                {
                    eprintln!("cannot write {obj_path}: {error}");
                    return ExitCode::FAILURE;
                }
            }
            let reverse = document
                .descriptor_ext
                .as_ref()
                .is_some_and(|ext| ext.face_winding_order == 1);
            for face in &geometry.faces {
                let layout = &face.layout_indices;
                for i in 2..layout.len() {
                    let a = geometry.vertex_layouts[layout[0] as usize].position_index + offset;
                    let b = geometry.vertex_layouts[layout[i - 1] as usize].position_index + offset;
                    let c = geometry.vertex_layouts[layout[i] as usize].position_index + offset;
                    let (b, c) = if reverse { (c, b) } else { (b, c) };
                    if let Err(error) = writeln!(writer, "f {a} {b} {c}") {
                        eprintln!("cannot write {obj_path}: {error}");
                        return ExitCode::FAILURE;
                    }
                }
            }
            offset += preview.len() as u32;
            mesh_position_cursor += preview.len();
        }
        if let Err(error) = writer.flush() {
            eprintln!("cannot write {obj_path}: {error}");
            return ExitCode::FAILURE;
        }
        let _ = mesh_position_cursor;
    }
    ExitCode::SUCCESS
}
