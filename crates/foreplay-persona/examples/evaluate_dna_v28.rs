// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Evaluate a decoded DNA 2.8 stream through the clean-room evaluator.
//!
//! ```sh
//! cargo run --locked -p foreplay-persona --example evaluate_dna_v28 -- \
//!   port_mounts/persona-mc-tina-dna/SKM_Face_DNA.dna \
//!   --lod 0 --pose deterministic
//! ```
//!
//! Poses: `initial`, `zero`, `jawOpen`, `eyeBlinkL`, `mouthCornerPullL`,
//! `deterministic`, `deterministic_wide`. Pass `--json` to serialize the full
//! `DnaV28Evaluation` instead of printing digests.

use std::env;
use std::fs;
use std::process::ExitCode;

use foreplay_persona::dna_v28::DnaV28Document;
use foreplay_persona::dna_v28_eval::DnaV28Evaluator;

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

fn initial_raw(document: &DnaV28Document) -> Vec<f32> {
    document
        .definition
        .raw_control_names
        .iter()
        .map(|name| {
            if name.ends_with(".w") || name.ends_with(".qw") {
                1.0
            } else {
                0.0
            }
        })
        .collect()
}

fn apply_pose(document: &DnaV28Document, raw: &mut [f32], pose: &str) -> Result<(), String> {
    let count = raw.len();
    match pose {
        "initial" => {}
        "zero" => raw.fill(0.0),
        "deterministic" => {
            for (i, value) in raw.iter_mut().enumerate() {
                let x = ((i as u64).wrapping_mul(2_654_435_761) >> 16) & 0xFFFF;
                *value = x as f32 / 65_535.0;
            }
        }
        "deterministic_wide" => {
            for (i, value) in raw.iter_mut().enumerate() {
                let x = ((i as u64).wrapping_mul(2_654_435_761) >> 16) & 0xFFFF;
                *value = (x as f32 - 32_768.0) / 16_384.0;
            }
        }
        name => {
            // Fixed friendly aliases map to the face raw control names; any
            // other name is looked up directly as a raw control (so body
            // controls such as `calf_l.qx` can be used as poses).
            let raw_name = match name {
                "jawOpen" => "CTRL_expressions.jawOpen",
                "eyeBlinkL" => "CTRL_expressions.eyeBlinkL",
                "mouthCornerPullL" => "CTRL_expressions.mouthCornerPullL",
                _ => name,
            };
            let index = document
                .definition
                .raw_control_names
                .iter()
                .position(|candidate| candidate == raw_name)
                .ok_or_else(|| format!("raw control {raw_name} is absent"))?;
            if index >= count {
                return Err(format!("raw control {raw_name} index is out of range"));
            }
            raw[index] = 1.0;
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(path) = args.first() else {
        eprintln!("usage: evaluate_dna_v28 <file.dna> [--lod N] [--pose NAME] [--json]");
        return ExitCode::from(2);
    };
    let mut lod = 0_u16;
    let mut pose = String::from("initial");
    let mut json = false;
    let mut dump_joint_file: Option<String> = None;
    let mut index = 1;
    while index < args.len() {
        match args[index].as_str() {
            "--lod" if index + 1 < args.len() => {
                lod = match args[index + 1].parse() {
                    Ok(value) => value,
                    Err(_) => {
                        eprintln!("invalid --lod value");
                        return ExitCode::from(2);
                    }
                };
                index += 2;
                continue;
            }
            "--pose" if index + 1 < args.len() => {
                pose = args[index + 1].clone();
                index += 2;
                continue;
            }
            "--dump-joint-file" if index + 1 < args.len() => {
                dump_joint_file = Some(args[index + 1].clone());
                index += 2;
                continue;
            }
            "--json" => json = true,
            other => {
                eprintln!("unknown argument: {other}");
                return ExitCode::from(2);
            }
        }
        index += 1;
    }

    let bytes = match fs::read(path) {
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
    let evaluator = match DnaV28Evaluator::new(&document) {
        Ok(evaluator) => evaluator,
        Err(error) => {
            eprintln!("cannot build evaluator: {error}");
            return ExitCode::FAILURE;
        }
    };

    let mut raw = initial_raw(&document);
    if let Err(error) = apply_pose(&document, &mut raw, &pose) {
        eprintln!("{error}");
        return ExitCode::from(2);
    }
    let evaluation = match evaluator.evaluate_lod(&raw, lod) {
        Ok(evaluation) => evaluation,
        Err(error) => {
            eprintln!("evaluation failed: {error}");
            return ExitCode::FAILURE;
        }
    };

    if let Some(dump_path) = &dump_joint_file {
        if let Some(joints) = &evaluation.joint_outputs {
            let mut bytes = Vec::with_capacity(joints.len() * 4);
            for value in joints {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            if let Err(error) = std::fs::write(dump_path, bytes) {
                eprintln!("cannot write {dump_path}: {error}");
                return ExitCode::FAILURE;
            }
        }
    }
    if json {
        match serde_json::to_string_pretty(&evaluation) {
            Ok(text) => println!("{text}"),
            Err(error) => {
                eprintln!("cannot serialize evaluation: {error}");
                return ExitCode::FAILURE;
            }
        }
        return ExitCode::SUCCESS;
    }

    let layout = evaluator.control_layout();
    let capabilities = evaluator.capabilities();
    println!("file={path}");
    println!("lod={lod}");
    println!("pose={pose}");
    println!(
        "controls.raw={} controls.psd={} controls.ml={} controls.rbf={}",
        layout.raw_controls, layout.psd_controls, layout.ml_controls, layout.rbf_controls
    );
    println!(
        "capabilities.psd={} capabilities.rbf={} capabilities.joints={} capabilities.animated_maps={} capabilities.blend_shapes={}",
        capabilities.psd,
        capabilities.rbf,
        capabilities.joints,
        capabilities.animated_maps,
        capabilities.blend_shapes
    );
    println!(
        "rbf.count={} rbf.nonzero={} rbf.fnv1a64={:016x}",
        evaluation.rbf_values.len(),
        evaluation
            .rbf_values
            .iter()
            .filter(|v| v.abs() > 1e-6)
            .count(),
        fnv1a64(&evaluation.rbf_values)
    );
    println!(
        "psd.count={} psd.nonzero={} psd.fnv1a64={:016x}",
        evaluation.psd_values.len(),
        evaluation
            .psd_values
            .iter()
            .filter(|v| v.abs() > 1e-6)
            .count(),
        fnv1a64(&evaluation.psd_values)
    );
    if let Some(joints) = &evaluation.joint_outputs {
        println!(
            "joints.count={} joints.nonzero={} joints.fnv1a64={:016x}",
            joints.len(),
            joints.iter().filter(|v| v.abs() > 1e-6).count(),
            fnv1a64(joints)
        );
    } else {
        println!("joints=unavailable");
    }
    if let Some(animated) = &evaluation.animated_map_outputs {
        println!(
            "animated_maps.count={} animated_maps.nonzero={} animated_maps.fnv1a64={:016x}",
            animated.len(),
            animated.iter().filter(|v| v.abs() > 1e-6).count(),
            fnv1a64(animated)
        );
    } else {
        println!("animated_maps=unavailable");
    }
    for limitation in &evaluation.limitations {
        println!("limitation={limitation}");
    }
    ExitCode::SUCCESS
}
