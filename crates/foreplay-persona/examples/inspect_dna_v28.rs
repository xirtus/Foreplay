// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Inspect an extracted indexed OpenRigLogic DNA 2.8 stream.
//!
//! ```sh
//! cargo run --locked -p foreplay-persona --example inspect_dna_v28 -- \
//!   port_mounts/persona-mc-tina-dna/SKM_Face_DNA.dna
//! ```
//!
//! Pass `--json` to print the complete decoded metadata document instead of
//! the compact summary.

use std::env;
use std::fs;
use std::process::ExitCode;

use foreplay_persona::dna_v28::DnaV28Document;

fn main() -> ExitCode {
    let mut args = env::args().skip(1);
    let Some(path) = args.next() else {
        eprintln!("usage: inspect_dna_v28 <file.dna> [--json]");
        return ExitCode::from(2);
    };
    let as_json = args.any(|arg| arg == "--json");

    let bytes = match fs::read(&path) {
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

    if as_json {
        match serde_json::to_string_pretty(&document) {
            Ok(json) => println!("{json}"),
            Err(error) => {
                eprintln!("cannot serialize decoded metadata: {error}");
                return ExitCode::FAILURE;
            }
        }
        return ExitCode::SUCCESS;
    }

    let descriptor = &document.descriptor;
    let definition = &document.definition;
    println!(
        "file_format={}.{}",
        document.version[0], document.version[1]
    );
    println!("name={}", descriptor.name);
    println!("archetype={}", descriptor.archetype);
    println!("gender={}", descriptor.gender);
    println!("age={}", descriptor.age);
    println!("metadata_count={}", descriptor.metadata.len());
    for (index, pair) in descriptor.metadata.iter().enumerate() {
        println!("metadata[{index}].key={}", pair.key);
        println!("metadata[{index}].value={}", pair.value);
    }
    println!("translation_unit={}", descriptor.translation_unit);
    println!(
        "translation_unit_name={}",
        descriptor.translation_unit_name()
    );
    println!("rotation_unit={}", descriptor.rotation_unit);
    println!("rotation_unit_name={}", descriptor.rotation_unit_name());
    let (x, y, z) = descriptor.coordinate_system.axis_names();
    println!("coordinate_system={x},{y},{z}");
    if let Some(ext) = &document.descriptor_ext {
        println!(
            "rotation_sequence={} ({})",
            ext.rotation_sequence,
            ext.rotation_sequence_name()
        );
        println!(
            "rotation_sign={},{},{}",
            ext.rotation_sign[0], ext.rotation_sign[1], ext.rotation_sign[2]
        );
        println!(
            "face_winding_order={} ({})",
            ext.face_winding_order,
            ext.face_winding_order_name()
        );
    }
    println!("lods={}", descriptor.lod_count);
    println!("db_max_lod={}", descriptor.max_lod);
    println!("db_complexity={}", descriptor.db_complexity);
    println!("db_name={}", descriptor.db_name);
    println!("gui_controls={}", definition.gui_control_names.len());
    println!("raw_controls={}", definition.raw_control_names.len());
    println!("joints={}", definition.joint_names.len());
    println!("blendshapes={}", definition.blend_shape_channel_names.len());
    println!("animated_maps={}", definition.animated_map_names.len());
    println!("meshes={}", definition.mesh_names.len());
    println!(
        "mesh_blendshape_mapping={}",
        definition.mesh_blend_shape_channel_mapping.len()
    );

    if let Some(behavior) = document.behavior_summary() {
        println!("behavior.psd_count={}", behavior.psd_count);
        println!(
            "behavior.gui_to_raw_input_indices={}",
            behavior.gui_to_raw_input_indices
        );
        println!(
            "behavior.gui_to_raw_output_indices={}",
            behavior.gui_to_raw_output_indices
        );
        println!(
            "behavior.gui_to_raw_from_values={}",
            behavior.gui_to_raw_from_values
        );
        println!(
            "behavior.gui_to_raw_to_values={}",
            behavior.gui_to_raw_to_values
        );
        println!(
            "behavior.gui_to_raw_slope_values={}",
            behavior.gui_to_raw_slope_values
        );
        println!(
            "behavior.gui_to_raw_cut_values={}",
            behavior.gui_to_raw_cut_values
        );
        println!("behavior.psd_row_indices={}", behavior.psd_row_indices);
        println!(
            "behavior.psd_column_indices={}",
            behavior.psd_column_indices
        );
        println!("behavior.psd_values={}", behavior.psd_values);
        println!("behavior.joint_row_count={}", behavior.joint_row_count);
        println!(
            "behavior.joint_column_count={}",
            behavior.joint_column_count
        );
        println!("behavior.joint_group_count={}", behavior.joint_group_count);
        println!(
            "behavior.joint_group_lod_entries={}",
            behavior.joint_group_lod_entries
        );
        println!(
            "behavior.joint_group_input_indices={}",
            behavior.joint_group_input_indices
        );
        println!(
            "behavior.joint_group_output_indices={}",
            behavior.joint_group_output_indices
        );
        println!(
            "behavior.joint_group_values={}",
            behavior.joint_group_values
        );
        println!(
            "behavior.joint_group_joint_indices={}",
            behavior.joint_group_joint_indices
        );
        println!(
            "behavior.blend_shape_channel_lods={}",
            behavior.blend_shape_channel_lods
        );
        println!(
            "behavior.blend_shape_channel_input_indices={}",
            behavior.blend_shape_channel_input_indices
        );
        println!(
            "behavior.blend_shape_channel_output_indices={}",
            behavior.blend_shape_channel_output_indices
        );
        println!("behavior.animated_map_lods={}", behavior.animated_map_lods);
        println!(
            "behavior.animated_map_input_indices={}",
            behavior.animated_map_input_indices
        );
        println!(
            "behavior.animated_map_output_indices={}",
            behavior.animated_map_output_indices
        );
        println!(
            "behavior.animated_map_from_values={}",
            behavior.animated_map_from_values
        );
        println!(
            "behavior.animated_map_to_values={}",
            behavior.animated_map_to_values
        );
        println!(
            "behavior.animated_map_slope_values={}",
            behavior.animated_map_slope_values
        );
        println!(
            "behavior.animated_map_cut_values={}",
            behavior.animated_map_cut_values
        );
    } else {
        println!("behavior=absent");
    }

    for summary in document.lod_summaries() {
        println!(
            "lod[{}].joints={} meshes={} blendshapes={} animated_maps={} positions={:?} faces={:?}",
            summary.lod,
            summary.joint_count,
            summary.mesh_count,
            summary.blend_shape_channel_count,
            summary.animated_map_count,
            summary.vertex_position_count,
            summary.face_count
        );
        for &mesh in &summary.mesh_indices {
            let name = definition
                .mesh_names
                .get(usize::from(mesh))
                .map_or("<unknown>", String::as_str);
            let counts = document
                .geometry
                .as_ref()
                .and_then(|geometry| geometry.meshes.get(usize::from(mesh)))
                .map_or_else(
                    || " (no geometry counts)".to_owned(),
                    |mesh| {
                        format!(
                            " vertices={} faces={}",
                            mesh.vertex_position_count, mesh.face_count
                        )
                    },
                );
            println!("lod[{}].mesh[{mesh}]={name}{counts}", summary.lod);
        }
    }

    ExitCode::SUCCESS
}
