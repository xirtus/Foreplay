// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Dump a bounded summary of the fully decoded DNA 2.8 geometry payload.
//!
//! ```sh
//! cargo run --locked -p foreplay-persona --example dump_dna_v28_geometry -- \
//!   port_mounts/persona-mc-tina-dna/SKM_Face_DNA.dna --per-mesh
//! ```
//!
//! The default output prints category totals and FNV-1a64 fingerprints over
//! every decoded position, texture coordinate, normal, vertex layout, face,
//! skin weight and blend-shape target. `--per-mesh` adds one count line per
//! mesh and `--json` serializes the fingerprint. Nothing is written to disk.

use std::env;
use std::fs;
use std::process::ExitCode;

use foreplay_persona::dna_v28::DnaV28Document;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(path) = args.first() else {
        eprintln!("usage: dump_dna_v28_geometry <file.dna> [--per-mesh] [--json]");
        return ExitCode::from(2);
    };
    let per_mesh = args.iter().skip(1).any(|arg| arg == "--per-mesh");
    let json = args.iter().skip(1).any(|arg| arg == "--json");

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
    let Some(geometry) = &document.geometry else {
        eprintln!("{path} has no geom section");
        return ExitCode::FAILURE;
    };
    let fingerprint = geometry.fingerprint();
    if json {
        match serde_json::to_string_pretty(&fingerprint) {
            Ok(text) => println!("{text}"),
            Err(error) => {
                eprintln!("cannot serialize fingerprint: {error}");
                return ExitCode::FAILURE;
            }
        }
        return ExitCode::SUCCESS;
    }

    println!("file={path}");
    println!("geometry.mesh_count={}", fingerprint.mesh_count);
    println!("geometry.positions.count={}", fingerprint.position_count);
    println!(
        "geometry.positions.fnv1a64=0x{:016x}",
        fingerprint.positions_fnv1a64
    );
    println!(
        "geometry.texture_coordinates.count={}",
        fingerprint.texture_coordinate_count
    );
    println!(
        "geometry.texture_coordinates.fnv1a64=0x{:016x}",
        fingerprint.texture_coordinates_fnv1a64
    );
    println!("geometry.normals.count={}", fingerprint.normal_count);
    println!(
        "geometry.normals.fnv1a64=0x{:016x}",
        fingerprint.normals_fnv1a64
    );
    println!(
        "geometry.vertex_layouts.count={}",
        fingerprint.vertex_layout_count
    );
    println!(
        "geometry.vertex_layouts.fnv1a64=0x{:016x}",
        fingerprint.vertex_layouts_fnv1a64
    );
    println!("geometry.faces.count={}", fingerprint.face_count);
    println!(
        "geometry.face_indices.count={}",
        fingerprint.face_index_count
    );
    println!(
        "geometry.faces.fnv1a64=0x{:016x}",
        fingerprint.faces_fnv1a64
    );
    println!(
        "geometry.maximum_influence_per_vertex_sum={}",
        fingerprint.maximum_influence_per_vertex_sum
    );
    println!(
        "geometry.skin_weights.count={}",
        fingerprint.skin_weight_set_count
    );
    println!(
        "geometry.skin_weight_values.count={}",
        fingerprint.skin_weight_value_count
    );
    println!(
        "geometry.skin_weight_joint_indices.count={}",
        fingerprint.skin_weight_joint_index_count
    );
    println!(
        "geometry.skin_weights.fnv1a64=0x{:016x}",
        fingerprint.skin_weights_fnv1a64
    );
    println!(
        "geometry.blend_shape_targets.count={}",
        fingerprint.blend_shape_target_count
    );
    println!(
        "geometry.blend_shape_deltas.count={}",
        fingerprint.blend_shape_delta_count
    );
    println!(
        "geometry.blend_shape_vertex_indices.count={}",
        fingerprint.blend_shape_vertex_index_count
    );
    println!(
        "geometry.blend_shape_targets.fnv1a64=0x{:016x}",
        fingerprint.blend_shape_targets_fnv1a64
    );
    if per_mesh {
        for (index, mesh) in geometry.meshes.iter().enumerate() {
            println!(
                "mesh[{index}].counts positions={} texture_coordinates={} normals={} vertex_layouts={} faces={} face_indices={} skin_weights={} skin_weight_values={} blend_shape_targets={} blend_shape_deltas={} max_influence={}",
                mesh.vertex_position_count,
                mesh.vertex_texture_coordinate_count,
                mesh.vertex_normal_count,
                mesh.vertex_layout_count,
                mesh.face_count,
                mesh.faces
                    .iter()
                    .map(|face| face.layout_indices.len())
                    .sum::<usize>(),
                mesh.skin_weight_count,
                mesh.skin_weights
                    .iter()
                    .map(|set| set.weights.len())
                    .sum::<usize>(),
                mesh.blend_shape_target_count,
                mesh.blend_shape_targets
                    .iter()
                    .map(|target| target.deltas.len())
                    .sum::<usize>(),
                mesh.maximum_influence_per_vertex,
            );
        }
    }
    ExitCode::SUCCESS
}
