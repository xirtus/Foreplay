// SPDX-License-Identifier: MPL-2.0

//! Round 41 G5-3 helper: apply a BodyControlState to the actual Tina body
//! and the accepted G1 top attachment through the public evaluator.
//!
//! Player's built-in body_controls branch requires the canonical MHR Full
//! Body Starter POSITION digest; Tina's 32,334-vertex body is not that mesh.
//! This helper calls the same public attachment-capable evaluator directly so
//! the resulting rest vertices can be baked into a shape-2 GLB for capture.

use foreplay_persona::body_controls::{
    BodyControlBase, BodyControlState, evaluate_body_controls_with_attachment,
};
use foreplay_persona::body_mhr::BodyMeasurements;

const ROOT: &str = "/Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/port_mounts/persona-tina-g5-3-second-shape";

fn read_positions(path: &str, mesh_index: usize) -> Vec<[f32; 3]> {
    let (doc, buffers, _images) = gltf::import(path).unwrap();
    let mesh = doc.meshes().nth(mesh_index).unwrap();
    let primitive = mesh.primitives().next().unwrap();
    primitive
        .reader(|buffer| Some(&buffers[buffer.index()].0))
        .read_positions()
        .unwrap()
        .collect()
}

fn write_f32(path: &str, values: &[[f32; 3]]) {
    let mut bytes = Vec::with_capacity(values.len() * 12);
    for v in values {
        for c in v {
            bytes.extend_from_slice(&c.to_le_bytes());
        }
    }
    std::fs::write(path, bytes).unwrap();
}

#[test]
fn g5_3_evaluate_muscle_shape_on_tina() {
    let base_path = format!("{ROOT}/Character-baseline.glb");
    let g1_path = format!("{ROOT}/Character-g1.glb");
    let baseline_body = read_positions(&base_path, 1);
    let g1_body = read_positions(&g1_path, 1);
    assert_eq!(baseline_body.len(), 32334);
    assert_eq!(
        baseline_body, g1_body,
        "body rest differs between baseline and G1 GLBs"
    );
    let baseline_top = read_positions(&base_path, 2);
    let g1_top = read_positions(&g1_path, 2);
    assert_eq!(baseline_top.len(), 5184);
    assert_eq!(g1_top.len(), 5184);

    let state: BodyControlState = serde_json::from_str(
        r#"{"schema":"foreplay.persona.body-controls/1","symmetry":"linked","values":{"build.muscle_mass":1.0}}"#,
    )
    .unwrap();
    state.validate().unwrap();

    let base = BodyControlBase::new(baseline_body.clone(), BodyMeasurements::default());
    let (body_eval, baseline_top_after) =
        evaluate_body_controls_with_attachment(&base, &state, &baseline_top).unwrap();
    let (_, g1_top_after) = evaluate_body_controls_with_attachment(&base, &state, &g1_top).unwrap();
    assert_eq!(body_eval.vertices.len(), 32334);

    let max_shift = |a: &[[f32; 3]], b: &[[f32; 3]]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| {
                ((x[0] - y[0]).powi(2) + (x[1] - y[1]).powi(2) + (x[2] - y[2]).powi(2)).sqrt()
            })
            .fold(0.0_f32, f32::max)
    };
    let body_shift = max_shift(&baseline_body, &body_eval.vertices);
    let top_shift = max_shift(&baseline_top, &baseline_top_after);
    let g1_shift = max_shift(&g1_top, &g1_top_after);
    eprintln!(
        "G5-3 body control: moved_vertices {} max_displacement_m {} body_shift {body_shift} baseline_top_shift {top_shift} g1_top_shift {g1_shift}",
        body_eval.moved_vertices, body_eval.max_displacement_m
    );
    assert!(body_shift > 0.001);
    assert!(top_shift > 0.001);
    assert!(g1_shift > 0.001);

    write_f32(&format!("{ROOT}/shape2_body_f32.bin"), &body_eval.vertices);
    write_f32(
        &format!("{ROOT}/shape2_baseline_top_f32.bin"),
        &baseline_top_after,
    );
    write_f32(&format!("{ROOT}/shape2_g1_top_f32.bin"), &g1_top_after);
    let metrics = serde_json::json!({
        "schema": "foreplay.persona.g5-3-shape2-evaluation/1",
        "state": {"schema":"foreplay.persona.body-controls/1","symmetry":"linked","values":{"build.muscle_mass":1.0}},
        "reference_measurements": "BodyMeasurements::default()",
        "base_vertices": baseline_body.len(),
        "moved_vertices": body_eval.moved_vertices,
        "max_displacement_m": body_eval.max_displacement_m,
        "body_max_shift_m": body_shift,
        "baseline_top_max_shift_m": top_shift,
        "g1_top_max_shift_m": g1_shift,
        "warning": "direct public evaluator on Tina mesh; Player body_controls branch rejects this GLB because its body is not the canonical MHR starter digest"
    });
    std::fs::write(
        format!("{ROOT}/shape2_evaluation.json"),
        serde_json::to_vec_pretty(&metrics).unwrap(),
    )
    .unwrap();
}
