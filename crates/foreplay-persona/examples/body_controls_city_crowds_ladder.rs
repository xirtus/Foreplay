// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Reproduce the local City Sample Crowds shape ladder with body-control
//! presets and write a measurement comparison report.
//!
//! Usage:
//! `cargo run -p foreplay-persona --example body_controls_city_crowds_ladder -- [out.json]`
//!
//! The reference numbers in `CITY_CROWDS_SHAPE_PRESETS` come from
//! `docs/persona/city-crowd-body-shape-ladder.json` (local, reference-only
//! evidence; no reference mesh or texture is included or read here). The
//! evaluator only needs the measurements, so an empty base with the canonical
//! `BodyMeasurements::default()` avoids needing the external MHR starter GLB.

use std::env;
use std::fs;

use foreplay_persona::body_controls::{
    BodyControlBase, CITY_CROWDS_SHAPE_PRESETS, evaluate_body_controls,
};
use foreplay_persona::body_mhr::BodyMeasurements;

fn main() -> Result<(), String> {
    let base = BodyControlBase::new(Vec::new(), BodyMeasurements::default());
    let mut rows = Vec::new();
    let mut worst_abs_cm = 0.0f32;
    let mut worst_ratio = 0.0f32;

    for preset in &CITY_CROWDS_SHAPE_PRESETS {
        let state = preset
            .control_state(&base)
            .map_err(|e| format!("{} preset: {e}", preset.key))?;
        state
            .validate()
            .map_err(|e| format!("{} invalid state: {e}", preset.key))?;
        let evaluation = evaluate_body_controls(&base, &state)
            .map_err(|e| format!("{} evaluation: {e}", preset.key))?;
        let m = evaluation.measurements;

        let abs_error = |got: f32, want: f32| (got - want).abs();
        let errors = [
            abs_error(m.height_cm, preset.height_cm),
            abs_error(m.chest_cm, preset.chest_perimeter_cm),
            abs_error(m.waist_cm, preset.waist_perimeter_cm),
            abs_error(m.hips_cm, preset.hip_perimeter_cm),
            abs_error(m.shoulder_width_cm, preset.shoulder_joint_span_cm),
        ];
        let max_error = errors.into_iter().fold(0.0f32, f32::max);
        worst_abs_cm = worst_abs_cm.max(max_error);

        let reference_w_h = preset.waist_perimeter_cm / preset.hip_perimeter_cm;
        let measured_w_h = m.waist_cm / m.hips_cm;
        let reference_c_h = preset.chest_perimeter_cm / preset.hip_perimeter_cm;
        let measured_c_h = m.chest_cm / m.hips_cm;
        worst_ratio = worst_ratio
            .max((reference_w_h - measured_w_h).abs())
            .max((reference_c_h - measured_c_h).abs());

        let overrides = state
            .overrides()
            .map(|(id, value)| (id.name().to_owned(), serde_json::json!(value)))
            .collect::<serde_json::Map<_, _>>();

        println!(
            "{:<14} chest {:6.2}/{:<6.2} waist {:6.2}/{:<6.2} hip {:6.2}/{:<6.2} height {:6.2} max_err {:.4} cm",
            preset.key,
            m.chest_cm,
            preset.chest_perimeter_cm,
            m.waist_cm,
            preset.waist_perimeter_cm,
            m.hips_cm,
            preset.hip_perimeter_cm,
            m.height_cm,
            max_error
        );
        rows.push(serde_json::json!({
            "key": preset.key,
            "target": {
                "height_cm": preset.height_cm,
                "chest_perimeter_cm": preset.chest_perimeter_cm,
                "waist_perimeter_cm": preset.waist_perimeter_cm,
                "hip_perimeter_cm": preset.hip_perimeter_cm,
                "shoulder_joint_span_cm": preset.shoulder_joint_span_cm,
                "upper_arm_length_cm": preset.upper_arm_length_cm,
                "lower_arm_length_cm": preset.lower_arm_length_cm,
            },
            "measured": {
                "height_cm": m.height_cm,
                "chest_cm": m.chest_cm,
                "waist_cm": m.waist_cm,
                "hips_cm": m.hips_cm,
                "shoulder_width_cm": m.shoulder_width_cm,
                "inseam_cm": m.inseam_cm,
                "arm_length_cm": m.arm_length_cm,
            },
            "max_abs_error_cm": max_error,
            "ratios": {
                "reference_waist_to_hip": reference_w_h,
                "measured_waist_to_hip": measured_w_h,
                "reference_chest_to_hip": reference_c_h,
                "measured_chest_to_hip": measured_c_h,
            },
            "overrides": overrides,
            "override_count": state.override_count(),
        }));
    }

    let report = serde_json::json!({
        "schema": "city-crowd-body-shape-ladder-comparison/1",
        "reference": "docs/persona/city-crowd-body-shape-ladder.json",
        "reference_note": "Local City Sample Crowds-derived silhouette proxies, reference-only; no mesh or texture is included.",
        "measurement_basis": "BodyControlBase::new(Vec::new(), BodyMeasurements::default())",
        "scope": "Measurement / circumference-proportion reproduction on the canonical base. This is not an independent mesh silhouette validation against a posed reference character. The base is empty here, so no vertex delta is measured; the unit test runs the same presets on the synthetic probe and asserts moved_vertices > 0.",
        "presets": rows,
        "max_abs_error_cm": worst_abs_cm,
        "max_ratio_error": worst_ratio,
    });
    let text = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
    if let Some(path) = env::args().nth(1) {
        fs::write(&path, &text).map_err(|e| format!("write {path}: {e}"))?;
        println!("comparison report written to {path}");
    } else {
        println!("{text}");
    }
    Ok(())
}
