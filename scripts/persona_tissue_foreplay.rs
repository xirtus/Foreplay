// SPDX-License-Identifier: MPL-2.0
//! Capture the production Persona cage and collider against the matched tissue fixture.

#[path = "../crates/foreplay-persona/src/secondary_motion/contact.rs"]
mod contact;
#[allow(dead_code)]
#[path = "../crates/foreplay-persona/src/secondary_motion/tetrahedral.rs"]
mod tetrahedral;

use std::{env, fs, io::Write, time::Instant};

use bevy_math::{Quat, Vec3};
use contact::{SecondaryMotionCollider, project_secondary_motion_contact};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tetrahedral::{TetrahedralTissueConfig, TetrahedralTissueState, TetrahedralTissueStep};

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
    space: String,
    rest_points_m: Vec<[f32; 3]>,
    tetrahedra: Vec<[usize; 4]>,
    pinned_ids: Vec<usize>,
    driver: Vec<Driver>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args_os().collect();
    let [_, fixture, output, frame, preset] = args.as_slice() else {
        return Err(
            "usage: persona_tissue_foreplay FIXTURE OUTPUT identity|reframed|oblique|counter-oblique PRESET_OR_CONFIG_JSON"
                .into(),
        );
    };
    let fixture = fs::read(fixture)?;
    let digest = format!("{:x}", Sha256::digest(&fixture));
    let fixture: Fixture = serde_json::from_slice(&fixture)?;
    if fixture.schema != "foreplay.persona.tissue-fixture/1"
        || fixture.space != "anchor-local XYZ metres"
        || fixture.sample_hz != 120
        || fixture.driver.len() != 481
        || fixture.driver.iter().enumerate().any(|(tick, sample)| {
            sample.tick as usize != tick
                || !sample.anchor_y_m.is_finite()
                || !sample.indenter_x_m.is_finite()
        })
    {
        return Err("expected an ordered 120 Hz, four-second, canonical tissue fixture".into());
    }
    let reframed = (
        Quat::from_rotation_y(0.52) * Quat::from_rotation_z(-0.61),
        Vec3::new(0.38, -0.27, 0.46),
    );
    let (rotation, origin, outward) = match frame.to_str() {
        Some("identity") => (Quat::IDENTITY, Vec3::ZERO, Vec3::X),
        Some("reframed") => (reframed.0, reframed.1, Vec3::X),
        Some("oblique") => (
            reframed.0,
            reframed.1,
            Vec3::new(1.0, 0.12, -0.08).normalize(),
        ),
        Some("counter-oblique") => (
            reframed.0,
            reframed.1,
            Vec3::new(1.0, -0.08, 0.15).normalize(),
        ),
        _ => return Err("frame must be identity, reframed, oblique, or counter-oblique".into()),
    };
    let config = match preset.to_str() {
        Some("stock") => TetrahedralTissueConfig::default(),
        Some("extended") => TetrahedralTissueConfig {
            max_displacement_m: 0.080,
            ..TetrahedralTissueConfig::default()
        },
        Some("stiff") => TetrahedralTissueConfig {
            edge_compliance: 2e-4,
            iterations: 10,
            ..TetrahedralTissueConfig::default()
        },
        Some("iterated") => TetrahedralTissueConfig {
            edge_compliance: 2e-4,
            volume_compliance: 0.0,
            iterations: 24,
            substeps: 4,
            max_displacement_m: 0.10,
            ..TetrahedralTissueConfig::default()
        },
        _ => serde_json::from_slice(&fs::read(preset)?)?,
    };
    let capture = capture(&fixture, digest, rotation, origin, outward, config)?;
    let mut target = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)?;
    serde_json::to_writer(&mut target, &capture)?;
    target.write_all(b"\n")?;
    Ok(())
}

fn capture(
    fixture: &Fixture,
    digest: String,
    rotation: Quat,
    origin: Vec3,
    outward: Vec3,
    config: TetrahedralTissueConfig,
) -> Result<Value, String> {
    let rest: Vec<_> = fixture
        .rest_points_m
        .iter()
        .copied()
        .map(Vec3::from_array)
        .collect();
    let mut solver =
        TetrahedralTissueState::new(&rest, &fixture.tetrahedra, &fixture.pinned_ids, config)?;
    let collider = SecondaryMotionCollider::GarmentPlane {
        point_m: [0.0; 3],
        outward: outward.to_array(),
        clearance_m: 0.0,
    };
    collider.validate()?;
    let inverse = rotation.inverse();
    let dt = 1.0 / fixture.sample_hz as f32;
    let mut samples = Vec::with_capacity(fixture.driver.len());
    let mut targets = rest.clone();
    let mut solve_us = Vec::with_capacity(fixture.driver.len() - 1);
    let mut contacts = 0u64;
    let mut rollback_ticks = Vec::new();
    let mut peak_pin_error = 0.0_f32;
    for (index, driver) in fixture.driver.iter().enumerate() {
        let anchor = origin + rotation * (Vec3::Y * driver.anchor_y_m);
        for (target, &rest) in targets.iter_mut().zip(&rest) {
            *target = anchor + rotation * rest;
        }
        if index == 0 {
            solver.reset(&targets)?;
        } else {
            let old = &fixture.driver[index - 1];
            let to_world = |y, x| origin + rotation * Vec3::new(x, y, 0.0);
            let old_plane = to_world(old.anchor_y_m, old.indenter_x_m);
            let new_plane = to_world(driver.anchor_y_m, driver.indenter_x_m);
            let substep_fraction = 1.0 / f32::from(config.substeps);
            let started = Instant::now();
            let step =
                solver.step_with_contact(&targets, dt, |_, previous, proposed, fraction| {
                    let previous_frame = old_plane.lerp(new_plane, fraction - substep_fraction);
                    let next_frame = old_plane.lerp(new_plane, fraction);
                    let result = project_secondary_motion_contact(
                        inverse * (previous - previous_frame),
                        inverse * (proposed - next_frame),
                        &collider,
                    );
                    if result.safe_normal.is_some() {
                        contacts += 1;
                        next_frame + rotation * result.position_m
                    } else {
                        proposed
                    }
                })?;
            solve_us.push(started.elapsed().as_secs_f64() * 1e6);
            if step != TetrahedralTissueStep::Advanced {
                rollback_ticks.push(driver.tick);
            }
        }
        for &pin in &fixture.pinned_ids {
            peak_pin_error = peak_pin_error.max(solver.positions()[pin].distance(targets[pin]));
        }
        let points: Vec<_> = solver
            .positions()
            .iter()
            .map(|&position| (inverse * (position - anchor)).to_array())
            .collect();
        samples.push(json!({"tick": driver.tick, "points_m": points}));
    }
    solve_us.sort_by(f64::total_cmp);
    let percentile = |p: f64| solve_us[(p * solve_us.len() as f64).ceil() as usize - 1];
    Ok(json!({
        "schema": "foreplay.persona.tissue-capture/1",
        "fixture_sha256": digest,
        "method": "foreplay",
        "sample_hz": fixture.sample_hz,
        "space": fixture.space,
        "provenance": {
            "software": "Foreplay Persona production tetrahedral XPBD and shared kinematic plane projector",
            "tetrahedral_source_sha256": format!("{:x}", Sha256::digest(include_bytes!(
                "../crates/foreplay-persona/src/secondary_motion/tetrahedral.rs"
            ))),
            "contact_source_sha256": format!("{:x}", Sha256::digest(include_bytes!(
                "../crates/foreplay-persona/src/secondary_motion/contact.rs"
            ))),
            "solver_config": config,
            "frame_translation_m": origin.to_array(),
            "frame_rotation_xyzw": rotation.to_array(),
            "indenter_outward_anchor_space": outward.to_array(),
            "contact_projections": contacts,
            "rollback_ticks": rollback_ticks,
            "world_pin_error_max_mm": peak_pin_error * 1000.0,
            "inversion_rollbacks": solver.metrics().inversion_rollbacks,
            "displacement_rollbacks": solver.metrics().displacement_rollbacks,
            "solve_tick_p50_us": percentile(0.5),
            "solve_tick_p95_us": percentile(0.95),
        },
        "samples": samples,
    }))
}
