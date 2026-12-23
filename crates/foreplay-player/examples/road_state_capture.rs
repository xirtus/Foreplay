// SPDX-License-Identifier: MPL-2.0
//! Produce paired native captures and independent physics measurements after FSCN reload.

use std::{error::Error, fmt::Write as _, fs, path::PathBuf};

use bevy_math::{Vec2, Vec3};
use foreplay_ir::road::{
    ROAD_CLASS, ROAD_NEPTUNE_STATE_PROPERTY, ROAD_SURFACE_STATE_PROPERTY, RoadSpec, RoadTerrain,
};
use foreplay_ir::{EditorCommand, IrScene, IrValue};
use foreplay_player::{
    PlayerRuntime,
    road_neptune::{RoadNeptuneGridSpec, RoadNeptuneReceiver},
};
use foreplay_terrain::roads::{
    authored::cook_bound_network,
    surface_state::{RoadDrainOutlet, RoadRainStep, RoadSurfaceState, RoadWearEvent},
};
use image::RgbaImage;

const SAMPLES: u16 = 4;
const IMAGE_SIZE: [u32; 2] = [1280, 720];

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1);
    let output = args
        .next()
        .map(PathBuf::from)
        .unwrap_or_else(|| "docs/design/foreplay-road-tool-evidence/road-state".into());
    let baseline = args
        .next()
        .map(PathBuf::from)
        .unwrap_or_else(|| "docs/design/foreplay-road-tool-evidence/gravel-bend.fscn".into());
    fs::create_dir_all(&output)?;
    let mut scene = IrScene::from_fscn_str(&fs::read_to_string(&baseline)?)?;
    let (id, node) = scene
        .nodes
        .iter()
        .find(|(_, node)| node.class_name == ROAD_CLASS)
        .ok_or("baseline has no road")?;
    let id = *id;
    let spec = RoadSpec::from_node(node)?;
    let terrain = RoadTerrain::from_node(node)?.ok_or("road has no bound terrain")?;
    let base = cook_bound_network(&terrain, &[spec])?;
    let empty = RoadSurfaceState::from_network(&base, &[])?;
    let lowest = empty
        .samples()
        .iter()
        .min_by(|a, b| a.support_y_m.total_cmp(&b.support_y_m))
        .ok_or("no road grades")?;
    let [outlet_x, outlet_z] = lowest.position_xz_m;
    let receiver_xyz_m = [outlet_x + 3.0, lowest.support_y_m - 1.0, outlet_z];
    let outlet = RoadDrainOutlet {
        inlet_xz_m: lowest.position_xz_m,
        receiver_xyz_m,
    };
    let mut state = RoadSurfaceState::from_network(&base, &[outlet])?;
    let mut rainfall = 0.0;
    let mut loss = 0.0;
    for _ in 0..40 {
        let tick = state.step_water(RoadRainStep {
            dt_s: 0.25,
            rain_m_per_s: 0.003,
            infiltration_m_per_s: 0.00012,
            evaporation_m_per_s: 0.00002,
        })?;
        rainfall += tick.rainfall_m3;
        loss += tick.infiltrated_m3 + tick.evaporated_m3;
    }
    let wheel = (base.centerlines[0].profile.roadway_half_width * 0.45).min(0.85);
    let centerline = &base.centerlines[0];
    let centers: Vec<_> = centerline
        .stations
        .iter()
        .filter(|station| (6.0..=16.0).contains(&station.arc_length))
        .map(|station| station.position + Vec2::new(-station.tangent.y, station.tangent.x) * wheel)
        .collect();
    let wear_points: Vec<_> = state
        .samples()
        .iter()
        .filter_map(|sample| {
            let p = Vec2::from_array(sample.position_xz_m);
            centers
                .iter()
                .any(|center| center.distance_squared(p) <= 0.28_f32.powi(2))
                .then_some(sample.position_xz_m)
        })
        .collect();
    if wear_points.len() < 8 {
        return Err("capture route did not reach enough support cells".into());
    }
    for &position_xz_m in &wear_points {
        state.apply_wear(RoadWearEvent {
            position_xz_m,
            slip_work_j: 65_000.0,
        })?;
    }
    let probe = wear_points[wear_points.len() / 2];
    let mut receiver = RoadNeptuneReceiver::new(RoadNeptuneGridSpec {
        dimensions: [4, 4],
        origin_xz_m: [receiver_xyz_m[0] - 1.5, receiver_xyz_m[2] - 1.5],
        cell_size_m: 1.0,
        bed_y_m: receiver_xyz_m[1] - 0.3,
        initial_depth_m: 0.002,
        max_depth_m: 0.006,
    })?;
    let pending_before = state.queued_outflow_m3();
    let transfer = receiver.transfer_outlet(&mut state, 0, [1, 1])?;
    if transfer.accepted_m3 <= 0.0
        || (pending_before - transfer.accepted_m3 - transfer.remaining_m3).abs() > 1e-10
    {
        return Err("native capture did not prove a volume-conserving Neptune handoff".into());
    }
    let mut receipt = String::new();
    writeln!(
        receipt,
        "command=cargo run --offline --locked -p foreplay-player --example road_state_capture -- {} {}",
        output.display(),
        baseline.display()
    )?;
    writeln!(
        receipt,
        "checkpoint=synthetic bounded rain and 65000J slip work per visited cell; no claim of mapping the mounted Timber Camp 601 trace into this standalone fixture"
    )?;
    writeln!(
        receipt,
        "rainfall_m3={rainfall:.12}, infiltrated_and_evaporated_m3={loss:.12}, road_stored_m3={:.12}, queued_m3={:.12}, neptune_received_m3={:.12}",
        state.stored_water_m3(),
        state.queued_outflow_m3(),
        transfer.accepted_m3
    )?;
    let base_scene = scene.to_fscn_string();
    fs::write(output.join("before.fscn"), &base_scene)?;
    let mut before = PlayerRuntime::new(IrScene::from_fscn_str(&base_scene)?);
    before.step_frame(1.0 / 60.0);
    let before_y = support(&mut before, probe)?;
    let before_pixels = capture(&mut before, &output, "dry-before", &mut receipt)?;
    let checkpoint = state.deformed_network(&base)?;
    for (key, json) in [
        (ROAD_SURFACE_STATE_PROPERTY, serde_json::to_string(&state)?),
        (
            ROAD_NEPTUNE_STATE_PROPERTY,
            serde_json::to_string(&receiver.snapshot())?,
        ),
    ] {
        EditorCommand::SetProperty {
            node_id: id,
            key: key.into(),
            old_value: None,
            new_value: Some(IrValue::String(json)),
        }
        .apply(&mut scene)?;
    }
    let saved = scene.to_fscn_string();
    fs::write(output.join("after.fscn"), &saved)?;
    let mut after = PlayerRuntime::new(IrScene::from_fscn_str(&saved)?);
    after.step_frame(1.0 / 60.0);
    let after_y = support(&mut after, probe)?;
    let depth = after
        .road_receiver_depth_m(Vec2::new(receiver_xyz_m[0], receiver_xyz_m[2]))
        .ok_or("native scene did not restore the Neptune receiver")?;
    if (depth - transfer.depth_m).abs() > 1e-6 || after_y >= before_y - 0.02 {
        return Err(format!("native checkpoint support or receiver mismatch: road {before_y:.6}→{after_y:.6}, receiver={depth:.6}").into());
    }
    let after_pixels = capture(&mut after, &output, "wet-worn-after", &mut receipt)?;
    let changed = before_pixels
        .chunks_exact(4)
        .zip(after_pixels.chunks_exact(4))
        .filter(|(a, b)| (0..3).map(|i| a[i].abs_diff(b[i])).max().unwrap_or(0) >= 16)
        .count();
    if changed < 1000 {
        return Err(format!("wet and worn capture changed only {changed} pixels").into());
    }
    writeln!(
        receipt,
        "worn_cells={}, probe=({:.3}, {:.3}), native_support_before_m={before_y:.6}, native_support_after_m={after_y:.6}, restored_neptune_depth_m={depth:.9}, pixels_changed_by_16_or_more={changed}",
        wear_points.len(),
        probe[0],
        probe[1]
    )?;
    let accumulated =
        state.stored_water_m3() + state.queued_outflow_m3() + transfer.accepted_m3 + loss;
    if (rainfall - accumulated).abs() > 1e-8 {
        return Err("rain/outlet accounting did not close".into());
    }
    let mut csv = String::from(
        "x_m,z_m,cook_before_y_m,cook_after_y_m,rapier_before_y_m,rapier_after_y_m,wetness\n",
    );
    for i in -40..=40 {
        let p = [probe[0] + i as f32 * 0.025, probe[1]];
        let xz = Vec2::from_array(p);
        let a = base.sample_height(xz).ok_or("probe outside base")?;
        let b = checkpoint
            .sample_height(xz)
            .ok_or("probe outside deformed support")?;
        let c = support(&mut before, p)?;
        let d = support(&mut after, p)?;
        if (a - c).abs().max((b - d).abs()) > 0.002 {
            return Err(format!("native contact profile diverged at {p:?}").into());
        }
        writeln!(
            csv,
            "{:.3},{:.3},{a:.6},{b:.6},{c:.6},{d:.6},{:.6}",
            p[0],
            p[1],
            state.wetness_at(xz)
        )?;
    }
    fs::write(output.join("support-profiles.csv"), csv)?;
    fs::write(
        output.join("neptune-outlet.csv"),
        format!(
            "outlet,cell_x,cell_z,queued_before_m3,received_m3,queued_after_m3,depth_before_m,depth_after_m,native_reloaded_depth_m\n0,1,1,{pending_before:.12},{:.12},{:.12},{:.9},{:.9},{depth:.9}\n",
            transfer.accepted_m3,
            transfer.remaining_m3,
            transfer.previous_depth_m,
            transfer.depth_m
        ),
    )?;
    fs::write(output.join("capture-verification.txt"), &receipt)?;
    print!("{receipt}");
    Ok(())
}

fn support(player: &mut PlayerRuntime, [x, z]: [f32; 2]) -> Result<f32, Box<dyn Error>> {
    let hit = player
        .physics_space
        .direct_state()
        .intersect_ray(Vec3::new(x, 20.0, z), Vec3::new(x, -20.0, z), 1, &[])
        .ok_or("native collider ray missed the road")?;
    Ok(hit.point.y)
}

fn capture(
    player: &mut PlayerRuntime,
    output: &std::path::Path,
    label: &str,
    receipt: &mut String,
) -> Result<Vec<u8>, Box<dyn Error>> {
    let [width, height] = IMAGE_SIZE;
    let mut frame = player.render_offscreen_unified_hdr(width, height)?;
    let mut accumulated: Vec<u16> = frame.rgba8.iter().copied().map(u16::from).collect();
    for _ in 1..SAMPLES {
        player.step_frame(1.0 / 60.0);
        frame = player.render_offscreen_unified_hdr(width, height)?;
        for (sum, &p) in accumulated.iter_mut().zip(&frame.rgba8) {
            *sum += u16::from(p);
        }
    }
    let covered = frame
        .depth_ndc
        .iter()
        .filter(|d| d.is_finite() && **d < 0.99999)
        .count();
    if !frame.used_hardware_gpu || frame.telemetry.draw_calls < 2 || covered < 100_000 {
        return Err(format!("{label} did not render a native visible terrain surface").into());
    }
    let pixels: Vec<u8> = accumulated
        .into_iter()
        .map(|p| ((p + SAMPLES / 2) / SAMPLES) as u8)
        .collect();
    RgbaImage::from_raw(width, height, pixels.clone())
        .ok_or("unexpected image layout")?
        .save(output.join(format!("{label}.png")))?;
    writeln!(
        receipt,
        "{label}: {width}x{height}, samples={SAMPLES}, adapter={}, backend={}, hardware={}, draws={}, triangles={}, covered_depth_pixels={covered}",
        frame.telemetry.adapter_name,
        frame.telemetry.backend,
        frame.used_hardware_gpu,
        frame.telemetry.draw_calls,
        frame.telemetry.triangles
    )?;
    Ok(pixels)
}
