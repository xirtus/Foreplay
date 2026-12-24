// SPDX-License-Identifier: MPL-2.0
//! Reproduce the Project Review captures from a saved authored scene.

use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;

use bevy_math::Vec2;
use foreplay_ir::road::{ROAD_TERRAIN_PROPERTY, RoadSpec, RoadTerrain};
use foreplay_ir::{IrScene, IrValue, NodeId};
use foreplay_player::PlayerRuntime;
use foreplay_player::runtime::create_ir_node;
use foreplay_terrain::roads::authored::cook_bound_road;
use image::RgbaImage;

const FRAME_SAMPLES: u16 = 8;

fn main() -> Result<(), Box<dyn Error>> {
    let output = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| "docs/design/foreplay-road-tool-evidence".into());
    fs::create_dir_all(&output)?;
    let mut scene = IrScene::new("Wooded gravel bend");
    let id = NodeId::new(1, 1).ok_or("invalid road fixture ID")?;
    let terrain = terrain_fixture();
    let spec = RoadSpec {
        points_m: vec![
            [-4.0, 0.0, 3.0],
            [-3.2, 0.0, 13.0],
            [0.0, 0.0, 23.0],
            [3.5, 0.0, 33.0],
            [2.0, 0.0, 47.0],
        ],
        half_width_m: 2.05,
        shoulder_m: 0.9,
        apron_m: 4.0,
        seed: 72,
        ..RoadSpec::default()
    };
    spec.insert_command(id, "Curved gravel approach".into(), None)?
        .apply(&mut scene)?;
    scene
        .nodes
        .get_mut(&id)
        .ok_or("road fixture was not inserted")?
        .properties
        .insert(ROAD_TERRAIN_PROPERTY.into(), terrain.to_value()?);

    let sun_id = NodeId::new(2, 1).ok_or("invalid sun fixture ID")?;
    let mut sun = create_ir_node(sun_id, "Low afternoon sun", "DirectionalLight3D");
    sun.properties
        .insert("direction".into(), IrValue::Vec3([0.90, -0.54, -0.16]));
    sun.properties
        .insert("light_energy".into(), IrValue::F64(2.0));
    sun.properties
        .insert("light_color".into(), IrValue::Vec3([1.0, 0.94, 0.82]));
    scene.nodes.insert(sun_id, sun);

    let mut receipt = String::from(
        "command=cargo run --offline --locked -p foreplay-player --example authored_road_capture -- docs/design/foreplay-road-tool-evidence\n",
    );
    let camera_id = NodeId::new(3, 1).ok_or("invalid camera fixture ID")?;
    let mut camera = create_ir_node(camera_id, "Road review camera", "Camera3D");
    for (name, eye, target, fov) in [
        ("driver", [-3.25, 1.66, 7.7], [-1.4, 0.15, 15.4], 48.0),
        ("overview", [-9.8, 7.8, 9.0], [0.1, 0.3, 22.1], 54.0),
    ] {
        camera
            .properties
            .insert("position".into(), IrValue::Vec3(eye));
        camera
            .properties
            .insert("target".into(), IrValue::Vec3(target));
        camera.properties.insert("fov".into(), IrValue::F64(fov));
        scene.nodes.insert(camera_id, camera.clone());
        let saved = scene.to_fscn_string();
        if name == "driver" {
            fs::write(output.join("gravel-bend.fscn"), &saved)?;
        }
        let reopened = IrScene::from_fscn_str(&saved)?;
        let mut player = PlayerRuntime::new(reopened);
        let mut frame = player.render_offscreen_unified_hdr(1280, 720)?;
        let mut accumulated: Vec<u16> = frame.rgba8.iter().copied().map(u16::from).collect();
        // Average the renderer's stochastic screen-space samples with a fixed camera.
        for _ in 1..FRAME_SAMPLES {
            player.step_frame(1.0 / 60.0);
            frame = player.render_offscreen_unified_hdr(1280, 720)?;
            for (sum, value) in accumulated.iter_mut().zip(&frame.rgba8) {
                *sum += u16::from(*value);
            }
        }
        let hit_pixels = frame
            .depth_ndc
            .iter()
            .filter(|depth| depth.is_finite() && **depth < 0.99999)
            .count();
        if !frame.used_hardware_gpu || frame.telemetry.draw_calls < 2 || hit_pixels < 100_000 {
            return Err(format!("expected visible road and roadside geometry through the GPU, got {name}: {:?}, {hit_pixels} covered pixels", frame.telemetry).into());
        }
        let pixels = accumulated
            .into_iter()
            .map(|sum| ((sum + FRAME_SAMPLES / 2) / FRAME_SAMPLES) as u8)
            .collect();
        let image = RgbaImage::from_raw(frame.width, frame.height, pixels)
            .ok_or("unexpected offscreen pixel layout")?;
        image.save(output.join(format!("gravel-bend-{name}.png")))?;
        writeln!(
            receipt,
            "{name}: {}x{}, samples={FRAME_SAMPLES}, adapter={}, backend={}, hardware={}, draws={}, triangles={}, covered_depth_pixels={hit_pixels}",
            frame.width,
            frame.height,
            frame.telemetry.adapter_name,
            frame.telemetry.backend,
            frame.used_hardware_gpu,
            frame.telemetry.draw_calls,
            frame.telemetry.triangles
        )?;
    }

    let road = cook_bound_road(&terrain, &spec)?;
    let mut profiles = String::from("station_m,offset_m,world_x_m,world_z_m,support_height_m\n");
    for station_m in [5.0_f32, 10.0, 15.0, 20.0, 25.0] {
        let station = road
            .centerline
            .stations
            .iter()
            .min_by(|a, b| {
                (a.arc_length - station_m)
                    .abs()
                    .total_cmp(&(b.arc_length - station_m).abs())
            })
            .ok_or("no fitted road stations")?;
        let lateral = Vec2::new(-station.tangent.y, station.tangent.x);
        for tick in -60..=60 {
            let offset = tick as f32 * 0.05;
            let xz = station.position + lateral * offset;
            let support = road.sample_height(xz).ok_or("profile outside the tile")?;
            writeln!(
                profiles,
                "{:.4},{offset:.3},{:.4},{:.4},{support:.6}",
                station.arc_length, xz.x, xz.y
            )?;
        }
    }
    fs::write(output.join("gravel-bend-profiles.csv"), profiles)?;
    fs::write(output.join("capture-verification.txt"), &receipt)?;
    print!("{receipt}");
    Ok(())
}

fn terrain_fixture() -> RoadTerrain {
    let (width, height) = (48, 66);
    let origin_xz_m = [-24.0, -8.0];
    let heights_m = (0..height)
        .flat_map(|z| {
            (0..width).map(move |x| {
                let x = origin_xz_m[0] + x as f32;
                let z = origin_xz_m[1] + z as f32;
                let hillside = (x.abs() / 20.0).powi(3) * (0.57 + 0.32 * (z * 0.18).cos());
                0.014 * z + 0.11 * (x * 0.36 + z * 0.12).sin() + hillside
            })
        })
        .collect();
    RoadTerrain {
        width,
        height,
        origin_xz_m,
        cell_size_m: 1.0,
        heights_m,
    }
}
