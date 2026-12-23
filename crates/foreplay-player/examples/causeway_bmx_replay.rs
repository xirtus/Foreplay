// SPDX-License-Identifier: MPL-2.0
//! Replays the Threadline bicycle over an authored Causeway terrain binding.

use std::{error::Error, fmt::Write as _, fs, path::PathBuf};

use bevy_math::{Vec2, Vec3};
use foreplay_ir::road::{
    BmxTrailProfile, ROAD_TERRAIN_PROPERTY, RoadEdgeStyle, RoadMaterial, RoadSpec, RoadTerrain,
};
use foreplay_ir::{IrScene, IrValue, NodeId};
use foreplay_physics::bmx::{BMX_DT, BmxInput, BmxRig, BmxSurface, BmxWorld};
use foreplay_player::{PlayerRuntime, runtime::create_ir_node};
use foreplay_terrain::roads::authored::{AuthoredRoad, cook_bound_road};

struct Trail<'a>(&'a AuthoredRoad);

impl BmxWorld for Trail<'_> {
    fn height(&self, x: f32, z: f32) -> f32 {
        self.0.sample_height(Vec2::new(x, z)).unwrap_or(-20.0)
    }

    fn surface(&self, x: f32, z: f32) -> BmxSurface {
        const STEP: f32 = 0.04;
        let dx = (self.height(x + STEP, z) - self.height(x - STEP, z)) / (2.0 * STEP);
        let dz = (self.height(x, z + STEP) - self.height(x, z - STEP)) / (2.0 * STEP);
        BmxSurface {
            height: self.height(x, z),
            normal: Vec3::new(-dx, 1.0, -dz).normalize(),
            friction: 0.86,
            material: 0,
        }
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let out = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .ok_or("supply an output directory")?;
    fs::create_dir_all(&out)?;
    let road_id = NodeId::new(1, 1).unwrap();
    let terrain = fixture_terrain();
    let spec = RoadSpec {
        points_m: vec![
            [0.0, 0.0, 0.0],
            [0.4, 0.0, 12.0],
            [0.6, 0.0, 22.0],
            [2.5, 0.0, 30.0],
            [9.0, 0.0, 36.0],
            [17.0, 0.0, 39.0],
            [28.0, 0.0, 39.5],
            [36.0, 0.0, 38.0],
        ],
        material: RoadMaterial::Dirt,
        edges: [RoadEdgeStyle::SoftVerge, RoadEdgeStyle::AngledDitch],
        half_width_m: 1.25,
        shoulder_m: 0.4,
        apron_m: 2.0,
        seed: 29,
        bmx: Some(BmxTrailProfile::default()),
    };
    let mut scene = IrScene::new("Causeway BMX hillside singletrack");
    spec.insert_command(road_id, "Hillside singletrack".into(), None)?
        .apply(&mut scene)?;
    scene
        .nodes
        .get_mut(&road_id)
        .unwrap()
        .properties
        .insert(ROAD_TERRAIN_PROPERTY.into(), terrain.to_value()?);
    let sun_id = NodeId::new(2, 1).unwrap();
    let mut sun = create_ir_node(sun_id, "Low sun", "DirectionalLight3D");
    sun.properties
        .insert("direction".into(), IrValue::Vec3([0.90, -0.54, -0.16]));
    sun.properties
        .insert("light_energy".into(), IrValue::F64(2.0));
    scene.nodes.insert(sun_id, sun);
    let camera_id = NodeId::new(3, 1).unwrap();
    let mut camera = create_ir_node(camera_id, "Singletrack overview", "Camera3D");
    camera
        .properties
        .insert("position".into(), IrValue::Vec3([-7.0, 9.3, 12.5]));
    camera
        .properties
        .insert("target".into(), IrValue::Vec3([4.0, 0.6, 27.5]));
    camera.properties.insert("fov".into(), IrValue::F64(64.0));
    scene.nodes.insert(camera_id, camera);

    let saved = scene.to_fscn_string();
    let reopened = IrScene::from_fscn_str(&saved)?;
    let reopened_road = &reopened.nodes[&road_id];
    let saved_spec = RoadSpec::from_node(reopened_road)?;
    if saved_spec != spec {
        return Err("saved BMX profile did not round-trip".into());
    }
    let saved_terrain = RoadTerrain::from_node(reopened_road)?.ok_or("missing terrain binding")?;
    let road = cook_bound_road(&saved_terrain, &saved_spec)?;
    let world = Trail(&road);
    let mut player = PlayerRuntime::new(reopened);
    player.physics_space.step(BMX_DT);

    let line = &road.centerline;
    let origin = line.stations[2];
    let mut bike = BmxRig::new(
        Vec3::new(origin.position.x, origin.elevation, origin.position.y),
        Vec3::new(origin.tangent.x, 0.0, origin.tangent.y),
        3.8,
        &world,
    );
    let mut contacts = [0usize; 2];
    let mut max_error = 0.0_f32;
    let mut max_lateral = 0.0_f32;
    let mut station_m = 0.0_f32;
    let mut max_travel = 0.0_f32;
    let mut trace =
        String::from("tick,wheel,station_m,x_m,y_m,z_m,collider_y_m,load_n,compression_m\n");
    for tick in 0..3600 {
        let p = Vec2::new(bike.position.x, bike.position.z);
        let near = line.closest_sample(p).ok_or("no nearby trail station")?;
        station_m = near.arc_length;
        max_lateral = max_lateral.max(near.signed_dist.abs());
        if station_m > line.total_length - 1.7 {
            break;
        }
        let lookahead = (1.2 + bike.speed() * 0.32).clamp(1.2, 3.8);
        let next = line
            .stations
            .partition_point(|s| s.arc_length < station_m + lookahead);
        let target = line.stations[next.min(line.stations.len() - 1)].position;
        let heading = (target - p).normalize_or(near.tangent);
        let b = bike.forward();
        let desired = Vec3::new(heading.x, 0.0, heading.y);
        let steer = (-b.cross(desired).y * 4.4).clamp(-0.8, 0.8);
        bike.step(
            BmxInput {
                steer,
                pedal: ((5.25 - bike.speed()) * 0.46 + 0.18).clamp(0.0, 0.80),
                rear_brake: ((bike.speed() - 5.5) * 0.18).clamp(0.0, 0.38),
                ..BmxInput::default()
            },
            &world,
        );
        for (index, wheel) in bike.wheels.iter().enumerate() {
            if !wheel.contact {
                continue;
            }
            let p = wheel.point;
            let hit = player
                .physics_space
                .direct_state()
                .intersect_ray(p + Vec3::Y * 4.0, p - Vec3::Y * 4.0, 1, &[])
                .ok_or("no collider beneath a loaded bicycle wheel")?;
            let error = (p.y - hit.point.y).abs();
            if hit.body_id != Some(road_id) || !error.is_finite() || error > 0.001 {
                return Err(format!(
                    "wheel {index} tick {tick} disagrees with saved support: {error} m at {p:?}"
                )
                .into());
            }
            max_error = max_error.max(error);
            max_travel = max_travel.max(wheel.travel);
            contacts[index] += 1;
            writeln!(
                trace,
                "{tick},{index},{station_m:.5},{:.6},{:.6},{:.6},{:.6},{:.3},{:.6}",
                p.x, p.y, p.z, hit.point.y, wheel.load, wheel.travel,
            )?;
        }
    }
    if station_m < line.total_length - 1.8
        || contacts.iter().any(|&n| n < 800)
        || max_lateral > spec.half_width_m
    {
        return Err(format!(
            "ride failed: traveled {station_m:.2}/{:.2} m, contacts {contacts:?}, lateral {max_lateral:.3} m",
            line.total_length,
        ).into());
    }
    fs::write(out.join("singletrack.fscn"), saved)?;
    fs::write(out.join("wheel-trace.csv"), trace)?;
    const CAPTURE_SAMPLES: u16 = 8;
    let mut frame = player.render_offscreen_unified_hdr(1280, 720)?;
    let mut accumulation: Vec<_> = frame.rgba8.iter().copied().map(u16::from).collect();
    for _ in 1..CAPTURE_SAMPLES {
        player.step_frame(1.0 / 60.0);
        frame = player.render_offscreen_unified_hdr(1280, 720)?;
        for (sum, &sample) in accumulation.iter_mut().zip(&frame.rgba8) {
            *sum += u16::from(sample);
        }
    }
    if !frame.used_hardware_gpu || frame.telemetry.draw_calls < 2 {
        return Err(format!(
            "expected the authored road and verge in the native renderer: {:?}",
            frame.telemetry
        )
        .into());
    }
    let rgba8 = accumulation
        .into_iter()
        .map(|sum| ((sum + CAPTURE_SAMPLES / 2) / CAPTURE_SAMPLES) as u8)
        .collect();
    let frame_png = image::RgbaImage::from_raw(frame.width, frame.height, rgba8)
        .ok_or("unexpected framebuffer size")?;
    frame_png.save(out.join("singletrack.png"))?;
    let receipt = format!(
        "{station_m:.2}/{:.2} m completed; contacts {contacts:?}; max lateral {max_lateral:.3} m; max wheel–collider delta {max_error:.7} m; peak travel {max_travel:.3} m; {} / {}, {} draws, {} triangles",
        line.total_length,
        frame.telemetry.adapter_name,
        frame.telemetry.backend,
        frame.telemetry.draw_calls,
        frame.telemetry.triangles,
    );
    fs::write(out.join("verification.txt"), &receipt)?;
    println!("{receipt}");
    Ok(())
}

fn fixture_terrain() -> RoadTerrain {
    let (width, height) = (64, 64);
    let origin = [-12.0, -8.0];
    let mut heights_m = Vec::with_capacity((width * height) as usize);
    for z in 0..height {
        for x in 0..width {
            let x = origin[0] + x as f32;
            let z = origin[1] + z as f32;
            let hillside = 0.024 * z + 0.027 * x;
            let shoulder = 1.6 * (-((x - 16.0).powi(2) / 84.0 + (z - 19.0).powi(2) / 230.0)).exp();
            let erosion = -0.34 * (-((x - 5.0 - z * 0.43) / 3.6).powi(2)).exp();
            heights_m.push(hillside + shoulder + erosion + 0.08 * (0.36 * x + 0.16 * z).sin());
        }
    }
    RoadTerrain {
        width,
        height,
        origin_xz_m: origin,
        cell_size_m: 1.0,
        heights_m,
    }
}
