// SPDX-License-Identifier: MPL-2.0
//! Native same-camera voxel fracture proof through the normal Rainline 601.

use super::{
    CONTACT_TIME, ContactPlay, FPS, Film, Graphics, ProofResult, Route, SIZE, Season,
    TICKS_PER_FRAME, View, World, camera, check_road, draw_state, drive, driving_view,
    original_rake, road, road_probe, terrain_height,
};
use crate::rainline::{
    graphics::{FrameLayers, PlayerSave, extent},
    snow_ledge::{FractureMode, SnowLedge},
};
use bevy_math::{Vec2, Vec3, Vec3Swizzles};
use foreplay_gameplay::VehicleInput;
use serde_json::{Value, json};
use std::{fs, path::Path, time::Instant};

const END_STATION_M: f32 = 9.75;

pub(crate) fn capture_ledge_loads(output: &Path, motion: bool) -> ProofResult<()> {
    fs::create_dir_all(output)?;
    let mut world = World::build()?;
    let (mut play, _) = ContactPlay::prepare(&mut world, None, None, false)?;
    play.session.select_season(Season::Winter);
    // Seed the same terrain and tracks as the preceding 601 shot.
    original_rake(&mut play)?;
    let stations = road::route()?;
    let supports = road_probe(&play.session, &stations);
    let center = play.session.prepare_snow_ledge_route()?;
    let shot = fracture_view(&play, &Route::new()?, center);
    let intact = ledge(&play)?.checkpoint();
    let (origin, along) = ledge(&play)?.source_frame();
    let side = along.perp();
    let mut graphics = if motion {
        let mut graph = Graphics::offscreen(&world, SIZE[0], SIZE[1])?;
        play.project_season(&mut graph, center, 0.9);
        play.project(&mut graph, 0.0, true)?;
        Some(graph)
    } else {
        None
    };
    let mut cases = Vec::new();
    for (name, mode, offset, direction, force_n, slip_work_j) in [
        (
            "center",
            FractureMode::Compression,
            Vec2::ZERO,
            along,
            2300.0,
            0.05,
        ),
        (
            "rake",
            FractureMode::Rake,
            Vec2::ZERO,
            along * 0.58 + side * 0.81,
            950.0,
            9.0,
        ),
        (
            "edge",
            FractureMode::EdgePeel,
            Vec2::new(0.04, 0.252),
            side,
            1850.0,
            1.5,
        ),
    ] {
        let mut specimen = SnowLedge::restore(intact.clone())?;
        let point = origin.xz() + along * offset.x + side * offset.y;
        let hit = Vec3::new(
            point.x,
            specimen
                .height_at(point)
                .ok_or("ledge contact outside its crust")?
                - 0.018,
            point.y,
        );
        let frames = output.join(name);
        if motion {
            fs::create_dir_all(&frames)?;
        }
        let mut revision = u64::MAX;
        let mut peak = 0;
        for frame in 0..30 {
            for _ in 0..TICKS_PER_FRAME {
                if frame >= 5 {
                    specimen.contact(hit, direction, force_n, slip_work_j);
                }
                specimen.step(|p| terrain_height(&play.session, p));
            }
            if revision != specimen.revision() {
                revision = specimen.revision();
                let mesh = specimen.mesh();
                peak = peak.max(mesh.indices.len() / 3);
                if let Some(graph) = &mut graphics {
                    // Each take restarts the version counter for an intact ledge.
                    if frame == 0 {
                        graph.snow_ledge = None;
                    }
                    graph.set_snow_ledge(&mesh, specimen.topology_revision());
                }
            }
            if let Some(graph) = &mut graphics {
                graph
                    .capture(shot, CONTACT_TIME)?
                    .save(frames.join(format!("frame-{frame:04}.png")))?;
            }
        }
        for _ in 0..360 {
            specimen.step(|p| terrain_height(&play.session, p));
        }
        let result = specimen.receipt();
        let restored = SnowLedge::restore(serde_json::from_slice(&serde_json::to_vec(
            &specimen.checkpoint(),
        )?)?)?;
        let actual = specimen.mesh();
        let reopened = restored.mesh();
        if result.mode != Some(mode)
            || result.active != 0
            || result.detached_voxels == 0
            || result.residual_kg != 0.0
            || restored.checkpoint() != specimen.checkpoint()
            || actual.indices != reopened.indices
            || bytemuck::cast_slice::<_, u8>(&actual.vertices)
                != bytemuck::cast_slice::<_, u8>(&reopened.vertices)
        {
            return Err(format!("failed {name} load or cold mass gate: {result:?}").into());
        }
        check_road(&play.session, &stations, &supports, name)?;
        if let Some(graph) = &mut graphics {
            graph.set_snow_ledge(&reopened, restored.topology_revision());
            graph
                .capture(shot, CONTACT_TIME)?
                .save(output.join(format!("{name}-reopened.png")))?;
        }
        cases.push(json!({
            "case":name, "load_n":force_n, "slip_work_j_per_contact":slip_work_j,
            "offset_m":offset.to_array(), "peak_triangles":peak,"settled":result, "cold_state":"exact"
        }));
    }
    let receipt = json!({"camera":camera(shot), "resolution":SIZE, "fps":FPS, "frames_per_case": if motion {30} else {0},
        "road_stations":stations.len(), "road_support_delta_m":0.0, "cases":cases});
    fs::write(
        output.join("receipt.json"),
        serde_json::to_vec_pretty(&receipt)?,
    )?;
    println!("{receipt}");
    Ok(())
}

fn ledge(play: &ContactPlay) -> ProofResult<&SnowLedge> {
    play.session
        .snow_ledge()
        .ok_or_else(|| "the Rainline snow ledge is missing".into())
}

fn fracture_view(play: &ContactPlay, route: &Route, center: Vec2) -> View {
    let (at, _) = route.nearest(center);
    let along = (route.at(at + 0.8) - route.at(at - 0.8))
        .xz()
        .normalize_or(Vec2::Y);
    let eye = center - along * 2.05 + along.perp() * 2.25;
    let y = terrain_height(&play.session, center);
    View {
        eye: Vec3::new(
            eye.x,
            terrain_height(&play.session, eye).max(y) + 0.83,
            eye.y,
        ),
        target: Vec3::new(center.x, y + 0.16, center.y),
        fov: 53.0,
    }
}

fn timing(mut us: Vec<u64>) -> Value {
    if us.is_empty() {
        return Value::Null;
    }
    us.sort_unstable();
    json!({
        "samples": us.len(),
        "median_us": us[us.len()/2],
        "p95_us": us[(us.len()*95).div_ceil(100)-1],
        "max_us": us[us.len()-1],
    })
}

// Warm offscreen frame completion with the same scene and camera on both paths.
// No readback, image encoding, surface acquire or display sync is timed here.
fn frame_cost(graphics: &mut Graphics, view: View) -> ProofResult<Value> {
    let target = graphics
        .device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("Rainline voxel ledge frame timing"),
            size: extent(SIZE[0], SIZE[1], 1),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: graphics.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        })
        .create_view(&Default::default());
    let mut hidden = None;
    let mut costs = [Vec::new(), Vec::new()];
    for burst in 0..6 {
        for visible in [burst % 2 == 0, burst % 2 != 0] {
            if graphics.snow_ledge.is_some() != visible {
                std::mem::swap(&mut hidden, &mut graphics.snow_ledge);
            }
            // Submit in short batches, as in the real frame loop. Measure
            // each batch through completion and report per-frame means.
            let started = Instant::now();
            for _ in 0..3 {
                let mut encoder = graphics.device.create_command_encoder(&Default::default());
                graphics.draw(
                    &mut encoder,
                    &target,
                    view,
                    CONTACT_TIME,
                    false,
                    FrameLayers::Full,
                );
                graphics.queue.submit([encoder.finish()]);
            }
            graphics
                .device
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                })
                .map_err(|error| error.to_string())?;
            if burst > 0 {
                costs[usize::from(visible)].push(started.elapsed().as_micros() as u64 / 3);
            }
        }
    }
    if graphics.snow_ledge.is_none() {
        graphics.snow_ledge = hidden;
    }
    let [baseline, with_ledge] = costs;
    Ok(json!({"batch_frames":3, "baseline":timing(baseline), "with_ledge":timing(with_ledge)}))
}

pub(crate) fn capture_snow_ledge(output: &Path, motion: bool) -> ProofResult<()> {
    fs::create_dir_all(output)?;
    let journal = output.join("player-journal");
    let intact_dir = output.join("intact-player-journal");
    if journal.try_exists()? || intact_dir.try_exists()? {
        return Err("snow ledge proof requires a fresh output directory".into());
    }
    let mut world = World::build()?;
    let (mut play, _) = ContactPlay::prepare(&mut world, Some(&journal), None, false)?;
    play.session.select_season(Season::Winter);
    let (rake, _) = original_rake(&mut play)?;
    let stations = road::route()?;
    let road_before = road_probe(&play.session, &stations);
    let center = play.session.prepare_snow_ledge_route()?;
    let approach = Route::new()?;
    let shot = fracture_view(&play, &approach, center);
    check_road(&play.session, &stations, &road_before, "ledge setup")?;
    let initial = ledge(&play)?.receipt();
    let initial_height = ledge(&play)?.height_at(center);
    let initial_mesh = ledge(&play)?.mesh();
    initial_mesh.validate()?;
    if initial_mesh.indices.is_empty()
        || initial.attached_voxels == 0
        || initial.detached_voxels != 0
    {
        return Err("the proof must begin with one intact ledge".into());
    }
    let mut film = if motion {
        // The stock player can open this second journal to try the pristine ledge.
        let (intact, _) = PlayerSave::open(Some(&intact_dir))?;
        let proof_save = std::mem::replace(&mut play.save, intact);
        let position = play.session.vehicle().pos;
        play.save(position, 0.0, -0.3, 53.0)?;
        play.save = proof_save;
        fs::create_dir(output.join("frames"))?;
        let mut take = Film {
            output,
            graphics: Graphics::offscreen(&world, SIZE[0], SIZE[1])?,
            frames: Vec::new(),
        };
        draw_state(&mut play, &mut take, center, 0.9, true)?;
        for _ in 0..9 {
            take.frame(rake, "archive-rake", 0, 2.2, 0.0)?;
        }
        take.graphics
            .capture(shot, CONTACT_TIME)?
            .save(output.join("ledge-intact.png"))?;
        for _ in 0..12 {
            take.frame(shot, "intact-ledge", 0, 2.2, 0.0)?;
        }
        Some(take)
    } else {
        None
    };
    let mut tick_costs = Vec::new();
    let mut ledge_upload_costs = Vec::new();
    let mut tick = 0;
    let mut station = 2.2;
    let mut furthest_station = station;
    let mut low_speed_ticks = 0;
    let mut peak_triangles = initial_mesh.indices.len() / 3;
    let mut seen_fracture = false;
    let mut first_fracture_drive_tick = None;
    while station < END_STATION_M && tick < 1_120 {
        let (at, off_route) = approach.nearest(play.session.vehicle().pos.xz());
        if off_route > 2.2 {
            return Err(
                format!("601 left the ledge route at {at:.2} m, lateral {off_route:.2} m").into(),
            );
        }
        let input = drive::controls(play.session.vehicle(), &approach, at, false, false);
        let started = Instant::now();
        play.session.step_120hz(&input)?;
        tick_costs.push(started.elapsed().as_micros() as u64);
        tick += 1;
        let car = play.session.vehicle();
        station = approach.nearest(car.pos.xz()).0;
        furthest_station = f32::max(furthest_station, station);
        let speed = car.vel.xz().length();
        let state = ledge(&play)?.receipt();
        let fractured_this_tick = !seen_fracture && state.detached_voxels > 0;
        if fractured_this_tick {
            seen_fracture = true;
            first_fracture_drive_tick = Some(tick);
            eprintln!("601 voxel ledge fractured at tick {tick}, station {station:.2} m");
        }
        if seen_fracture && speed < 0.06 {
            low_speed_ticks += 1;
        } else {
            low_speed_ticks = 0;
        }
        if tick % 120 == 0 {
            eprintln!(
                "601 ledge take at tick {tick}, station {station:.2} m, speed {speed:.2} m/s; slabs {}, crumbs {}",
                state.slabs, state.crumbs
            );
            check_road(&play.session, &stations, &road_before, "rolling ledge take")?;
        }
        if let Some(take) = &mut film
            && (fractured_this_tick || tick % TICKS_PER_FRAME == 0 && station > 3.45)
        {
            let view = if station < 4.65 && !seen_fracture {
                driving_view(&play.session, &approach, station)
            } else {
                shot
            };
            draw_state(&mut play, take, center, 1.0 / FPS as f32, false)?;
            if let Some(us) = play.snow_ledge_upload_us {
                ledge_upload_costs.push(us);
            }
            if let Some(upload) = &take.graphics.snow_ledge {
                peak_triangles = peak_triangles.max(upload.mesh.count as usize / 3);
            }
            if fractured_this_tick {
                take.graphics
                    .capture(shot, CONTACT_TIME)?
                    .save(output.join("ledge-first-fracture.png"))?;
            }
            let phase = if fractured_this_tick {
                "crack"
            } else if seen_fracture {
                "slab-motion"
            } else {
                "approach"
            };
            take.frame(view, phase, tick, station, speed)?;
            if let Some(frame) = take.frames.last_mut() {
                frame["ledge"] = serde_json::to_value(state)?;
            }
        }
        // A completely stopped vehicle has already loaded the ledge. Keep
        // filming its settling pieces without repeatedly accelerating in place.
        if low_speed_ticks >= 180 {
            break;
        }
    }
    if !seen_fracture {
        return Err(format!(
            "601 did not fracture the ledge, station {station:.2} m: {}",
            serde_json::to_value(ledge(&play)?.receipt())?
        )
        .into());
    }
    let pause = VehicleInput {
        brake: 0.85,
        handbrake: true,
        ..Default::default()
    };
    for waiting in 0..240 {
        let started = Instant::now();
        play.session.step_120hz(&pause)?;
        if waiting < 90 {
            tick_costs.push(started.elapsed().as_micros() as u64);
        }
        tick += 1;
        if tick % TICKS_PER_FRAME == 0
            && waiting < 75
            && let Some(take) = &mut film
        {
            let speed = play.session.vehicle().vel.xz().length();
            draw_state(&mut play, take, center, 1.0 / FPS as f32, false)?;
            if let Some(us) = play.snow_ledge_upload_us {
                ledge_upload_costs.push(us);
            }
            take.frame(shot, "settlement", tick, station, speed)?;
            if let Some(frame) = take.frames.last_mut() {
                frame["ledge"] = serde_json::to_value(ledge(&play)?.receipt())?;
            }
        }
    }
    let settled = ledge(&play)?.receipt();
    let final_height = ledge(&play)?.height_at(center);
    let minimum_slabs = if settled.mode == Some(FractureMode::EdgePeel) {
        1
    } else {
        2
    };
    if settled.slabs < minimum_slabs
        || settled.crumbs == 0
        || settled.settled == 0
        || settled.peak_active == 0
        || settled.detached_voxels == 0
        || settled.residual_kg.abs() > 1.0e-5
        || settled.first_fracture_tick.is_none()
        || settled.attached_voxels >= initial.attached_voxels
    {
        return Err(format!(
            "the ledge failed its slab, crumble, or solid-mass gate: {}",
            serde_json::to_value(settled)?
        )
        .into());
    }
    check_road(&play.session, &stations, &road_before, "slab settlement")?;
    let final_mesh = ledge(&play)?.mesh();
    final_mesh.validate()?;
    let ledge_save = serde_json::to_value(ledge(&play)?.checkpoint())?;
    let trail_save = play.session.foot_trail().checkpoint();
    let car_at_save = play.session.vehicle().pos;
    play.save(car_at_save, 0.0, -0.3, 53.0)?;
    let mut frames = Vec::new();
    let mut adapter = None;
    let mut draw_cost = Value::Null;
    let mut before_pixels = None;
    if let Some(mut take) = film {
        draw_state(&mut play, &mut take, center, 0.9, true)?;
        let image = take.graphics.capture(shot, CONTACT_TIME)?;
        image.save(output.join("ledge-settled.png"))?;
        before_pixels = Some(image);
        for _ in 0..12 {
            take.frame(shot, "saved-ledge", tick, station, 0.0)?;
        }
        adapter = Some(format!(
            "{} ({:?})",
            take.graphics.adapter().name,
            take.graphics.adapter().backend
        ));
        draw_cost = frame_cost(&mut take.graphics, shot)?;
        frames = take.frames;
    }
    drop(play);
    drop(world);

    let mut world = World::build()?;
    let (mut cold, saved) = ContactPlay::prepare(&mut world, Some(&journal), None, false)?;
    let saved = saved.ok_or("no player journal in fresh ledge simulation")?;
    let cold_ledge = ledge(&cold)?;
    let cold_mesh = cold_ledge.mesh();
    if serde_json::to_value(cold_ledge.checkpoint())? != ledge_save
        || cold_mesh.indices != final_mesh.indices
        || bytemuck::cast_slice::<_, u8>(&cold_mesh.vertices)
            != bytemuck::cast_slice::<_, u8>(&final_mesh.vertices)
        || cold_ledge.height_at(center) != final_height
        || cold.session.foot_trail().checkpoint() != trail_save
        || saved.player_xyz_m != car_at_save.to_array()
        || cold.session.vehicle().pos != car_at_save
    {
        return Err("cold reload changed a voxel, slab pose, support, 601, or tire rut".into());
    }
    check_road(&cold.session, &stations, &road_before, "cold reopen")?;
    let mut matched_pixels = None;
    if motion {
        let mut take = Film {
            output,
            graphics: Graphics::offscreen(&world, SIZE[0], SIZE[1])?,
            frames,
        };
        draw_state(&mut cold, &mut take, center, 0.9, true)?;
        let image = take.graphics.capture(shot, CONTACT_TIME)?;
        image.save(output.join("ledge-reopened.png"))?;
        matched_pixels = before_pixels.map(|before| before == image);
        for _ in 0..16 {
            take.frame(shot, "cold-ledge", tick, station, 0.0)?;
        }
        frames = take.frames;
    }
    let receipt = json!({
        "adapter": adapter, "rake_camera": camera(rake), "ledge_camera": camera(shot), "fps": FPS, "resolution_px": SIZE,
        "fixture_xz_m": center.to_array(), "initial_height_m": initial_height, "settled_height_m": final_height,
        "initial": initial, "settled": settled, "max_draw_triangles": peak_triangles,
        "first_fracture_drive_tick": first_fracture_drive_tick, "total_ticks": tick,
        "furthest_station_m": furthest_station, "drive_end_station_m": station,
        "passed_ledge": furthest_station >= END_STATION_M, "frame_count": frames.len(),
        "cold_state": "exact", "cold_pixels_match": matched_pixels,
        "protected_road_stations": stations.len(), "road_support_delta_m":0.0,
        "drive_tick_cpu":timing(tick_costs), "ledge_mesh_upload_cpu":timing(ledge_upload_costs),
        "warm_frame_completion": draw_cost,
    });
    fs::write(
        output.join("receipt.json"),
        serde_json::to_vec_pretty(&receipt)?,
    )?;
    if motion {
        fs::write(output.join("timeline.json"), serde_json::to_vec(&frames)?)?;
    }
    println!("{receipt}");
    Ok(())
}
