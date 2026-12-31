// SPDX-License-Identifier: MPL-2.0

use std::{error::Error, fs, net::SocketAddr, path::Path};

use bevy_math::{Vec2, Vec3, Vec3Swizzles};
use foreplay_render::PerspectiveCamera3D;
use serde_json::json;

use super::{
    Command, Response,
    ditch::{ditch_state, move_ditch, support_probe},
    drive_request,
    motion::{FPS, FRAME_PERIOD, SIZE, Take},
    project::mesh_eq,
    request_in, support,
};
use crate::rainline::{
    View, World,
    checkpoint::Checkpoint,
    graphics::{Graphics, ditch_view},
    live_reach::{Authoring, Publication, ReachChange},
    road::{self, LiveDitch},
};

fn projected_channel(ditch: &LiveDitch, view: View) -> Result<Vec<[f32; 2]>, &'static str> {
    let mut camera = PerspectiveCamera3D::new(view.eye, view.fov, SIZE[0] as f32 / SIZE[1] as f32);
    camera.look_at(view.target, Vec3::Y);
    let projection = camera.view_projection_matrix();
    ditch
        .centerline()
        .iter()
        .map(|&point| {
            let y = ditch
                .height_at(point)
                .ok_or("channel leaves the ditch mesh")?;
            let projected = projection * Vec3::new(point.x, y + 0.025, point.y).extend(1.0);
            if !projected.is_finite() || projected.w <= 0.0 {
                return Err("ditch route leaves the capture camera");
            }
            let ndc = Vec2::new(projected.x, projected.y) / projected.w;
            Ok([
                (ndc.x * 0.5 + 0.5) * SIZE[0] as f32,
                (0.5 - ndc.y * 0.5) * SIZE[1] as f32,
            ])
        })
        .collect()
}

fn verified_runoff(
    take: &Take<'_>,
    phase: &str,
    expected_cell: [u32; 2],
) -> Result<usize, Box<dyn Error>> {
    let cell = json!(expected_cell);
    let mut ticks = std::collections::BTreeSet::new();
    for frame in take.frames.iter().filter(|frame| frame["phase"] == phase) {
        let runoff = &frame["runoff"];
        if runoff.is_null() {
            continue;
        }
        if runoff["cell"] != cell {
            return Err(
                format!("rendered {phase} runoff used the wrong receiver: {runoff}").into(),
            );
        }
        if runoff["accepted_m3"]
            .as_f64()
            .is_some_and(|volume| volume > 0.0)
            && let Some(tick) = frame["rendered_water_tick"].as_u64()
        {
            ticks.insert(tick);
        }
    }
    if ticks.len() < 2 {
        return Err(
            format!("{phase} did not render at least two measured runoff transfers").into(),
        );
    }
    Ok(ticks.len())
}

pub(crate) fn run_ditch_motion(output: &Path) -> Result<(), Box<dyn Error>> {
    fs::create_dir_all(output)?;
    let path = output.join("rainline-project.json");
    if path.try_exists()? {
        return Err("live ditch capture requires a new project output directory".into());
    }
    fs::create_dir(output.join("frames"))?;

    let address = SocketAddr::from(([127, 0, 0, 1], 0));
    let viewport = ditch_view();
    let mut world = World::live_project(&path)?;
    let mut graphics = Graphics::offscreen(&world, SIZE[0], SIZE[1])?;
    let initial = world.reach.take().ok_or("the Rainline reach is missing")?;
    let start = LiveDitch::original_xz();
    let destination = start + LiveDitch::EDIT_OFFSET_XZ;
    let target = initial.ditch().edited_to(destination)?;
    let route_before = projected_channel(initial.ditch(), viewport)?;
    let route_after = projected_channel(&target, viewport)?;
    let bank_probe = support_probe(initial.ditch(), &target)?;
    let affected = initial
        .ditch_cover()
        .affected_plant_ids(initial.ditch(), &target);
    let original_plants = initial.ditch_cover().states().to_vec();
    let deck = road::route()?;
    let deck_probe = deck
        .iter()
        .map(|point| point.xz())
        .min_by(|a, b| {
            a.distance_squared(start)
                .total_cmp(&b.distance_squared(start))
        })
        .ok_or("the Causeway has no support stations")?;

    let mut link = Authoring::start(address, initial)?;
    let support_before = support(&link, bank_probe);
    let deck_heights: Vec<_> = deck
        .iter()
        .map(|point| support(&link, point.xz()))
        .collect();
    let road_delta = |link: &Authoring| {
        deck.iter()
            .zip(&deck_heights)
            .map(|(point, &y)| (support(link, point.xz()) - y).abs())
            .fold(0.0_f32, f32::max)
    };
    let mut take = Take {
        output,
        view: viewport,
        support_probes: [deck_probe, bank_probe],
        frames: Vec::new(),
        water_tick: link.tick(),
        runoff: None,
    };

    let (read, _) = request_in(&mut link, Command::ReadDitch, viewport, |_| Ok(()))?;
    if read != ditch_state(0, start) {
        return Err(format!("unexpected starting ditch state: {read:?}").into());
    }
    take.motion(&mut graphics, &link, "before", 30)?;
    let initial_tick = take.water_tick;
    let (moved, publication) = drive_request(
        &mut link,
        move_ditch(0, destination),
        viewport,
        Some(FRAME_PERIOD),
        |link, update| {
            let phase = if update.is_some() {
                "published"
            } else {
                "cooking"
            };
            take.frame(&mut graphics, link, phase, update, None)
        },
    )?;
    let Some(Publication {
        change: ReachChange::Ditch(edit),
        ..
    }) = publication
    else {
        return Err(format!("the ditch did not publish: {moved:?}").into());
    };
    let support_after = support(&link, bank_probe);
    let render_floor = edit
        .ditch
        .height_at(bank_probe)
        .ok_or("missing ditch floor mesh")?;
    let road_live_delta = road_delta(&link);
    if moved != ditch_state(1, destination)
        || (support_after - support_before).abs() <= 0.04
        || (support_after - render_floor).abs() > 1e-5
        || road_live_delta != 0.0
        || edit.changed_plants == 0
        || original_plants.len() != edit.cover.states().len()
        || original_plants
            .iter()
            .zip(edit.cover.states())
            .enumerate()
            .any(|(id, (old, new))| old != new && !affected.contains(&id))
    {
        return Err(
            "ditch publication disagrees with the bank mesh, local Flora or protected road".into(),
        );
    }

    let water = edit.creek;
    if water.old_cell == water.new_cell
        || water.new_accepted_m3 <= 0.0
        || water.new_depth_delta_m <= 0.0
        || water.flow_changed_faces == 0
        || water.bed_changed_cells == 0
        || water.tick <= initial_tick
        || water.road_balance_error_m3.abs() > 1e-10
        || water.receiver_balance_error_m3.abs() > 1e-7
        || water.volume_residual_m3.abs() > 5e-4
    {
        return Err(
            format!("ditch publication did not conserve and redirect runoff: {water:?}").into(),
        );
    }
    let before_samples = verified_runoff(&take, "before", water.old_cell)?;
    take.motion(&mut graphics, &link, "follow-through", 62)?;
    let follow_through_tick = take.water_tick;
    let after_samples = verified_runoff(&take, "follow-through", water.new_cell)?;

    let (saved_state, save_pub) = drive_request(
        &mut link,
        Command::SaveProject {
            expected_revision: 1,
        },
        viewport,
        Some(FRAME_PERIOD),
        |link, update| take.frame(&mut graphics, link, "follow-through", update, None),
    )?;
    let saved = Checkpoint::read(&path)?;
    if save_pub.is_some()
        || saved.revision != 1
        || saved.ditch_receiver_xz_m != destination.to_array()
        || saved_state
            != (Response::ProjectState {
                revision: 1,
                enabled: true,
                saved_revision: Some(1),
                saved_tick: Some(saved.creek.tick),
            })
        || road_delta(&link) != 0.0
    {
        return Err(format!("the moved ditch did not finish saving: {saved_state:?}").into());
    }
    take.motion(&mut graphics, &link, "saved", 18)?;
    let adapter = format!(
        "{} ({:?})",
        graphics.adapter().name,
        graphics.adapter().backend
    );
    drop(link);
    drop(graphics);

    let mut reopened = World::live_project(&path)?;
    let cold = reopened
        .reach
        .as_ref()
        .ok_or("the cold-reopened reach is missing")?;
    let (receiver, runoff) = cold.verify_restored_water(&saved)?;
    if receiver != water.new_cell
        || runoff <= 0.0
        || !mesh_eq(cold.ditch().mesh(), edit.ditch.mesh())
        || !mesh_eq(cold.ditch_cover().mesh(), edit.cover.mesh())
    {
        return Err("cold recook did not reproduce the moved outlet, geometry and Flora".into());
    }

    let mut graphics = Graphics::offscreen(&reopened, SIZE[0], SIZE[1])?;
    let cold_draw_indices = [
        cold.ditch().mesh().indices.len(),
        cold.ditch_cover().mesh().indices.len(),
    ];
    if graphics.live_ditch_draw_counts() != Some(cold_draw_indices) {
        return Err("the cold-reopened frame is missing saved ditch or Flora draw buffers".into());
    }
    let mut cold_link = Authoring::start(
        address,
        reopened
            .reach
            .take()
            .ok_or("the cold-reopened reach is missing")?,
    )?;
    let (read, _) = request_in(&mut cold_link, Command::ReadDitch, viewport, |_| Ok(()))?;
    let road_cold_delta = road_delta(&cold_link);
    if read != ditch_state(1, destination)
        || support(&cold_link, bank_probe) != support_after
        || road_cold_delta != 0.0
    {
        return Err(
            "the cold-reopened player did not keep the edited bank and protected road".into(),
        );
    }
    take.water_tick = saved.creek.tick;
    take.runoff = None;
    take.motion(&mut graphics, &cold_link, "reopened", 32)?;
    let cold_samples = verified_runoff(&take, "reopened", water.new_cell)?;

    let metrics = json!({
        "adapter": adapter,
        "origin_xz_m": start.to_array(),
        "destination_xz_m": destination.to_array(),
        "bank_probe_xz_m": bank_probe.to_array(),
        "bank_support_m": [support_before, support_after],
        "protected_road_stations": deck.len(),
        "road_live_max_delta_m": road_live_delta,
        "road_cold_max_delta_m": road_cold_delta,
        "flora_changed": edit.changed_plants,
        "flora_affected": affected.len(),
        "flora_total": original_plants.len(),
        "old_cell": water.old_cell,
        "new_cell": water.new_cell,
        "published_runoff_m3": water.new_accepted_m3,
        "before_rendered_runoff_ticks": before_samples,
        "moved_rendered_runoff_ticks": after_samples,
        "cold_rendered_runoff_ticks": cold_samples,
        "bed_changed_cells": water.bed_changed_cells,
        "water_changed_faces": water.flow_changed_faces,
        "road_balance_error_m3": water.road_balance_error_m3,
        "water_receiver_balance_error_m3": water.receiver_balance_error_m3,
        "water_volume_residual_m3": water.volume_residual_m3,
        "published_tick": water.tick,
        "follow_through_tick": follow_through_tick,
        "saved_tick": saved.creek.tick,
        "reopened_receiver": receiver,
        "first_reopened_runoff_m3": runoff,
        "cold_draw_indices": cold_draw_indices,
        "cold_recook_matches": true,
    });
    let timeline = json!({
        "fps": FPS,
        "resolution": SIZE,
        "camera": { "eye": viewport.eye.to_array(), "target": viewport.target.to_array(), "fov_deg": viewport.fov },
        "projected_channel_px": { "before": route_before, "moved": route_after },
        "frames": take.frames,
        "metrics": metrics,
    });
    fs::write(
        output.join("timeline.json"),
        serde_json::to_vec_pretty(&timeline)?,
    )?;
    fs::write(
        output.join("verification.json"),
        serde_json::to_vec_pretty(&metrics)?,
    )?;
    println!("{metrics}");
    Ok(())
}
