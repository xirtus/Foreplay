// SPDX-License-Identifier: MPL-2.0

use std::error::Error;
use std::fs;
use std::net::SocketAddr;
use std::path::Path;

use bevy_math::{Vec2, Vec3Swizzles};
use serde_json::json;

use super::{
    Command, Response, drive_request,
    motion::{FPS, FRAME_PERIOD, SIZE, Take},
    project::mesh_eq,
    support,
};
use crate::rainline::{
    World,
    checkpoint::Checkpoint,
    graphics::{Graphics, reach_view},
    ground::RiverBoulder,
    live_reach::{Authoring, Publication, ReachChange},
    road,
};

fn move_rock(expected_revision: u64, position: Vec2) -> Command {
    Command::MoveRock {
        expected_revision,
        x_m: position.x,
        z_m: position.y,
    }
}

fn rock_state(revision: u64, position: Vec2) -> Response {
    Response::RockState {
        revision,
        x_m: position.x,
        z_m: position.y,
    }
}

pub(crate) fn run_rock_motion(output: &Path) -> Result<(), Box<dyn Error>> {
    fs::create_dir_all(output)?;
    let path = output.join("rainline-project.json");
    if path.try_exists()? {
        return Err("live rock capture requires a new project output directory".into());
    }
    fs::create_dir(output.join("frames"))?;

    let address = SocketAddr::from(([127, 0, 0, 1], 0));
    let mut world = World::live_project(&path)?;
    let mut graphics = Graphics::offscreen(&world, SIZE[0], SIZE[1])?;
    let initial = world.reach.take().ok_or("the Rainline reach is missing")?;
    let start = RiverBoulder::original_xz();
    let destination = start + RiverBoulder::EDIT_OFFSET_XZ;
    let candidate = initial.boulder().translated_to(destination)?;
    let affected = initial
        .cover()
        .affected_plant_ids(initial.boulder(), &candidate);
    let original_plants = initial.cover().states().to_vec();
    let mut link = Authoring::start(address, initial)?;
    let deck = road::route()?;
    let deck_heights: Vec<_> = deck
        .iter()
        .map(|point| support(&link, point.xz()))
        .collect();
    let support_at_rock = |link: &Authoring| [support(link, start), support(link, destination)];
    let before = support_at_rock(&link);
    let mut take = Take {
        output,
        view: reach_view(),
        support_probes: [start, destination],
        frames: Vec::new(),
        water_tick: link.tick(),
        runoff: None,
    };

    let (read, _) = super::request(&mut link, Command::ReadRock, |_| Ok(()))?;
    if read != rock_state(0, start) {
        return Err(format!("unexpected starting boulder state: {read:?}").into());
    }
    take.motion(&mut graphics, &link, "before", 30)?;
    let before_move_tick = link.tick();
    let (moved, publication) = drive_request(
        &mut link,
        move_rock(0, destination),
        take.view,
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
        change: ReachChange::Rock(edit),
        ..
    }) = publication
    else {
        return Err(format!("the boulder did not publish: {moved:?}").into());
    };
    let after = support_at_rock(&link);
    if moved != rock_state(1, destination)
        || before[0] - after[0] < 0.15
        || after[1] - before[1] < 0.15
        || edit.creek.changed_cells == 0
        || edit.creek.reopened_cells == 0
        || edit.creek.flow_changed_faces == 0
        || edit.creek.volume_residual_m3.abs() > 5e-4
        || edit.changed_plants == 0
        || original_plants.len() != edit.cover.states().len()
        || original_plants
            .iter()
            .zip(edit.cover.states())
            .enumerate()
            .any(|(id, (old, new))| old != new && !affected.contains(&id))
    {
        return Err(
            "the boulder publication did not reconcile contact, water and local Flora".into(),
        );
    }
    take.motion(&mut graphics, &link, "follow-through", 48)?;
    let follow_through_tick = take.water_tick;
    if follow_through_tick <= edit.creek.tick {
        return Err("no later Neptune surface reached the moving shot".into());
    }

    let (saved_state, save_pub) = drive_request(
        &mut link,
        Command::SaveProject {
            expected_revision: 1,
        },
        take.view,
        Some(FRAME_PERIOD),
        |link, update| take.frame(&mut graphics, link, "follow-through", update, None),
    )?;
    let saved = Checkpoint::read(&path)?;
    if save_pub.is_some()
        || saved.revision != 1
        || saved.boulder_xz_m != destination.to_array()
        || saved_state
            != (Response::ProjectState {
                revision: 1,
                enabled: true,
                saved_revision: Some(1),
                saved_tick: Some(saved.creek.tick),
            })
    {
        return Err(format!("the edited boulder was not saved: {saved_state:?}").into());
    }
    take.motion(&mut graphics, &link, "saved", 18)?;

    let (unsaved, reverse) = drive_request(
        &mut link,
        move_rock(1, start),
        take.view,
        Some(FRAME_PERIOD),
        |link, update| {
            let phase = if update.is_some() {
                "unsaved-reset"
            } else {
                "saved"
            };
            take.frame(&mut graphics, link, phase, update, None)
        },
    )?;
    let Some(Publication {
        change: ReachChange::Rock(reverse),
        ..
    }) = reverse
    else {
        return Err(format!("the unsaved reverse move did not publish: {unsaved:?}").into());
    };
    if unsaved != rock_state(2, start)
        || support_at_rock(&link) != before
        || reverse.cover.states() != original_plants
    {
        return Err("the unsaved reverse move did not restore original support and plants".into());
    }
    take.motion(&mut graphics, &link, "unsaved-reset", 16)?;

    let (reloaded, reload_pub) = drive_request(
        &mut link,
        Command::ReloadProject {
            expected_revision: 2,
        },
        take.view,
        Some(FRAME_PERIOD),
        |link, update| {
            let phase = if update.is_some() {
                "live-reload"
            } else {
                "unsaved-reset"
            };
            take.frame(&mut graphics, link, phase, update, Some(saved.creek.tick))
        },
    )?;
    let Some(Publication {
        change: ReachChange::Reload(restored),
        water,
        ..
    }) = reload_pub
    else {
        return Err(format!("the saved move did not publish on reload: {reloaded:?}").into());
    };
    if support_at_rock(&link) != after
        || reloaded
            != (Response::ProjectState {
                revision: 3,
                enabled: true,
                saved_revision: Some(1),
                saved_tick: Some(saved.creek.tick),
            })
        || !mesh_eq(restored.boulder.mesh(), edit.boulder.mesh())
        || !mesh_eq(restored.cover.mesh(), edit.cover.mesh())
        || deck
            .iter()
            .zip(&deck_heights)
            .any(|(point, &height)| support(&link, point.xz()) != height)
    {
        return Err("reloading the project changed the saved rock, Flora or protected road".into());
    }
    take.motion(&mut graphics, &link, "live-reload", 18)?;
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
        .ok_or("the reopened reach is missing")?;
    let (receiver, runoff) = cold.verify_restored_water(&saved)?;
    if !mesh_eq(cold.cover().mesh(), restored.cover.mesh())
        || !mesh_eq(cold.boulder().mesh(), restored.boulder.mesh())
        || !mesh_eq(&reopened.water, &water)
    {
        return Err("cold recook disagrees with the live reload".into());
    }

    // Upload the reopened reach before the authoring worker takes its CPU state.
    let mut graphics = Graphics::offscreen(&reopened, SIZE[0], SIZE[1])?;
    let cold_draw_indices = [
        cold.boulder().mesh().indices.len(),
        cold.cover().mesh().indices.len(),
    ];
    if graphics.live_rock_draw_counts() != Some(cold_draw_indices) {
        return Err("the reopened frame is missing saved rock or Flora draw buffers".into());
    }
    let mut cold_link = Authoring::start(
        address,
        reopened
            .reach
            .take()
            .ok_or("the reopened reach is missing")?,
    )?;
    let (read, _) = super::request(&mut cold_link, Command::ReadRock, |_| Ok(()))?;
    if read != rock_state(1, destination) || support_at_rock(&cold_link) != after {
        return Err("the reopened player did not reproduce the saved boulder and collision".into());
    }
    take.water_tick = saved.creek.tick;
    take.motion(&mut graphics, &cold_link, "reopened", 30)?;

    let metrics = json!({
        "adapter": adapter,
        "origin_xz_m": start.to_array(),
        "destination_xz_m": destination.to_array(),
        "support_origin_m": [before[0], after[0]],
        "support_destination_m": [before[1], after[1]],
        "flora_changed": edit.changed_plants,
        "flora_affected": affected.len(),
        "flora_total": original_plants.len(),
        "water_changed_cells": edit.creek.changed_cells,
        "water_reopened_cells": edit.creek.reopened_cells,
        "water_changed_faces": edit.creek.flow_changed_faces,
        "water_volume_residual_m3": edit.creek.volume_residual_m3,
        "before_move_tick": before_move_tick,
        "published_tick": edit.creek.tick,
        "ticks_during_cook": edit.ticks_during_cook,
        "follow_through_tick": follow_through_tick,
        "saved_tick": saved.creek.tick,
        "reopened_receiver": receiver,
        "first_reopened_runoff_m3": runoff,
        "protected_road_stations": deck.len(),
        "cold_draw_indices": cold_draw_indices,
        "cold_recook_matches": true,
    });
    let timeline = json!({
        "fps": FPS,
        "resolution": SIZE,
        "camera": { "eye": take.view.eye.to_array(), "target": take.view.target.to_array(), "fov_deg": take.view.fov },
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
