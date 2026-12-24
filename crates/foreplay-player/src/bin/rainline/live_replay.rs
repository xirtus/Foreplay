// SPDX-License-Identifier: MPL-2.0
//! Exercise the normal Polymour request and Rainline publication paths on a native GPU.

use std::error::Error;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use bevy_math::Vec2;
use foreplay_polyamour::{
    RainlineAuthoringCommand as Command, RainlineAuthoringResponse as Response,
    rainline_authoring_request,
};

use super::{
    View, World,
    graphics::{Graphics, reach_view},
    ground::RiverBoulder,
    live_reach::{Authoring, Publication, ReachChange, walking_support},
};

mod bank_motion;
mod cave;
mod cave_pressure;
mod cave_scene;
mod ditch;
mod ditch_motion;
mod motion;
mod project;
mod rock_motion;
pub(super) use bank_motion::run_bank_motion;
pub(super) use cave::run_cave;
pub(super) use cave_pressure::run_cave_pressure;
pub(super) use cave_scene::run_cave_scene;
pub(super) use ditch::run_ditch;
pub(super) use ditch_motion::run_ditch_motion;
pub(super) use project::run_project;
pub(super) use rock_motion::run_rock_motion;

const TIMEOUT: Duration = Duration::from_secs(10);
const CAPTURE_TIME: f32 = 3.0;

fn request(
    link: &mut Authoring,
    command: Command,
    on_frame: impl FnMut(Option<&Publication>) -> Result<(), Box<dyn Error>>,
) -> Result<(Response, Option<Publication>), Box<dyn Error>> {
    request_in(link, command, reach_view(), on_frame)
}

fn request_in(
    link: &mut Authoring,
    command: Command,
    viewport: View,
    mut on_frame: impl FnMut(Option<&Publication>) -> Result<(), Box<dyn Error>>,
) -> Result<(Response, Option<Publication>), Box<dyn Error>> {
    drive_request(link, command, viewport, None, |_, update| on_frame(update))
}

fn drive_request(
    link: &mut Authoring,
    command: Command,
    viewport: View,
    record_every: Option<Duration>,
    mut on_frame: impl FnMut(&Authoring, Option<&Publication>) -> Result<(), Box<dyn Error>>,
) -> Result<(Response, Option<Publication>), Box<dyn Error>> {
    let address = link.address()?;
    let (send, receive) = mpsc::sync_channel(1);
    std::thread::spawn(move || {
        let _ = send.send(rainline_authoring_request(address, command, TIMEOUT));
    });
    on_frame(link, None)?;
    let deadline = Instant::now() + TIMEOUT;
    let mut published = None;
    let mut drew_during_cook = false;
    let mut last_frame = Instant::now();
    while Instant::now() < deadline {
        if let Some(update) = link.next(viewport.eye) {
            on_frame(link, Some(&update))?;
            link.presented();
            published = Some(update);
            last_frame = Instant::now();
        } else if link.is_preparing()
            && record_every.map_or(!drew_during_cook, |period| last_frame.elapsed() >= period)
        {
            on_frame(link, None)?;
            last_frame = Instant::now();
            drew_during_cook = true;
        }
        match receive.try_recv() {
            Ok(response) => return Ok((response?, published)),
            Err(mpsc::TryRecvError::Empty) => {}
            Err(mpsc::TryRecvError::Disconnected) => return Err("Polymour client stopped".into()),
        }
        std::thread::sleep(Duration::from_millis(3));
    }
    Err("Rainline live edit replay timed out".into())
}

fn support(link: &Authoring, at: Vec2) -> f32 {
    walking_support(Some(link.boulder()), Some(link.ditch()), at.x, at.y, 8.0)
}

pub(super) fn run(mut world: World, output: &Path) -> Result<(), Box<dyn Error>> {
    std::fs::create_dir_all(output)?;
    let mut renderer = Graphics::offscreen(&world, 960, 600)?;
    let initial = world
        .reach
        .take()
        .ok_or("live replay requires a live reach")?;
    let original = RiverBoulder::original_xz();
    let destination = original + RiverBoulder::EDIT_OFFSET_XZ;
    let target = initial.boulder().translated_to(destination)?;
    let influence = initial
        .cover()
        .affected_plant_ids(initial.boulder(), &target);
    let initial_plants = initial.cover().states().to_vec();
    let viewport = reach_view();
    let mut link = Authoring::start(SocketAddr::from(([127, 0, 0, 1], 0)), initial)?;
    let mut frames = 0;
    let before = renderer.capture(viewport, CAPTURE_TIME)?;
    frames += 1;
    before.save(output.join("before.png"))?;
    let old_support = support(&link, original);
    let new_support = support(&link, destination);
    let initial_tick = link.tick();
    let state = |revision, point: Vec2| Response::RockState {
        revision,
        x_m: point.x,
        z_m: point.y,
    };
    let (read, _) = request(&mut link, Command::ReadRock, |_| Ok(()))?;
    if read != state(0, original) {
        return Err(format!("unexpected Polymour starting state {read:?}").into());
    }
    let edit_started = Instant::now();
    let mut edited_image = None;
    let (result, edit) = request(
        &mut link,
        Command::MoveRock {
            expected_revision: 0,
            x_m: destination.x,
            z_m: destination.y,
        },
        |publication| {
            if let Some(update) = publication {
                renderer.publish_reach(update);
                edited_image = Some(renderer.capture(viewport, CAPTURE_TIME)?);
            } else {
                renderer.capture(viewport, CAPTURE_TIME)?;
            }
            frames += 1;
            Ok(())
        },
    )?;
    if result != state(1, destination) {
        return Err(format!("move was not applied and acknowledged: {result:?}").into());
    }
    let Some(Publication {
        change: ReachChange::Rock(edit),
        ..
    }) = edit
    else {
        return Err("acknowledged a boulder move without the corresponding publication".into());
    };
    let edit_latency_ms = edit_started.elapsed().as_secs_f64() * 1_000.0;
    let image = edited_image.ok_or("live edit did not produce a frame")?;
    let changed_pixels = before
        .pixels()
        .zip(image.pixels())
        .filter(|(a, b)| (0..3).any(|channel| a[channel].abs_diff(b[channel]) >= 12))
        .count();
    image.save(output.join("after.png"))?;
    let old_after = support(&link, original);
    let new_after = support(&link, destination);
    if old_support - old_after < 0.15 || new_after - new_support < 0.15 {
        return Err(format!("player support did not transfer ({old_support:.3} → {old_after:.3}; {new_support:.3} → {new_after:.3})").into());
    }
    let water = edit.creek;
    if water.changed_cells == 0
        || water.reopened_cells == 0
        || water.flow_changed_faces == 0
        || water.tick <= initial_tick
        || water.volume_residual_m3.abs() > 5e-4
    {
        return Err(format!("live edit did not redirect Neptune flow: {water:?}").into());
    }
    let edited_plants = edit.cover.states();
    if edit.changed_plants == 0
        || initial_plants.len() != edited_plants.len()
        || initial_plants
            .iter()
            .zip(edited_plants)
            .enumerate()
            .any(|(id, (a, b))| a != b && !influence.contains(&id))
    {
        return Err("Flora revision did not update only the local plant slots".into());
    }
    if changed_pixels < 100 || frames < 4 {
        return Err("the running renderer did not show the edited reach".into());
    }

    let refresh_deadline = Instant::now() + TIMEOUT;
    let refreshed_tick = loop {
        if let Some(update) = link.refreshed_water() {
            renderer.publish_water(&update.mesh, &update.lips, &update.bank_film);
            renderer
                .capture(viewport, CAPTURE_TIME)?
                .save(output.join("water-follow-through.png"))?;
            frames += 1;
            break update.tick;
        }
        if Instant::now() >= refresh_deadline {
            return Err("Neptune did not publish a later surface for the edited reach".into());
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    if refreshed_tick <= water.tick {
        return Err("the refreshed water surface did not advance past the edit tick".into());
    }

    let (stale, unexpected) = request(
        &mut link,
        Command::MoveRock {
            expected_revision: 0,
            x_m: original.x,
            z_m: original.y,
        },
        |_| Ok(()),
    )?;
    if !matches!(stale, Response::Rejected { reason } if reason.contains("stale revision 0"))
        || unexpected.is_some()
        || link.revision() != 1
    {
        return Err("a stale Polymour revision changed the reach".into());
    }
    let (restored, reverse) = request(
        &mut link,
        Command::MoveRock {
            expected_revision: 1,
            x_m: original.x,
            z_m: original.y,
        },
        |publication| {
            if let Some(update) = publication {
                renderer.publish_reach(update);
                renderer
                    .capture(viewport, CAPTURE_TIME)?
                    .save(output.join("restored.png"))?;
                frames += 1;
            }
            Ok(())
        },
    )?;
    let Some(Publication {
        change: ReachChange::Rock(reverse),
        ..
    }) = reverse
    else {
        return Err(format!("boulder restore did not publish: {restored:?}").into());
    };
    if restored != state(2, original)
        || reverse.cover.states() != initial_plants
        || (support(&link, original) - old_support).abs() > 1e-5
        || reverse.creek.tick <= water.tick
    {
        return Err("restoring the authored position reset the wrong world state".into());
    }
    let deadline = Instant::now() + Duration::from_secs(2);
    while link.tick() <= reverse.creek.tick && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    if link.tick() <= reverse.creek.tick {
        return Err("the Neptune tick did not advance after restore".into());
    }
    let adapter = renderer.adapter();
    let receipt = format!(
        "adapter={} backend={:?} frames={frames} revision=0→1→2 stale=rejected ticks={initial_tick}→{}→{refreshed_tick}→{}→{}\n\
         origin_xz={original:?} destination_xz={destination:?} edit_to_ack_ms={edit_latency_ms:.2} changed_pixels={changed_pixels}\n\
         support_origin_m={old_support:.5}→{old_after:.5} support_destination_m={new_support:.5}→{new_after:.5}\n\
         water_depth_at_destination_m={:.5}→{:.5}\n\
         changed_cells={} reopened={} newly_solid={} solid={} submerged={} changed_flux_faces={} max_flux_delta_m2_s={:.8}\n\
         volume_before_m3={:.9} volume_after_m3={:.9} source_delta_m3={:.9} unexplained_m3={:+.9}\n\
         flora_changed={} flora_affected={} flora_total={} restored_flora=true\n",
        adapter.name,
        adapter.backend,
        water.tick,
        reverse.creek.tick,
        link.tick(),
        edit.destination_depth_m[0],
        edit.destination_depth_m[1],
        water.changed_cells,
        water.reopened_cells,
        water.newly_solid_cells,
        water.solid_cells,
        water.submerged_cells,
        water.flow_changed_faces,
        water.max_flow_delta_m2_s,
        water.volume_before_m3,
        water.volume_after_m3,
        water.source_delta_m3,
        water.volume_residual_m3,
        edit.changed_plants,
        influence.len(),
        initial_plants.len(),
    );
    std::fs::write(output.join("receipt.txt"), &receipt)?;
    print!("{receipt}");
    Ok(())
}
