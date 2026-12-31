// SPDX-License-Identifier: MPL-2.0

use std::error::Error;
use std::net::SocketAddr;
use std::path::Path;

use bevy_math::Vec3Swizzles;

use super::{CAPTURE_TIME, Command, Response, ditch::support_probe, request_in, support};
use crate::rainline::{
    Mesh, World,
    checkpoint::Checkpoint,
    graphics::{Graphics, ditch_view},
    ground::RiverBoulder,
    live_reach::{Authoring, Publication, ReachChange},
    road::{self, LiveDitch},
};

pub(crate) fn run_project(output: &Path) -> Result<(), Box<dyn Error>> {
    std::fs::create_dir_all(output)?;
    let file_path = output.join("rainline-project.json");
    if file_path.try_exists()? {
        return Err(
            "project replay requires an output directory without rainline-project.json".into(),
        );
    }
    let mut world = World::live_project(&file_path)?;
    let mut graphics = Graphics::offscreen(&world, 800, 500)?;
    let initial = world.reach.take().ok_or("the Rainline reach is missing")?;
    let viewport = ditch_view();
    let rock = RiverBoulder::original_xz() + RiverBoulder::EDIT_OFFSET_XZ;
    let original = LiveDitch::original_xz();
    let moved = original + LiveDitch::EDIT_OFFSET_XZ;
    let probe = support_probe(initial.ditch(), &initial.ditch().edited_to(moved)?)?;
    let address = SocketAddr::from(([127, 0, 0, 1], 0));
    let mut link = Authoring::start(address, initial)?;
    let original_height = support(&link, probe);
    let road_route = road::route()?;
    let road_heights: Vec<_> = road_route
        .iter()
        .map(|point| support(&link, point.xz()))
        .collect();
    let mut frames = 0;
    let mut request = |link: &mut Authoring, command| {
        request_in(link, command, viewport, |publication| {
            if let Some(publication) = publication {
                graphics.publish_reach(publication);
            }
            graphics.capture(viewport, CAPTURE_TIME)?;
            frames += 1;
            Ok(())
        })
    };

    let (status, _) = request(&mut link, Command::ReadProject)?;
    if status
        != (Response::ProjectState {
            revision: 0,
            enabled: true,
            saved_revision: None,
            saved_tick: None,
        })
    {
        return Err(format!("unexpected new project state {status:?}").into());
    }
    let (
        _,
        Some(Publication {
            change: ReachChange::Rock(rock_edit),
            ..
        }),
    ) = request(
        &mut link,
        Command::MoveRock {
            expected_revision: 0,
            x_m: rock.x,
            z_m: rock.y,
        },
    )?
    else {
        return Err("boulder move did not publish".into());
    };
    let (
        _,
        Some(Publication {
            change: ReachChange::Ditch(ditch_edit),
            ..
        }),
    ) = request(
        &mut link,
        Command::MoveDitch {
            expected_revision: 1,
            x_m: moved.x,
            z_m: moved.y,
        },
    )?
    else {
        return Err("ditch move did not publish".into());
    };
    let moved_height = support(&link, probe);
    if (moved_height - original_height).abs() < 0.04 || ditch_edit.changed_plants == 0 {
        return Err("saved ditch move did not affect collision and Flora".into());
    }
    let (status, publication) = request(
        &mut link,
        Command::SaveProject {
            expected_revision: 2,
        },
    )?;
    let saved = Checkpoint::read(&file_path)?;
    if publication.is_some()
        || status
            != (Response::ProjectState {
                revision: 2,
                enabled: true,
                saved_revision: Some(2),
                saved_tick: Some(saved.creek.tick),
            })
        || saved.boulder_xz_m != rock.to_array()
        || saved.ditch_receiver_xz_m != moved.to_array()
    {
        return Err(format!("unexpected save result {status:?}").into());
    }

    let (_, undo) = request(
        &mut link,
        Command::MoveDitch {
            expected_revision: 2,
            x_m: original.x,
            z_m: original.y,
        },
    )?;
    if undo.is_none() || (support(&link, probe) - original_height).abs() > 1e-5 {
        return Err("unsaved authoring edit did not supersede saved collision".into());
    }
    let (stale, _) = request(
        &mut link,
        Command::ReloadProject {
            expected_revision: 2,
        },
    )?;
    if !matches!(stale, Response::Rejected { .. }) {
        return Err("stale project reload was accepted".into());
    }

    let (status, Some(restored)) = request(
        &mut link,
        Command::ReloadProject {
            expected_revision: 3,
        },
    )?
    else {
        return Err("project reload did not publish".into());
    };
    let ReachChange::Reload(assets) = &restored.change else {
        return Err("project reload did not publish all reach assets".into());
    };
    if status
        != (Response::ProjectState {
            revision: 4,
            enabled: true,
            saved_revision: Some(2),
            saved_tick: Some(saved.creek.tick),
        })
        || support(&link, probe) != moved_height
        || road_route
            .iter()
            .zip(&road_heights)
            .any(|(point, &height)| support(&link, point.xz()) != height)
        || assets.ditch_cover.states() != ditch_edit.cover.states()
        || assets.cover.states() != rock_edit.cover.states()
    {
        return Err("live reload changed the saved collision, Flora or revision".into());
    }

    // Exercise an unreadable checkpoint without consuming a revision or replacing the running reach.
    std::fs::write(&file_path, b"{}")?;
    let (invalid, publication) = request(
        &mut link,
        Command::ReloadProject {
            expected_revision: 4,
        },
    )?;
    saved.write(&file_path)?;
    if !matches!(invalid, Response::Rejected { .. })
        || publication.is_some()
        || link.revision() != 4
        || support(&link, probe) != moved_height
    {
        return Err("invalid project altered the running Rainline reach".into());
    }
    let mut reopened = World::live_project(&file_path)?;
    let cold = reopened
        .reach
        .take()
        .ok_or("reopened Rainline reach is missing")?;
    let (receiver, accepted_m3) = cold.verify_restored_water(&saved)?;
    if receiver != ditch_edit.creek.new_cell
        || !mesh_eq(&reopened.water, &restored.water)
        || !mesh_eq(cold.ditch_cover().mesh(), assets.ditch_cover.mesh())
        || !mesh_eq(cold.cover().mesh(), assets.cover.mesh())
    {
        return Err("cold reopen and live reload differ in flow or Flora".into());
    }
    let mut cold_link = Authoring::start(address, cold)?;
    let (state, _) = request(&mut cold_link, Command::ReadDitch)?;
    if state
        != (Response::DitchState {
            revision: 2,
            x_m: moved.x,
            z_m: moved.y,
        })
        || support(&cold_link, probe) != moved_height
    {
        return Err("Polymour could not read restored collision and authoring state".into());
    }
    drop(request);
    graphics
        .capture(viewport, CAPTURE_TIME)?
        .save(output.join("reloaded.png"))?;
    let receipt = format!(
        "adapter={} ({:?})\nframes={frames}\nsaved_tick={}\nlive_revision=4\nreopened_revision=2\nditch_support_m={original_height:.5} -> {moved_height:.5}\nroad_stations_unchanged={}\nNeptune_receiver={receiver:?}\nfirst_reopened_runoff_m3={accepted_m3:.9}\nFlora_slots_changed={}\n",
        graphics.adapter().name,
        graphics.adapter().backend,
        saved.creek.tick,
        road_route.len(),
        ditch_edit.changed_plants
    );
    std::fs::write(output.join("verification.txt"), &receipt)?;
    print!("{receipt}");
    Ok(())
}

pub(super) fn mesh_eq(a: &Mesh, b: &Mesh) -> bool {
    a.indices == b.indices
        && bytemuck::cast_slice::<_, u8>(&a.vertices) == bytemuck::cast_slice::<_, u8>(&b.vertices)
}
