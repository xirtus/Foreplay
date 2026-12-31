// SPDX-License-Identifier: MPL-2.0

use std::error::Error;
use std::net::SocketAddr;
use std::path::Path;

use bevy_math::{Vec2, Vec3Swizzles};

use super::{CAPTURE_TIME, Command, Response, request_in, support};
use crate::rainline::{
    World,
    checkpoint::Checkpoint,
    graphics::{Graphics, cave_view},
    live_cave::LiveCave,
    live_reach::{Authoring, Publication, ReachChange},
    road,
};

pub(crate) fn run_cave(output: &Path) -> Result<(), Box<dyn Error>> {
    std::fs::create_dir_all(output)?;
    let path = output.join("rainline-cave-project.json");
    if path.try_exists()? {
        return Err(
            "cave replay requires an output directory without rainline-cave-project.json".into(),
        );
    }
    let mut world = World::live_project(&path)?;
    let mut renderer = Graphics::offscreen(&world, 800, 500)?;
    let initial = world.reach.take().ok_or("Rainline live reach is missing")?;
    let original = initial.cave().clone();
    let original_walk = original.terrain.verify_traverse()?;
    let port = SocketAddr::from(([127, 0, 0, 1], 0));
    let viewport = cave_view();
    let mut link = Authoring::start(port, initial)?;
    let road_route = road::route()?;
    let road_supports: Vec<_> = road_route
        .iter()
        .map(|point| support(&link, point.xz()))
        .collect();
    let before_frame = renderer.capture(viewport, CAPTURE_TIME)?;
    before_frame.save(output.join("before.png"))?;
    let mut frames = 1;
    let mut moved_frame = None;
    let (read, _) = request_in(&mut link, Command::ReadCavePortal, viewport, |_| Ok(()))?;
    let from = LiveCave::original_xz();
    let to = from + LiveCave::EDIT_OFFSET_XZ;
    if read != portal_state(0, from) {
        return Err(format!("unexpected Polymour portal state {read:?}").into());
    }

    let (response, publication) =
        request_in(&mut link, move_portal(0, to), viewport, |publication| {
            if let Some(update) = publication {
                renderer.publish_reach(update);
            }
            let frame = renderer.capture(viewport, CAPTURE_TIME)?;
            if publication.is_some() {
                moved_frame = Some(frame);
            }
            frames += 1;
            Ok(())
        })?;
    let Some(Publication {
        change: ReachChange::CavePortal(edit),
        water,
        ..
    }) = publication
    else {
        return Err(format!("cave edit did not publish: {response:?}").into());
    };
    if response != portal_state(1, to) {
        return Err(format!("unexpected published portal state {response:?}").into());
    }
    let terrain = &edit.assets.terrain;
    let moved_walk = terrain.verify_traverse()?;
    let occupied_eye = terrain.edit_overlap_witness(&original.terrain).ok_or(
        "no clear capsule position in the changed portal would be enclosed by the reverse edit",
    )?;
    let probe = occupied_eye.xz();
    let old_support = original
        .terrain
        .top_support(probe)
        .ok_or("missing original portal support")?
        .position
        .y;
    let new_support = terrain
        .top_support(probe)
        .ok_or("missing moved portal support")?
        .position
        .y;
    if terrain.recipe().passages[0].waypoints_m.last() != Some(&terrain.portal().to_array()) {
        return Err("published portal differs from the anchor recipe".into());
    }
    if original_walk
        .support_triangles
        .iter()
        .any(|&count| count == 0)
        || moved_walk.support_triangles.iter().any(|&count| count == 0)
        || road_route
            .iter()
            .zip(&road_supports)
            .any(|(point, &height)| support(&link, point.xz()) != height)
    {
        return Err("cave edit lost a tile or changed the Causeway road".into());
    }
    let affected = original
        .cover
        .affected_plant_ids(&original.terrain, terrain);
    let new_states = edit.assets.cover.states();
    if edit.changed_plants == 0
        || original
            .cover
            .states()
            .iter()
            .zip(new_states)
            .any(|(old, new)| old != new && !affected.contains(&old.id))
    {
        return Err("portal Flora changed outside its dirty footprint or did not recook".into());
    }
    let flow = &edit.water;
    let crate::rainline::water::CaveWaterReceipts::Single {
        original: original_flow,
        redirected,
    } = &flow.receipts
    else {
        return Err("built-in Rainline fixture did not publish its single cave reach".into());
    };
    if original_flow.outlet_cell == redirected.outlet_cell
        || redirected.discharged_m3 <= 0.0
        || redirected.receiver_after_m <= redirected.receiver_before_m
        || redirected.balance_error_m3.abs() > 1e-5
        || flow.changed_surface_faces == 0
        || flow.changed_cave_faces == 0
        || redirected.moving_faces == 0
        || edit.ticks_during_cook == 0
        || original_flow.tick != redirected.tick
    {
        return Err(format!(
            "cave water did not reroute and conserve a running tick: old={:?}, new={:?}, surface_faces={}, cave_faces={}, ticks_during_cook={}",
            original_flow, redirected, flow.changed_surface_faces, flow.changed_cave_faces, edit.ticks_during_cook,
        ).into());
    }

    let after_frame = moved_frame.ok_or("cave edit did not submit a frame")?;
    let changed_pixels = before_frame
        .pixels()
        .zip(after_frame.pixels())
        .filter(|(a, b)| (0..3).any(|channel| a[channel].abs_diff(b[channel]) >= 12))
        .count();
    if changed_pixels < 50 {
        return Err(
            format!("cave publication changed only {changed_pixels} rendered pixels").into(),
        );
    }
    after_frame.save(output.join("moved.png"))?;

    let (stale, unpublished) = request_in(&mut link, move_portal(0, from), viewport, |_| Ok(()))?;
    if !matches!(stale, Response::Rejected { .. }) || unpublished.is_some() {
        return Err("a stale cave command modified the reach".into());
    }
    let (invalid, unpublished) = request_in(
        &mut link,
        move_portal(1, Vec2::new(25.0, 30.0)),
        viewport,
        |_| Ok(()),
    )?;
    if !matches!(invalid, Response::Rejected { .. })
        || unpublished.is_some()
        || link.revision() != 1
    {
        return Err("a cave command outside the authored region modified the reach".into());
    }
    let occupied_view = crate::rainline::View {
        eye: occupied_eye,
        ..viewport
    };
    let (occupied, unpublished) =
        request_in(&mut link, move_portal(1, from), occupied_view, |_| Ok(()))?;
    if !matches!(&occupied, Response::Rejected { reason } if reason.contains("overlap"))
        || unpublished.is_some()
        || link.revision() != 1
    {
        return Err(format!("reverse edit would enclose the live capsule: {occupied:?}").into());
    }
    let (saved, _) = request_in(
        &mut link,
        Command::SaveProject {
            expected_revision: 1,
        },
        viewport,
        |_| Ok(()),
    )?;
    let file = Checkpoint::read(&path)?;
    if !matches!(
        saved,
        Response::ProjectState {
            saved_revision: Some(1),
            ..
        }
    ) || file.cave_portal_xz_m != Some(to.to_array())
    {
        return Err("Polymour did not save the edited cave portal".into());
    }
    let mut draw = |publication: Option<&Publication>| -> Result<(), Box<dyn Error>> {
        if let Some(update) = publication {
            renderer.publish_reach(update);
        }
        renderer.capture(viewport, CAPTURE_TIME)?;
        frames += 1;
        Ok(())
    };
    let (reverse, _) = request_in(&mut link, move_portal(1, from), viewport, &mut draw)?;
    if reverse != portal_state(2, from) {
        return Err(format!("unoccupied reverse edit did not publish: {reverse:?}").into());
    }
    let (reload, publication) = request_in(
        &mut link,
        Command::ReloadProject {
            expected_revision: 2,
        },
        viewport,
        &mut draw,
    )?;
    let Some(Publication {
        change: ReachChange::Reload(reloaded_assets),
        water: reloaded_water,
        ..
    }) = publication
    else {
        return Err(format!("live cave project reload did not publish: {reload:?}").into());
    };
    if !matches!(
        reload,
        Response::ProjectState {
            revision: 3,
            saved_revision: Some(1),
            ..
        }
    ) || reloaded_assets.cave.terrain.portal().xz() != to
        || reloaded_assets.cave.cover.states() != new_states
    {
        return Err("live reload did not restore the saved portal and recooked Flora".into());
    }
    let reopened = World::live_project(&path)?;
    let reach = reopened
        .reach
        .as_ref()
        .ok_or("reopened Rainline reach is missing")?;
    reach.verify_restored_water(&file)?;
    if reloaded_water.indices != reopened.water.indices
        || bytemuck::cast_slice::<_, u8>(&reloaded_water.vertices)
            != bytemuck::cast_slice::<_, u8>(&reopened.water.vertices)
        || reach.cave().terrain.portal().xz() != to
        || reach.cave().cover.states() != new_states
        || reach
            .cave()
            .terrain
            .top_support(probe)
            .map(|hit| hit.position.y)
            != Some(new_support)
    {
        return Err("reopened cave differs in portal, collision, or Flora".into());
    }

    let receipt = format!(
        "adapter={} ({:?})\nframes={frames}\nchanged_pixels={changed_pixels}\nportal={from:?} -> {to:?}\ncollision_probe={probe:?} ({old_support:.3} -> {new_support:.3} m)\nold_traverse={original_walk:?}\nnew_traverse={moved_walk:?}\nroad_stations_unchanged={}\nFlora_slots_changed={} ({} affected candidates)\nNeptune_surface_outlet={:?} -> {:?}\nNeptune_discharge_m3={:.9} -> {:.9}\nNeptune_cave_balance_error_m3={:+.9}\nNeptune_surface_balance_error_m3={:+.9}\nchanged_surface_faces={}\nchanged_cave_faces={}\nmax_cave_flux_delta_m2_s={:.9}\nNeptune_ticks_during_geometry_cook={}\nNeptune_render_triangles={}\nsaved_tick={}\n",
        renderer.adapter().name,
        renderer.adapter().backend,
        road_route.len(),
        edit.changed_plants,
        affected.len(),
        original_flow.outlet_cell,
        redirected.outlet_cell,
        original_flow.discharged_m3,
        redirected.discharged_m3,
        redirected.balance_error_m3,
        flow.surface_balance_error_m3,
        flow.changed_surface_faces,
        flow.changed_cave_faces,
        flow.max_cave_delta_m2_s,
        edit.ticks_during_cook,
        water.indices.len() / 3,
        file.creek.tick
    );
    let receipt =
        format!("{receipt}occupied_edit_rejected_at={occupied_eye:?}\nlive_reload_revision=3\n");
    let receipt = format!(
        "{receipt}old_traverse_x_m={:?}\nnew_traverse_x_m={:?}\nnew_seam_floor_m={:?}\nnew_seam_headroom_m={:?}\n",
        original_walk.completed_x_m,
        moved_walk.completed_x_m,
        moved_walk.seam_floor_m,
        moved_walk.seam_headroom_m
    );
    std::fs::write(output.join("verification.txt"), &receipt)?;
    print!("{receipt}");
    Ok(())
}

fn portal_state(revision: u64, p: Vec2) -> Response {
    Response::CavePortalState {
        revision,
        x_m: p.x,
        z_m: p.y,
    }
}

fn move_portal(expected_revision: u64, p: Vec2) -> Command {
    Command::MoveCavePortal {
        expected_revision,
        x_m: p.x,
        z_m: p.y,
    }
}
