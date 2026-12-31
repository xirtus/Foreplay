// SPDX-License-Identifier: MPL-2.0

use std::error::Error;
use std::net::SocketAddr;
use std::path::Path;

use bevy_math::Vec3Swizzles;

use super::{CAPTURE_TIME, Command, Response, request_in, support};
use crate::rainline::{
    World,
    checkpoint::Checkpoint,
    graphics::{Graphics, cave_portal_view},
    live_cave::{CaveEndpoint, graph_proof_scene},
    live_reach::{Authoring, Publication, ReachChange},
    road,
    water::CaveWaterReceipts,
};

pub(crate) fn run_cave_scene(output: &Path) -> Result<(), Box<dyn Error>> {
    std::fs::create_dir_all(output)?;
    let fscn = output.join("three-tile-cave.fscn");
    let project = output.join("stacked-rainline.json");
    if fscn.try_exists()? || project.try_exists()? {
        return Err("FSCN cave replay requires an empty output directory".into());
    }
    let (scene, source, destination) = graph_proof_scene()?;
    std::fs::write(&fscn, scene.to_fscn_string())?;
    let mut world = World::live_cave_scene(&project, &fscn, source, 0, CaveEndpoint::End)?;
    let mut graphics = Graphics::offscreen(&world, 800, 500)?;
    let initial = world
        .reach
        .take()
        .ok_or("missing authored Rainline reach")?;
    let before = initial.cave().clone();
    let viewport = cave_portal_view(&before.terrain);
    let initial_path = before.navigation.verify(&before.terrain)?;
    if initial_path.tile_owners.len() < 3 {
        return Err(format!(
            "FSCN navigation did not traverse all three terrain tiles: {initial_path:?}"
        )
        .into());
    }
    let [lower, upper] = before.terrain.passages() else {
        return Err("FSCN replay needs two accepted passages".into());
    };
    let low_floor = lower.route[1];
    let high_floor = upper.route[1];
    if low_floor.xz().distance(high_floor.xz()) > 0.12 || high_floor.y - low_floor.y < 2.5 {
        return Err("FSCN proof passages do not overlap at distinct floor heights".into());
    }

    let mut link = Authoring::start(SocketAddr::from(([127, 0, 0, 1], 0)), initial)?;
    let road_route = road::route()?;
    let stations: Vec<_> = road_route.iter().map(|p| support(&link, p.xz())).collect();
    graphics
        .capture(viewport, CAPTURE_TIME)?
        .save(output.join("before.png"))?;

    let (initial_status, _) = request_in(&mut link, Command::ReadCavePath, viewport, |_| Ok(()))?;
    let (unconnected, _) = request_in(
        &mut link,
        Command::FindCavePath {
            from_floor_m: low_floor.to_array(),
            to_floor_m: high_floor.to_array(),
        },
        viewport,
        |_| Ok(()),
    )?;
    if !matches!(
        initial_status,
        Response::CavePathState {
            revision: 0,
            tiles: 3,
            ..
        }
    ) || !matches!(unconnected, Response::Rejected { .. })
    {
        return Err(format!("unexpected initial navigation or cross-floor shortcut: {initial_status:?}, {unconnected:?}").into());
    }

    let mut frames = 1;
    let (reply, published) = request_in(
        &mut link,
        Command::MoveCavePortal {
            expected_revision: 0,
            x_m: destination.x,
            z_m: destination.y,
        },
        viewport,
        |published| {
            if let Some(published) = published {
                graphics.publish_reach(published);
            }
            let frame = graphics.capture(viewport, CAPTURE_TIME)?;
            if published.is_some() {
                frame.save(output.join("moved.png"))?;
            }
            frames += 1;
            Ok(())
        },
    )?;
    let Some(Publication {
        change: ReachChange::CavePortal(edit),
        ..
    }) = published
    else {
        return Err(format!("Polymour move did not publish the FSCN graph: {reply:?}").into());
    };
    if reply
        != (Response::CavePortalState {
            revision: 1,
            x_m: destination.x,
            z_m: destination.y,
        })
    {
        return Err(format!("Polymour acknowledged the wrong portal: {reply:?}").into());
    }

    let moved = &edit.assets;
    let moved_path = moved.navigation.verify(&moved.terrain)?;
    let probe = moved
        .terrain
        .edit_overlap_witness(&before.terrain)
        .ok_or("no native collision contact changed at the selected portal")?
        .xz();
    let before_support = before
        .terrain
        .top_support(probe)
        .ok_or("missing original collision contact")?
        .position
        .y;
    let after_support = moved
        .terrain
        .top_support(probe)
        .ok_or("missing moved collision contact")?
        .position
        .y;
    if before_support == after_support
        || moved_path.exterior_portals[1]
            .xz()
            .distance(initial_path.exterior_portals[1].xz())
            < 0.35
        || moved_path.tile_owners != initial_path.tile_owners
        || moved.navigation.find_path(low_floor, high_floor).is_some()
        || moved.terrain.passages()[1].route != upper.route
        || road_route
            .iter()
            .zip(&stations)
            .any(|(point, &height)| support(&link, point.xz()) != height)
    {
        return Err("FSCN cave edit changed another passage, left stale navigation, or moved protected road support".into());
    }
    let dirty = before
        .cover
        .affected_plant_ids(&before.terrain, &moved.terrain);
    if edit.changed_plants == 0
        || before
            .cover
            .states()
            .iter()
            .zip(moved.cover.states())
            .any(|(a, b)| a != b && !dirty.contains(&a.id))
    {
        return Err("FSCN portal edit failed local Flora invalidation".into());
    }
    let (state, _) = request_in(&mut link, Command::ReadCavePath, viewport, |_| Ok(()))?;
    if !matches!(
        state,
        Response::CavePathState {
            revision: 1,
            tiles: 3,
            ..
        }
    ) {
        return Err(format!("Polymour did not see the new navigation revision: {state:?}").into());
    }

    let flow = &edit.water;
    let CaveWaterReceipts::Stacked {
        original,
        redirected,
        unchanged_layers,
        ..
    } = &flow.receipts
    else {
        return Err("FSCN replaced the stacked Neptune graph with a single cave grid".into());
    };
    let old_lower = original
        .routes
        .iter()
        .find(|r| r.id.source == source && r.id.passage == 0);
    let new_lower = redirected
        .routes
        .iter()
        .find(|r| r.id.source == source && r.id.passage == 0);
    let unchanged_upper = redirected
        .routes
        .iter()
        .find(|r| r.id.source == source && r.id.passage == 1);
    let (Some(old_lower), Some(new_lower), Some(unchanged_upper)) =
        (old_lower, new_lower, unchanged_upper)
    else {
        return Err(
            format!("FSCN did not retain both independent water layers: {redirected:?}").into(),
        );
    };
    if old_lower.surface_cell.is_none()
        || new_lower.surface_cell.is_none()
        || old_lower.surface_cell == new_lower.surface_cell
        || new_lower.transferred_m3 <= 0.0
        || new_lower.receiver_after_m <= new_lower.receiver_before_m
        || unchanged_upper.moving_faces == 0
        || *unchanged_layers != 1
        || flow.changed_cave_faces == 0
        || flow.changed_surface_faces == 0
        || redirected.tick != original.tick
        || redirected.balance_error_m3.abs() > 1e-5
        || edit.ticks_during_cook == 0
    {
        return Err(format!("stacked Neptune portal handoff failed: old={original:?}, new={redirected:?}, unchanged_layers={unchanged_layers}, ticks_during_cook={}", edit.ticks_during_cook).into());
    }

    let (saved, _) = request_in(
        &mut link,
        Command::SaveProject {
            expected_revision: 1,
        },
        viewport,
        |_| Ok(()),
    )?;
    if !matches!(
        saved,
        Response::ProjectState {
            saved_revision: Some(1),
            ..
        }
    ) {
        return Err(format!("FSCN cave project save failed: {saved:?}").into());
    }
    let persisted = Checkpoint::read(&project)?;
    let reopened = World::live_cave_scene(&project, &fscn, source, 0, CaveEndpoint::End)?;
    let restored = reopened
        .reach
        .as_ref()
        .ok_or("missing reopened authored cave reach")?;
    restored.verify_restored_water(&persisted)?;
    if restored.cave().terrain.portal() != moved.terrain.portal()
        || restored.cave().navigation.portal_path() != moved.navigation.portal_path()
        || restored.cave().cover.states() != moved.cover.states()
    {
        return Err(
            "FSCN project reopen changed the accepted collision, navigation, or Flora".into(),
        );
    }

    let receipt = format!(
        "adapter={} ({:?})\nframes={frames}\nsource={source:?}\nFSCN_tiles={}\nFSCN_passages=2\ncollision_probe={probe:?} ({before_support:.3} -> {after_support:.3} m)\nnav_waypoints={} -> {}\nnav_new_exterior={:?}\nnav_cross_layer_shortcut=rejected\nroad_stations_unchanged={}\nFlora_slots_changed={}\nstacked_receiver={:?} -> {:?}\nredirected_discharge_m3={:.9}\nupper_layer_moving_faces={}\nunchanged_layers={unchanged_layers}\nchanged_surface_faces={}\nchanged_cave_faces={}\nstacked_balance_error_m3={:+.9}\nNeptune_ticks_during_cook={}\nreopen=match\n",
        graphics.adapter().name,
        graphics.adapter().backend,
        moved_path.tile_owners.len(),
        initial_path.waypoints,
        moved_path.waypoints,
        moved_path.exterior_portals,
        road_route.len(),
        edit.changed_plants,
        old_lower.surface_cell,
        new_lower.surface_cell,
        new_lower.transferred_m3,
        unchanged_upper.moving_faces,
        flow.changed_surface_faces,
        flow.changed_cave_faces,
        redirected.balance_error_m3,
        edit.ticks_during_cook
    );
    std::fs::write(output.join("verification.txt"), &receipt)?;
    print!("{receipt}");
    Ok(())
}
