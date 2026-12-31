// SPDX-License-Identifier: MPL-2.0

use std::{
    collections::BTreeMap, error::Error, net::SocketAddr, path::Path, sync::Arc, time::Instant,
};

use bevy_math::{Vec2, Vec3Swizzles};
use foreplay_ir::{EditorCommand, IrValue};
use foreplay_polyamour::RainlineCavePortalId;

use super::{CAPTURE_TIME, Command, Response, TIMEOUT, request_in, support};
use crate::rainline::{
    View, World,
    checkpoint::Checkpoint,
    graphics::{Graphics, cave_portal_view},
    live_cave::{CaveEndpoint, LiveCave, split_proof_scene},
    live_reach::{Authoring, Publication, ReachChange},
    road,
    water::{CaveWaterReceipts, PRESSURE_PROPERTY},
};

pub(crate) fn run_cave_pressure(output: &Path) -> Result<(), Box<dyn Error>> {
    std::fs::create_dir_all(output)?;
    let fscn = output.join("pressurized-split.fscn");
    let project = output.join("pressurized-rainline.json");
    if fscn.try_exists()? || project.try_exists()? {
        return Err("pressure replay requires an empty output directory".into());
    }
    let (mut scene, source) = split_proof_scene()?;
    EditorCommand::SetProperty {
        node_id: source,
        key: PRESSURE_PROPERTY.into(),
        old_value: None,
        new_value: Some(IrValue::Map(BTreeMap::from([(
            "0".into(),
            IrValue::F64(0.55),
        )]))),
    }
    .apply(&mut scene)?;
    std::fs::write(&fscn, scene.to_fscn_string())?;
    let mut world = World::live_cave_scene(&project, &fscn, source, 1, CaveEndpoint::End)?;
    let initial = world.reach.take().ok_or("missing pressure reach")?;
    let initial_pressure = initial
        .cave_pressure_stats()
        .ok_or("missing stacked pressure")?;
    if initial_pressure.storage_m3 <= 0.0 || initial_pressure.max_head_m <= 0.0 {
        return Err(format!(
            "authored pressure did not initialize against the native crown: {initial_pressure:?}"
        )
        .into());
    }
    let initial_cave = initial.cave().clone();
    let viewport = cave_portal_view(&initial_cave.terrain);
    // The renderer needs the startup cave meshes even though Authoring subsequently owns them.
    world.reach = Some(initial);
    let mut graphics = Graphics::offscreen(&world, 800, 500)?;
    graphics
        .capture(viewport, CAPTURE_TIME)?
        .save(output.join("before.png"))?;
    let initial = world
        .reach
        .take()
        .ok_or("missing pressure reach after renderer setup")?;
    let mut link = Authoring::start(SocketAddr::from(([127, 0, 0, 1], 0)), initial)?;
    let source_id = |passage| RainlineCavePortalId {
        source: source.index,
        generation: source.generation.get(),
        passage,
        end: true,
    };
    let west = source_id(1);
    let east = source_id(2);
    let original_east = Vec2::new(4.62, 44.58);
    let new_west = Vec2::new(4.62, 42.04);
    let new_east = original_east + Vec2::Y * 0.56;
    let road_route = road::route()?;
    let road_before: Vec<_> = road_route
        .iter()
        .map(|point| support(&link, point.xz()))
        .collect();
    let (page, _) = request_in(
        &mut link,
        Command::ReadCavePortals { offset: 2 },
        viewport,
        |_| Ok(()),
    )?;
    if !matches!(page, Response::CavePortals { revision: 0, total: 6, selected, ref portals, .. }
        if selected == west && portals.iter().any(|portal| portal.id == west && portal.surface_open))
    {
        return Err(
            format!("Polymour could not enumerate the authored split portals: {page:?}").into(),
        );
    }

    let mut drive = |link: &mut Authoring, command, view: View, capture: Option<&Path>| {
        request_in(link, command, view, |update| {
            if let Some(update) = update {
                graphics.publish_reach(update);
            }
            let frame = graphics.capture(view, CAPTURE_TIME)?;
            if update.is_some()
                && let Some(path) = capture
            {
                frame.save(path)?;
            }
            Ok(())
        })
    };
    let (reply, publication) = drive(
        &mut link,
        move_portal(0, west, new_west),
        viewport,
        Some(&output.join("west-edited.png")),
    )?;
    check_pose(&reply, 1, west, new_west)?;
    let Some(Publication {
        change: ReachChange::CavePortal(west_edit),
        ..
    }) = publication
    else {
        return Err("west portal move did not publish".into());
    };
    let west_flow = flow_check(&west_edit, 1, SurfaceTransfer::TailwaterBlocked)?;
    let west_height_delta = contact_delta(&initial_cave.terrain, &west_edit.assets.terrain);

    let (reply, publication) = drive(
        &mut link,
        Command::SelectCavePortal {
            expected_revision: 1,
            id: east,
        },
        viewport,
        None,
    )?;
    check_pose(&reply, 2, east, original_east)?;
    let Some(Publication {
        change: ReachChange::CaveSelected(east_selection),
        water,
        ..
    }) = publication
    else {
        return Err("selection did not reach a live presentation boundary".into());
    };
    if !east_selection
        .terrain
        .shares_geometry(&west_edit.assets.terrain)
        || !Arc::ptr_eq(&east_selection.cover, &west_edit.assets.cover)
        || !east_selection
            .navigation
            .shares_topology(&west_edit.assets.navigation)
        || !water.indices.is_empty()
    {
        return Err("selecting a portal replaced collision, Flora, or water buffers".into());
    }
    let (nav, _) = request_in(&mut link, Command::ReadCavePath, viewport, |_| Ok(()))?;
    if !matches!(nav, Response::CavePathState { revision: 2, waypoints, .. } if waypoints > 1) {
        return Err(format!("selection did not publish the east walking route: {nav:?}").into());
    }
    let east_view = cave_portal_view(&east_selection.terrain);
    let (reply, publication) = drive(
        &mut link,
        move_portal(2, east, new_east),
        east_view,
        Some(&output.join("east-edited.png")),
    )?;
    check_pose(&reply, 3, east, new_east)?;
    let Some(Publication {
        change: ReachChange::CavePortal(east_edit),
        ..
    }) = publication
    else {
        return Err("east portal move did not publish".into());
    };
    let east_flow = flow_check(&east_edit, 2, SurfaceTransfer::Discharging)?;
    let east_height_delta = contact_delta(&east_selection.terrain, &east_edit.assets.terrain);
    let east_path = east_edit
        .assets
        .navigation
        .walk_selected(&east_edit.assets.terrain)?;
    if east_path
        .points
        .last()
        .map(|p| p.xz())
        .is_none_or(|p| p.distance(new_east) > 1.5)
        || east_selection.navigation.portal_path() == Some(east_path)
    {
        return Err("east walking route did not follow the new portal".into());
    }
    for (before, after) in road_before.iter().zip(&road_route) {
        if *before != support(&link, after.xz()) {
            return Err("portal edit changed protected road support".into());
        }
    }

    let (reply, back) = drive(
        &mut link,
        Command::SelectCavePortal {
            expected_revision: 3,
            id: west,
        },
        viewport,
        None,
    )?;
    check_pose(&reply, 4, west, new_west)?;
    let Some(Publication {
        change: ReachChange::CaveSelected(back),
        ..
    }) = back
    else {
        return Err("return to west portal did not publish".into());
    };
    let west_path = back.navigation.walk_selected(&back.terrain)?;
    if west_path
        .points
        .last()
        .map(|p| p.xz())
        .is_none_or(|p| p.distance(new_west) > 1.5)
        || !back.terrain.shares_geometry(&east_edit.assets.terrain)
    {
        return Err("return to the west portal lost its edit or replaced geometry".into());
    }
    let peak_pressure = link.peak_pressure_head_m();
    if west_height_delta < 0.035
        || east_height_delta < 0.035
        || west_edit.changed_plants == 0
        || east_edit.changed_plants == 0
        || west_edit.ticks_during_cook == 0
        || east_edit.ticks_during_cook == 0
        || peak_pressure <= 0.05
    {
        return Err(format!(
            "live gates missed collision, Flora, water advancement, or pressure: contact={west_height_delta:.4},{east_height_delta:.4}; Flora={},{}; ticks={},{}; pressure={},{}, peak={peak_pressure:.6}",
            west_edit.changed_plants, east_edit.changed_plants, west_edit.ticks_during_cook,
            east_edit.ticks_during_cook, west_flow.pressure_head_m, east_flow.pressure_head_m,
        ).into());
    }
    let (saved, _) = request_in(
        &mut link,
        Command::SaveProject {
            expected_revision: 4,
        },
        viewport,
        |_| Ok(()),
    )?;
    if !matches!(
        saved,
        Response::ProjectState {
            saved_revision: Some(4),
            ..
        }
    ) {
        return Err(format!("pressure project save failed: {saved:?}").into());
    }
    let saved = Checkpoint::read(&project)?;
    let (reply, _) = drive(
        &mut link,
        Command::SelectCavePortal {
            expected_revision: 4,
            id: east,
        },
        east_view,
        None,
    )?;
    check_pose(&reply, 5, east, new_east)?;
    let (reply, _) = drive(
        &mut link,
        move_portal(5, east, original_east),
        east_view,
        None,
    )?;
    check_pose(&reply, 6, east, original_east)?;
    let (reload, update) = drive(
        &mut link,
        Command::ReloadProject {
            expected_revision: 6,
        },
        viewport,
        None,
    )?;
    let Some(Publication {
        change: ReachChange::Reload(reloaded),
        ..
    }) = update
    else {
        return Err(format!("saved split did not reload in the running player: {reload:?}").into());
    };
    if !matches!(
        reload,
        Response::ProjectState {
            revision: 7,
            saved_revision: Some(4),
            ..
        }
    ) || reloaded.cave.terrain.portal().xz() != new_west
        || reloaded.cave.terrain.endpoint_edits() != back.terrain.endpoint_edits()
        || reloaded.cave.navigation.portal_path() != Some(west_path)
    {
        return Err("live reload did not retain both original saved moves and navigation".into());
    }
    let deadline = Instant::now() + TIMEOUT;
    let ticks_after_reload = loop {
        if Instant::now() >= deadline {
            return Err("Neptune did not keep stepping after the live reload".into());
        }
        let ticks = if let Some(update) = link.refreshed_water() {
            graphics.publish_water(&update.mesh, &update.lips, &update.bank_film);
            update.tick.saturating_sub(saved.creek.tick)
        } else {
            0
        };
        graphics.capture(viewport, CAPTURE_TIME)?;
        if ticks >= 12 {
            break ticks;
        }
    };
    let reopened = World::live_cave_scene(&project, &fscn, source, 2, CaveEndpoint::End)?;
    let reach = reopened
        .reach
        .as_ref()
        .ok_or("missing reopened pressure reach")?;
    reach.verify_restored_water(&saved)?;
    if reach.cave().terrain.portal().xz() != new_west
        || reach.cave().terrain.endpoint_edits() != back.terrain.endpoint_edits()
        || reach.cave().cover.states() != back.cover.states()
        || reach.cave().navigation.portal_path() != Some(west_path)
    {
        return Err("reopened project did not retain both portal edits, navigation, Flora and active selection".into());
    }
    let receipt = format!(
        "adapter={} ({:?})
FSCN_portals=6
staged_revisions=1,2,3,4,5,6,7
collision_delta_m={west_height_delta:.6},{east_height_delta:.6}
Flora_slots_changed={},{}
nav_waypoints_west={}
nav_waypoints_east={}
road_stations_unchanged={}
west_edit_branch_transfer_m3={:.9},{:.9}
east_edit_branch_transfer_m3={:.9},{:.9}
west_surface_cells={:?}->{:?}
east_surface_cells={:?}->{:?}
west_surface_discharge_m3={:.9}->{:.9}
east_surface_discharge_m3={:.9}->{:.9}
initial_pressure_storage_m3={:.9}
max_pressure_head_m={:.6},{:.6}
peak_running_pressure_head_m={peak_pressure:.6}
Neptune_ticks_during_cook={},{}
Neptune_ticks_after_live_reload={ticks_after_reload}
selection_reused_geometry_flora_and_nav_topology=true
live_reload_preserved_both_portal_edits=true
reopened_portal_overrides=2
",
        graphics.adapter().name,
        graphics.adapter().backend,
        west_edit.changed_plants,
        east_edit.changed_plants,
        west_path.points.len(),
        east_path.points.len(),
        road_route.len(),
        west_flow.branch_m3[0],
        west_flow.branch_m3[1],
        east_flow.branch_m3[0],
        east_flow.branch_m3[1],
        west_flow.surface_cells[0],
        west_flow.surface_cells[1],
        east_flow.surface_cells[0],
        east_flow.surface_cells[1],
        west_flow.surface_m3[0],
        west_flow.surface_m3[1],
        east_flow.surface_m3[0],
        east_flow.surface_m3[1],
        initial_pressure.storage_m3,
        west_flow.pressure_head_m,
        east_flow.pressure_head_m,
        west_edit.ticks_during_cook,
        east_edit.ticks_during_cook,
    );
    std::fs::write(output.join("verification.txt"), &receipt)?;
    print!("{receipt}");
    Ok(())
}

fn move_portal(expected_revision: u64, id: RainlineCavePortalId, position: Vec2) -> Command {
    Command::MoveSelectedCavePortal {
        expected_revision,
        id,
        x_m: position.x,
        z_m: position.y,
    }
}

fn check_pose(
    reply: &Response,
    revision: u64,
    id: RainlineCavePortalId,
    position: Vec2,
) -> Result<(), Box<dyn Error>> {
    if matches!(reply, Response::CavePortalSelected { revision: rev, portal }
        if *rev == revision && portal.id == id && portal.xz_m == position.to_array())
    {
        Ok(())
    } else {
        Err(format!("unexpected portal reply {reply:?}").into())
    }
}

fn contact_delta(before: &LiveCave, after: &LiveCave) -> f32 {
    let portal = after.portal().xz();
    (0..20)
        .flat_map(|x| (-16..=16).map(move |z| portal + Vec2::new(x as f32, z as f32) * 0.20))
        .filter_map(|p| {
            Some((before.top_support(p)?.position.y - after.top_support(p)?.position.y).abs())
        })
        .fold(0.0, f32::max)
}

enum SurfaceTransfer {
    TailwaterBlocked,
    Discharging,
}

struct LiveFlowReceipt {
    branch_m3: [f64; 2],
    surface_cells: [[u32; 2]; 2],
    surface_m3: [f64; 2],
    pressure_head_m: f32,
}

fn flow_check(
    edit: &crate::rainline::live_reach::CaveUpdate,
    moved_passage: usize,
    expected: SurfaceTransfer,
) -> Result<LiveFlowReceipt, Box<dyn Error>> {
    let CaveWaterReceipts::Stacked {
        original,
        redirected,
        pressure,
        ..
    } = &edit.water.receipts
    else {
        return Err("split did not publish a stacked water receipt".into());
    };
    let old = original
        .routes
        .iter()
        .find(|r| r.id.passage == moved_passage)
        .ok_or("original outfall missing")?;
    let new = redirected
        .routes
        .iter()
        .find(|r| r.id.passage == moved_passage)
        .ok_or("edited outfall missing")?;
    let donor = redirected
        .routes
        .iter()
        .find(|r| r.id.passage == 0)
        .ok_or("split donor missing")?;
    let old_cell = old.surface_cell.ok_or("original outlet misses the creek")?;
    let new_cell = new.surface_cell.ok_or("moved outlet misses the creek")?;
    let expected_surface_transfer = match expected {
        SurfaceTransfer::TailwaterBlocked => {
            new.transferred_m3 == 0.0
                && new.receiver_after_m == new.receiver_before_m
                && new.receiver_before_m > old.receiver_before_m
        }
        SurfaceTransfer::Discharging => {
            new.transferred_m3 > 0.0 && new.receiver_after_m > new.receiver_before_m
        }
    };
    if old_cell == new_cell
        || old.transferred_m3 <= 0.0
        || !expected_surface_transfer
        || edit.water.changed_surface_faces == 0
        || donor.branches.len() != 2
        || donor
            .branches
            .iter()
            .any(|branch| branch.transferred_m3 <= 0.0)
        || redirected.balance_error_m3.abs() > 1e-5
        || edit.water.changed_cave_faces == 0
    {
        return Err(format!("live split failed to reroute the selected surface outlet: old={old:?}, new={new:?}, donor={donor:?}, pressure={pressure:?}").into());
    }
    Ok(LiveFlowReceipt {
        branch_m3: [
            donor.branches[0].transferred_m3,
            donor.branches[1].transferred_m3,
        ],
        surface_cells: [old_cell, new_cell],
        surface_m3: [old.transferred_m3, new.transferred_m3],
        pressure_head_m: pressure.max_head_m,
    })
}
