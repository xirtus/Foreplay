// SPDX-License-Identifier: MPL-2.0

use std::{error::Error, fs, net::SocketAddr, path::Path};

use bevy_math::{Vec2, Vec3, Vec3Swizzles};
use foreplay_ir::rainline_bank::{RainlineBankPin, RainlineBankRecipe, RainlineBankSculpt};
use foreplay_render::PerspectiveCamera3D;
use serde_json::json;

use super::{
    Command, Response,
    ditch::{ditch_state, move_ditch},
    drive_request,
    motion::{FPS, FRAME_PERIOD, SIZE, Take},
    project::mesh_eq,
    request_in, support,
};
use crate::rainline::{
    View, World,
    checkpoint::Checkpoint,
    flora::DitchCover,
    graphics::{Graphics, ditch_view},
    live_reach::{Authoring, Publication, ReachChange},
    road::{self, LiveDitch},
};

const STROKE: RainlineBankSculpt = RainlineBankSculpt {
    center_xz_m: [-2.0, 24.3],
    radius_m: 0.65,
    depth_m: 0.28,
};

fn fixture_recipe(ditch: &LiveDitch, cover: &DitchCover) -> Result<RainlineBankRecipe, String> {
    let mut recipe = RainlineBankRecipe {
        sculpt: Some(STROKE),
        ..RainlineBankRecipe::default()
    };
    let sculpted = ditch.with_bank_recipe(recipe)?;
    let shifted = sculpted.edited_to(LiveDitch::original_xz() + LiveDitch::EDIT_OFFSET_XZ)?;
    let center = Vec2::from_array(STROKE.center_xz_m);
    let mut visible: Vec<_> = cover
        .states()
        .iter()
        .filter(|plant| plant.blades > 0)
        .collect();
    visible.sort_by(|a, b| {
        a.root
            .xz()
            .distance_squared(center)
            .total_cmp(&b.root.xz().distance_squared(center))
    });
    let mut pins = visible.into_iter().filter_map(|plant| {
        let xz = plant.root.xz() + Vec2::new(0.08, 0.045);
        (sculpted.allows_pin(xz) && shifted.allows_pin(xz)).then_some(RainlineBankPin {
            slot: plant.id as u16,
            root_xz_m: xz.to_array(),
        })
    });
    for pin in recipe.pins.iter_mut().take(2) {
        *pin = Some(
            pins.next()
                .ok_or("no visible bank plant could be pinned in both cooks")?,
        );
    }
    Ok(recipe)
}

fn pinned_roots(
    recipe: &RainlineBankRecipe,
    ditch: &LiveDitch,
    cover: &DitchCover,
) -> Result<Vec<[f32; 3]>, String> {
    recipe
        .pins
        .iter()
        .flatten()
        .map(|pin| {
            let state = cover
                .states()
                .iter()
                .find(|plant| plant.id == pin.slot as usize)
                .ok_or_else(|| format!("bank pin {} lost its placement ID", pin.slot))?;
            let xz = Vec2::from_array(pin.root_xz_m);
            let surface = ditch
                .height_at(xz)
                .ok_or("bank pin lost its support triangle")?;
            if state.root.xz() != xz || state.blades == 0 || (state.root.y - surface).abs() > 1e-5 {
                return Err(format!(
                    "bank pin {} lost its authored location or support",
                    pin.slot
                ));
            }
            Ok(state.root.to_array())
        })
        .collect()
}

fn bank_pixels(
    view: View,
    ditch: &LiveDitch,
    roots: &[[f32; 3]],
) -> Result<serde_json::Value, String> {
    let mut camera = PerspectiveCamera3D::new(view.eye, view.fov, SIZE[0] as f32 / SIZE[1] as f32);
    camera.look_at(view.target, Vec3::Y);
    let projection = camera.view_projection_matrix();
    let project = |position: Vec3| {
        let clip = projection * position.extend(1.0);
        if !clip.is_finite() || clip.w <= 0.0 {
            return Err("bank proof leaves its capture camera".to_owned());
        }
        Ok([
            (0.5 + clip.x / clip.w * 0.5) * SIZE[0] as f32,
            (0.5 - clip.y / clip.w * 0.5) * SIZE[1] as f32,
        ])
    };
    let brush = Vec2::from_array(STROKE.center_xz_m);
    let brush_y = ditch
        .height_at(brush)
        .ok_or("no mesh below the sculpt probe")?;
    let roots: Vec<_> = roots
        .iter()
        .copied()
        .map(Vec3::from_array)
        .map(project)
        .collect::<Result<_, _>>()?;
    let outline: Vec<_> = (0..32)
        .map(|i| {
            let t = i as f32 / 32.0 * std::f32::consts::TAU;
            let point = brush + Vec2::new(t.cos(), t.sin()) * STROKE.radius_m;
            let y = ditch
                .height_at(point)
                .ok_or("no mesh below the sculpt outline")?;
            project(Vec3::new(point.x, y, point.y))
        })
        .collect::<Result<_, _>>()?;
    Ok(json!({
        "brush": project(Vec3::new(brush.x, brush_y, brush.y))?,
        "brush_outline": outline,
        "pins": roots,
    }))
}

pub(crate) fn run_bank_motion(output: &Path) -> Result<(), Box<dyn Error>> {
    fs::create_dir_all(output)?;
    let path = output.join("rainline-project.json");
    if path.try_exists()? {
        return Err("live bank motion requires a new project output directory".into());
    }
    fs::create_dir(output.join("frames"))?;

    let address = SocketAddr::from(([127, 0, 0, 1], 0));
    let view = ditch_view();
    let mut world = World::live_project(&path)?;
    let mut graphics = Graphics::offscreen(&world, SIZE[0], SIZE[1])?;
    let initial = world
        .reach
        .take()
        .ok_or("bank capture requires a live reach")?;
    let recipe = fixture_recipe(initial.ditch(), initial.ditch_cover())?;
    let destination = LiveDitch::original_xz() + LiveDitch::EDIT_OFFSET_XZ;
    let plain_shifted = initial.ditch().edited_to(destination)?;
    let probe = Vec2::from_array(STROKE.center_xz_m);
    let plain_curve_height = plain_shifted
        .height_at(probe)
        .ok_or("no mesh below the curve probe")?;
    let road_stations = road::route()?;
    let road_probe = road_stations
        .iter()
        .map(|point| point.xz())
        .min_by(|a, b| {
            a.distance_squared(probe)
                .total_cmp(&b.distance_squared(probe))
        })
        .ok_or("missing Causeway support probes")?;
    let original_overlay = bank_pixels(view, initial.ditch(), &[])?;
    let mut link = Authoring::start(address, initial)?;
    let original_height = support(&link, probe);
    let deck: Vec<_> = road_stations
        .iter()
        .map(|point| support(&link, point.xz()))
        .collect();
    let road_holds = |link: &Authoring| {
        road_stations
            .iter()
            .zip(&deck)
            .all(|(point, &old)| support(link, point.xz()) == old)
    };
    let bank_state = |revision| Response::BankState { revision, recipe };
    let mut take = Take {
        output,
        view,
        support_probes: [road_probe, probe],
        frames: Vec::new(),
        water_tick: link.tick(),
        runoff: None,
    };
    let (read, _) = request_in(&mut link, Command::ReadBank, view, |_| Ok(()))?;
    if read
        != (Response::BankState {
            revision: 0,
            recipe: RainlineBankRecipe::default(),
        })
    {
        return Err(format!("unexpected starting bank recipe: {read:?}").into());
    }
    take.motion(&mut graphics, &link, "before", 27)?;
    let (edited, publication) = drive_request(
        &mut link,
        Command::EditBank {
            expected_revision: 0,
            recipe,
        },
        view,
        Some(FRAME_PERIOD),
        |link, update| {
            let phase = if update.is_some() {
                "bank-published"
            } else {
                "bank-cooking"
            };
            take.frame(&mut graphics, link, phase, update, None)
        },
    )?;
    let Some(Publication {
        change: ReachChange::Ditch(edit),
        ..
    }) = publication
    else {
        return Err(format!("bank sculpt and pins did not publish: {edited:?}").into());
    };
    let sculpted_height = support(&link, probe);
    let bank_roots = pinned_roots(&recipe, &edit.ditch, &edit.cover)?;
    let sculpt_overlay = bank_pixels(view, &edit.ditch, &bank_roots)?;
    if edited != bank_state(1)
        || !road_holds(&link)
        || original_height - sculpted_height < 0.05
        || edit.creek.bed_changed_cells == 0
        || edit.changed_plants == 0
        || (sculpted_height - edit.ditch.height_at(probe).unwrap_or(f32::INFINITY)).abs() > 1e-5
        || edit.creek.volume_residual_m3.abs() > 5e-4
    {
        return Err("bank sculpt did not match native water, collision and protected road".into());
    }
    take.motion(&mut graphics, &link, "bank-live", 36)?;

    let (moved, publication) = drive_request(
        &mut link,
        move_ditch(1, destination),
        view,
        Some(FRAME_PERIOD),
        |link, update| {
            let phase = if update.is_some() {
                "curve-published"
            } else {
                "bank-live"
            };
            take.frame(&mut graphics, link, phase, update, None)
        },
    )?;
    let Some(Publication {
        change: ReachChange::Ditch(recooked),
        ..
    }) = publication
    else {
        return Err(format!("curve recook did not publish the saved bank: {moved:?}").into());
    };
    let after_curve_height = support(&link, probe);
    let recooked_roots = pinned_roots(&recipe, &recooked.ditch, &recooked.cover)?;
    let curve_overlay = bank_pixels(view, &recooked.ditch, &recooked_roots)?;
    let water = recooked.creek;
    let (read, _) = request_in(&mut link, Command::ReadBank, view, |_| Ok(()))?;
    if moved != ditch_state(2, destination)
        || read != bank_state(2)
        || !road_holds(&link)
        || plain_curve_height - after_curve_height < 0.05
        || (after_curve_height - recooked.ditch.height_at(probe).unwrap_or(f32::INFINITY)).abs()
            > 1e-5
        || water.old_cell == water.new_cell
        || water.new_accepted_m3 <= 0.0
        || water.volume_residual_m3.abs() > 5e-4
    {
        return Err("curve recook lost authoring intent or failed to reroute runoff safely".into());
    }
    take.motion(&mut graphics, &link, "recooked", 48)?;
    let flowing_tick = take.water_tick;
    if flowing_tick <= water.tick
        || !take
            .runoff
            .is_some_and(|(cell, volume)| cell == water.new_cell && volume > 0.0)
    {
        return Err("no measured runoff reached the moved outlet in the shot".into());
    }

    let (response, update) = request_in(
        &mut link,
        Command::SaveProject {
            expected_revision: 2,
        },
        view,
        |_| Ok(()),
    )?;
    let saved = Checkpoint::read(&path)?;
    if update.is_some()
        || saved.bank_recipe != recipe
        || saved.ditch_receiver_xz_m != destination.to_array()
        || response
            != (Response::ProjectState {
                revision: 2,
                enabled: true,
                saved_revision: Some(2),
                saved_tick: Some(saved.creek.tick),
            })
    {
        return Err(format!("the sculpt and pins were not saved: {response:?}").into());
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
        .ok_or("the reopened bank is missing")?;
    let (receiver, runoff) = cold.verify_restored_water(&saved)?;
    let cold_roots = pinned_roots(&recipe, cold.ditch(), cold.ditch_cover())?;
    if cold_roots != recooked_roots
        || receiver != water.new_cell
        || runoff <= 0.0
        || !mesh_eq(cold.ditch().mesh(), recooked.ditch.mesh())
        || !mesh_eq(cold.ditch_cover().mesh(), recooked.cover.mesh())
    {
        return Err("the cold recook changed the sculpt, attachments, or restored water".into());
    }
    // Upload the cold reach before its CPU data moves to the authoring worker.
    let mut graphics = Graphics::offscreen(&reopened, SIZE[0], SIZE[1])?;
    let cold_draw_indices = [
        cold.ditch().mesh().indices.len(),
        cold.ditch_cover().mesh().indices.len(),
    ];
    if graphics.live_ditch_draw_counts() != Some(cold_draw_indices) {
        return Err("the cold renderer did not upload the edited bank and plant meshes".into());
    }
    let cold = reopened
        .reach
        .take()
        .ok_or("the reopened bank is missing")?;
    let mut cold_link = Authoring::start(address, cold)?;
    let (read, _) = request_in(&mut cold_link, Command::ReadBank, view, |_| Ok(()))?;
    if read != bank_state(2)
        || support(&cold_link, probe) != after_curve_height
        || !road_holds(&cold_link)
    {
        return Err("the reopened bank revision or walking support disagrees".into());
    }
    take.water_tick = saved.creek.tick;
    take.runoff = None;
    take.motion(&mut graphics, &cold_link, "reopened", 35)?;
    if !take
        .runoff
        .is_some_and(|(cell, volume)| cell == water.new_cell && volume > 0.0)
    {
        return Err("reopened motion did not receive runoff at the saved outlet".into());
    }

    let metrics = json!({
        "adapter": adapter,
        "recipe": recipe,
        "bank_support_m": [original_height, sculpted_height, after_curve_height],
        "unsculpted_curve_support_m": plain_curve_height,
        "pinned_roots_after_sculpt_m": bank_roots,
        "pinned_roots_after_curve_m": recooked_roots,
        "pinned_roots_after_reopen_m": cold_roots,
        "sculpt_bed_changed_cells": edit.creek.bed_changed_cells,
        "sculpt_flora_changed": edit.changed_plants,
        "curve_flora_changed": recooked.changed_plants,
        "old_cell": water.old_cell,
        "new_cell": water.new_cell,
        "reopened_cell": receiver,
        "moved_accepted_m3": water.new_accepted_m3,
        "first_reopened_runoff_m3": runoff,
        "protected_road_stations": road_stations.len(),
        "road_max_delta_m": 0.0,
        "curve_published_tick": water.tick,
        "follow_through_tick": flowing_tick,
        "saved_tick": saved.creek.tick,
        "cold_draw_indices": cold_draw_indices,
        "cold_recook_matches": true,
    });
    let timeline = json!({
        "resolution": SIZE,
        "fps": FPS,
        "camera": { "eye": view.eye.to_array(), "target": view.target.to_array(), "fov_deg": view.fov },
        "overlays": { "before": original_overlay, "sculpt": sculpt_overlay, "curve": curve_overlay },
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
