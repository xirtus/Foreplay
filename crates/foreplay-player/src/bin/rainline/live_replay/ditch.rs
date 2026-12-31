// SPDX-License-Identifier: MPL-2.0

use std::error::Error;
use std::net::SocketAddr;
use std::path::Path;
use std::time::{Duration, Instant};

use bevy_math::{Vec2, Vec3Swizzles};

use super::{CAPTURE_TIME, Command, Response, TIMEOUT, request_in, support};
use crate::rainline::{
    World,
    graphics::{Graphics, ditch_view},
    live_reach::{Authoring, Publication, ReachChange},
    road::{self, LiveDitch},
};

pub(super) fn ditch_state(revision: u64, at: Vec2) -> Response {
    Response::DitchState {
        revision,
        x_m: at.x,
        z_m: at.y,
    }
}

pub(super) fn move_ditch(expected_revision: u64, at: Vec2) -> Command {
    Command::MoveDitch {
        expected_revision,
        x_m: at.x,
        z_m: at.y,
    }
}

pub(super) fn support_probe(old: &LiveDitch, new: &LiveDitch) -> Result<Vec2, &'static str> {
    let [low, high] = LiveDitch::patch_bounds();
    (0..=40)
        .flat_map(|i| {
            (0..=30).map(move |j| low + (high - low) * Vec2::new(i as f32 / 40.0, j as f32 / 30.0))
        })
        .filter(|point| new.cut_depth_m(*point) > 0.05)
        .filter_map(|point| Some((point, (old.height_at(point)? - new.height_at(point)?).abs())))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .filter(|&(_, delta)| delta > 0.04)
        .map(|(point, _)| point)
        .ok_or("ditch cook did not produce a displaced support surface")
}

pub(crate) fn run_ditch(mut world: World, output: &Path) -> Result<(), Box<dyn Error>> {
    std::fs::create_dir_all(output)?;
    let mut renderer = Graphics::offscreen(&world, 960, 600)?;
    let initial = world
        .reach
        .take()
        .ok_or("ditch replay requires a live reach")?;
    let original = LiveDitch::original_xz();
    let destination = original + LiveDitch::EDIT_OFFSET_XZ;
    let candidate = initial.ditch().edited_to(destination)?;
    let probe = support_probe(initial.ditch(), &candidate)?;
    let route = road::route()?;
    let influence = initial
        .ditch_cover()
        .affected_plant_ids(initial.ditch(), &candidate);
    let initial_plants = initial.ditch_cover().states().to_vec();
    let viewport = ditch_view();
    let mut link = Authoring::start(SocketAddr::from(([127, 0, 0, 1], 0)), initial)?;

    let route_before: Vec<_> = route
        .iter()
        .map(|point| support(&link, point.xz()))
        .collect();
    let probe_before = support(&link, probe);
    let before = renderer.capture(viewport, CAPTURE_TIME)?;
    before.save(output.join("before.png"))?;
    let initial_tick = link.tick();
    let mut frames = 1;
    let (read, _) = request_in(&mut link, Command::ReadDitch, viewport, |_| Ok(()))?;
    if read != ditch_state(0, original) {
        return Err(format!("unexpected initial ditch state {read:?}").into());
    }

    let mut moved_frame = None;
    let (response, candidate) =
        request_in(&mut link, move_ditch(0, destination), viewport, |update| {
            if let Some(update) = update {
                renderer.publish_reach(update);
                moved_frame = Some(renderer.capture(viewport, CAPTURE_TIME)?);
            } else {
                renderer.capture(viewport, CAPTURE_TIME)?;
            }
            frames += 1;
            Ok(())
        })?;
    let Some(Publication {
        change: ReachChange::Ditch(edit),
        ..
    }) = candidate
    else {
        return Err(format!("ditch move produced no publication: {response:?}").into());
    };
    if response != ditch_state(1, destination) {
        return Err(
            format!("ditch publication acknowledged the wrong revision: {response:?}").into(),
        );
    }
    let moved_frame = moved_frame.ok_or("ditch move produced no rendered frame")?;
    let changed_pixels = before
        .pixels()
        .zip(moved_frame.pixels())
        .filter(|(a, b)| (0..3).any(|channel| a[channel].abs_diff(b[channel]) >= 12))
        .count();
    moved_frame.save(output.join("after.png"))?;

    let after = support(&link, probe);
    let expected = edit
        .ditch
        .height_at(probe)
        .ok_or("ditch mesh has no triangle under support probe")?;
    let route_delta = route
        .iter()
        .zip(route_before)
        .map(|(point, before)| (support(&link, point.xz()) - before).abs())
        .fold(0.0, f32::max);
    if (expected - after).abs() > 1e-5
        || (after - probe_before).abs() <= 0.04
        || route_delta > 0.001
    {
        return Err(format!("ditch support did not follow the render mesh or changed wheel/deck support: {probe_before} → {after}, mesh={expected}, route={route_delta}").into());
    }
    let water = edit.creek;
    if water.old_cell == water.new_cell
        || water.bed_changed_cells == 0
        || water.max_bed_delta_m <= 0.0
        || water.old_accepted_m3 <= 0.0
        || water.new_accepted_m3 <= 0.0
        || water.old_depth_delta_m <= 0.0
        || water.new_depth_delta_m <= 0.0
        || water.flow_changed_faces == 0
        || water.tick <= initial_tick
        || water.road_balance_error_m3.abs() > 1e-10
        || water.receiver_balance_error_m3.abs() > 1e-7
        || water.volume_residual_m3.abs() > 5e-4
    {
        return Err(format!("ditch did not reroute a conserved runoff pulse: {water:?}").into());
    }
    let moved_plants = edit.cover.states();
    if edit.changed_plants == 0
        || initial_plants.len() != moved_plants.len()
        || initial_plants
            .iter()
            .zip(moved_plants)
            .enumerate()
            .any(|(id, (before, after))| before != after && !influence.contains(&id))
    {
        return Err("ditch Flora did not recook only neighboring slots".into());
    }
    if frames < 4 || changed_pixels < 100 {
        return Err("the live renderer did not show a changed ditch".into());
    }

    let deadline = Instant::now() + TIMEOUT;
    let refreshed = loop {
        if let Some(update) = link.refreshed_water() {
            renderer.publish_water(&update.mesh, &update.lips, &update.bank_film);
            renderer
                .capture(viewport, CAPTURE_TIME)?
                .save(output.join("runoff-follow-through.png"))?;
            frames += 1;
            break update.tick;
        }
        if Instant::now() >= deadline {
            return Err("no later Neptune surface was published".into());
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    if refreshed <= water.tick {
        return Err("flow refresh did not advance from the signed edit".into());
    }

    let (rejected, unexpected) =
        request_in(&mut link, move_ditch(0, original), viewport, |_| Ok(()))?;
    if !matches!(rejected, Response::Rejected { reason } if reason.contains("stale revision 0"))
        || unexpected.is_some()
        || link.revision() != 1
    {
        return Err("a stale ditch revision changed the active reach".into());
    }
    let (restored, reverse) = request_in(&mut link, move_ditch(1, original), viewport, |update| {
        if let Some(update) = update {
            renderer.publish_reach(update);
            renderer
                .capture(viewport, CAPTURE_TIME)?
                .save(output.join("restored.png"))?;
            frames += 1;
        }
        Ok(())
    })?;
    let Some(Publication {
        change: ReachChange::Ditch(reverse),
        ..
    }) = reverse
    else {
        return Err(format!("ditch restore produced no publication: {restored:?}").into());
    };
    if restored != ditch_state(2, original)
        || reverse.cover.states() != initial_plants
        || (support(&link, probe) - probe_before).abs() > 1e-5
        || reverse.creek.new_cell != water.old_cell
        || reverse.creek.tick <= refreshed
    {
        return Err("restoring the ditch failed to recover support, outlet, or plants".into());
    }
    let adapter = renderer.adapter();
    let receipt = format!(
        "adapter={} backend={:?} frames={frames} revision=0→1→2 stale=rejected ticks={initial_tick}→{}→{refreshed}→{}\n\
         move_ticks_during_cook={} restore_ticks_during_cook={}\n\
         original_outlet_xz={original:?} moved_outlet_xz={destination:?} old_cell={:?} new_cell={:?} restored_cell={:?}\n\
         road_probe_xz={probe:?} support_m={probe_before:.5}→{after:.5}→{:.5} protected_route_max_delta_m={route_delta:.8}\n\
         control_accepted_m3={:.10} moved_accepted_m3={:.10} old_depth_delta_m={:.9} new_depth_delta_m={:.9} changed_flow_faces={} max_flux_delta_m2_s={:.9} bed_changed_cells={} max_bed_delta_m={:.5}\n\
         queued_before_m3={:.10} queued_after_m3={:.10} road_residual_m3={:+.10} receiver_residual_m3={:+.10} grid_residual_m3={:+.10}\n\
         flora_changed={} flora_affected={} flora_total={} changed_pixels={changed_pixels} restored_flora=true\n",
        adapter.name,
        adapter.backend,
        water.tick,
        reverse.creek.tick,
        edit.ticks_during_cook,
        reverse.ticks_during_cook,
        water.old_cell,
        water.new_cell,
        reverse.creek.new_cell,
        support(&link, probe),
        water.old_accepted_m3,
        water.new_accepted_m3,
        water.old_depth_delta_m,
        water.new_depth_delta_m,
        water.flow_changed_faces,
        water.max_flow_delta_m2_s,
        water.bed_changed_cells,
        water.max_bed_delta_m,
        water.queued_before_m3,
        water.queued_after_m3,
        water.road_balance_error_m3,
        water.receiver_balance_error_m3,
        water.volume_residual_m3,
        edit.changed_plants,
        influence.len(),
        initial_plants.len(),
    );
    std::fs::write(output.join("receipt.txt"), &receipt)?;
    print!("{receipt}");
    Ok(())
}
