// SPDX-License-Identifier: MPL-2.0

use std::{fmt::Write, fs, path::Path};

use bevy_math::{Vec2, Vec3, Vec3Swizzles};
use serde_json::json;

use super::{
    FIXED_DT, ISLAND_SEED, IslandRenderer, IslandState, IslandWorld, coastal_relief,
    gameplay::{InputState, IslandGameplay, replay_ford},
    paved_causeway::{EDGE, FIRST_KNOT, LAST_KNOT, OUTFALL_ID, PavedCauseway, SupportId},
    types::{CameraFrame, WeatherPreset},
};

fn support_name(id: SupportId) -> String {
    serde_json::to_value(id)
        .unwrap()
        .as_str()
        .unwrap()
        .to_owned()
}

fn camera(eye: Vec3, target: Vec3, fov_deg: f32) -> CameraFrame {
    CameraFrame {
        eye,
        target,
        up: Vec3::Y,
        fov_deg,
        near: 0.15,
        far: 1400.0,
        underwater: false,
        inside_tunnel: false,
        inside_bunker: false,
    }
}

fn write(path: &Path, content: impl AsRef<[u8]>) -> Result<(), String> {
    fs::write(path, content).map_err(|err| format!("{}: {err}", path.display()))
}

struct DriveReport {
    trace: String,
    counts: [usize; 3],
    maximum_error_m: f32,
    travel_m: f32,
    max_speed_mps: f32,
    max_wheel_film_m: f32,
    chase: CameraFrame,
    chase_instances: Vec<(usize, super::DynamicInstance)>,
}

fn drive(world: &IslandWorld, target_speed: f32) -> Result<DriveReport, String> {
    let road = world.paved.as_ref().ok_or("missing paved road")?;
    let mut game = IslandGameplay::new(world);
    let start = road.sections[12];
    let lane_point = |row: usize| {
        let section = road.sections[row];
        section.center + Vec3::new(section.tangent.y, 0.0, -section.tangent.x) * 1.85
    };
    game.start_paved_drive(world, lane_point(12), start.tangent);
    let mut trace =
        String::from("tick,wheel,support_id,x_m,y_m,z_m,mesh_y_m,normal_load_n,film_m\n");
    let mut counts = [0; 3];
    let mut maximum_error_m = 0.0_f32;
    let mut max_speed_mps = 0.0_f32;
    let mut max_wheel_film_m = 0.0_f32;
    let mut cursor = 12;
    let finish = road.sections.len() - 22;
    let mut chase = None;
    for tick in 0..(60 * 36) {
        let (pos, front, speed) = game.paved_drive_pose();
        while cursor < finish
            && pos.xz().distance_squared(lane_point(cursor + 1).xz())
                < pos.xz().distance_squared(lane_point(cursor).xz())
        {
            cursor += 1;
        }
        if chase.is_none() && cursor >= road.deck.start.saturating_sub(28) {
            chase = Some((
                game.camera_frame(world),
                game.collect_instances(world)
                    .into_iter()
                    .map(|(kind, inst)| (IslandState::prop_slot(kind), inst))
                    .collect(),
            ));
        }
        if cursor >= finish {
            break;
        }
        let target =
            lane_point((cursor + (14.0 + speed * 0.8) as usize).min(road.sections.len() - 1));
        let desired = (target - pos).with_y(0.0).normalize_or_zero();
        let heading = front.with_y(0.0).normalize_or_zero();
        let yaw = heading.cross(desired).y.atan2(heading.dot(desired));
        game.step(
            FIXED_DT,
            InputState {
                forward: ((target_speed - speed) * 0.23 + 0.10).clamp(0.0, 0.9),
                right: (-yaw * 1.5).clamp(-0.75, 0.75),
                crouch: speed > target_speed + 1.0,
                ..Default::default()
            },
            world,
        );
        max_speed_mps = max_speed_mps.max(speed);
        for (wheel, point, load, id) in game.paved_wheel_contacts() {
            let (Some(id), Some(mesh)) = (id, road.support_at(point.xz())) else {
                if tick > 15 {
                    return Err(format!(
                        "tick {tick}: wheel {wheel} at {point} left the Causeway surface (station {cursor}, car {pos}, speed {speed})"
                    ));
                }
                continue;
            };
            if Some(id) != Some(mesh.id) && (mesh.point.y - point.y).abs() > 0.0001 {
                return Err(format!(
                    "wheel ownership differs at {point}: {id:?} vs {:?}",
                    mesh.id
                ));
            }
            let index = match id {
                SupportId::WestApproach => 0,
                SupportId::BridgeDeck => 1,
                SupportId::EastApproach => 2,
                SupportId::AlpineBed => return Err("paved car contacted Alpine ford".into()),
            };
            counts[index] += 1;
            maximum_error_m = maximum_error_m.max((point.y - mesh.point.y).abs());
            let film_m = road.water_depth(point.xz());
            max_wheel_film_m = max_wheel_film_m.max(film_m);
            writeln!(
                trace,
                "{tick},{wheel},{},{:.7},{:.7},{:.7},{:.7},{load:.3},{film_m:.8}",
                support_name(id),
                point.x,
                point.y,
                point.z,
                mesh.point.y
            )
            .unwrap();
        }
    }
    if cursor < finish || counts.iter().any(|count| *count < 80) || maximum_error_m > 0.001 {
        let (pos, _, speed) = game.paved_drive_pose();
        return Err(format!(
            "paved drive failed at station {cursor}/{finish}, car {pos} at {speed} m/s, contacts {counts:?}, maximum error {maximum_error_m} m"
        ));
    }
    let (chase, chase_instances) = chase.ok_or("drive missed its chase capture station")?;
    Ok(DriveReport {
        trace,
        counts,
        maximum_error_m,
        travel_m: road.sections[cursor].arc - start.arc,
        max_speed_mps,
        max_wheel_film_m,
        chase,
        chase_instances,
    })
}

fn verify_pins(world: &IslandWorld) -> Result<(), String> {
    let road = world.paved.as_ref().ok_or("missing Causeway")?;
    for (pin, [before, after]) in [
        (
            road.deck.start,
            [SupportId::WestApproach, SupportId::BridgeDeck],
        ),
        (
            road.deck.end,
            [SupportId::BridgeDeck, SupportId::EastApproach],
        ),
    ] {
        let section = road.sections[pin];
        let tangent = section.tangent;
        let right = Vec2::new(tangent.y, -tangent.x);
        for lateral in [-3.5, -1.75, 0.0, 1.75, 3.5] {
            let edge = section.center.xz() + right * lateral;
            let mut heights = [0.0; 2];
            for (index, step) in [-0.015, 0.015].into_iter().enumerate() {
                let hit = road
                    .support_at(edge + tangent * step)
                    .ok_or("open pavement seam")?;
                if hit.id != [before, after][index] {
                    return Err("bridge pin did not switch to the adjacent support ID".into());
                }
                heights[index] = hit.point.y;
            }
            if (heights[0] - heights[1]).abs() > 0.003 {
                return Err(
                    "bridge pin has a vertical step greater than the surveyed joint".into(),
                );
            }
        }
    }
    let under = Vec3::new(-18.0, 0.05, -195.0);
    if road.raycast(under, under - Vec3::Y * 8.0).is_some()
        || world.sample_fluid(under, 1.0).depth < 2.0
    {
        return Err("bridge deck claimed under-deck river support".into());
    }
    Ok(())
}

pub(super) fn run(dir: &Path, width: u32, height: u32) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|err| err.to_string())?;
    let baseline = IslandWorld::new(ISLAND_SEED);
    let (weathered, weathered_binding) = coastal_relief::prepare(baseline.clone())?;
    let paved = weathered.clone().with_paved_causeway()?;
    let dry_repeat = weathered.with_paved_causeway()?;
    let unchanged_terrain_control = baseline.clone().with_paved_causeway()?;
    verify_pins(&paved)?;
    let dry = drive(&paved, 11.0)?;
    let repeat = drive(&dry_repeat, 11.0)?;
    if dry.trace != repeat.trace || dry.trace != drive(&unchanged_terrain_control, 11.0)?.trace {
        return Err(
            "paved replay differs after recook or with the weathered terrain enabled".into(),
        );
    }
    let ford = replay_ford(&baseline)?;
    let ford_control = replay_ford(&paved)?;
    if ford != ford_control
        || ford
            .wheels
            .iter()
            .any(|w| w.support_id != Some(SupportId::AlpineBed))
    {
        return Err("Causeway changed Alpine ford support or its ownership".into());
    }
    let road = paved.paved.as_ref().unwrap();
    let (outlet, origin, cell) = road.outlet_survey();
    let [ox, _, oz] = outlet.receiver_xyz_m;
    let outfall_probe = Vec3::new(ox, 0.05, oz);
    let before = paved.sample_fluid(outfall_probe, 1.0);
    let mut rainfall_m3 = 0.0;
    let mut accepted_m3 = 0.0;
    let mut ledger = String::from(
        "step,rain_m3,accepted_m3,stored_on_deck_m3,queued_m3,stored_at_outfall_m3,closure_error_m3\n",
    );
    let mut final_rain = None;
    for step in 0..160 {
        let pulse = road.advance_drain(0.25, if step < 40 { 0.0008 } else { 0.0 })?;
        rainfall_m3 += pulse.rainfall_m3;
        accepted_m3 += pulse.accepted_m3;
        writeln!(
            ledger,
            "{step},{:.10},{:.10},{:.10},{:.10},{:.10},{:.12}",
            pulse.rainfall_m3,
            pulse.accepted_m3,
            pulse.stored_on_deck_m3,
            pulse.queued_m3,
            pulse.stored_at_outfall_m3,
            pulse.closure_error_m3
        )
        .unwrap();
        final_rain = Some(pulse);
    }
    let rain = final_rain.unwrap();
    let closure = rainfall_m3 - rain.queued_m3 - rain.stored_on_deck_m3 - rain.stored_at_outfall_m3;
    let after = paved.sample_fluid(outfall_probe, 1.0);
    if accepted_m3 <= 0.001
        || closure.abs() > 0.00001
        || (f64::from(after.height - before.height) - rain.stored_at_outfall_m3).abs() > 0.00001
        || paved.terrain_height(ox, oz).to_bits() != baseline.terrain_height(ox, oz).to_bits()
        || before.flow_velocity != after.flow_velocity
    {
        return Err(format!(
            "Neptune handoff failed: {rain:?}, cumulative rain {rainfall_m3}, closure {closure}"
        ));
    }
    let wet = drive(&paved, 8.0)?;
    if wet.max_wheel_film_m <= 0.0001 || dry.max_wheel_film_m != 0.0 {
        return Err("wet and dry controls did not produce distinct tire water samples".into());
    }
    let terrain_delta = weathered_binding
        .terrain
        .heights_m
        .iter()
        .zip(&weathered_binding.source.heights_m)
        .map(|(a, b)| (a - b).abs());
    let changed_ground_samples = terrain_delta.clone().filter(|m| *m > 0.00001).count();
    let max_ground_delta = terrain_delta.fold(0.0_f32, f32::max);
    write(
        &dir.join("coastal-weathering.fscn"),
        coastal_relief::to_fscn(&weathered_binding)?,
    )?;
    coastal_relief::capture_delta(&weathered_binding, &dir.join("coastal-height-delta.png"))?;
    let report = json!({
        "schema": "causeway.fernbank-paved/1",
        "source": {"native_island_seed": ISLAND_SEED.to_string(), "survey_knots": [FIRST_KNOT, LAST_KNOT],
            "centerline_xyz_m": baseline.road_spline()[FIRST_KNOT..=LAST_KNOT].iter().map(|p| p.to_array()).collect::<Vec<_>>(),
            "deck_abutment_xyz_m": [road.sections[road.deck.start].center.to_array(), road.sections[road.deck.end].center.to_array()],
            "deck_abutment_station_m": [road.sections[road.deck.start].arc, road.sections[road.deck.end].arc]},
        "width_m": 2.0 * EDGE,
        "terrain_weathering": {"changed_samples":changed_ground_samples,"max_delta_m":max_ground_delta,
            "source_pitch_m":weathered_binding.source.cell_size_m,"dry_wheel_trace_preserved":true},
        "support_ids_in_drive_order": [SupportId::WestApproach, SupportId::BridgeDeck, SupportId::EastApproach],
        "dry": {"contacts_by_layer":dry.counts,"distance_m":dry.travel_m,"peak_speed_mps":dry.max_speed_mps,
            "maximum_mesh_error_m":dry.maximum_error_m,"deterministic_repeat":true},
        "wet": {"contacts_by_layer":wet.counts,"distance_m":wet.travel_m,"peak_speed_mps":wet.max_speed_mps,
            "maximum_mesh_error_m":wet.maximum_error_m,"maximum_wheel_film_m":wet.max_wheel_film_m},
        "alpine_ford": {"support_id":SupportId::AlpineBed,"contacts":ford.wheels.len(),
            "peak_depth_m":ford.depth_m,"peak_current_mps":ford.current_mps,"replay_unchanged":true},
        "neptune_outfall": {"id":OUTFALL_ID,"outlet":outlet,"grid_origin_xz_m":origin.to_array(),"cell":cell,
            "rainfall_m3":rainfall_m3,"accepted_m3":accepted_m3,"stored_at_outfall_m3":rain.stored_at_outfall_m3,
            "stored_on_deck_m3":rain.stored_on_deck_m3,"queued_m3":rain.queued_m3,
            "closure_error_m3":closure,"ground_and_baseline_current_preserved":true}
    });
    write(
        &dir.join("fixture.json"),
        serde_json::to_vec_pretty(&report).map_err(|err| err.to_string())?,
    )?;
    write(&dir.join("dry-wheel-support.csv"), &dry.trace)?;
    write(&dir.join("wet-wheel-support.csv"), &wet.trace)?;
    write(&dir.join("neptune-ledger.csv"), ledger)?;
    let mut bed_contacts = String::from("tick,wheel,support_id,y_m,mesh_y_m,normal_load_n\n");
    for witness in &ford.wheels {
        writeln!(
            bed_contacts,
            "{},{},{},{:.8},{:.8},{:.3}",
            witness.tick,
            witness.wheel,
            support_name(SupportId::AlpineBed),
            witness.height_m,
            witness.support_m,
            witness.load_n
        )
        .unwrap();
    }
    write(&dir.join("ford-wheel-support.csv"), bed_contacts)?;
    let mut mesh = String::from("row,column,x_m,y_m,z_m,offset_m\n");
    for (index, vertex) in road.vertices.iter().enumerate() {
        let col = index % road.columns();
        writeln!(
            mesh,
            "{},{},{:.8},{:.8},{:.8},{:.2}",
            index / road.columns(),
            col,
            vertex.x,
            vertex.y,
            vertex.z,
            PavedCauseway::offset(col)
        )
        .unwrap();
    }
    write(&dir.join("support-vertices.csv"), mesh)?;
    let mut profiles =
        String::from("station_m,center_x_m,center_y_m,center_z_m,bank_grade,crown_m,support_id\n");
    for (row, section) in road.sections.iter().enumerate() {
        writeln!(
            profiles,
            "{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{}",
            section.arc,
            section.center.x,
            section.center.y,
            section.center.z,
            section.bank,
            section.crown,
            support_name(road.strip_id(row))
        )
        .unwrap();
    }
    write(&dir.join("cross-sections.csv"), profiles)?;
    println!(
        "Fernbank Causeway verified: dry {:?}, wet {:?}, {:.4} L accepted, closure {:.9} m³",
        dry.counts,
        wet.counts,
        accepted_m3 * 1000.0,
        closure
    );

    let west = road.sections[road.deck.start - 50];
    let view = camera(
        west.center + Vec3::new(-8.0, 2.2, -5.5),
        west.center + Vec3::new(35.0, -0.2, -3.0),
        65.0,
    );
    let bridge = camera(
        Vec3::new(-41.0, 12.0, -214.0),
        Vec3::new(-13.0, 4.0, -193.0),
        65.0,
    );
    let bank = camera(
        Vec3::new(18.0, 20.0, -104.0),
        Vec3::new(46.0, 10.0, -53.0),
        61.0,
    );
    let mut renderer = IslandRenderer::new_headless(width, height)?;
    let before_state = IslandState::from_world(baseline);
    before_state.upload_to_renderer(&mut renderer);
    renderer.render_to_png(
        &dir.join("approach-before.png"),
        &view,
        WeatherPreset::CoastalSun,
        1.5,
        &[],
    )?;
    renderer.render_to_png(
        &dir.join("bank-before.png"),
        &bank,
        WeatherPreset::GoldenHour,
        1.5,
        &[],
    )?;
    drop(before_state);
    let dry_state = IslandState::from_world(dry_repeat);
    let vehicle = dry_state
        .props
        .records()
        .iter()
        .find(|record| record.kind == super::PropKind::SportsCar)
        .ok_or("Causeway capture has no mounted car")?;
    if !vehicle.source.starts_with("RainGame 601:") {
        return Err("mount the existing RainGame 601 GLB or set FP_FERNBANK_601_GLB for the Causeway review captures".into());
    }
    let adapter = renderer.adapter_info();
    write(
        &dir.join("capture-source.json"),
        serde_json::to_vec_pretty(&json!({
            "adapter": adapter.name, "backend": format!("{:?}", adapter.backend),
            "resolution": [width, height],
            "vehicle": vehicle.source, "vehicle_triangles": vehicle.triangle_count,
        }))
        .map_err(|error| error.to_string())?,
    )?;
    dry_state.upload_to_renderer(&mut renderer);
    renderer.render_to_png(
        &dir.join("approach-after.png"),
        &view,
        WeatherPreset::CoastalSun,
        1.5,
        &[],
    )?;
    renderer.render_to_png(
        &dir.join("bank-after.png"),
        &bank,
        WeatherPreset::GoldenHour,
        1.5,
        &[],
    )?;
    renderer.render_to_png(
        &dir.join("drive-dry.png"),
        &dry.chase,
        WeatherPreset::CoastalSun,
        1.5,
        &dry.chase_instances,
    )?;
    drop(dry_state);
    let wet_state = IslandState::from_world(paved);
    wet_state.upload_to_renderer(&mut renderer);
    renderer.render_to_png(
        &dir.join("drive-wet.png"),
        &wet.chase,
        WeatherPreset::TropicalStorm,
        1.5,
        &wet.chase_instances,
    )?;
    renderer.render_to_png(
        &dir.join("bridge-outfall.png"),
        &bridge,
        WeatherPreset::CoastalSun,
        1.5,
        &[],
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paved_drive_crosses_both_seams_and_has_stable_support() {
        let world = IslandWorld::new(ISLAND_SEED).with_paved_causeway().unwrap();
        verify_pins(&world).unwrap();
        let witness = drive(&world, 11.0).unwrap();
        assert!(witness.travel_m > 100.0);
        assert!(witness.maximum_error_m < 0.001);
    }
}
