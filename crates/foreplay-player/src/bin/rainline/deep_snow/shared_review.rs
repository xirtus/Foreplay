// SPDX-License-Identifier: MPL-2.0
//! One Rainline replay through the live K10, walking and tool paths.

use super::{
    CELL, COLS, DeepPlay, DriveSession, EXIT_M, Field, Graphics, Lane, OFFSET, ParkedTruck, ROWS,
    STEP_S, SnowWalkResistance, VehicleInput, View, WalkInput, Walking, World,
};
use crate::rainline::{mud_k10, road, snow_tools::SnowAction, walk::WalkEvents};
use bevy_math::{Vec2, Vec3, Vec3Swizzles};
use serde_json::{Value, json};
use std::{error::Error, fs, path::Path};

type Proof<T> = Result<T, Box<dyn Error>>;
const SIZE: [u32; 2] = [960, 600];
const SAMPLE_TICKS: usize = 15;
const FPS: u32 = 120 / SAMPLE_TICKS as u32;

fn wall_probe(
    mut field: Field,
    session: &mut DriveSession,
    wall: Vec2,
    heading: Vec2,
) -> Result<f32, String> {
    let start = wall - heading * 0.62;
    let mut eye = Vec3::new(start.x, field.support_at(start) + 1.68, start.y);
    let mut walking = Walking::default();
    for _ in 0..240 {
        walking.shared_snow_tick(
            &mut eye,
            WalkInput {
                direction: heading,
                ..WalkInput::default()
            },
            session,
            &mut field,
        )?;
        if (eye.xz() - wall).dot(heading) > 0.35 {
            break;
        }
    }
    Ok((eye.xz() - wall).dot(heading))
}

/// Numeric body-plow summary accumulated from the live walker's events.
#[derive(Clone, Default)]
struct WalkPlowProof {
    body_sweep_calls: u32,
    body_sweep_cell_touches: u64,
    body_swept_distance_m: f32,
    body_removed_kg: f64,
    body_powder_kg: f64,
    body_berm_kg: f64,
    body_packed_kg: f64,
    body_rim_kg: f64,
    body_packed_deposit_kg: f64,
    body_max_cut_depth_m: f32,
    body_max_pile_rise_m: f32,
    resistance_samples: u32,
    resistance_min_speed_scale: f32,
    resistance_max_drag_force_n: f32,
    resistance_max_penetration_m: f32,
    resistance_max_compaction: f32,
    resistance_max_depth_m: f32,
    deepest_resistance: Option<SnowWalkResistance>,
    speed_at_deepest_mps: f32,
    walked_distance_m: f32,
    last_position: Option<Vec2>,
}

impl WalkPlowProof {
    fn record(&mut self, events: WalkEvents) {
        if let Some(sweep) = events.body_sweep {
            self.body_sweep_calls += 1;
            self.body_sweep_cell_touches += u64::from(sweep.touched_cells);
            self.body_swept_distance_m += sweep.swept_length_m;
            self.body_removed_kg += sweep.removed_kg;
            self.body_powder_kg += sweep.powder_kg;
            self.body_berm_kg += sweep.berm_kg;
            self.body_packed_kg += sweep.packed_kg;
            self.body_rim_kg += sweep.rim_kg;
            self.body_packed_deposit_kg += sweep.packed_deposit_kg;
            self.body_max_cut_depth_m = self.body_max_cut_depth_m.max(sweep.max_cut_depth_m);
            self.body_max_pile_rise_m = self.body_max_pile_rise_m.max(sweep.max_pile_rise_m);
        }
        if let Some(resistance) = events.snow_resistance {
            if self.resistance_samples == 0 {
                self.resistance_min_speed_scale = resistance.speed_scale;
            } else {
                self.resistance_min_speed_scale =
                    self.resistance_min_speed_scale.min(resistance.speed_scale);
            }
            self.resistance_samples += 1;
            self.resistance_max_drag_force_n = self
                .resistance_max_drag_force_n
                .max(resistance.drag_force_n);
            self.resistance_max_penetration_m = self
                .resistance_max_penetration_m
                .max(resistance.penetration_m);
            self.resistance_max_compaction =
                self.resistance_max_compaction.max(resistance.compaction);
            if resistance.snow_depth_m > self.resistance_max_depth_m {
                self.resistance_max_depth_m = resistance.snow_depth_m;
                self.deepest_resistance = Some(resistance);
                self.speed_at_deepest_mps = events.speed_mps;
            }
        }
    }

    fn summary(&self, before: &Field, after: &Field, lane: Lane) -> Value {
        let mut max_drop = 0.0f32;
        let mut max_at = Vec2::ZERO;
        let mut max_rim_rise = 0.0f32;
        let mut max_packed_rise = 0.0f32;
        for x in 0..ROWS {
            for z in 0..COLS {
                let q = OFFSET + Vec2::new(x as f32, z as f32) * CELL;
                let point = lane.point(q.x, q.y);
                let drop = before.surface_at(point) - after.surface_at(point);
                if drop > max_drop {
                    max_drop = drop;
                    max_at = point;
                }
                max_rim_rise = max_rim_rise.max(after.berm_at(point) - before.berm_at(point));
                max_packed_rise = max_packed_rise.max(
                    after.material_sample(point).packed_m - before.material_sample(point).packed_m,
                );
            }
        }
        json!({
            "method": "swept 0.42 x 0.64 m elliptical body volume; wide normalized Gaussian to rim_m, tight normalized Gaussian to packed_m",
            "body_sweep_calls": self.body_sweep_calls,
            "body_sweep_cell_touches": self.body_sweep_cell_touches,
            "body_swept_distance_m": self.body_swept_distance_m,
            "body_pile_mass_kg": self.body_rim_kg + self.body_packed_deposit_kg,
            "body_removed_kg": self.body_removed_kg,
            "body_powder_kg": self.body_powder_kg,
            "body_berm_kg": self.body_berm_kg,
            "body_packed_kg": self.body_packed_kg,
            "body_rim_kg": self.body_rim_kg,
            "body_packed_deposit_kg": self.body_packed_deposit_kg,
            "body_max_cut_depth_m": self.body_max_cut_depth_m,
            "body_max_pile_rise_m": self.body_max_pile_rise_m,
            "max_rim_rise_m": max_rim_rise,
            "max_packed_rise_m": max_packed_rise,
            "max_surface_drop_m": max_drop,
            "max_surface_drop_at_m": max_at.to_array(),
            "field_mass_delta_kg": after.mass_kg() - before.mass_kg(),
            "walked_distance_m": self.walked_distance_m,
            "resistance_samples": self.resistance_samples,
            "resistance_min_speed_scale": self.resistance_min_speed_scale,
            "resistance_max_drag_force_n": self.resistance_max_drag_force_n,
            "resistance_max_penetration_m": self.resistance_max_penetration_m,
            "resistance_max_compaction": self.resistance_max_compaction,
            "resistance_max_depth_m": self.resistance_max_depth_m,
            "speed_at_deepest_mps": self.speed_at_deepest_mps,
            "deepest_resistance": self.deepest_resistance,
        })
    }
}

struct Take<'a> {
    scene: DeepPlay,
    renderer: Option<Graphics>,
    out: &'a Path,
    eye: Vec3,
    heading: Vec2,
    tick: usize,
    plants: u32,
    frames: Vec<Value>,
    walk_plow: WalkPlowProof,
}

impl Take<'_> {
    fn frame(&mut self, camera: View, phase: &str) -> Proof<()> {
        if let Some(renderer) = &mut self.renderer {
            self.scene.project(renderer, true);
            let frame = self.frames.len();
            let file = format!("frame-{frame:04}.png");
            renderer
                .capture(camera, 5.25 + self.tick as f32 * STEP_S)?
                .save(self.out.join("frames").join(&file))?;
            self.frames
                .push(json!({"file":file,"phase":phase,"tick":self.tick}));
        }
        Ok(())
    }

    fn player_frame(&mut self, phase: &str) -> Proof<()> {
        self.frame(self.scene.character_view(self.eye, self.heading), phase)
    }

    fn still(&mut self, camera: View, name: &str) -> Proof<()> {
        if let Some(renderer) = &mut self.renderer {
            self.scene.project(renderer, true);
            renderer
                .capture(camera, 5.25 + self.tick as f32 * STEP_S)?
                .save(self.out.join(name))?;
        }
        Ok(())
    }

    fn step(&mut self, input: WalkInput, drive: VehicleInput) -> Proof<()> {
        let plant = self.scene.tick(&mut self.eye, input, drive)?;
        let at = self.eye.xz();
        if let Some(previous) = self.walk_plow.last_position {
            self.walk_plow.walked_distance_m += at.distance(previous);
        }
        self.walk_plow.last_position = Some(at);
        self.walk_plow.record(self.scene.last_walk_events());
        self.plants += u32::from(plant.is_some());
        self.tick += 1;
        Ok(())
    }

    fn walk_to(&mut self, target: Vec2, phase: &str) -> Proof<()> {
        for _ in 0..1500 {
            let delta = target - self.eye.xz();
            if delta.length() < 0.13 {
                return Ok(());
            }
            self.heading = delta.normalize();
            self.step(
                WalkInput {
                    direction: self.heading,
                    ..WalkInput::default()
                },
                VehicleInput::default(),
            )?;
            if self.tick % SAMPLE_TICKS == 0 {
                self.player_frame(phase)?;
            }
        }
        Err(format!(
            "player could not reach {phase} at {target:?} from {:?}",
            self.eye.xz()
        )
        .into())
    }

    fn idle(&mut self, ticks: usize, phase: &str, camera: Option<View>) -> Proof<()> {
        for _ in 0..ticks {
            self.step(WalkInput::default(), VehicleInput::default())?;
            if self.tick % SAMPLE_TICKS == 0 {
                let view =
                    camera.unwrap_or_else(|| self.scene.character_view(self.eye, self.heading));
                self.frame(view, phase)?;
            }
        }
        Ok(())
    }

    fn scoop(&mut self, prefer_berm: bool) -> Proof<()> {
        let field = &self.scene.truck.field;
        let start = self.eye.xz();
        let mut choices: Vec<_> = (0..40)
            .map(|i| Vec2::from_angle(i as f32 * std::f32::consts::TAU / 40.0))
            .filter_map(|direction| {
                let point = start + direction * 1.20;
                if !field.contains(point) || !road::clears_causeway(point, 1.75) {
                    return None;
                }
                let depth = field.surface_at(point) - mud_k10::height(point);
                let score = depth
                    + if prefer_berm {
                        field.berm_at(point) * 7.0
                    } else {
                        field.berm_at(point)
                    };
                Some((score, direction))
            })
            .collect();
        choices.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (_, direction) in choices {
            if self
                .scene
                .snow_action(SnowAction::Dig, self.eye, flat(direction))
            {
                return Ok(());
            }
        }
        Err("no snow inside the player's scoop reach".into())
    }
}

fn flat(p: Vec2) -> Vec3 {
    Vec3::new(p.x, 0.0, p.y)
}

fn road_heights(field: &Field, stations: &[Vec3]) -> Vec<f32> {
    stations.iter().map(|p| field.support_at(p.xz())).collect()
}

fn deepest_rut(lane: Lane, field: &Field, before: &Field) -> (f32, f32) {
    let mut best = (0.0, 0.0);
    for i in -15..=15 {
        let across = i as f32 * 0.10;
        let change: f32 = (0..8)
            .map(|step| lane.point(3.70 + step as f32 * 0.32, across))
            .map(|p| (before.surface_at(p) - field.surface_at(p)).max(0.0))
            .sum();
        if change > best.1 {
            best = (across, change);
        }
    }
    (best.0, best.1 / 8.0)
}

pub(crate) fn capture_shared(out: &Path, motion: bool) -> Proof<()> {
    fs::create_dir_all(out)?;
    if motion {
        fs::create_dir(out.join("frames"))?;
    }
    let (scene, renderer) = if motion {
        let world = World::build()?;
        let mut graphics = Graphics::offscreen(&world, SIZE[0], SIZE[1])?;
        let scene = DeepPlay::new(&mut graphics)?;
        if scene.character.is_none() {
            return Err(
                "the mounted Oxide Andreas Xirtus avatar is required for the motion take".into(),
            );
        }
        (scene, Some(graphics))
    } else {
        (DeepPlay::simulation(false)?, None)
    };
    let lane = scene.truck.field.lane;
    let initial_field = Field::new(lane);
    let initial_mass_kg = scene.truck.field.mass_kg();
    let road_stations = road::route()?;
    let before_road = road_heights(&scene.truck.field, &road_stations);
    let initial_eye = scene.entry_view().eye;
    let mut take = Take {
        scene,
        renderer,
        out,
        eye: initial_eye,
        heading: lane.forward,
        tick: 0,
        plants: 0,
        frames: Vec::new(),
        walk_plow: WalkPlowProof::default(),
    };
    take.scene.toggle_truck();
    for _ in 0..1040 {
        let drive = take.scene.truck.scripted_input();
        take.step(WalkInput::default(), drive)?;
        if take.tick % SAMPLE_TICKS == 0 {
            take.frame(
                lane.view(take.scene.truck.position()),
                "K10 plows the shared drift",
            )?;
        }
        if lane.local(take.scene.truck.position().xz()).x > EXIT_M + 0.36 {
            break;
        }
    }
    let exit_station = lane.local(take.scene.truck.position().xz()).x;
    let berm_after_truck = take.scene.truck.field.berm_kg();
    let (rut_across, rut_depth) = deepest_rut(lane, &take.scene.truck.field, &initial_field);
    if exit_station < EXIT_M || berm_after_truck < 30.0 || rut_depth < 0.11 {
        return Err(format!("K10 failed its shared-field gate: station {exit_station}, berm {berm_after_truck}, rut {rut_depth}").into());
    }
    let field_after_truck = take.scene.truck.field.mass_breakdown();
    println!(
        "Shared snow drive {exit_station:.3} m, rut {rut_depth:.3} m, berms {berm_after_truck:.3} kg"
    );
    take.eye = take.scene.toggle_truck().eye;
    let field_before_walk = take.scene.truck.field.clone();
    take.still(lane.rut_view(), "walk-plow-before.png")?;
    let parked = ParkedTruck::new(&take.scene.truck);
    let rear = parked.point(-3.40, 1.58);
    take.walk_to(rear, "Andreas steps down and walks around the K10")?;
    take.walk_to(
        lane.point((lane.local(rear).x - 0.22).max(5.20), rut_across),
        "Andreas walks into the K10 rut",
    )?;
    take.walk_to(
        lane.point(4.85, rut_across),
        "Andreas walks in the same rut",
    )?;
    let plants_in_run = take.plants;
    let rut_center = take.eye;
    take.still(
        take.scene.character_view(take.eye, take.heading),
        "shared-rut.png",
    )?;
    take.still(lane.rut_view(), "walk-plow-after.png")?;
    let walk_plow_initial =
        take.walk_plow
            .summary(&field_before_walk, &take.scene.truck.field, lane);
    if walk_plow_initial["body_sweep_calls"].as_u64().unwrap_or(0) == 0
        || walk_plow_initial["body_removed_kg"].as_f64().unwrap_or(0.0) <= 0.0
        || walk_plow_initial["max_surface_drop_m"]
            .as_f64()
            .unwrap_or(0.0)
            < 0.05
    {
        return Err(format!("the walk-through-snow plow gate failed: {walk_plow_initial}").into());
    }
    let before_dig = take.scene.truck.field.berm_kg();
    for _ in 0..4 {
        take.scoop(true)?;
        take.idle(15, "Dig snow from the K10 berm", None)?;
    }
    let berm_dug_kg = before_dig - take.scene.truck.field.berm_kg();
    if plants_in_run == 0 || berm_dug_kg < 2.0 {
        return Err(format!(
            "walk/dig failed its gate: {plants_in_run} contact plants, {berm_dug_kg} kg from berm"
        )
        .into());
    }
    let backward = flat(-lane.forward);
    if !take.scene.snow_action(SnowAction::Pack, take.eye, backward)
        || !take
            .scene
            .snow_action(SnowAction::Throw, take.eye, backward + Vec3::Y * 0.04)
    {
        return Err("the player could not pack and throw the berm snow".into());
    }
    take.heading = -lane.forward;
    let throw_view = take.scene.character_view(take.eye, take.heading);
    take.idle(
        150,
        "Throw packed snow back onto the field",
        Some(throw_view),
    )?;
    let landed = take.scene.tools.receipt().landed_kg;
    if landed < 0.10 || take.scene.tools.receipt().flight_kg != 0.0 {
        return Err(
            format!("the thrown snow did not land and transfer: {landed} kg accepted").into(),
        );
    }
    take.still(throw_view, "shared-throw.png")?;

    // Aim into a low spot down the same lane. The foundation remains a terrain
    // height, so the deposit can be encountered by the walker and the truck.
    take.heading = -lane.forward;
    let before_wall = take.scene.truck.field.clone();
    for course in 0..5 {
        if course >= 1 {
            for _ in 0..2 {
                take.scoop(true)?;
            }
            take.scene.snow_action(SnowAction::Pack, take.eye, backward);
        }
        if !take.scene.snow_action(SnowAction::Wall, take.eye, backward) {
            return Err(format!("the wall rejected course {}", course + 1).into());
        }
        take.idle(24, "Build a wall with packed berm snow", None)?;
    }
    let wall = take.scene.tools.receipt();
    let wall_at = Vec2::from_array(wall.wall_xz_m.ok_or("wall did not produce a site")?);
    let wall_y = take.scene.truck.field.surface_at(wall_at);
    let wall_rise_m = wall_y - before_wall.surface_at(wall_at);
    let baseline_wall_clearance_m =
        wall_probe(before_wall, &mut take.scene.session, wall_at, take.heading)?;
    let placed_wall_clearance_m = wall_probe(
        take.scene.truck.field.clone(),
        &mut take.scene.session,
        wall_at,
        take.heading,
    )?;
    let wall_blocks_walk = baseline_wall_clearance_m > 0.10 && placed_wall_clearance_m < -0.10;
    println!(
        "Shared snow walker {plants_in_run} plants, berm scoop {berm_dug_kg:.3} kg, thrown {landed:.3} kg landed, wall {:.3} kg",
        wall.wall_kg
    );
    let wall_view = take.scene.character_view(take.eye, take.heading);
    take.still(wall_view, "shared-wall.png")?;

    take.walk_to(
        lane.point(5.25, -1.84),
        "Carry more snow to the snowman site",
    )?;
    let figure_heading = lane.forward;
    let figure_at = take.eye.xz() + figure_heading * 0.82;
    let mut stacked = 0;
    for piece in 0..3 {
        for _ in 0..16 {
            for _ in 0..4 {
                if take.scene.tools.mass_kg() >= 11.96 {
                    break;
                }
                take.scoop(false)?;
            }
            take.scene
                .snow_action(SnowAction::Pack, take.eye, flat(figure_heading));
            if take.scene.stack_snowball(take.eye, figure_heading) {
                stacked += 1;
                take.heading = figure_heading;
                take.idle(42, "Stack the snowman from shared snow", None)?;
                break;
            }
            take.heading = figure_heading;
            take.idle(15, "Dig and pack the next snowman piece", None)?;
        }
        if stacked != piece + 1 {
            return Err(format!(
                "snowman piece {} could not be stacked: {}",
                piece + 1,
                take.scene.snowman_prompt()
            )
            .into());
        }
    }
    let field = &take.scene.truck.field;
    let figure_y = field.surface_at(figure_at);
    let angle = lane.across() * -2.78 + lane.forward * 1.76;
    let figure_view = View {
        eye: Vec3::new(
            figure_at.x + angle.x,
            figure_y + 1.55,
            figure_at.y + angle.y,
        ),
        target: Vec3::new(figure_at.x, figure_y + 0.76, figure_at.y),
        fov: 43.0,
    };
    take.idle(
        75,
        "Snowman, finished in the shared drift",
        Some(figure_view),
    )?;
    take.still(figure_view, "shared-snowman.png")?;
    let tools = take.scene.tools.receipt();
    let field = &take.scene.truck.field;
    let figure_kg = take.scene.snowman.mass_kg();
    let field_final_kg = field.mass_kg();
    let residual_kg = initial_mass_kg - field_final_kg - take.scene.tools.mass_kg() - figure_kg;
    let roads_exact = before_road == road_heights(field, &road_stations);
    if tools.wall_kg < 15.0
        || tools.figure_feed_kg < 40.0
        || residual_kg.abs() > 0.035
        || !roads_exact
    {
        return Err(format!("shared snow accounting failed: wall {} kg, figure {figure_kg} kg, mass residual {residual_kg} kg, protected road exact {roads_exact}", tools.wall_kg).into());
    }
    let receipt = json!({
        "resolution": SIZE, "fps": FPS, "frames": take.frames,
        "character": if take.renderer.is_some() { Some("Oxide Andreas Xirtus") } else { None },
        "npcs": 0, "truck_exit_station_m": exit_station,
        "rut_across_m": rut_across, "average_rut_cut_m": rut_depth,
        "walker_rut_sample_m": rut_center.to_array(), "boot_contacts_to_berm": plants_in_run,
        "berm_after_truck_kg": berm_after_truck, "berm_dug_in_first_pass_kg": berm_dug_kg,
        "wall_surface_m": wall_y, "wall_rise_m": wall_rise_m, "wall_blocks_walk": wall_blocks_walk,
        "baseline_wall_clearance_m": baseline_wall_clearance_m,
        "placed_wall_clearance_m": placed_wall_clearance_m,
        "tools": tools, "snowman_pieces": stacked, "snowman_kg": figure_kg,
        "initial_field_kg": initial_mass_kg, "truck_field": field_after_truck,
        "final_field": field.mass_breakdown(), "left_in_inventory_kg": take.scene.tools.mass_kg(),
        "residual_kg": residual_kg, "road_stations": road_stations.len(), "road_support_exact": roads_exact,
        "walk_plow": walk_plow_initial,
    });
    fs::write(
        out.join("walk-plow.json"),
        serde_json::to_vec_pretty(&walk_plow_initial)?,
    )?;
    fs::write(
        out.join("receipt.json"),
        serde_json::to_vec_pretty(&receipt)?,
    )?;
    println!("{receipt}");
    Ok(())
}
