// SPDX-License-Identifier: MPL-2.0
//! Fixed-tick proof through the ordinary 601 contact, draw, and journal paths.

use super::{
    ContactPlay, Graphics, Season, View, World, base_height, road, seasonal_play, snow_rake_view,
};
use crate::rainline::{
    contact_trail::drive::{self, DriveSession, Route},
    foot_surface,
    walk::{STANDING_EYE_M, WalkInput},
};
use bevy_math::{Vec2, Vec3, Vec3Swizzles};
use foreplay_gameplay::VehicleInput;
use serde_json::{Value, json};
use std::{error::Error, fs, path::Path};

#[path = "snow_ledge_motion.rs"]
mod snow_ledge_motion;
pub(crate) use snow_ledge_motion::{capture_ledge_loads, capture_snow_ledge};

const SIZE: [u32; 2] = [960, 600];
const FPS: u32 = 24;
const TICKS_PER_FRAME: usize = 120 / FPS as usize;
const CONTACT_TIME: f32 = 5.25;

type ProofResult<T> = Result<T, Box<dyn Error>>;

struct Film<'a> {
    output: &'a Path,
    graphics: Graphics,
    frames: Vec<Value>,
}

impl Film<'_> {
    fn frame(
        &mut self,
        view: View,
        phase: &str,
        tick: usize,
        station: f32,
        speed: f32,
    ) -> ProofResult<()> {
        let frame = self.frames.len();
        self.graphics
            .capture(view, CONTACT_TIME + frame as f32 / FPS as f32)?
            .save(self.output.join(format!("frames/frame-{frame:04}.png")))?;
        self.frames.push(json!({
            "frame": frame, "phase": phase, "tick": tick, "station_m": station,
            "speed_mps": speed, "camera": camera(view),
        }));
        Ok(())
    }
}

fn camera(view: View) -> Value {
    json!({"eye_m": view.eye.to_array(), "target_m": view.target.to_array(), "fov_deg": view.fov})
}

fn original_rake(play: &mut ContactPlay) -> ProofResult<(View, Vec2)> {
    let approach = &foot_surface::zones()?[0];
    let start = approach.point(0.4, 0.0);
    let forward = approach.forward;
    let mut eye = Vec3::new(start.x, base_height(start) + STANDING_EYE_M, start.y);
    let mut first = None;
    for tick in 0..310 {
        let events = play.foot_tick(
            &mut eye,
            WalkInput {
                direction: forward,
                sprint: true,
                slide: tick >= 112,
            },
        )?;
        first = first.or(events.step_at);
    }
    let mark = first.ok_or("the archived rake camera could not find its first winter boot mark")?;
    let h = play
        .session
        .seasonal_contact(mark, seasonal_play::SeasonalContactKind::Boot, 1.0)
        .ok_or("no winter support below the rake camera")?;
    Ok((
        snow_rake_view(
            mark,
            forward,
            base_height(mark) + h.surface_height_m - h.bed_height_m,
        ),
        mark,
    ))
}

fn draw_state(
    play: &mut ContactPlay,
    film: &mut Film<'_>,
    focus: Vec2,
    dt: f32,
    force: bool,
) -> ProofResult<()> {
    play.project_season(&mut film.graphics, focus, dt);
    play.project(&mut film.graphics, dt, force)?;
    play.pose(&mut film.graphics);
    Ok(())
}

fn terrain_height(session: &DriveSession, point: Vec2) -> f32 {
    let snow = session
        .season
        .as_ref()
        .and_then(|season| season.sample(point));
    let surface = snow.map_or(0.0, |pack| pack.snow_depth_m + pack.crust_depth_m);
    let mark = session
        .foot_trail()
        .sample(seasonal_play::SUPPORT_ID, point.to_array());
    base_height(point) + (surface + mark.rim_m - mark.depth_m).max(0.0)
}

fn road_probe(session: &DriveSession, stations: &[Vec3]) -> Vec<[f32; 5]> {
    stations
        .iter()
        .map(|p| {
            let xz = p.xz();
            let snowy = session
                .foot_trail()
                .sample(seasonal_play::SUPPORT_ID, xz.to_array());
            let dirt = session.trail().sample(drive::SUPPORT_ID, xz.to_array());
            [
                session.snow_tire_support(xz),
                snowy.depth_m,
                snowy.rim_m,
                dirt.depth_m,
                dirt.rim_m,
            ]
        })
        .collect()
}

fn check_road(
    session: &DriveSession,
    stations: &[Vec3],
    before: &[[f32; 5]],
    phase: &str,
) -> ProofResult<()> {
    let now = road_probe(session, stations);
    if let Some((i, (prior, current))) = before
        .iter()
        .zip(&now)
        .enumerate()
        .find(|(_, (prior, current))| prior != current || current[1..] != [0.0; 4])
    {
        return Err(format!("protected Causeway station {i} at {:?} changed during {phase}: {prior:?} → {current:?}", stations[i].xz()).into());
    }
    Ok(())
}

fn driving_view(session: &DriveSession, route: &Route, station: f32) -> View {
    let car = session.vehicle();
    let forward = (route.at(station + 1.0) - route.at(station - 0.8))
        .xz()
        .normalize_or(Vec2::Y);
    let side = forward.perp();
    let p = car.pos.xz();
    let eye = p - forward * 3.3 + side * 2.5;
    let target = p + forward * 0.20;
    View {
        eye: Vec3::new(
            eye.x,
            terrain_height(session, eye).max(car.pos.y - 0.38) + 1.12,
            eye.y,
        ),
        target: Vec3::new(target.x, car.pos.y - 0.05, target.y),
        fov: 54.0,
    }
}

fn tread_view(session: &DriveSession, route: &Route, at: Vec2) -> View {
    let (station, _) = route.nearest(at);
    let forward = (route.at(station + 0.8) - route.at(station - 0.8))
        .xz()
        .normalize_or(Vec2::Y);
    snow_rake_view(at, forward, terrain_height(session, at) + 0.03)
}

pub(crate) fn capture_snow_drive(output: &Path, motion: bool) -> ProofResult<()> {
    fs::create_dir_all(output)?;
    let journal = output.join("player-journal");
    if journal.try_exists()? {
        return Err("snow drive proof requires a fresh output directory".into());
    }
    let mut world = World::build()?;
    let (mut play, _) = ContactPlay::prepare(&mut world, Some(&journal), None, false)?;
    play.session.select_season(Season::Winter);
    let (rake, boot) = original_rake(&mut play)?;
    let mut film = if motion {
        fs::create_dir(output.join("frames"))?;
        Some(Film {
            output,
            graphics: Graphics::offscreen(&world, SIZE[0], SIZE[1])?,
            frames: Vec::new(),
        })
    } else {
        None
    };
    if let Some(film) = &mut film {
        play.project_season(&mut film.graphics, boot, 0.9);
        play.project(&mut film.graphics, 0.0, true)?;
        film.graphics.set_local_snow_shadows(false);
        film.graphics
            .capture(rake, CONTACT_TIME)?
            .save(output.join("rake-baseline.png"))?;
        for _ in 0..12 {
            film.frame(rake, "archive-rake", 0, 0.0, 0.0)?;
        }
        film.graphics.set_local_snow_shadows(true);
        film.graphics
            .capture(rake, CONTACT_TIME)?
            .save(output.join("rake-local-shadow.png"))?;
    }
    let stations = road::route()?;
    let road_before = road_probe(&play.session, &stations);
    play.session.prepare_snow_tire_route()?;
    check_road(&play.session, &stations, &road_before, "strip setup")?;
    let initial_stamp_count = play.session.stamps();
    let route = Route::new()?;
    let start_position = play.session.vehicle().pos.xz();
    let mut peak_speed_mps = 0.0_f32;
    let mut peak_airborne_kg = 0.0_f64;
    let mut tick = 0;
    let mut station = 2.2;
    if let Some(film) = &mut film {
        let focus = play.session.vehicle().pos.xz();
        draw_state(&mut play, film, focus, 0.9, true)?;
    }
    while station < 13.35 && tick < 900 {
        let (at, error) = route.nearest(play.session.vehicle().pos.xz());
        if error > 2.2 {
            return Err(
                format!("601 left the snow route at {at:.2} m, lateral {error:.2} m").into(),
            );
        }
        let input = drive::controls(play.session.vehicle(), &route, at, false, false);
        play.session.step_120hz(&input)?;
        tick += 1;
        let car = play.session.vehicle();
        let speed = car.vel.xz().length();
        station = route.nearest(car.pos.xz()).0;
        peak_speed_mps = peak_speed_mps.max(speed);
        let clumps = play
            .session
            .season
            .as_ref()
            .ok_or("snowpack missing during the drive")?
            .clumps()
            .receipt();
        peak_airborne_kg = peak_airborne_kg.max(clumps.airborne_kg);
        if tick % 120 == 0 {
            eprintln!("601 snow take at tick {tick}, station {station:.2} m, speed {speed:.2} m/s");
            check_road(&play.session, &stations, &road_before, "tire run")?;
        }
        if let Some(film) = &mut film
            && tick % TICKS_PER_FRAME == 0
        {
            let focus = (car.pos - car.forward() * 0.70).xz();
            let view = driving_view(&play.session, &route, station);
            draw_state(&mut play, film, focus, 1.0 / FPS as f32, false)?;
            film.frame(view, "tire-run", tick, station, speed)?;
        }
    }
    if station < 13.3 {
        return Err(format!(
            "601 stalled at {station:.2} m, position {:?}, stats {:?}",
            play.session.vehicle().pos,
            play.session.snow_tire_stats()
        )
        .into());
    }
    let end_station = station;
    let pause = VehicleInput {
        brake: 0.85,
        handbrake: true,
        ..Default::default()
    };
    for step in 0..210 {
        play.session.step_120hz(&pause)?;
        tick += 1;
        if let Some(film) = &mut film
            && step < 50
            && tick % TICKS_PER_FRAME == 0
        {
            let view = driving_view(&play.session, &route, end_station);
            draw_state(&mut play, film, view.target.xz(), 1.0 / FPS as f32, false)?;
            film.frame(
                view,
                "brake-and-settle",
                tick,
                station,
                play.session.vehicle().vel.xz().length(),
            )?;
        }
    }
    let stats = play.session.snow_tire_stats();
    if stats
        .iter()
        .any(|material| material.stamps == 0 || material.excavated_m3 <= 0.0)
    {
        return Err(format!("601 did not excavate all three snow states: {stats:?}").into());
    }
    let season = play
        .session
        .season
        .as_ref()
        .ok_or("winter pack absent before save")?;
    let clumps = season.clumps().receipt();
    let clump_state = serde_json::to_value(&clumps)?;
    let clump_mesh = season.clumps().mesh();
    if peak_airborne_kg <= 0.0
        || clump_mesh.indices.is_empty()
        || clumps.settled == 0
        || clumps.residual_kg.abs() > (clumps.emitted_kg * 0.005).max(1e-8)
    {
        return Err(format!("no paid visible clumps followed the tire: {clump_state}").into());
    }
    check_road(&play.session, &stations, &road_before, "settling")?;
    let (patch, _) = play
        .session
        .foot_trail()
        .cells(seasonal_play::SUPPORT_ID)
        .filter(|(p, entry)| {
            entry.depth_m > 0.004 && (4.8..8.2).contains(&route.nearest(Vec2::from_array(*p)).0)
        })
        .max_by(|(_, a), (_, b)| a.depth_m.total_cmp(&b.depth_m))
        .ok_or("crust rut did not leave a measurable tread")?;
    let patch = Vec2::from_array(patch);
    let close = tread_view(&play.session, &route, patch);
    let stats = serde_json::to_value(stats)?;
    let tire_stamps = play.session.stamps() - initial_stamp_count;
    let feet = play.session.foot_trail().checkpoint();
    let pack = season.checkpoint();
    let car_at_save = play.session.vehicle().pos;
    play.save(car_at_save, 0.0, -0.3, 53.0)?;
    let mut shadow_changed_px = 0;
    let mut frames = Vec::new();
    let mut adapter = None;
    if let Some(mut take) = film {
        draw_state(&mut play, &mut take, patch, 0.9, true)?;
        take.graphics.set_local_snow_shadows(false);
        let broad = take.graphics.capture(close, CONTACT_TIME)?;
        broad.save(output.join("tread-broad-shadow.png"))?;
        take.graphics.set_local_snow_shadows(true);
        let local = take.graphics.capture(close, CONTACT_TIME)?;
        local.save(output.join("tread-local-shadow.png"))?;
        shadow_changed_px = broad
            .pixels()
            .zip(local.pixels())
            .filter(|(a, b)| (0..3).any(|channel| a[channel].abs_diff(b[channel]) >= 4))
            .count();
        if shadow_changed_px < 40 {
            return Err(
                format!("local tread shadows changed only {shadow_changed_px} pixels").into(),
            );
        }
        for _ in 0..18 {
            take.frame(close, "saved-tread", tick, end_station, 0.0)?;
        }
        adapter = Some(format!(
            "{} ({:?})",
            take.graphics.adapter().name,
            take.graphics.adapter().backend
        ));
        frames = take.frames;
    }
    drop(play);
    drop(world);

    let mut reopened_world = World::build()?;
    let (mut reopened, saved) =
        ContactPlay::prepare(&mut reopened_world, Some(&journal), None, false)?;
    let saved = saved.ok_or("the new Rainline session did not read the player journal")?;
    let cold = reopened
        .session
        .season
        .as_ref()
        .ok_or("winter pack absent after reopen")?;
    let cold_clumps = cold.clumps();
    let cold_mesh = cold_clumps.mesh();
    check_road(&reopened.session, &stations, &road_before, "cold reopen")?;
    let same_geometry = clump_mesh.indices == cold_mesh.indices
        && bytemuck::cast_slice::<_, u8>(&clump_mesh.vertices)
            == bytemuck::cast_slice::<_, u8>(&cold_mesh.vertices);
    if feet != reopened.session.foot_trail().checkpoint()
        || pack != cold.checkpoint()
        || serde_json::to_value(cold_clumps.receipt())? != clump_state
        || !same_geometry
        || saved.player_xyz_m != car_at_save.to_array()
        || reopened.session.vehicle().pos != car_at_save
    {
        return Err(
            "cold reopen changed the 601, ruts, packed snow, clumps, or the protected road".into(),
        );
    }
    if motion {
        let mut take = Film {
            output,
            graphics: Graphics::offscreen(&reopened_world, SIZE[0], SIZE[1])?,
            frames,
        };
        draw_state(&mut reopened, &mut take, patch, 0.9, true)?;
        take.graphics
            .capture(close, CONTACT_TIME)?
            .save(output.join("tread-after-reopen.png"))?;
        for _ in 0..24 {
            take.frame(close, "cold-reopen", tick, end_station, 0.0)?;
        }
        frames = take.frames;
    }
    let receipt = json!({
        "adapter": adapter, "resolution_px": SIZE, "fps": FPS, "ticks": tick,
        "rake_camera": camera(rake), "tread_camera": camera(close), "tread_focus_xz_m": patch.to_array(),
        "start_xz_m": start_position.to_array(), "end_station_m": end_station,
        "peak_speed_mps": peak_speed_mps, "snow_states": stats, "cold_reopen": "exact",
        "all_tire_stamps": tire_stamps,
        "clumps": clump_state, "peak_airborne_kg": peak_airborne_kg,
        "protected_road_stations": stations.len(), "road_support_delta_m": 0.0,
        "shadow_changed_px": shadow_changed_px, "frame_count": frames.len(),
    });
    fs::write(
        output.join("receipt.json"),
        serde_json::to_vec_pretty(&receipt)?,
    )?;
    if motion {
        fs::write(output.join("timeline.json"), serde_json::to_vec(&frames)?)?;
    }
    println!("{receipt}");
    Ok(())
}
