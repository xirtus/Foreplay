// SPDX-License-Identifier: MPL-2.0
//! Replays fixed-tick control inputs on the playable bike. The film supplies
//! the pacing benchmark and the optical references, never wheel positions.

use std::{
    fs,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
};

use bevy_math::{Vec3, Vec3Swizzles};
use foreplay_physics::bmx::{BMX_DT, BMX_WHEELBASE, BmxInput};

use super::{
    FrameCamera, Mesh,
    camera::{self, FilmFrame, View},
    donors::Donors,
    render::FilmRenderer,
    ride::{FILM_END, FILM_START, GATES, ROUTE, RideSession},
};

pub const HELP: &str = "Playable reference verification

  threadline_film ride-verify [--reference FILM.jsonl] [--output RECEIPT.json] [--oxide]
  threadline_film ride-stills --bike BIKE.glb --rider ANDREAS.glb --output DIRECTORY
  threadline_film ride-frames --bike BIKE.glb --rider ANDREAS.glb --output DIRECTORY
     [--view side|left|front|behind|chase|pov] [--from S --until S --every S]
     [--pedal 0..1, to pedal through it instead of braking]

The replay steers and brakes the normal mounted bike on Rainslot. Each physical
cue is compared with both film rigs at its matching station.";

fn control(ride: &RideSession) -> BmxInput {
    let speed = ride.bike.speed();
    let basis = ride.bike.forward();
    let right = basis.cross(Vec3::Y);
    let station = ride.station.max(0.) + 0.72 + speed * 0.10;
    let track = ride.world.sample(station);
    // Set up left of the crown before the turn at 205 m. The pilot chooses
    // this line through normal steering inputs, as a rider would.
    let margin = (1. - ((station - 204.8) / 3.1).abs()).clamp(0., 1.);
    let offset = -0.12 * margin * margin * (3. - 2. * margin);
    let target = track.position + track.tangent.cross(Vec3::Y).normalize() * offset;
    let difference = (target - ride.bike.position).xz();
    let curvature = 2.0 * difference.dot(right.xz()) / difference.length_squared().max(0.55);
    let steer_limit = 0.68 / (1. + 0.018 * speed * speed);
    let steer = (0.78 * (curvature * BMX_WHEELBASE).atan() / steer_limit).clamp(-1., 1.);
    let (desired_station, desired_speed) =
        camera::motion(ROUTE, (FILM_START + ride.elapsed()).min(FILM_END));
    let pace = desired_speed + (0.48 * (desired_station - ride.station)).clamp(-2.7, 2.7);
    let corner = (3.4 / curvature.abs().max(0.01)).sqrt();
    let target_speed = pace.clamp(0.85, 7.7).min(corner);
    let error = target_speed - speed;
    let brake = (-error * 0.41).clamp(0., 1.);
    BmxInput {
        steer,
        pedal: (error * 0.60).clamp(0., 1.),
        front_brake: brake * 0.73,
        rear_brake: brake * 0.58,
        pump: if (229.92..230.82).contains(&ride.station) {
            0.68
        } else {
            0.
        },
        hop: false,
    }
}

#[derive(Debug, Clone, Copy)]
struct CameraPair {
    filmed: FilmFrame,
    live: FilmFrame,
    clearance: f32,
}

struct Replay {
    ride: RideSession,
    cues: Vec<[CameraPair; 2]>,
    max_travel: [f32; 2],
    surfaces: [u32; 4],
    lateral_max: f32,
    covered_ticks: u32,
    root_ticks: [Option<u32>; 2],
    camera_checks: u32,
    min_clearance: [f32; 2],
    max_step: [f32; 2],
    previous_cameras: Option<[FrameCamera; 2]>,
}

const VIEWS: [View; 2] = [View::Pov, View::Chase];

fn clearance(ride: &RideSession, camera: FrameCamera) -> f32 {
    let eye = camera.eye;
    ride.world
        .clearance(eye)
        .min(eye.y - ride.world.height(eye.x, eye.z))
}

fn start(oxide: bool) -> Result<Replay, String> {
    let mut ride = RideSession::new();
    if oxide {
        ride.enable_oxide()?;
    }
    let mut replay = Replay {
        ride,
        cues: Vec::new(),
        max_travel: [0.; 2],
        surfaces: [0; 4],
        lateral_max: 0.,
        covered_ticks: 0,
        root_ticks: [None; 2],
        camera_checks: 0,
        min_clearance: [f32::MAX; 2],
        max_step: [0.; 2],
        previous_cameras: None,
    };
    for _ in 0..((FILM_END - FILM_START + 6.) / BMX_DT).round() as u32 {
        let input = control(&replay.ride);
        replay.ride.step(input);
        let bike = &replay.ride.bike;
        if !bike.position.is_finite() || !bike.velocity.is_finite() {
            return Err(format!(
                "nonfinite bike state at tick {}",
                replay.ride.ticks
            ));
        }
        let (_, side, distance) = replay
            .ride
            .world
            .ride_station(bike.position.x, bike.position.z);
        replay.lateral_max = replay.lateral_max.max(side.abs().max(distance));
        if bike.wheels.iter().any(|wheel| wheel.contact) {
            replay.covered_ticks += 1;
        }
        for (index, wheel) in bike.wheels.iter().enumerate() {
            replay.max_travel[index] = replay.max_travel[index].max(wheel.travel);
            if wheel.contact {
                if let Some(count) = replay.surfaces.get_mut(wheel.surface.material as usize) {
                    *count += 1;
                }
                if wheel.surface.material == 2 && replay.root_ticks[index].is_none() {
                    replay.root_ticks[index] = Some(replay.ride.ticks);
                }
            }
        }
        if replay.ride.ticks % 8 == 0 || replay.ride.finished() {
            let cameras = VIEWS.map(|view| replay.ride.frame(view).camera);
            for (index, camera) in cameras.into_iter().enumerate() {
                let gap = clearance(&replay.ride, camera);
                if !gap.is_finite() || !camera.target.is_finite() || !camera.up.is_finite() {
                    return Err(format!("invalid live camera at tick {}", replay.ride.ticks));
                }
                replay.min_clearance[index] = replay.min_clearance[index].min(gap);
                if let Some(previous) = replay.previous_cameras {
                    replay.max_step[index] =
                        replay.max_step[index].max(previous[index].eye.distance(camera.eye));
                }
            }
            replay.previous_cameras = Some(cameras);
            replay.camera_checks += 1;
        }
        if let Some((gate, _)) = GATES.get(replay.cues.len())
            && replay.ride.gates > replay.cues.len()
        {
            let at = reference_at(*gate);
            let pair = VIEWS.map(|view| {
                let filmed = camera::route_frame(&replay.ride.world, ROUTE, at, view);
                let live = replay.ride.frame(view);
                CameraPair {
                    filmed,
                    live,
                    clearance: clearance(&replay.ride, live.camera),
                }
            });
            replay.cues.push(pair);
        }
        if replay.ride.finished() {
            break;
        }
    }
    Ok(replay)
}

fn reference_at(station: f32) -> f32 {
    let (mut lo, mut hi) = (FILM_START, FILM_END);
    for _ in 0..21 {
        let mid = (lo + hi) * 0.5;
        if camera::station_at(ROUTE, mid) < station {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (hi + lo) * 0.5
}

fn angle(a: FrameCamera, b: FrameCamera) -> f32 {
    (a.target - a.eye)
        .normalize()
        .angle_between((b.target - b.eye).normalize())
        .to_degrees()
}

fn json_frame(frame: FilmFrame) -> serde_json::Value {
    serde_json::json!({
        "view": format!("{:?}", frame.view),
        "station": frame.station,
        "speed": frame.speed,
        "eye": frame.camera.eye.to_array(),
        "target": frame.camera.target.to_array(),
        "front": frame.front.to_array(),
        "rear": frame.rear.to_array(),
        "fisheye": frame.camera.fisheye,
        "fov_y": frame.camera.fov_y,
    })
}

fn film_receipt(path: &Path, ride: &RideSession) -> Result<usize, String> {
    let file = fs::File::open(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let mut frames = 0;
    let mut cues = [false; 2];
    for line in BufReader::new(file).lines() {
        let line = line.map_err(|error| format!("read reference: {error}"))?;
        let frame: serde_json::Value = serde_json::from_str(&line)
            .map_err(|error| format!("decode film telemetry: {error}"))?;
        if frame["route"] != ROUTE.slug() {
            continue;
        }
        let Some(time) = frame["route_seconds"].as_f64() else {
            continue;
        };
        if (f64::from(FILM_START)..f64::from(FILM_END)).contains(&time) {
            frames += 1;
            for (index, (seconds, view)) in [(38., View::Pov), (59., View::Chase)]
                .into_iter()
                .enumerate()
            {
                if (time - seconds).abs() < 0.001 {
                    let expected = camera::route_frame(&ride.world, ROUTE, seconds as f32, view);
                    let matches_vector = |field, v: Vec3| {
                        serde_json::from_value::<[f32; 3]>(frame[field].clone())
                            .is_ok_and(|recorded| Vec3::from_array(recorded).distance(v) < 0.002)
                    };
                    cues[index] = frame["camera"] == format!("{view:?}")
                        && frame["fisheye"] == expected.camera.fisheye
                        && frame["fov_y_radians"].as_f64().is_some_and(|fov| {
                            (fov - f64::from(expected.camera.fov_y)).abs() < 0.001
                        })
                        && matches_vector("eye", expected.camera.eye)
                        && matches_vector("target", expected.camera.target)
                        && matches_vector("up", expected.camera.up);
                }
            }
        }
    }
    if frames != 900 || cues != [true; 2] {
        return Err(format!(
            "reference does not contain 900 Rainslot frames and both authored camera cues: {frames}, {cues:?}"
        ));
    }
    Ok(frames)
}

fn receipt(
    replay: &Replay,
    reference_frames: Option<usize>,
    deterministic: bool,
) -> serde_json::Value {
    serde_json::json!({
        "route": ROUTE.slug(), "film_window_seconds": [FILM_START, FILM_END],
        "finished": replay.ride.finished(), "deterministic": deterministic, "station": replay.ride.station,
        "seconds": replay.ride.elapsed(), "ticks": replay.ride.ticks, "distance": replay.ride.distance,
        "gate_count": replay.ride.gates, "collisions": replay.ride.collisions,
        "maximum_suspension_mm": replay.max_travel.map(|metres| metres * 1000.),
        "root_first_contact_tick": replay.root_ticks, "contact_ticks_by_card": replay.surfaces,
        "max_lateral_error_m": replay.lateral_max, "grounded_ticks": replay.covered_ticks,
        "camera_sample_order": ["Pov", "Chase"],
        "camera_samples_per_view": replay.camera_checks,
        "camera_min_clearance_m": replay.min_clearance,
        "camera_max_eye_step_m": replay.max_step,
        "reference_frames": reference_frames,
        "oxide": replay.ride.oxide_status().map(|(ticks, stamina, position)|
            serde_json::json!({"ticks":ticks, "stamina": stamina, "position":position.to_array()})),
        "camera_pairs": replay.cues.iter().map(|pair| pair.map(|cue| serde_json::json!({
            "film": json_frame(cue.filmed), "live": json_frame(cue.live),
            "eye_offset_m": cue.filmed.camera.eye.distance(cue.live.camera.eye),
            "aim_delta_deg": angle(cue.filmed.camera, cue.live.camera), "live_clearance_m": cue.clearance,
        }))).collect::<Vec<_>>()
    })
}

pub fn run(mut args: impl Iterator<Item = String>) -> Result<(), String> {
    let (mut reference, mut output, mut oxide) = (None, None, false);
    while let Some(option) = args.next() {
        match option.as_str() {
            "--oxide" => oxide = true,
            "--reference" => {
                reference = args
                    .next()
                    .map(PathBuf::from)
                    .ok_or("missing reference path")
                    .map(Some)?
            }
            "--output" => {
                output = args
                    .next()
                    .map(PathBuf::from)
                    .ok_or("missing output path")
                    .map(Some)?
            }
            _ => return Err(format!("unknown ride-verify option {option:?}")),
        }
    }
    let replay = start(oxide)?;
    let frames = reference
        .as_deref()
        .map(|path| film_receipt(path, &replay.ride))
        .transpose()?;
    let second = start(oxide)?;
    let deterministic = replay.ride.bike == second.ride.bike
        && replay.ride.ticks == second.ride.ticks
        && replay.ride.oxide_status() == second.ride.oxide_status();
    let result = serde_json::to_string_pretty(&receipt(&replay, frames, deterministic))
        .map_err(|error| error.to_string())?;
    if let Some(output) = output {
        fs::write(&output, &result).map_err(|error| format!("{}: {error}", output.display()))?;
    }
    println!("{result}");
    validate(&replay, deterministic)
}

fn validate(replay: &Replay, deterministic: bool) -> Result<(), String> {
    if !replay.ride.finished() || replay.cues.len() != GATES.len() {
        return Err(format!(
            "playable run missed a gate or finish at {:.2} m after {:.2}s ({} crossings)",
            replay.ride.station,
            replay.ride.elapsed(),
            replay.ride.gates
        ));
    }
    if !deterministic
        || replay.surfaces[1..].contains(&0)
        || replay.root_ticks.iter().any(Option::is_none)
    {
        return Err(
            "playable run did not reproduce both wheel contacts on the root, wet rock and timber"
                .into(),
        );
    }
    if let Some((ticks, _, _)) = replay.ride.oxide_status()
        && ticks != u64::from(replay.ride.ticks / 2)
    {
        return Err(format!("Oxide only advanced {ticks} native ticks"));
    }
    if replay.ride.collisions != 0 || replay.ride.elapsed() > 31. {
        return Err(format!(
            "paced ride lost its clean line: {} impacts in {:.2}s",
            replay.ride.collisions,
            replay.ride.elapsed()
        ));
    }
    if replay.min_clearance.iter().any(|gap| *gap < 0.14) {
        return Err(format!(
            "moving camera came too close to a solid: {:?} m",
            replay.min_clearance
        ));
    }
    for cue in replay.cues.iter().flatten() {
        if cue.live.camera.fisheye != cue.filmed.camera.fisheye
            || cue.clearance < 0.14
            || cue.live.camera.eye.distance(cue.filmed.camera.eye) > 0.95
            || angle(cue.live.camera, cue.filmed.camera) > 25.
        {
            return Err(format!(
                "play camera {:?} diverged from film at {:.2} m",
                cue.live.view, cue.live.station
            ));
        }
    }
    Ok(())
}

pub fn stills(mut args: impl Iterator<Item = String>) -> Result<(), String> {
    let (mut bike, mut rider, mut output) = (None, None, None);
    while let Some(option) = args.next() {
        let path = PathBuf::from(
            args.next()
                .ok_or_else(|| format!("missing path for {option}"))?,
        );
        match option.as_str() {
            "--bike" => bike = Some(path),
            "--rider" => rider = Some(path),
            "--output" => output = Some(path),
            _ => return Err(format!("unknown ride-stills option {option:?}")),
        }
    }
    let (Some(bike), Some(rider), Some(output)) = (bike, rider, output) else {
        return Err("ride-stills requires --bike, --rider and --output".into());
    };
    let replay = start(false)?;
    validate(&replay, true)?;
    let donors = Donors::load(&bike, &rider)?;
    fs::create_dir_all(&output).map_err(|error| format!("{}: {error}", output.display()))?;
    let (width, height) = (1280, 720);
    let mut renderer = pollster::block_on(FilmRenderer::new(
        width,
        height,
        &replay.ride.world.mesh(),
        ROUTE,
        donors.rider_albedo(),
    ))?;
    let mut mesh = Mesh::default();
    for ((gate, _), pair) in GATES.iter().zip(replay.cues) {
        let at = reference_at(*gate);
        for cue in pair {
            for (kind, frame) in [("film", cue.filmed), ("play", cue.live)] {
                donors.pose(&frame, &mut mesh);
                let rgba = renderer.frame(frame.camera, &mesh, at)?;
                let path =
                    output.join(format!("{gate:.0}-{:?}-{kind}.png", cue.live.view).to_lowercase());
                if path.exists() {
                    return Err(format!("choose an unused output: {}", path.display()));
                }
                image::save_buffer(&path, &rgba, width, height, image::ColorType::Rgba8)
                    .map_err(|error| format!("{}: {error}", path.display()))?;
            }
        }
    }
    println!("Saved film and playable matches to {}", output.display());
    Ok(())
}

/// The autopilot's ride seen from close by, to judge the rider frame by frame.
pub fn frames(mut args: impl Iterator<Item = String>) -> Result<(), String> {
    let (mut bike, mut rider, mut output) = (None, None, None);
    let (mut from, mut until, mut every) = (2.0f32, 3.0f32, 0.1f32);
    let mut view = "side".to_owned();
    let mut pedal = None;
    while let Some(option) = args.next() {
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {option}"))?;
        let number = || {
            value
                .parse::<f32>()
                .map_err(|_| format!("invalid value for {option}: {value:?}"))
        };
        match option.as_str() {
            "--bike" => bike = Some(PathBuf::from(value)),
            "--rider" => rider = Some(PathBuf::from(value)),
            "--output" => output = Some(PathBuf::from(value)),
            "--from" => from = number()?,
            "--until" => until = number()?,
            "--every" => every = number()?.max(BMX_DT),
            "--view" => view = value,
            "--pedal" => pedal = Some(number()?),
            _ => return Err(format!("unknown ride-frames option {option:?}")),
        }
    }
    let (Some(bike), Some(rider), Some(output)) = (bike, rider, output) else {
        return Err("ride-frames requires --bike, --rider and --output".into());
    };
    let beside = match view.as_str() {
        "side" => Some(Vec3::new(2.5, 0.75, 0.1)),
        "left" => Some(Vec3::new(-2.5, 0.75, 0.1)),
        "front" => Some(Vec3::new(0.7, 0.75, 2.5)),
        "behind" => Some(Vec3::new(0.0, 0.9, -2.5)),
        "chase" | "pov" => None,
        _ => return Err(format!("unknown view {view:?}")),
    };
    let donors = Donors::load(&bike, &rider)?;
    fs::create_dir_all(&output).map_err(|error| format!("{}: {error}", output.display()))?;
    let mut ride = RideSession::new();
    let mut scene = ride.world.mesh();
    if beside.is_some() {
        // Only what lies low, so that no trunk or rock stands in the way.
        let low: Vec<bool> = scene
            .vertices
            .iter()
            .map(|v| v.position[1] < ride.world.height(v.position[0], v.position[2]) + 0.12)
            .collect();
        scene.indices = scene
            .indices
            .chunks_exact(3)
            .filter(|face| face.iter().all(|&vertex| low[vertex as usize]))
            .flatten()
            .copied()
            .collect();
    }
    let (width, height) = (640, 480);
    let mut renderer = pollster::block_on(FilmRenderer::new(
        width,
        height,
        &scene,
        ROUTE,
        donors.rider_albedo(),
    ))?;
    let mut mesh = Mesh::default();
    let mut next = from;
    while ride.elapsed() < until && !ride.finished() {
        let mut input = control(&ride);
        if let Some(pedal) = pedal.filter(|_| ride.elapsed() + 1.5 > from) {
            input = BmxInput {
                pedal,
                front_brake: 0.,
                rear_brake: 0.,
                ..input
            };
        }
        ride.step(input);
        if ride.elapsed() + 1e-4 < next {
            continue;
        }
        next += every;
        let mut frame = ride.frame(if view == "pov" { View::Pov } else { View::Chase });
        if let Some(from) = beside {
            let ahead = ride.bike.forward();
            let middle = ride.bike.position + Vec3::Y * 0.42;
            let eye = middle + ahead.cross(Vec3::Y) * from.x + Vec3::Y * from.y + ahead * from.z;
            frame.camera = FrameCamera {
                eye: eye.with_y(eye.y.max(ride.world.height(eye.x, eye.z) + 0.3)),
                target: middle,
                up: Vec3::Y,
                fov_y: 40f32.to_radians(),
                fisheye: false,
            };
        }
        donors.pose(&frame, &mut mesh);
        let rgba = renderer.frame(frame.camera, &mesh, ride.elapsed())?;
        let path = output.join(format!("{view}-{:06.2}.png", ride.elapsed()));
        image::save_buffer(&path, &rgba, width, height, image::ColorType::Rgba8)
            .map_err(|error| format!("{}: {error}", path.display()))?;
        println!(
            "{:.2} s  {:.1} m/s  lean {:+.2}  pedal {:.2}  brake {:.2}  {:.2?}",
            ride.elapsed(),
            frame.speed,
            frame.lean,
            input.pedal,
            input.front_brake,
            frame.rider
        );
    }
    Ok(())
}
