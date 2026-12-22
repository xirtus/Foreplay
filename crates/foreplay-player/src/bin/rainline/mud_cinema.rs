// SPDX-License-Identifier: MPL-2.0
//! Six deterministic, independently staged takes on the native Rainline mud trail.

use super::{
    View, World,
    graphics::Graphics,
    mud_cinema_audio::{Mix, SAMPLE_RATE},
    mud_drive::Replay,
    mud_film::{encoder, truck_frame},
    mud_k10::Range,
    mud_k10_model::Model,
    mud_trail,
};
use bevy_math::{Vec3, Vec3Swizzles};
use image::{GenericImage, RgbaImage};
use serde::Serialize;
use std::{
    error::Error,
    fs::File,
    io::{BufWriter, Write},
    path::Path,
    process::Command,
};

const FPS: u32 = 24;
const WIDTH: u32 = 1600;
const HEIGHT: u32 = 900;
const PHYSICS_HZ: u32 = 120;
const DRIVER_WIPER_FRAME: u32 = 103;

#[derive(Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Camera {
    DriverEye,
    AmberBowl,
    HeadOn,
    CrossAxle,
    Buried,
    TireExit,
    DeepHeadOn,
    DeepClimb,
    TreadExit,
    Runoff,
    RearRunoff,
}

#[derive(Clone, Copy)]
enum Route {
    Approach(Range),
    Climb,
}

struct Shot {
    reference: u32,
    slug: &'static str,
    title: &'static str,
    camera: Camera,
    route: Route,
    preroll_s: f32,
    frames: u32,
    ticks_per_frame: u32,
    park_after_s: Option<f32>,
    hero_fraction: f32,
}

const SHOTS: [Shot; 6] = [
    Shot {
        reference: 6,
        slug: "driver-eye",
        title: "Into the flooded timber lane",
        camera: Camera::DriverEye,
        route: Route::Approach(Range::FourHigh),
        preroll_s: 3.15,
        frames: 132,
        ticks_per_frame: 5,
        park_after_s: None,
        hero_fraction: 0.45,
    },
    Shot {
        reference: 4,
        slug: "amber-bowl",
        title: "Down into the amber bowl",
        camera: Camera::AmberBowl,
        route: Route::Approach(Range::FourLow),
        preroll_s: 4.2,
        frames: 120,
        ticks_per_frame: 5,
        park_after_s: None,
        hero_fraction: 0.64,
    },
    Shot {
        reference: 1,
        slug: "mud-wings",
        title: "Two wings of brown water",
        camera: Camera::HeadOn,
        route: Route::Approach(Range::FourHigh),
        preroll_s: 3.9,
        frames: 120,
        ticks_per_frame: 4,
        park_after_s: None,
        hero_fraction: 0.48,
    },
    Shot {
        reference: 2,
        slug: "cross-axle",
        title: "Across the off-camber ruts",
        camera: Camera::CrossAxle,
        route: Route::Approach(Range::FourLow),
        preroll_s: 4.70,
        frames: 120,
        ticks_per_frame: 5,
        park_after_s: None,
        hero_fraction: 0.61,
    },
    Shot {
        reference: 3,
        slug: "buried-and-dripping",
        title: "Buried to the hubs",
        camera: Camera::Buried,
        route: Route::Approach(Range::FourHigh),
        preroll_s: 23.1,
        frames: 118,
        ticks_per_frame: 5,
        park_after_s: Some(2.1),
        hero_fraction: 0.68,
    },
    Shot {
        reference: 5,
        slug: "clay-climb",
        title: "Clawing up the clay exit",
        camera: Camera::TireExit,
        route: Route::Climb,
        preroll_s: 0.85,
        frames: 144,
        ticks_per_frame: 5,
        park_after_s: None,
        hero_fraction: 0.46,
    },
];

impl Shot {
    fn replay(&self) -> Result<Replay, String> {
        match self.route {
            Route::Approach(range) => Replay::new(range),
            Route::Climb => self.stage_climb(),
        }
    }

    fn stage_climb(&self) -> Result<Replay, String> {
        // Survey the rims and the shallower side pools on either side of the
        // main bowl. The stock K10 needs both a wet contact and usable support.
        let preroll = (self.preroll_s * PHYSICS_HZ as f32).round() as u32;
        let mut attempts = Vec::new();
        let mut lines = Vec::new();
        for start in [
            4.4_f32, 6.3, 8.4, 10.2, 12.3, 13.75, 14.35, 29.3, 30.15, 32.9,
        ] {
            for direction in [-1.0, 1.0] {
                for offset in [-0.55, 0.0, 0.55] {
                    let end = (start + 5.5 * direction).clamp(1.0, 33.8);
                    let a = mud_trail::position_at(start, offset).ok_or("missing climb start")?;
                    let b = mud_trail::position_at(end, offset).ok_or("missing climb crest")?;
                    if b.y > a.y + 0.15 && (end - start).abs() > 2.3 {
                        lines.push((start, end, offset, b.y - a.y));
                    }
                }
            }
        }
        lines.sort_by(|a, b| b.3.total_cmp(&a.3));
        for (start, end, offset, _) in lines {
            let stage = || Replay::staged(Range::FourLow, start, end, offset, 2.5);
            let mut survey = stage()?;
            for _ in 0..preroll {
                survey.step()?;
            }
            let start_y = survey.drive.position().y;
            let start_station = survey.station_m();
            let mut min_up = 1.0_f32;
            let mut wet = 0.0_f32;
            for _ in 0..self.frames * self.ticks_per_frame {
                survey.step()?;
                min_up = min_up.min(survey.drive.pose().body.y_axis.y);
                wet = wet.max(survey.drive.contact_depths_m().0);
            }
            let rise = survey.drive.position().y - start_y;
            let travel = (survey.station_m() - start_station).abs();
            attempts.push((start, end, offset, rise, travel, wet));
            if min_up > 0.55 && rise > 0.27 && travel > 2.1 && wet > 0.025 {
                println!(
                    "Rainline filmed climb line {start:.2} m / {offset:+.2} m: {rise:+.2} m rise on {travel:.2} m of wet trail",
                );
                return stage();
            }
        }
        Err(format!(
            "Rainline climb survey found no wet ascent: {attempts:?}"
        ))
    }
}

impl Camera {
    pub(super) fn view(self, run: &Replay, progress: f32) -> View {
        if matches!(self, Self::Runoff) {
            return run.runoff_view();
        }
        let drive = &run.drive;
        if matches!(self, Self::TreadExit) {
            let pose = drive.pose();
            let hub = pose.wheels[1].w_axis.truncate();
            let forward = drive.forward().with_y(0.0).normalize_or(Vec3::NEG_Z);
            let right = forward.cross(Vec3::Y);
            let eye = hub + right * 1.65 + forward * 0.47 + Vec3::Y * 0.27;
            let bed = mud_trail::support_height(eye.xz())
                .unwrap_or_else(|| super::ground::terrain_height(eye.x, eye.z));
            return View {
                eye: eye.with_y(eye.y.max(bed + 0.30)),
                target: hub - forward * 0.19 + Vec3::Y * 0.03,
                fov: 46.0,
            };
        }
        if matches!(self, Self::RearRunoff) {
            let position = drive.position();
            let forward = drive.forward().with_y(0.0).normalize_or(Vec3::NEG_Z);
            let right = forward.cross(Vec3::Y);
            let target = position - forward * 1.8 + Vec3::Y * 1.08;
            // Keep the eye over the open wheel track. A wider camera on the
            // shoulder shoots through the shrubs immediately behind the crest.
            let track = mud_trail::position_at(run.station_m() - 6.6, -0.54)
                .unwrap_or(position - forward * 6.6 - right * 0.54);
            return View {
                eye: track.with_y((position.y + 2.75).max(track.y + 2.3)),
                target,
                fov: 54.0,
            };
        }
        let body = drive.pose().body;
        if matches!(self, Self::DriverEye) {
            return super::mud_wiper::cabin(body);
        }
        let nose = body.transform_point3(Vec3::new(0.0, 0.82, -0.72));
        let forward = drive.forward().with_y(0.0).normalize_or(Vec3::NEG_Z);
        let right = forward.cross(Vec3::Y);
        // Offsets are in meters from the grille datum. Larger lens angles keep
        // near-wheel motion visible when a wheel drops below the chassis.
        let (lead, side, rise, fov, aim) = match self {
            Self::AmberBowl => (4.1, -2.8, 3.95, 50.0, nose + forward * 0.60),
            Self::HeadOn => (
                5.45 - 1.55 * progress,
                0.04,
                1.23,
                49.0,
                nose + Vec3::Y * 0.49,
            ),
            Self::DeepHeadOn => (
                7.4 - 0.8 * progress,
                0.05,
                1.23,
                56.0,
                nose + Vec3::Y * 1.12,
            ),
            Self::CrossAxle => (3.15, 2.05, 0.10, 49.0, nose - forward * 0.68),
            Self::Buried => (2.55, 2.52, 0.56, 47.0, nose - forward * 0.75),
            Self::TireExit => (
                1.85,
                -2.12,
                -0.12,
                53.0,
                nose - forward * 0.82 - Vec3::Y * 0.15,
            ),
            Self::DeepClimb => (2.3, 2.43, 0.14, 52.0, nose - forward * 0.69),
            Self::DriverEye | Self::Runoff | Self::RearRunoff | Self::TreadExit => unreachable!(),
        };
        let mut eye = nose + forward * lead + right * side + Vec3::Y * rise;
        let ground = |p: Vec3| {
            mud_trail::support_height(p.xz())
                .unwrap_or_else(|| super::ground::terrain_height(p.x, p.z))
        };
        let stage = mud_trail::water_surface(eye.xz()).map_or(ground(eye), |w| w.height_m);
        eye.y = eye.y.max(stage + 0.33).max(ground(eye) + 0.50);
        // Keep banks from occluding the grille and wheel at close range.
        for segment in 1..=8 {
            let t = segment as f32 / 11.0;
            let sample = eye.lerp(aim, t);
            eye.y += ((ground(sample) + 0.13 - sample.y) / (1.0 - t)).max(0.0);
        }
        View {
            eye,
            target: aim,
            fov,
        }
    }

    pub(super) fn stabilize(self, previous: View, target: View) -> View {
        if matches!(self, Self::DriverEye) {
            return target;
        }
        View {
            eye: previous.eye.lerp(target.eye, 0.19),
            target: previous.target.lerp(target.target, 0.35),
            fov: target.fov,
        }
    }
}

#[derive(Serialize)]
struct TakeReceipt {
    reference: u32,
    title: &'static str,
    still: String,
    camera: Camera,
    first_frame: u32,
    frames: u32,
    final_station_m: f32,
    start_station_m: f32,
    start_hub_datum_y_m: f32,
    end_hub_datum_y_m: f32,
    lowest_hub_datum_y_m: f32,
    highest_hub_datum_y_m: f32,
    peak_roll_deg: f32,
    wheel_travel_min_m: [f32; 4],
    wheel_travel_max_m: [f32; 4],
    peak_water_depth_m: f32,
    peak_tire_sink_m: f32,
    peak_live_spray: usize,
    peak_resolved_spray: super::mud_spray::FragmentCounts,
    still_resolved_spray: super::mud_spray::FragmentCounts,
    peak_thick_coat_voxels: u32,
    peak_tread_cake_m: f32,
    wiper_sweeps: u32,
    wiped_mud_units: u64,
    latest_spray: super::mud_spray::SprayStats,
}

impl TakeReceipt {
    fn new(shot: &Shot, run: &Replay, first_frame: u32) -> Self {
        let y = run.drive.pose().body.w_axis.y;
        let travel = run.drive.suspension_travel_m();
        Self {
            reference: shot.reference,
            title: shot.title,
            still: format!("{:02}-{}.png", shot.reference, shot.slug),
            camera: shot.camera,
            first_frame,
            frames: shot.frames,
            start_station_m: run.station_m(),
            final_station_m: run.station_m(),
            start_hub_datum_y_m: y,
            end_hub_datum_y_m: y,
            lowest_hub_datum_y_m: y,
            highest_hub_datum_y_m: y,
            peak_roll_deg: 0.0,
            wheel_travel_min_m: travel,
            wheel_travel_max_m: travel,
            peak_water_depth_m: 0.0,
            peak_tire_sink_m: 0.0,
            peak_live_spray: 0,
            peak_resolved_spray: Default::default(),
            still_resolved_spray: Default::default(),
            peak_thick_coat_voxels: 0,
            peak_tread_cake_m: 0.0,
            wiper_sweeps: 0,
            wiped_mud_units: 0,
            latest_spray: run.drive.spray_stats(),
        }
    }

    fn observe(&mut self, run: &Replay) {
        let drive = &run.drive;
        let body = drive.pose().body;
        let y = body.w_axis.y;
        self.final_station_m = run.station_m();
        self.end_hub_datum_y_m = y;
        self.lowest_hub_datum_y_m = self.lowest_hub_datum_y_m.min(y);
        self.highest_hub_datum_y_m = self.highest_hub_datum_y_m.max(y);
        self.peak_roll_deg = self
            .peak_roll_deg
            .max(body.x_axis.y.abs().clamp(0.0, 1.0).asin().to_degrees());
        for (i, t) in drive.suspension_travel_m().into_iter().enumerate() {
            self.wheel_travel_min_m[i] = self.wheel_travel_min_m[i].min(t);
            self.wheel_travel_max_m[i] = self.wheel_travel_max_m[i].max(t);
        }
        let (water, sink) = drive.contact_depths_m();
        self.peak_water_depth_m = self.peak_water_depth_m.max(water);
        self.peak_tire_sink_m = self.peak_tire_sink_m.max(sink);
        self.latest_spray = drive.spray_stats();
        (self.wiper_sweeps, self.wiped_mud_units) = drive.windshield_wipe_receipt();
        self.peak_live_spray = self.peak_live_spray.max(self.latest_spray.live);
        self.peak_thick_coat_voxels = self.peak_thick_coat_voxels.max(run.thick_mud_voxels());
        self.peak_tread_cake_m = drive
            .tread_cake_m()
            .into_iter()
            .fold(self.peak_tread_cake_m, f32::max);
    }

    fn observe_render(&mut self, fragments: super::mud_spray::FragmentCounts, still: bool) {
        if fragments.total() > self.peak_resolved_spray.total() {
            self.peak_resolved_spray = fragments;
        }
        if still {
            self.still_resolved_spray = fragments;
        }
    }
}

pub(super) fn capture(output: &Path, preview: bool) -> Result<(), Box<dyn Error>> {
    capture_mode(output, preview, None)
}

pub(super) fn capture_deep(output: &Path, preview: bool) -> Result<(), Box<dyn Error>> {
    let survey = survey_deep()?;
    capture_mode(output, preview, Some(survey))
}

fn capture_mode(
    output: &Path,
    preview: bool,
    deep: Option<DeepSurvey>,
) -> Result<(), Box<dyn Error>> {
    std::fs::create_dir_all(output)?;
    let model = Model::load()?;
    let world = World::build()?;
    let (width, height) = if preview { (640, 360) } else { (WIDTH, HEIGHT) };
    let mut render = Graphics::offscreen(&world, width, height)?;
    render.set_mud_vehicle(Some(&model));

    let pending = output.join(format!("rainline-{}.partial.mp4", std::process::id()));
    let pcm = output.join(format!("rainline-{}.partial.f32le", std::process::id()));
    let mut audio = if preview {
        None
    } else {
        Some(BufWriter::new(File::create(&pcm)?))
    };
    let mut child = if preview {
        None
    } else {
        Some(encoder(&pending, width, height, FPS)?)
    };
    let mut pipe = child
        .as_mut()
        .and_then(|child| child.stdin.take())
        .map(BufWriter::new);
    let take_result = if let Some(survey) = &deep {
        capture_deep_takes(&mut render, output, survey, &mut pipe, &mut audio)
    } else {
        capture_takes(&mut render, output, width, height, &mut pipe, &mut audio)
    };
    drop(pipe);
    drop(audio);
    if let Some(mut child) = child {
        let status = child.wait()?;
        if !status.success() || take_result.is_err() {
            let _ = std::fs::remove_file(&pending);
            let _ = std::fs::remove_file(&pcm);
            take_result?;
            return Err(format!("Rainline cinematic encoder exited {status}").into());
        }
        let muxed = output.join(format!("rainline-{}.muxed.mp4", std::process::id()));
        let status = Command::new("ffmpeg")
            .args(["-hide_banner", "-loglevel", "error", "-nostdin", "-i"])
            .arg(&pending)
            .args([
                "-f",
                "f32le",
                "-ar",
                &SAMPLE_RATE.to_string(),
                "-ac",
                "2",
                "-i",
            ])
            .arg(&pcm)
            .args([
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
            ])
            .arg(&muxed)
            .status()?;
        std::fs::remove_file(&pcm)?;
        if !status.success() {
            let _ = std::fs::remove_file(&muxed);
            return Err(format!("Rainline cinematic audio mux exited {status}").into());
        }
        std::fs::rename(&muxed, output.join("rainline-mud-crawl.mp4"))?;
        std::fs::remove_file(&pending)?;
    }

    let receipts = take_result?;
    let frames: u32 = receipts.iter().map(|take| take.frames).sum();
    let receipt = serde_json::json!({
        "vehicle": model.receipt,
        "terrain": world.mud.as_ref().map(|(_, receipt)| receipt),
        "adapter": render.adapter().name,
        "backend": format!("{:?}", render.adapter().backend),
        "fps": FPS,
        "frames": frames,
        "duration_s": f64::from(frames) / f64::from(FPS),
        "preview": preview,
        "continuous_deep_run": deep,
        "audio": (!preview).then_some("48 kHz stereo, K10 firing order and RPM, wet tire noise and modal water splashes"),
        "takes": receipts,
    });
    std::fs::write(
        output.join("takes.json"),
        serde_json::to_vec_pretty(&receipt)?,
    )?;
    Ok(())
}

fn capture_takes(
    render: &mut Graphics,
    output: &Path,
    width: u32,
    height: u32,
    pipe: &mut Option<BufWriter<std::process::ChildStdin>>,
    audio: &mut Option<BufWriter<File>>,
) -> Result<Vec<TakeReceipt>, Box<dyn Error>> {
    let mut elapsed_frames = 0;
    let mut receipts = Vec::with_capacity(SHOTS.len());
    let mut mix = audio.as_ref().map(|_| Mix::new());
    for shot in &SHOTS {
        let mut run = shot.replay()?;
        for _ in 0..(shot.preroll_s * PHYSICS_HZ as f32).round() as u32 {
            run.step()?;
        }
        if let Some(mix) = mix.as_mut() {
            mix.begin_take(&run.drive);
        }
        let mut receipt = TakeReceipt::new(shot, &run, elapsed_frames);
        let mut camera = shot.camera.view(&run, 0.0);
        let hero = (shot.frames as f32 * shot.hero_fraction) as u32;
        let sample_frames = [shot.frames / 6, hero, shot.frames * 5 / 6];
        let mut strip = pipe.is_none().then(|| RgbaImage::new(width * 3, height));
        for frame in 0..shot.frames {
            let time = frame as f32 / FPS as f32;
            if matches!(shot.camera, Camera::DriverEye) && frame == DRIVER_WIPER_FRAME {
                run.drive.wipe_windshield();
            }
            let progress = frame as f32 / (shot.frames - 1) as f32;
            camera = shot
                .camera
                .stabilize(camera, shot.camera.view(&run, progress));
            receipt.observe(&run);
            if let (Some(mix), Some(audio)) = (mix.as_mut(), audio.as_mut()) {
                let fade = |i: u32| (i.min(shot.frames - i) as f32 / 2.0).min(1.0);
                mix.frame::<{ (SAMPLE_RATE / FPS) as usize }>(
                    &run.drive,
                    matches!(shot.camera, Camera::DriverEye),
                    [fade(frame), fade(frame + 1)],
                    audio,
                )?;
            }
            let sample = sample_frames.iter().position(|&i| frame == i);
            if pipe.is_some() || sample.is_some() {
                let (image, fragments) = truck_frame(render, &run.drive, camera, time)?;
                receipt.observe_render(fragments, frame == hero);
                if let Some(pipe) = pipe.as_mut() {
                    pipe.write_all(image.as_raw())?;
                }
                if let (Some(sample), Some(strip)) = (sample, strip.as_mut()) {
                    strip.copy_from(&image, width * sample as u32, 0)?;
                }
                if frame == hero {
                    image.save(output.join(&receipt.still))?;
                }
            }
            for _ in 0..shot.ticks_per_frame {
                if shot.park_after_s.is_some_and(|park| time >= park) {
                    run.drive.runoff_hold();
                } else {
                    run.step()?;
                }
            }
        }
        if let Some(strip) = strip {
            strip.save(output.join(format!("preview-{:02}.png", shot.reference)))?;
        }
        println!(
            "Rainline film {:02} {} station {:.2} -> {:.2}, chassis elevation {:+.2} m, peak water {:.2} m, roll {:.1}°, spray {}, thick coat {}",
            shot.reference,
            shot.slug,
            receipt.start_station_m,
            receipt.final_station_m,
            receipt.end_hub_datum_y_m - receipt.start_hub_datum_y_m,
            receipt.peak_water_depth_m,
            receipt.peak_roll_deg,
            receipt.peak_live_spray,
            receipt.peak_thick_coat_voxels,
        );
        elapsed_frames += shot.frames;
        receipts.push(receipt);
    }
    if let Some(pipe) = pipe.as_mut() {
        pipe.flush()?;
    }
    if let Some(audio) = audio.as_mut() {
        audio.flush()?;
    }
    Ok(receipts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mud_deep_splat_crossing_keeps_both_fans_and_climbs_with_caked_tread() {
        let survey = survey_deep().expect("one K10 run reaches the crest after the deep spray");
        assert!(
            survey
                .cuts
                .windows(2)
                .all(|cuts| cuts[0].until == cuts[1].from)
        );
        assert!(
            survey.cuts[1].from < survey.wiper_frame && survey.wiper_frame < survey.cuts[1].until
        );
        let mut run = DeepRun::new(survey.shelf_line).expect("replay the selected line");
        while run.frame < survey.cuts[1].until {
            run.advance(Some(survey.wiper_frame))
                .expect("advance the continuous cab cut");
        }
        let drive = &run.replay.drive;
        let hits = drive.spray_stats().body_glass_hits;
        let (sweeps, removed) = drive.windshield_wipe_receipt();
        println!("Deep cab cut: {hits} glass hits, {sweeps} sweep, {removed} mud units wiped");
        assert!(hits > 0 && sweeps == 1 && removed > 0);
    }

    #[test]
    fn mud_cinema_cab_wipes_deposits_during_the_driver_take() {
        let shot = &SHOTS[0];
        let mut run = shot.replay().expect("stage the cab take");
        for _ in 0..(shot.preroll_s * PHYSICS_HZ as f32).round() as u32 {
            run.step().expect("approach the water");
        }
        for frame in 0..shot.frames {
            if frame == DRIVER_WIPER_FRAME {
                run.drive.wipe_windshield();
            }
            for _ in 0..shot.ticks_per_frame {
                run.step().expect("drive through the water");
            }
        }
        let (sweeps, removed) = run.drive.windshield_wipe_receipt();
        println!("Approach cab take: {sweeps} sweep, {removed} mud units wiped");
        assert!(sweeps == 1 && removed > 0);
        assert!(run.drive.wiper_angle() < 0.001);
    }

    #[test]
    fn mud_cinema_keeps_the_steep_takes_on_solid_support() {
        for (index, direction) in [(5, 1.0), (1, -1.0)] {
            let shot = &SHOTS[index];
            let mut run = shot.replay().expect("stage the K10");
            for _ in 0..(shot.preroll_s * PHYSICS_HZ as f32).round() as u32 {
                run.step().expect("roll into the shot");
            }
            let start = run.drive.position();
            let station = run.station_m();
            for _ in 0..shot.frames * shot.ticks_per_frame {
                run.step().expect("drive the steep shot");
                let p = run.drive.position();
                let ground = mud_trail::support_height(p.xz()).expect("K10 remains on the terrace");
                assert!(
                    p.y > ground + 0.1,
                    "{} chassis under the trail at {p:?}",
                    shot.slug
                );
                assert!(
                    run.drive.pose().body.y_axis.y > 0.55,
                    "{} rolled over at station {:.2}",
                    shot.slug,
                    run.station_m(),
                );
            }
            let finish = run.drive.position();
            let travel = (run.station_m() - station).abs();
            let rise = (finish.y - start.y) * direction;
            println!("{}: travel {travel:.2} m, elevation {rise:.2} m", shot.slug);
            assert!(travel > 2.0 && rise > 0.24, "{} lost the grade", shot.slug);
        }
    }
}

struct DeepRun {
    replay: Replay,
    frame: u32,
    stalled_frames: u32,
    shift_frames: u32,
    low_range: bool,
    reverse_frames: u32,
    retries: u32,
}

impl DeepRun {
    fn new(line: [f32; 2]) -> Result<Self, String> {
        Ok(Self {
            replay: Replay::with_shelf_line(Range::FourHigh, line[0], line[1])?,
            frame: 0,
            stalled_frames: 0,
            shift_frames: 0,
            low_range: false,
            reverse_frames: 0,
            retries: 0,
        })
    }

    fn advance(&mut self, wipe_at: Option<u32>) -> Result<(), String> {
        if wipe_at == Some(self.frame) {
            self.replay.drive.wipe_windshield();
        }
        let bogged = self.replay.station_m() > 19.0 && self.replay.drive.speed_mps().abs() < 0.30;
        if bogged {
            self.stalled_frames += 1;
        } else {
            self.stalled_frames = 0;
        }
        if !self.low_range && self.stalled_frames == FPS {
            // The mechanical transfer case only shifts stopped, off throttle.
            self.shift_frames = FPS / 2;
        }
        if self.low_range && self.retries < 2 && self.stalled_frames >= FPS * 2 {
            // Back out of a rut under power before trying the shelf again.
            self.reverse_frames = FPS + FPS / 3;
            self.retries += 1;
            self.stalled_frames = 0;
        }
        if self.shift_frames > 0 {
            for _ in 0..PHYSICS_HZ / FPS {
                self.replay.drive.runoff_hold();
            }
            self.shift_frames -= 1;
            if self.shift_frames == 0 {
                self.low_range = self.replay.drive.set_range(Range::FourLow);
            }
        } else if self.reverse_frames > 0 {
            self.reverse_frames -= 1;
            for _ in 0..PHYSICS_HZ / FPS {
                self.replay.drive.step(
                    super::mud_k10::STEP_S,
                    foreplay_physics::vehicle::VehicleInput {
                        throttle: -0.56,
                        steer: if self.retries == 1 { -0.26 } else { 0.30 },
                        ..Default::default()
                    },
                );
            }
        } else {
            for _ in 0..PHYSICS_HZ / FPS {
                self.replay.step()?;
            }
        }
        self.frame += 1;
        Ok(())
    }
}

#[derive(Clone, Copy, Serialize)]
struct DeepCut {
    from: u32,
    until: u32,
    still_at: u32,
    camera: Camera,
    reference: u32,
    slug: &'static str,
    title: &'static str,
}

#[derive(Serialize)]
struct DeepSurvey {
    cuts: [DeepCut; 4],
    wiper_frame: u32,
    final_station_m: f32,
    lowest_chassis_m: f32,
    crest_chassis_m: f32,
    peak_water_m: f32,
    peak_tread_cake_m: f32,
    peak_bilateral_fan_m: f32,
    peak_bilateral_fan_count: usize,
    shifted_to_low: bool,
    shelf_line: [f32; 2],
    reverse_retries: u32,
}

fn survey_deep() -> Result<DeepSurvey, String> {
    let mut error = String::new();
    for line in [[0.61, 25.9], [0.30, 25.3], [0.83, 26.8], [-0.23, 24.8]] {
        match survey_line(line) {
            Ok(survey) => return Ok(survey),
            Err(failure) => error = failure,
        }
    }
    Err(error)
}

fn survey_line(line: [f32; 2]) -> Result<DeepSurvey, String> {
    let mut run = DeepRun::new(line)?;
    let mut hero = 0;
    let mut hero_score = 0.0;
    let mut floor = f32::INFINITY;
    let mut tire = 0.0_f32;
    let mut exit_start = 0;
    while !run.replay.completed() && run.frame < FPS * 41 {
        if run.replay.station_m() >= 24.25 && exit_start == 0 {
            exit_start = run.frame;
        }
        let drive = &run.replay.drive;
        let (height, count) = drive.bilateral_fan();
        let score = height * (count.min(160) as f32).sqrt();
        if score > hero_score {
            hero_score = score;
            hero = run.frame;
        }
        if run.replay.station_m() >= 15.0 {
            floor = floor.min(drive.pose().body.w_axis.y);
        }
        tire = drive.tread_cake_m().into_iter().fold(tire, f32::max);
        run.advance(None)?;
    }
    let crest = run.replay.drive.pose().body.w_axis.y;
    let water = run.replay.deepest_contact_m();
    let spray = run.replay.drive.spray_stats();
    println!(
        "Deep crossing survey: {:.2} m station, {:.2} m rise, {:.2} m water, {:.1} mm tread, {:.2} m bilateral fan ({} minimum per side), fan frame {}, body glass hits {}, low range {}",
        run.replay.station_m(),
        crest - floor,
        water,
        tire * 1000.0,
        spray.peak_bilateral_fan_m,
        spray.peak_bilateral_fan_count,
        hero,
        spray.body_glass_hits,
        run.low_range,
    );
    if !run.replay.completed()
        || crest - floor < 0.45
        || water < 0.58
        || tire < 0.021
        || spray.peak_bilateral_fan_m < 2.30
        || spray.peak_bilateral_fan_count < 7
    {
        let drive = &run.replay.drive;
        println!(
            "Deep crossing stop: speed {:.2}, route error {:.2}, tire water {:.2}, roll {:.1}°",
            drive.speed_mps(),
            run.replay.route_error_m(),
            drive.contact_depths_m().0,
            drive
                .pose()
                .body
                .x_axis
                .y
                .abs()
                .clamp(0.0, 1.0)
                .asin()
                .to_degrees(),
        );
        println!(
            "Wheel load/grip/slip/water/normal: {:?}",
            drive.wheel_reaction_summary()
        );
        return Err(format!(
            "deep crossing failed capture gates at frame {}: {spray:?}",
            run.frame
        ));
    }
    let cab_start = (hero + 20).min(exit_start.saturating_sub(52));
    let climb = exit_start.max(cab_start + 48);
    let wiper_frame = cab_start + 21;
    Ok(DeepSurvey {
        cuts: [
            DeepCut {
                from: hero.saturating_sub(65),
                until: cab_start,
                still_at: hero,
                camera: Camera::DeepHeadOn,
                reference: 1,
                slug: "bilateral-mud-fans",
                title: "Tire-driven fans and flying clods",
            },
            DeepCut {
                from: cab_start,
                until: climb,
                still_at: wiper_frame + 11,
                camera: Camera::DriverEye,
                reference: 6,
                slug: "windshield-wipe",
                title: "Mud on the glass and a wiper sweep",
            },
            DeepCut {
                from: climb,
                until: run.frame,
                still_at: climb + (run.frame - climb) * 2 / 3,
                camera: Camera::DeepClimb,
                reference: 5,
                slug: "deep-bog-exit",
                title: "The bog exit on the same drive",
            },
            DeepCut {
                from: run.frame,
                until: run.frame + FPS * 3,
                still_at: run.frame + FPS,
                camera: Camera::Runoff,
                reference: 3,
                slug: "dripping-at-the-crest",
                title: "Wet tread and runoff after the climb",
            },
        ],
        wiper_frame,
        final_station_m: run.replay.station_m(),
        lowest_chassis_m: floor,
        crest_chassis_m: crest,
        peak_water_m: water,
        peak_tread_cake_m: tire,
        peak_bilateral_fan_m: spray.peak_bilateral_fan_m,
        peak_bilateral_fan_count: spray.peak_bilateral_fan_count,
        shifted_to_low: run.low_range,
        shelf_line: line,
        reverse_retries: run.retries,
    })
}

fn capture_deep_takes(
    render: &mut Graphics,
    output: &Path,
    survey: &DeepSurvey,
    pipe: &mut Option<BufWriter<std::process::ChildStdin>>,
    audio: &mut Option<BufWriter<File>>,
) -> Result<Vec<TakeReceipt>, Box<dyn Error>> {
    let mut run = DeepRun::new(survey.shelf_line)?;
    let mut mix = audio.as_ref().map(|_| Mix::new());
    let mut emitted = 0;
    let mut receipts = Vec::with_capacity(survey.cuts.len());
    for cut in &survey.cuts {
        while run.frame < cut.from {
            run.advance(Some(survey.wiper_frame))?;
        }
        let frames = cut.until - cut.from;
        let shot = Shot {
            reference: cut.reference,
            slug: cut.slug,
            title: cut.title,
            camera: cut.camera,
            route: Route::Approach(Range::FourHigh),
            preroll_s: 0.0,
            frames,
            ticks_per_frame: PHYSICS_HZ / FPS,
            park_after_s: None,
            hero_fraction: 0.0,
        };
        let mut receipt = TakeReceipt::new(&shot, &run.replay, emitted);
        let mut view = cut.camera.view(&run.replay, 0.0);
        if let Some(mix) = mix.as_mut() {
            mix.begin_take(&run.replay.drive);
        }
        let still_at = cut.still_at.clamp(cut.from, cut.until - 1);
        while run.frame < cut.until {
            let progress = (run.frame - cut.from) as f32 / frames as f32;
            view = cut
                .camera
                .stabilize(view, cut.camera.view(&run.replay, progress));
            receipt.observe(&run.replay);
            if pipe.is_some() || run.frame == still_at {
                let (image, fragments) = truck_frame(
                    render,
                    &run.replay.drive,
                    view,
                    run.frame as f32 / FPS as f32,
                )?;
                receipt.observe_render(fragments, run.frame == still_at);
                if let Some(pipe) = pipe.as_mut() {
                    pipe.write_all(image.as_raw())?;
                }
                if run.frame == still_at {
                    image.save(output.join(&receipt.still))?;
                }
            }
            if let (Some(mix), Some(audio)) = (mix.as_mut(), audio.as_mut()) {
                mix.frame::<{ (SAMPLE_RATE / FPS) as usize }>(
                    &run.replay.drive,
                    matches!(cut.camera, Camera::DriverEye),
                    [1.0; 2],
                    audio,
                )?;
            }
            run.advance(Some(survey.wiper_frame))?;
        }
        println!(
            "{}: station {:.2} -> {:.2}, {:.1} mm mud on tread, {} thick voxels, {} wiped units",
            cut.slug,
            receipt.start_station_m,
            receipt.final_station_m,
            1000.0 * receipt.peak_tread_cake_m,
            receipt.peak_thick_coat_voxels,
            receipt.wiped_mud_units,
        );
        emitted += frames;
        receipts.push(receipt);
    }
    if let Some(pipe) = pipe.as_mut() {
        pipe.flush()?;
    }
    if let Some(audio) = audio.as_mut() {
        audio.flush()?;
    }
    Ok(receipts)
}
