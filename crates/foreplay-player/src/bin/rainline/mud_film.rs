// SPDX-License-Identifier: MPL-2.0
//! Synchronized 4H and 4L capture from the native Rainline player.

use super::{
    View, World,
    graphics::Graphics,
    mud_cinema::Camera,
    mud_cinema_audio::{Mix, SAMPLE_RATE},
    mud_drive::{Drive, Replay},
    mud_k10::Range,
    mud_k10_model::Model,
};
use image::{GenericImage, Rgba, RgbaImage};
use serde::Serialize;
use serde_json::{Value, json};
use std::{
    error::Error,
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
    process::{Command, Stdio},
};

const FPS: u32 = 24;
const TICKS_PER_FRAME: u32 = 120 / FPS;
const PANEL_WIDTH: u32 = 960;
const HEIGHT: u32 = 540;
const MAX_SECONDS: u32 = 40;
const AUDIO_SAMPLES: usize = (SAMPLE_RATE / FPS) as usize;

pub(super) fn encoder(
    output: &Path,
    width: u32,
    height: u32,
    fps: u32,
) -> std::io::Result<std::process::Child> {
    Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgba",
            "-video_size",
            &format!("{width}x{height}"),
            "-framerate",
            &fps.to_string(),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
        ])
        .arg(output)
        .stdin(Stdio::piped())
        .spawn()
}

#[derive(Serialize)]
struct Timeline {
    head_on: u32,
    climb: u32,
    wheel_exit: u32,
    arrive: u32,
    driver: u32,
    wipe: u32,
    runoff: u32,
    rear_runoff: u32,
    end: u32,
}

impl Timeline {
    fn camera(&self, frame: u32) -> Option<Camera> {
        if frame >= self.rear_runoff {
            Some(Camera::RearRunoff)
        } else if frame >= self.runoff {
            Some(Camera::Runoff)
        } else if frame >= self.driver {
            Some(Camera::DriverEye)
        } else if frame >= self.wheel_exit {
            Some(Camera::TreadExit)
        } else if frame >= self.climb {
            Some(Camera::DeepClimb)
        } else if frame >= self.head_on {
            Some(Camera::DeepHeadOn)
        } else {
            None
        }
    }

    fn is_cut(&self, frame: u32) -> bool {
        frame == 0
            || [
                self.head_on,
                self.climb,
                self.wheel_exit,
                self.driver,
                self.runoff,
                self.rear_runoff,
            ]
            .contains(&frame)
    }
}

fn pair() -> Result<[Replay; 2], String> {
    let runs = [Replay::new(Range::FourHigh)?, Replay::new(Range::FourLow)?];
    if runs[0].drive.pose().body != runs[1].drive.pose().body {
        return Err("K10 4H and 4L must start with the same parked body transform".into());
    }
    Ok(runs)
}

fn advance(runs: &mut [Replay; 2], wipe: bool) -> Result<(), String> {
    for run in runs {
        if wipe {
            run.drive.wipe_windshield();
        }
        for _ in 0..TICKS_PER_FRAME {
            run.step()?;
        }
    }
    Ok(())
}

fn survey() -> Result<Timeline, String> {
    let mut runs = pair()?;
    let mut head_on = None;
    let mut climb = None;
    let mut wheel_exit = None;
    for frame in 0..=FPS * MAX_SECONDS {
        let leading_station = runs[0].station_m().max(runs[1].station_m());
        if leading_station >= 12.25 {
            head_on.get_or_insert(frame);
        }
        if leading_station >= 23.25 {
            climb.get_or_insert(frame);
        }
        if runs[1].station_m() >= 25.2 {
            wheel_exit.get_or_insert(frame);
        }
        if runs.iter().all(Replay::completed) && runs.iter().all(|r| r.deepest_contact_m() >= 0.58)
        {
            println!(
                "Rainline paired survey: 4H and 4L both climbed out by {:.2}s ({:.3}m / {:.3}m free water)",
                frame as f32 / FPS as f32,
                runs[0].deepest_contact_m(),
                runs[1].deepest_contact_m(),
            );
            return Ok(Timeline {
                head_on: head_on.ok_or("comparison did not enter the bog on the guided route")?,
                climb: climb.ok_or("comparison did not record the climb approach")?,
                wheel_exit: wheel_exit.ok_or("4L did not reach the wheel close-up")?,
                arrive: frame,
                driver: frame + FPS / 2,
                wipe: frame + FPS,
                runoff: frame + 2 * FPS,
                rear_runoff: frame + 7 * FPS / 2,
                end: frame + 5 * FPS,
            });
        }
        advance(&mut runs, false)?;
    }
    Err(format!(
        "same-route K10 gate failed: 4H completed={} at {:.2}m in {:.3}m water; 4L completed={} at {:.2}m in {:.3}m water",
        runs[0].completed(),
        runs[0].station_m(),
        runs[0].deepest_contact_m(),
        runs[1].completed(),
        runs[1].station_m(),
        runs[1].deepest_contact_m(),
    ))
}

fn save_comparison(
    output: &Path,
    timeline: &Timeline,
    model: &Model,
    world: &World,
) -> Result<(), Box<dyn Error>> {
    let mut render = Graphics::offscreen(world, PANEL_WIDTH, HEIGHT)?;
    let [overview, banks] = super::mud_trail::bog_views();
    let [puddles, _] = super::mud_trail::views();
    for (name, camera) in [
        ("deep-bog", overview),
        ("deep-bog-bank", banks),
        ("timber-hillside", super::mud_trail::hillside_view()),
        ("approach-puddles", puddles),
    ] {
        render
            .capture(camera, 3.2)?
            .save(output.join(format!("{name}.png")))?;
    }
    render.set_mud_vehicle(Some(model));
    let mut runs = pair()?;
    let spawn = runs[0].drive.pose().body.to_cols_array();
    let mut mixers = [Mix::new(), Mix::new()];
    for (mix, run) in mixers.iter_mut().zip(&runs) {
        mix.begin_take(&run.drive);
    }

    let process = std::process::id();
    let pending = output.join(format!("k10-{process}.partial.mp4"));
    let pcm = output.join(format!("k10-{process}.partial.f32le"));
    let muxed = output.join(format!("k10-{process}.muxed.mp4"));
    let mut sound = BufWriter::new(File::create(&pcm)?);
    let mut video = encoder(&pending, PANEL_WIDTH * 2, HEIGHT, FPS)
        .map_err(|error| format!("start ffmpeg for Rainline capture: {error}"))?;
    let mut writer = BufWriter::new(video.stdin.take().ok_or("ffmpeg input pipe is missing")?);

    let mut panel = RgbaImage::new(PANEL_WIDTH * 2, HEIGHT);
    let mut views = [None, None];
    let mut samples = Vec::new();
    let mut splash = None;
    let mut peak_fragments = [0usize; 2];
    let result = (|| -> Result<(), Box<dyn Error>> {
        for frame in 0..timeline.end {
            if frame == timeline.arrive && runs.iter().any(|run| !run.completed()) {
                return Err("render replay disagreed with the paired climb-out survey".into());
            }
            if timeline.is_cut(frame) {
                views = [None, None];
            }
            let camera = timeline.camera(frame);
            let time = frame as f32 / FPS as f32;
            let counts = composite(&mut render, &runs, &mut panel, time, camera, &mut views)?;
            writer.write_all(panel.as_raw())?;
            write_audio(
                &mut mixers,
                &runs,
                matches!(camera, Some(Camera::DriverEye)),
                &mut sound,
            )?;
            if frame.is_multiple_of(6) {
                samples.push(json!({
                    "frame": frame,
                    "left_4h": frame_evidence(&runs[0], counts[0]),
                    "right_4l": frame_evidence(&runs[1], counts[1]),
                }));
            }
            for (peak, count) in peak_fragments.iter_mut().zip(counts) {
                *peak = (*peak).max(count.total());
            }
            if matches!(camera, Some(Camera::DeepHeadOn)) {
                let fragments: usize = counts.iter().map(|count| count.total()).sum();
                let score =
                    fragments as f32 * (1.0 + runs.iter().map(Replay::splash_score).sum::<f32>());
                if splash.as_ref().is_none_or(|(best, _)| score > *best) {
                    splash = Some((score, panel.clone()));
                }
            }
            if frame == timeline.climb + FPS / 2 {
                panel.save(output.join("k10-suspension-climb.png"))?;
            }
            if frame == timeline.wheel_exit + 2 * FPS {
                panel.save(output.join("k10-tread-shedding.png"))?;
            }
            if frame == timeline.arrive {
                panel.save(output.join("k10-coated.png"))?;
            }
            if frame == timeline.wipe + FPS / 2 {
                panel.save(output.join("k10-windshield-wipe.png"))?;
            }
            if frame == timeline.runoff + FPS / 2 {
                panel.save(output.join("k10-dripping-comparison.png"))?;
                let covered = usize::from(runs[1].thick_mud_voxels() > runs[0].thick_mud_voxels());
                image::imageops::crop_imm(
                    &panel,
                    covered as u32 * PANEL_WIDTH,
                    0,
                    PANEL_WIDTH,
                    HEIGHT,
                )
                .to_image()
                .save(output.join("k10-dripping.png"))?;
            }
            if frame == timeline.rear_runoff + FPS / 3 {
                panel.save(output.join("k10-tailgate-comparison.png"))?;
            }
            if frame.is_multiple_of(3 * FPS) {
                println!(
                    "Rainline 4H/4L video: {time:.1}s of {:.1}s",
                    timeline.end as f32 / FPS as f32
                );
            }
            advance(&mut runs, frame == timeline.wipe)?;
        }
        if runs.iter().any(|run| run.thick_mud_voxels() == 0) || peak_fragments.contains(&0) {
            return Err(
                "both paired takes must show spray and retain thick body coating at the crest"
                    .into(),
            );
        }
        if runs
            .iter()
            .any(|run| run.drive.coating_stats().drips_released == 0)
        {
            return Err("both paired takes must release runoff drops from the body".into());
        }
        writer.flush()?;
        sound.flush()?;
        Ok(())
    })();
    drop(writer);
    drop(sound);

    let status = video.wait()?;
    let encoded = result.and_then(|()| {
        if !status.success() {
            return Err(format!("Rainline comparison video encoder exited {status}").into());
        }
        mux_audio(&pending, &pcm, &muxed)
    });
    let _ = fs::remove_file(&pending);
    let _ = fs::remove_file(&pcm);
    if encoded.is_err() {
        let _ = fs::remove_file(&muxed);
    }
    encoded?;

    if let Some((_, image)) = splash {
        image.save(output.join("k10-splash.png"))?;
    }
    let adapter = render.adapter();
    let receipt = json!({
        "vehicle": model.receipt,
        "terrain": world.mud.as_ref().map(|(_, receipt)| receipt),
        "adapter": adapter.name,
        "backend": format!("{:?}", adapter.backend),
        "fps": FPS,
        "frames": timeline.end,
        "width": PANEL_WIDTH * 2,
        "height": HEIGHT,
        "duration_s": f64::from(timeline.end) / f64::from(FPS),
        "runoff_closeup_s": 3,
        "timeline": timeline,
        "camera": "Matched approach, head-on spray, low suspension climb, front-right tread recovery, cab wipe and parked runoff at the same replay times.",
        "driver": "Identical steering, throttle and braking policy from the same parked start; no transfer shifts or replay resets.",
        "audio": "Shared procedural K10 synthesis, 4H biased left and 4L biased right.",
        "spawn_body_matrix": spawn,
        "peak_submitted_fragments": peak_fragments,
        "left_4h": runs[0].receipt,
        "right_4l": runs[1].receipt,
        "final_left_4h": frame_evidence(&runs[0], Default::default()),
        "final_right_4l": frame_evidence(&runs[1], Default::default()),
        "samples": samples,
    });
    fs::write(
        output.join("comparison.json"),
        serde_json::to_vec_pretty(&receipt)?,
    )?;
    fs::rename(&muxed, output.join("k10-4h-vs-4l.mp4"))?;
    println!(
        "Rainline matched K10 film: {} frames, both solver-driven arrivals verified",
        timeline.end
    );
    Ok(())
}

pub fn capture(output: &Path, preview: bool) -> Result<(), Box<dyn Error>> {
    let timeline = survey()?;
    let model = Model::load()?;
    let world = World::build()?;
    fs::create_dir_all(output)?;
    if !preview {
        return save_comparison(output, &timeline, &model, &world);
    }
    let mut render = Graphics::offscreen(&world, PANEL_WIDTH, HEIGHT)?;
    render.set_mud_vehicle(Some(&model));
    let mut runs = pair()?;
    let frame = (timeline.head_on + timeline.climb) / 2;
    for _ in 0..frame {
        advance(&mut runs, false)?;
    }
    let mut panel = RgbaImage::new(PANEL_WIDTH * 2, HEIGHT);
    composite(
        &mut render,
        &runs,
        &mut panel,
        frame as f32 / FPS as f32,
        Some(Camera::DeepHeadOn),
        &mut [None, None],
    )?;
    panel.save(output.join("k10-preview.png"))?;
    Ok(())
}

fn frame_evidence(run: &Replay, fragments: super::mud_spray::FragmentCounts) -> Value {
    let (rpm, pedal) = run.drive.engine_sound_state();
    let (depth, sink) = run.drive.contact_depths_m();
    let (wiper_sweeps, wiped_mud_units) = run.drive.windshield_wipe_receipt();
    let (locker_engaged, locker_transfer_nm) = run.drive.rear_locker_state();
    let wheels = run.drive.wheel_reaction_summary().map(|wheel| {
        wheel.map(|[load_n, grip, slip_mps, water_depth_m, normal_y]| {
            json!({
                "load_n": load_n, "grip": grip, "slip_mps": slip_mps,
                "water_depth_m": water_depth_m, "normal_y": normal_y,
            })
        })
    });
    json!({
        "station_m": run.station_m(), "chassis_y_m": run.drive.position().y,
        "completed": run.completed(), "speed_mps": run.drive.speed_mps(),
        "rpm": rpm, "pedal": pedal, "water_depth_m": depth, "sink_m": sink,
        "wheels_fl_fr_rl_rr": wheels, "suspension_m": run.drive.suspension_travel_m(),
        "rear_locker_engaged": locker_engaged, "rear_locker_transfer_nm": locker_transfer_nm,
        "tread_cake_m": run.drive.tread_cake_m(), "thick_body_voxels": run.thick_mud_voxels(),
        "tread_speed_mps": run.drive.tread_speed_mps(),
        "tread_grip_multiplier": run.drive.tread_grip_multiplier(),
        "body_coat": run.drive.coating_stats(), "mud_film": run.drive.mud_film(),
        "spray_fragments": fragments,
        "wiper_sweeps": wiper_sweeps, "wiped_mud_units": wiped_mud_units,
    })
}

fn composite(
    render: &mut Graphics,
    runs: &[Replay; 2],
    frame: &mut RgbaImage,
    time: f32,
    camera: Option<Camera>,
    views: &mut [Option<View>; 2],
) -> Result<[super::mud_spray::FragmentCounts; 2], Box<dyn Error>> {
    let mut counts = [super::mud_spray::FragmentCounts::default(); 2];
    for (index, run) in runs.iter().enumerate() {
        let view = camera.map_or_else(
            || run.film_view(),
            |shot| {
                let mut next = shot.view(run, 0.45);
                if matches!(shot, Camera::Runoff) {
                    // Show the hood and the falling beads in the same view.
                    next.eye.y += 0.88;
                    next.target.y += 0.18;
                }
                views[index].map_or(next, |previous| shot.stabilize(previous, next))
            },
        );
        views[index] = Some(view);
        let (shot, fragments) = truck_frame(render, &run.drive, view, time)?;
        counts[index] = fragments;
        let offset = index as u32 * PANEL_WIDTH;
        frame.copy_from(&shot, offset, 0)?;
        range_label(frame, offset, index == 0);
        if matches!(camera, Some(Camera::TreadExit)) {
            grip_label(frame, offset, run.drive.tread_grip_multiplier()[1]);
        }
    }
    for y in 0..HEIGHT {
        for x in PANEL_WIDTH - 1..=PANEL_WIDTH {
            frame.put_pixel(x, y, Rgba([12, 19, 20, 255]));
        }
    }
    Ok(counts)
}

fn write_audio(
    mixes: &mut [Mix; 2],
    runs: &[Replay; 2],
    cab: bool,
    output: &mut impl Write,
) -> std::io::Result<()> {
    let mut panels = [[[0.0; 2]; AUDIO_SAMPLES]; 2];
    for ((mix, run), panel) in mixes.iter_mut().zip(runs).zip(&mut panels) {
        mix.observe_drive(&run.drive, 1.0 / FPS as f32);
        mix.render(cab, panel);
    }
    for (a, b) in panels[0].iter().zip(&panels[1]) {
        let left = 0.5 * (a[0] + a[1]);
        let right = 0.5 * (b[0] + b[1]);
        for sample in [left * 0.73 + right * 0.21, right * 0.73 + left * 0.21] {
            output.write_all(&sample.to_le_bytes())?;
        }
    }
    Ok(())
}

fn mux_audio(video: &Path, pcm: &Path, output: &Path) -> Result<(), Box<dyn Error>> {
    let status = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-nostdin", "-i"])
        .arg(video)
        .args([
            "-f",
            "f32le",
            "-ar",
            &SAMPLE_RATE.to_string(),
            "-ac",
            "2",
            "-i",
        ])
        .arg(pcm)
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
        .arg(output)
        .status()?;
    if !status.success() {
        return Err(format!("Rainline comparison audio mux exited {status}").into());
    }
    Ok(())
}

pub(super) fn truck_frame(
    render: &mut Graphics,
    drive: &Drive,
    camera: super::View,
    time: f32,
) -> Result<(RgbaImage, super::mud_spray::FragmentCounts), String> {
    render.update_mud_pose(
        drive.pose(),
        drive.wetness(),
        drive.tread_cake_m(),
        drive.contact_shadows(),
        drive.wiper_angle(),
    );
    render.set_mud_deposits(&drive.deposit_mesh());
    let (spray, fragments) = drive.spray_frame(camera);
    render.set_mud_motion(&spray, drive.wakes());
    render.set_mud_coating(drive.body_coating(), drive.mud_film());
    Ok((render.capture(camera, time + 3.2)?, fragments))
}

fn range_label(image: &mut RgbaImage, x: u32, high: bool) {
    const FOUR: [u8; 7] = [
        0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010, 0b00010,
    ];
    const H: [u8; 7] = [
        0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
    ];
    const L: [u8; 7] = [
        0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111,
    ];
    for y in 16..57 {
        for u in x + 16..x + 75 {
            let pixel = image.get_pixel_mut(u, y);
            for value in &mut pixel.0[..3] {
                *value = (*value as f32 * 0.23 + 8.0) as u8;
            }
        }
    }
    for (i, glyph) in [FOUR, if high { H } else { L }].into_iter().enumerate() {
        for (row, line) in glyph.into_iter().enumerate() {
            for col in 0..5 {
                if line & (1 << (4 - col)) != 0 {
                    let u = x + 26 + i as u32 * 22 + col * 3;
                    let y = 26 + row as u32 * 3;
                    for dy in 0..3 {
                        for dx in 0..3 {
                            image.put_pixel(u + dx, y + dy, Rgba([242, 236, 217, 255]));
                        }
                    }
                }
            }
        }
    }
}

fn grip_label(image: &mut RgbaImage, offset: u32, multiplier: Option<f32>) {
    const DIGITS: [[u8; 5]; 10] = [
        [7, 5, 5, 5, 7],
        [2, 6, 2, 2, 7],
        [7, 1, 7, 4, 7],
        [7, 1, 7, 1, 7],
        [5, 5, 7, 1, 1],
        [7, 4, 7, 1, 7],
        [7, 4, 7, 5, 7],
        [7, 1, 2, 2, 2],
        [7, 5, 7, 5, 7],
        [7, 5, 7, 1, 7],
    ];
    let text = multiplier.map_or_else(
        || "GRIP --".to_owned(),
        |ratio| format!("GRIP {}%", (ratio * 100.0).round() as u8),
    );
    let origin = (offset + 18, HEIGHT - 37);
    for y in origin.1 - 7..origin.1 + 21 {
        for x in origin.0 - 6..origin.0 + text.len() as u32 * 12 + 4 {
            image.put_pixel(x, y, Rgba([21, 24, 22, 255]));
        }
    }
    for (index, letter) in text.bytes().enumerate() {
        let rows = match letter {
            b'0'..=b'9' => DIGITS[(letter - b'0') as usize],
            b'G' => [7, 4, 5, 5, 7],
            b'R' => [6, 5, 6, 5, 5],
            b'I' => [7, 2, 2, 2, 7],
            b'P' => [6, 5, 6, 4, 4],
            b'%' => [5, 1, 2, 4, 5],
            b'-' => [0, 0, 7, 0, 0],
            _ => [0; 5],
        };
        for (y, bits) in rows.into_iter().enumerate() {
            for x in 0..3 {
                if bits & (1 << (2 - x)) != 0 {
                    for dy in 0..3 {
                        for dx in 0..3 {
                            image.put_pixel(
                                origin.0 + (index as u32 * 4 + x) * 3 + dx,
                                origin.1 + y as u32 * 3 + dy,
                                Rgba([242, 236, 217, 255]),
                            );
                        }
                    }
                }
            }
        }
    }
}
