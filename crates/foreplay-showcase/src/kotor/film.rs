//! Film the same 120 Hz replay used by the physical encounter verifier.

use super::{KotorStreet, PLAYER, camera_clear, replay};
use crate::launch::LaunchOptions;
use crate::play::Game;
use crate::render::Renderer;
use bevy_math::{Quat, Vec3};
use foreplay_gameplay::SIM_DT;
use serde::Serialize;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::process::{Command, Stdio};

const FPS: u32 = 24;
const TICKS_PER_FRAME: u32 = 120 / FPS;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Lens {
    Windshield,
    Chase,
    Axle,
    Passing,
}

#[derive(Clone, Copy, Debug, Serialize)]
struct Shot {
    name: &'static str,
    from: u32,
    to: u32,
    lens: Lens,
}

const CUT: [Shot; 5] = [
    Shot {
        name: "Blind corner",
        from: 120,
        to: 660,
        lens: Lens::Windshield,
    },
    Shot {
        name: "Reverse to the driveway",
        from: 1_260,
        to: 1_680,
        lens: Lens::Chase,
    },
    Shot {
        name: "Driveway lip",
        from: 1_680,
        to: 1_920,
        lens: Lens::Axle,
    },
    Shot {
        name: "Mirror clearance",
        from: 3_180,
        to: 4_020,
        lens: Lens::Passing,
    },
    Shot {
        name: "Return to the road",
        from: 4_750,
        to: 5_225,
        lens: Lens::Chase,
    },
];

pub(super) fn render(options: &LaunchOptions) -> Result<(), String> {
    let dir = options
        .capture
        .as_deref()
        .ok_or("--kotor-film needs --capture DIR")?;
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let width = options.width.unwrap_or(1280);
    let height = options.height.unwrap_or(720);
    if width == 0 || height == 0 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
        return Err("Kotor film dimensions must be positive and even".into());
    }
    let picture = dir.join("picture.mp4");
    let mut encoder = Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-n",
            "-f",
            "rawvideo",
        ])
        .args([
            "-pixel_format",
            "rgba",
            "-video_size",
            &format!("{width}x{height}"),
        ])
        .args(["-framerate", &FPS.to_string(), "-i", "pipe:0", "-an"])
        .args([
            "-c:v", "libx264", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p",
        ])
        .args(["-movflags", "+faststart"])
        .arg(&picture)
        .stdin(Stdio::piped())
        .spawn()
        .map_err(|e| format!("start ffmpeg: {e}"))?;
    let mut input = BufWriter::new(encoder.stdin.take().expect("ffmpeg pipe"));
    let result = render_frames(options, width, height, dir, &mut input);
    drop(input);
    if result.is_err() {
        let _ = encoder.kill();
    }
    let encoded = encoder.wait().map_err(|e| format!("finish ffmpeg: {e}"))?;
    result?;
    if !encoded.success() {
        return Err(format!("ffmpeg exited with {encoded}"));
    }
    Ok(())
}

fn render_frames(
    options: &LaunchOptions,
    width: u32,
    height: u32,
    dir: &Path,
    out: &mut impl Write,
) -> Result<(), String> {
    let street = KotorStreet::default();
    let scene = crate::kotor_scene::build_film(&street);
    let mut renderer = Renderer::new(&scene).map_err(|e| format!("Kotor film renderer: {e:?}"))?;
    renderer.live_ocean = true;
    let mut prepared = false;
    let mut frames = 0;
    let receipt = replay::record(
        "driver",
        |_, _, _, _| Ok(()),
        |game, tick| {
            let Some(shot) = CUT.iter().find(|s| s.from <= tick && tick < s.to) else {
                return Ok(());
            };
            if !(tick - shot.from).is_multiple_of(TICKS_PER_FRAME) {
                return Ok(());
            }
            if tick == shot.from {
                eprintln!("[film] {} · source {:.2}s", shot.name, tick as f32 * SIM_DT);
            }
            if !prepared {
                renderer.prepare_overlays(&mut game.overlays());
                prepared = true;
            }
            let t = tick as f32 * SIM_DT;
            let saved = game.first_person;
            game.first_person = matches!(shot.lens, Lens::Windshield | Lens::Passing);
            let mut frame = game.frame(0.0, t);
            game.first_person = saved;

            let car = &game.garage.cars[PLAYER];
            let flat = Vec3::new(car.forward().x, 0.0, car.forward().z).normalize_or(Vec3::Z);
            match shot.lens {
                Lens::Windshield | Lens::Passing => {
                    // Camera remains inside the 601, forward of the
                    // driver eye so the original dash is only a thin edge.
                    let eye = car.seat_eye() + car.forward() * 0.53 + car.up() * 0.16
                        - car.rot * Vec3::X * 0.15;
                    let turn = if shot.lens == Lens::Passing {
                        let toward_pass = ((tick - shot.from) as f32 / 340.0).clamp(0.0, 1.0);
                        -0.14 - 0.09 * toward_pass
                    } else {
                        0.0
                    };
                    frame.view.eye = eye;
                    frame.view.target =
                        eye + Quat::from_rotation_y(turn) * flat * 12.0 - Vec3::Y * 0.64;
                    frame.view.fov_deg = if shot.lens == Lens::Passing {
                        65.0
                    } else {
                        61.0
                    };
                }
                Lens::Chase => {
                    let pivot = car.pos + Vec3::Y * 0.92;
                    let wanted = frame.view.eye.lerp(pivot, 0.22);
                    frame.view.eye = camera_clear(&game.street, pivot, wanted);
                    frame.view.fov_deg = 59.0;
                }
                Lens::Axle => {
                    let wheel = car
                        .wheels
                        .iter()
                        .filter(|w| w.hub_rest.z < 0.0)
                        .max_by(|a, b| a.hub_rest.x.total_cmp(&b.hub_rest.x))
                        .expect("rear wheels");
                    let pivot = wheel.hub + Vec3::Y * 0.24;
                    let eye = pivot + car.rot * Vec3::X * 0.64 + flat * 0.75;
                    frame.view.eye = camera_clear(&game.street, pivot, eye);
                    frame.view.target = wheel.hub - flat * 0.48 - Vec3::Y * 0.04;
                    frame.view.fov_deg = 60.0;
                }
            }
            frame.view.shadow_center = car.pos;
            frame.env.sun_intensity = 2.0;
            frame.env.cloud_cover = 0.83;
            frame.env.cloud_boost = 0.24;
            frame.env.wet = 0.32;
            frame.env.puddles = 0.015;
            frame.env.sky_tint = Vec3::new(0.80, 0.84, 0.88);
            frame.hud.clear();
            frame.rects.clear();
            let image = renderer.render_play_image(
                &frame,
                &mut game.overlays(),
                width,
                height,
                options.render_scale,
            );
            if std::env::var_os("FP_KOTOR_FILM_STILLS").is_some()
                && tick
                    == shot.from + ((shot.to - shot.from) / (2 * TICKS_PER_FRAME)) * TICKS_PER_FRAME
            {
                let path = dir.join(format!("review-{tick:05}.png"));
                image
                    .save(&path)
                    .map_err(|e| format!("{}: {e}", path.display()))?;
            }
            out.write_all(image.as_raw())
                .map_err(|e| format!("write film frame {frames}: {e}"))?;
            frames += 1;
            if frames % FPS as usize == 0 {
                eprintln!("[film] {frames} frames encoded");
            }
            Ok(())
        },
    )?;
    let expected = CUT
        .iter()
        .map(|s| ((s.to - s.from) / TICKS_PER_FRAME) as usize)
        .sum::<usize>();
    if frames != expected {
        return Err(format!(
            "Kotor film ended after {frames} of {expected} frames"
        ));
    }
    out.flush().map_err(|e| format!("flush film frames: {e}"))?;
    let log = serde_json::json!({"fps": FPS, "frames": frames, "tick_hz": 120, "shots": CUT, "receipt": receipt});
    let log = serde_json::to_vec_pretty(&log).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("film.json"), log).map_err(|e| e.to_string())?;
    eprintln!("[film] {frames} frames saved in {}", dir.display());
    Ok(())
}
