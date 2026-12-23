// SPDX-License-Identifier: MPL-2.0

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

use serde_json::json;

use super::camera::{self, FilmFrame, View};
use super::donors::Donors;
use super::film_audio;
use super::render::FilmRenderer;
use super::{Mesh, Route, World};

pub const HELP: &str = "Foreplay Threadline reference capture

  threadline_film verify
  threadline_film capture --bike BIKE.glb --rider ANDREAS.glb --output FILE.mp4
     [--route all|alder|hemlock|ravine] [--view edit|pov|chase] [--fps 60]
     [--width 1920 --height 1080] [--from SECONDS --until SECONDS]
     [--still SECONDS] [--ffmpeg PATH] [--encoder x264|videotoolbox]

The full edit is 378 seconds. A window or still uses local seconds when a single
route is selected, or film seconds when all routes are selected. Stills require
a .png output. Video capture streams native RGBA frames to FFmpeg and saves a
camera and trail telemetry JSONL. The GLBs remain in their source projects.";

#[derive(Clone, Copy, Debug)]
enum Encoder {
    X264,
    VideoToolbox,
}

#[derive(Debug)]
struct Capture {
    routes: Vec<Route>,
    view: View,
    fps: u32,
    width: u32,
    height: u32,
    from: f64,
    until: f64,
    still: Option<f64>,
    output: PathBuf,
    bike: PathBuf,
    rider: PathBuf,
    ffmpeg: PathBuf,
    encoder: Encoder,
}

impl Capture {
    fn parse(mut arguments: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut routes = Route::ALL.to_vec();
        let mut view = View::Edit;
        let (mut width, mut height, mut fps) = (1920_u32, 1080_u32, 60_u32);
        let (mut from, mut until, mut still) = (0.0, None, None);
        let (mut output, mut bike, mut rider) = (None, None, None);
        let mut ffmpeg = PathBuf::from("ffmpeg");
        let mut encoder = Encoder::X264;
        while let Some(option) = arguments.next() {
            let value = arguments
                .next()
                .ok_or_else(|| format!("missing value for {option}"))?;
            match option.as_str() {
                "--route" => {
                    routes = match value.as_str() {
                        "all" => Route::ALL.to_vec(),
                        "alder" => vec![Route::Alder],
                        "hemlock" => vec![Route::Hemlock],
                        "ravine" => vec![Route::Ravine],
                        _ => return Err(format!("unknown route {value:?}")),
                    }
                }
                "--view" => {
                    view = match value.as_str() {
                        "edit" => View::Edit,
                        "pov" => View::Pov,
                        "chase" => View::Chase,
                        _ => return Err(format!("unknown view {value:?}")),
                    }
                }
                "--width" => width = parse(&option, &value)?,
                "--height" => height = parse(&option, &value)?,
                "--fps" => fps = parse(&option, &value)?,
                "--from" => from = parse(&option, &value)?,
                "--until" => until = Some(parse(&option, &value)?),
                "--still" => still = Some(parse(&option, &value)?),
                "--output" => output = Some(PathBuf::from(value)),
                "--bike" => bike = Some(PathBuf::from(value)),
                "--rider" => rider = Some(PathBuf::from(value)),
                "--ffmpeg" => ffmpeg = PathBuf::from(value),
                "--encoder" => {
                    encoder = match value.as_str() {
                        "x264" => Encoder::X264,
                        "videotoolbox" => Encoder::VideoToolbox,
                        _ => return Err(format!("unknown video encoder {value:?}")),
                    }
                }
                _ => return Err(format!("unknown option {option:?}")),
            }
        }
        let (Some(output), Some(bike), Some(rider)) = (output, bike, rider) else {
            return Err("capture requires --output, --bike and --rider".into());
        };
        if !(16..=3840).contains(&width)
            || !(16..=2160).contains(&height)
            || !width.is_multiple_of(2)
            || !height.is_multiple_of(2)
            || !(1..=120).contains(&fps)
        {
            return Err("capture requires even dimensions up to 3840×2160 and 1–120 fps".into());
        }
        let duration = routes
            .iter()
            .map(|route| f64::from(route.seconds()))
            .sum::<f64>();
        let end = until.unwrap_or(duration);
        if !(0.0..duration).contains(&from)
            || !(from..=duration).contains(&end)
            || end == from
            || still.is_some_and(|time| !(0.0..duration).contains(&time))
            || (still.is_some() && (from != 0.0 || until.is_some()))
        {
            return Err(format!(
                "capture window must be inside 0–{duration} seconds; --still takes one time without a window"
            ));
        }
        let extension = if still.is_some() { "png" } else { "mp4" };
        if output.extension().and_then(|value| value.to_str()) != Some(extension) {
            return Err(format!("expected an output path ending in .{extension}"));
        }
        Ok(Self {
            routes,
            view,
            fps,
            width,
            height,
            from,
            until: end,
            still,
            output,
            bike,
            rider,
            ffmpeg,
            encoder,
        })
    }

    fn renderer(
        &self,
        world: &World,
        route: Route,
        donors: &Donors,
    ) -> Result<FilmRenderer, String> {
        let mesh = world.mesh();
        eprintln!(
            "  scene: {} triangles, {} vertices",
            mesh.indices.len() / 3,
            mesh.vertices.len()
        );
        pollster::block_on(FilmRenderer::new(
            self.width,
            self.height,
            &mesh,
            route,
            donors.rider_albedo(),
        ))
    }
}

fn parse<T: std::str::FromStr>(option: &str, value: &str) -> Result<T, String> {
    value
        .parse()
        .map_err(|_| format!("invalid value for {option}: {value:?}"))
}

fn mount(route: Route) -> World {
    eprintln!("Loading {}", route.slug());
    World::new(route)
}

fn locate(routes: &[Route], time: f64) -> (Route, f32) {
    let mut offset = 0.0;
    for &route in routes {
        let duration = f64::from(route.seconds());
        if time < offset + duration {
            return (route, (time - offset) as f32);
        }
        offset += duration;
    }
    let route = *routes.last().expect("at least one route");
    (route, route.seconds())
}

fn frame_note(stamp: usize, route: Route, time: f32, frame: &FilmFrame) -> serde_json::Value {
    json!({
        "frame": stamp,
        "route": route.slug(),
        "route_seconds": time,
        "station_metres": frame.station,
        "speed_metres_per_second": frame.speed,
        "camera": format!("{:?}", frame.view),
        "eye": frame.camera.eye.to_array(),
        "target": frame.camera.target.to_array(),
        "up": frame.camera.up.to_array(),
        "fov_y_radians": frame.camera.fov_y,
        "fisheye": frame.camera.fisheye,
        "front_contact": frame.front.to_array(),
        "rear_contact": frame.rear.to_array(),
        "lean_radians": frame.lean,
        "steering_radians": frame.steer,
    })
}

pub fn run(arguments: impl Iterator<Item = String>) -> Result<(), String> {
    let options = Capture::parse(arguments)?;
    if let Some(parent) = options
        .output
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        fs::create_dir_all(parent).map_err(|error| format!("{}: {error}", parent.display()))?;
    }
    let telemetry = options.output.with_extension("jsonl");
    if options.output.exists() || telemetry.exists() {
        return Err(format!(
            "choose an unused output path: {}",
            options.output.display()
        ));
    }
    let donors = Donors::load(&options.bike, &options.rider)?;
    if let Some(time) = options.still {
        let (route, local) = locate(&options.routes, time);
        let world = mount(route);
        let frame = camera::FilmedRider::new(route).frame(&world, local, options.view);
        let mut renderer = options.renderer(&world, route, &donors)?;
        let mut moving = Mesh::default();
        donors.pose(&frame, &mut moving);
        let rgba = renderer.frame(frame.camera, &moving, local)?;
        image::save_buffer(
            &options.output,
            &rgba,
            options.width,
            options.height,
            image::ColorType::Rgba8,
        )
        .map_err(|error| format!("save still {}: {error}", options.output.display()))?;
        fs::write(
            telemetry,
            format!("{}\n", frame_note(0, route, local, &frame)),
        )
        .map_err(|error| format!("write frame note: {error}"))?;
        eprintln!("Saved {}", options.output.display());
        return Ok(());
    }
    let temp_movie = options
        .output
        .with_extension(format!("partial-{}.mp4", std::process::id()));
    let temp_notes = temp_movie.with_extension("jsonl");
    if let Err(error) = write_movie(&options, &donors, &temp_movie, &temp_notes) {
        let _ = fs::remove_file(&temp_movie);
        let _ = fs::remove_file(&temp_notes);
        return Err(error);
    }
    fs::rename(&temp_movie, &options.output).map_err(|error| format!("publish film: {error}"))?;
    fs::rename(&temp_notes, telemetry).map_err(|error| format!("publish telemetry: {error}"))?;
    eprintln!("Saved {}", options.output.display());
    Ok(())
}

fn write_movie(
    options: &Capture,
    donors: &Donors,
    movie: &Path,
    metadata: &Path,
) -> Result<(), String> {
    let frame_count = ((options.until - options.from) * f64::from(options.fps)).ceil() as usize;
    let mut notes = BufWriter::new(
        File::create_new(metadata).map_err(|error| format!("create telemetry: {error}"))?,
    );
    let wave = movie.with_extension("wav");
    let audio_result = film_audio::write_wave(&wave, &options.routes, options.from, options.until);
    if let Err(error) = audio_result {
        let _ = fs::remove_file(&wave);
        return Err(error);
    }
    let mut command = Command::new(&options.ffmpeg);
    command
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-n",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
        ])
        .arg("-video_size")
        .arg(format!("{}x{}", options.width, options.height))
        .arg("-framerate")
        .arg(options.fps.to_string())
        .args(["-i", "pipe:0", "-i"])
        .arg(&wave)
        .args([
            "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "192k",
        ]);
    match options.encoder {
        Encoder::X264 => {
            command.args(["-c:v", "libx264", "-preset", "veryfast", "-crf", "18"]);
        }
        Encoder::VideoToolbox => {
            command.args([
                "-c:v",
                "h264_videotoolbox",
                "-b:v",
                "20M",
                "-profile:v",
                "high",
            ]);
        }
    }
    let encoder = command
        .args(["-pix_fmt", "yuv420p", "-movflags", "+faststart"])
        .arg(movie)
        .stdin(Stdio::piped())
        .spawn();
    let mut encoder = match encoder {
        Ok(child) => child,
        Err(error) => {
            let _ = fs::remove_file(&wave);
            return Err(format!("start FFmpeg: {error}"));
        }
    };
    let mut pipe = encoder.stdin.take().expect("FFmpeg with piped stdin");
    let (mut route, _) = locate(&options.routes, options.from);
    let start = Instant::now();
    let render_result = (|| {
        let mut world = mount(route);
        let mut renderer = Some(options.renderer(&world, route, donors)?);
        let mut rider = camera::FilmedRider::new(route);
        let mut moving = Mesh::default();
        for index in 0..frame_count {
            let elapsed = options.from + index as f64 / f64::from(options.fps);
            let (next, local) = locate(&options.routes, elapsed);
            if next != route {
                drop(renderer.take());
                world = mount(next);
                route = next;
                rider = camera::FilmedRider::new(route);
                renderer = Some(options.renderer(&world, route, donors)?);
            }
            let frame = rider.frame(&world, local, options.view);
            donors.pose(&frame, &mut moving);
            let rgba = renderer.as_mut().expect("renderer for route").frame(
                frame.camera,
                &moving,
                local,
            )?;
            pipe.write_all(&rgba)
                .map_err(|error| format!("send frame {index} to FFmpeg: {error}"))?;
            writeln!(notes, "{}", frame_note(index, route, local, &frame))
                .map_err(|error| format!("write frame {index} telemetry: {error}"))?;
            if index == 0 || (index + 1) % 120 == 0 || index + 1 == frame_count {
                eprintln!(
                    "  frame {}/{} · {:.1} frames/s",
                    index + 1,
                    frame_count,
                    (index + 1) as f64 / start.elapsed().as_secs_f64().max(0.001)
                );
            }
        }
        notes
            .flush()
            .map_err(|error| format!("flush telemetry: {error}"))
    })();
    drop(pipe);
    if render_result.is_err() {
        let _ = encoder.kill();
    }
    let status = encoder.wait();
    let _ = fs::remove_file(&wave);
    let status = status.map_err(|error| format!("finish FFmpeg: {error}"))?;
    render_result?;
    if !status.success() {
        return Err(format!("FFmpeg exited with {status}"));
    }
    Ok(())
}
