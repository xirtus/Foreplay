// SPDX-License-Identifier: MPL-2.0
//! Deterministic native capture of the Threadline reference descents.
#![forbid(unsafe_code)]

#[path = "threadline_film/camera.rs"]
mod camera;
#[path = "threadline_film/capture.rs"]
mod capture;
#[path = "threadline_film/donors.rs"]
mod donors;
#[path = "threadline_film/film_audio.rs"]
mod film_audio;
#[cfg(test)]
#[path = "threadline_film/oxide_tests.rs"]
mod oxide_tests;
#[path = "threadline_film/play.rs"]
mod play;
#[path = "threadline_film/render.rs"]
mod render;
#[path = "threadline_film/ride.rs"]
mod ride;
#[path = "threadline_film/rider.rs"]
mod rider;
#[path = "threadline_film/ride_verify.rs"]
mod ride_verify;
#[path = "threadline_film/world.rs"]
mod world;

use bevy_math::Vec3;
use bytemuck::{Pod, Zeroable};
use camera::View;
use world::World;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Route {
    Alder,
    Hemlock,
    Ravine,
}

impl Route {
    const ALL: [Self; 3] = [Self::Alder, Self::Hemlock, Self::Ravine];

    pub const fn length(self) -> f32 {
        match self {
            Self::Alder => 520.0,
            Self::Hemlock => 640.0,
            Self::Ravine => 780.0,
        }
    }

    pub const fn seconds(self) -> f32 {
        match self {
            Self::Alder => 98.0,
            Self::Hemlock => 126.0,
            Self::Ravine => 154.0,
        }
    }

    pub const fn slug(self) -> &'static str {
        match self {
            Self::Alder => "alder-slot",
            Self::Hemlock => "hemlock-chute",
            Self::Ravine => "rainslot-ravine",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FrameCamera {
    pub eye: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    pub fov_y: f32,
    pub fisheye: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct TrailSample {
    pub position: Vec3,
    pub tangent: Vec3,
    pub width: f32,
    pub bank: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 3],
    pub material: f32,
    pub uv: [f32; 2],
}

impl Vertex {
    pub fn new(position: Vec3, normal: Vec3, color: [f32; 3], material: f32) -> Self {
        Self {
            position: position.to_array(),
            normal: normal.to_array(),
            color,
            material,
            uv: [0.0; 2],
        }
    }
}

#[derive(Default, Debug)]
pub struct Mesh {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

fn verify() -> Result<(), String> {
    for route in Route::ALL {
        let world = World::new(route);
        for &camera::Cue {
            seconds,
            station,
            view,
        } in camera::cues(route)
        {
            if (camera::station_at(route, seconds) - station).abs() > 0.001
                || camera::route_frame(&world, route, seconds, View::Edit).view != view
            {
                return Err(format!("missed cue for {} at {seconds:.3}s", route.slug()));
            }
        }
        let mut previous = 0.0;
        for tick in 0..=(route.seconds() * 60.0) as usize {
            let time = tick as f32 / 60.0;
            let sample = camera::route_frame(&world, route, time, View::Edit);
            if !sample.camera.eye.is_finite()
                || !sample.camera.target.is_finite()
                || !sample.camera.up.is_finite()
                || !sample.front.is_finite()
                || !sample.rear.is_finite()
                || !sample.station.is_finite()
                || sample.station < previous - 0.001
                || !(0.0..=route.length() + 0.001).contains(&sample.station)
            {
                return Err(format!(
                    "invalid camera or trail sample in {} at {time:.3}s",
                    route.slug()
                ));
            }
            previous = sample.station;
        }
        let drop = world.sample(0.0).position.y - world.sample(route.length()).position.y;
        if (previous - route.length()).abs() > 0.01 || drop < 40.0 {
            return Err(format!(
                "route {} failed its finish or descent",
                route.slug()
            ));
        }
        println!(
            "{}: {:.0} m, {:.1} m descent, {:.0} s, {} film cues",
            route.slug(),
            route.length(),
            drop,
            route.seconds(),
            camera::cues(route).len()
        );
    }
    Ok(())
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    match args.next().as_deref() {
        None | Some("-h" | "--help") => {
            println!(
                "{}\n\n{}\n\n{}",
                capture::HELP,
                play::HELP,
                ride_verify::HELP
            );
            Ok(())
        }
        Some("verify") if args.next().is_none() => verify(),
        Some("capture") => capture::run(args),
        Some("play") => play::run(args),
        Some("ride-verify") => ride_verify::run(args),
        Some("ride-stills") => ride_verify::stills(args),
        Some("ride-frames") => ride_verify::frames(args),
        _ => Err(capture::HELP.to_owned()),
    }
}

#[allow(dead_code)]
pub(crate) fn oxide_play(args: impl Iterator<Item = String>) -> Result<(), String> {
    play::run(std::iter::once("--oxide".into()).chain(args))
}

#[allow(dead_code)]
pub(crate) fn oxide_verify(args: impl Iterator<Item = String>) -> Result<(), String> {
    ride_verify::run(std::iter::once("--oxide".into()).chain(args))
}

fn main() {
    if let Err(error) = run() {
        eprintln!("Threadline: {error}");
        std::process::exit(1);
    }
}
