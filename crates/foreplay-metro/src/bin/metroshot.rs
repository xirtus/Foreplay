// SPDX-License-Identifier: MPL-2.0
//! Pictures of the railway: `metroshot DIR [VIEW[,VIEW...]] [--size WxH] [--samples N]
//! [--eye x,y,z --at x,y,z --fov DEGREES]`.

use bevy_math::{DVec3, Vec3};
use foreplay_metro::car::{CarSpec, car};
use foreplay_metro::render::{Camera, Day, Stage};
use foreplay_metro::station::{StationSpec, TRACK, station};
use foreplay_metro::tunnel::tunnel;
use foreplay_metro::works::{Finish, Works, coat};
use std::error::Error;
use std::time::Instant;

struct Args(Vec<String>);

impl Args {
    fn text(&self, name: &str) -> Option<&str> {
        let i = self.0.iter().position(|a| a == name)?;
        self.0.get(i + 1).map(String::as_str)
    }
    fn place(&self, name: &str) -> Result<Option<Vec3>, Box<dyn Error>> {
        let Some(t) = self.text(name) else { return Ok(None) };
        let v: Vec<f32> = t.split(',').map(str::parse).collect::<Result<_, _>>()?;
        Ok(Some(Vec3::new(*v.first().ok_or("x missing")?, *v.get(1).ok_or("y missing")?, *v.get(2).ok_or("z missing")?)))
    }
}

struct View {
    name: &'static str,
    scene: Scene,
    eye: [f32; 3],
    at: [f32; 3],
    fov: f32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Scene {
    Car,
    Station,
}

const VIEWS: &[View] = &[
    View { name: "car", scene: Scene::Car, eye: [13.5, 2.0, 6.5], at: [3.4, 1.9, 0.0], fov: 32.0 },
    View { name: "car-side", scene: Scene::Car, eye: [0.8, 2.3, 7.5], at: [-0.5, 2.2, 0.0], fov: 40.0 },
    View { name: "car-inside", scene: Scene::Car, eye: [-7.2, 2.72, -0.42], at: [2.0, 2.25, 0.22], fov: 58.0 },
    View { name: "car-seat", scene: Scene::Car, eye: [1.9, 2.4, -0.95], at: [-0.6, 2.05, 1.3], fov: 56.0 },
    View { name: "platform", scene: Scene::Station, eye: [-19.0, 2.75, 6.9], at: [4.0, 2.35, 4.6], fov: 52.0 },
    View { name: "wall", scene: Scene::Station, eye: [-7.5, 2.55, 4.4], at: [-11.6, 2.35, 8.4], fov: 50.0 },
    View { name: "tracks", scene: Scene::Station, eye: [-26.0, 2.8, -4.4], at: [0.0, 1.6, 2.6], fov: 50.0 },
    View { name: "gates", scene: Scene::Station, eye: [8.0, 2.75, 5.9], at: [18.0, 2.5, 7.5], fov: 55.0 },
    View { name: "stairs-up", scene: Scene::Station, eye: [14.6, 2.6, 7.5], at: [21.0, 4.7, 7.5], fov: 58.0 },
];

fn build(s: Scene) -> (Works, Option<Day>) {
    let mut w = Works::default();
    match s {
        Scene::Car => {
            w.append(&car(&CarSpec::default()), DVec3::ZERO, 0.0);
            w.block(DVec3::new(-60.0, -0.4, -60.0), DVec3::new(60.0, -0.2, 60.0), 0.01, coat(Finish::Concrete, 0.4, 0.4, 0.39));
        }
        Scene::Station => {
            let s = StationSpec::default();
            w.append(&station(&s), DVec3::ZERO, 0.0);
            let t = tunnel(30);
            let l = s.half_length();
            w.append(&t, DVec3::new(l, 0.0, 0.0), 0.0);
            w.append(&t, DVec3::new(-l, 0.0, 0.0), std::f64::consts::PI);
            for i in -1..=1 {
                w.append(&car(&CarSpec { open: [1.0, 0.0], number: 3614 + (i + 1) as u32, ..CarSpec::default() }), DVec3::new(f64::from(i) * 18.36 - 3.0, 0.0, TRACK), 0.0);
            }
        }
    }
    (w, Some(Day::afternoon(Vec3::new(0.55, 0.62, 0.72))))
}

fn main() -> Result<(), Box<dyn Error>> {
    let a = Args(std::env::args().skip(1).collect());
    let dir = a.0.first().ok_or("say where the pictures go")?;
    std::fs::create_dir_all(dir)?;
    let want: Vec<&str> = a.0.get(1).filter(|v| !v.starts_with("--")).map_or(vec!["all"], |v| v.split(',').collect());
    if let Some(n) = want.iter().find(|n| **n != "all" && !VIEWS.iter().any(|v| v.name == **n)) {
        return Err(format!("no view {n}; there are {}", VIEWS.iter().map(|v| v.name).collect::<Vec<_>>().join(", ")).into());
    }
    let (w, h) = a.text("--size").unwrap_or("1600x900").split_once('x').ok_or("size looks like 1600x900")?;
    let size: (usize, usize) = (w.parse()?, h.parse()?);
    let samples = a.text("--samples").unwrap_or("48").parse()?;
    let mut scenes: Vec<Scene> = Vec::new();
    let views: Vec<&View> = VIEWS.iter().filter(|v| want.contains(&"all") || want.contains(&v.name)).collect();
    for v in &views {
        if !scenes.contains(&v.scene) {
            scenes.push(v.scene);
        }
    }
    for s in scenes {
        let t = Instant::now();
        let (works, day) = build(s);
        let made = t.elapsed().as_secs_f32();
        let stage = Stage::new(&works, day);
        println!("{} pieces of {} shapes, {} triangles, {} lamps: built in {made:.1} s, ready in {:.1} s", works.model.pieces.len(), works.model.shapes.len(), works.model.triangles(0), works.lamps.len(), t.elapsed().as_secs_f32());
        for v in views.iter().filter(|v| v.scene == s) {
            let t = Instant::now();
            let cam = Camera { eye: a.place("--eye")?.unwrap_or(Vec3::from(v.eye)), at: a.place("--at")?.unwrap_or(Vec3::from(v.at)), fov: a.text("--fov").map_or(Ok(v.fov), str::parse)? };
            let px = stage.shoot(&cam, size, samples, None);
            let file = std::path::Path::new(dir).join(format!("{}.png", v.name));
            image::RgbImage::from_raw(size.0 as u32, size.1 as u32, px).ok_or("picture size")?.save(&file)?;
            println!("{} in {:.0} s", file.display(), t.elapsed().as_secs_f32());
        }
    }
    Ok(())
}
