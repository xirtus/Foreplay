// SPDX-License-Identifier: MPL-2.0
//! Pictures of the railway: `metroshot DIR [VIEW[,VIEW...]] [--size WxH] [--samples N]
//! [--eye x,y,z --at x,y,z --fov DEGREES]`.

use bevy_math::{DMat3, DVec3, Vec3};
use foreplay_crumple::CARS;
use foreplay_metro::building::{BuildingSpec, Side, Style, building};
use foreplay_metro::car::{CarSpec, car};
use foreplay_metro::coach::{LENGTH, TRUCKS, coach};
use foreplay_metro::grand;
use foreplay_metro::level::land;
use foreplay_metro::line::ours;
use foreplay_metro::parked::car_at_kerb;
use foreplay_metro::render::{Camera, Day, Stage};
use foreplay_metro::rails::{both_tracks, third_rail_unit, track_along};
use foreplay_rail::alignment::Alignment;
use foreplay_metro::station::{BENT, StationSpec, TRACK, station};
use foreplay_metro::street::{CitySpec, city, earth};
use foreplay_metro::tunnel::tunnel;
use foreplay_metro::works::{Finish, Works, coat};
use rayon::prelude::*;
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
    /// Fixed for evening pictures, which a meter would turn into day.
    exposure: Option<f32>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Scene {
    Car,
    Station,
    Houses,
    City,
    /// The city at nightfall with trains below, open along a line through the stairs.
    Section,
    Dusk,
    /// The grand station at the end of the line.
    Grand,
    /// The wooden car on its own.
    Coach,
}

const VIEWS: &[View] = &[
    View { name: "car", scene: Scene::Car, eye: [13.5, 2.0, 6.5], at: [3.4, 1.9, 0.0], fov: 32.0, exposure: None },
    View { name: "car-front", scene: Scene::Car, eye: [13.2, 2.35, 1.6], at: [9.0, 2.35, 0.15], fov: 42.0, exposure: None },
    View { name: "car-side", scene: Scene::Car, eye: [0.8, 2.3, 7.5], at: [-0.5, 2.2, 0.0], fov: 40.0, exposure: None },
    View { name: "car-inside", scene: Scene::Car, eye: [-7.2, 2.72, -0.42], at: [2.0, 2.25, 0.22], fov: 58.0, exposure: None },
    View { name: "car-seat", scene: Scene::Car, eye: [1.9, 2.4, -0.95], at: [-0.6, 2.05, 1.3], fov: 56.0, exposure: None },
    View { name: "houses", scene: Scene::Houses, eye: [-12.0, 6.0, 34.0], at: [1.0, 10.0, 0.0], fov: 50.0, exposure: None },
    View { name: "shop", scene: Scene::Houses, eye: [-5.0, 1.65, 9.0], at: [-9.0, 3.2, 0.0], fov: 55.0, exposure: None },
    View { name: "escape", scene: Scene::Houses, eye: [2.0, 1.65, 11.0], at: [-2.0, 9.5, 0.0], fov: 50.0, exposure: None },
    View { name: "street", scene: Scene::City, eye: [34.0, 8.2, 0.6], at: [0.0, 10.2, -0.6], fov: 55.0, exposure: None },
    View { name: "entrance", scene: Scene::City, eye: [31.2, 7.9, 9.2], at: [20.0, 7.5, 5.8], fov: 56.0, exposure: None },
    View { name: "corner", scene: Scene::City, eye: [58.0, 8.2, 9.0], at: [30.0, 11.5, -8.0], fov: 58.0, exposure: None },
    View { name: "above", scene: Scene::City, eye: [84.0, 58.0, 58.0], at: [8.0, 10.0, -4.0], fov: 45.0, exposure: None },
    View { name: "dusk", scene: Scene::Dusk, eye: [34.0, 8.2, 0.6], at: [0.0, 10.2, -0.6], fov: 55.0, exposure: Some(8.0) },
    View { name: "section", scene: Scene::Section, eye: [15.0, 9.0, 48.0], at: [13.0, 7.6, 0.0], fov: 32.0, exposure: Some(8.0) },
    View { name: "platform", scene: Scene::Station, eye: [-19.0, 2.75, 6.9], at: [4.0, 2.35, 4.6], fov: 52.0, exposure: None },
    View { name: "truck", scene: Scene::Station, eye: [-3.0, 1.0, -1.0], at: [1.0, 0.45, 1.6], fov: 50.0, exposure: None },
    View { name: "wall", scene: Scene::Station, eye: [-7.5, 2.55, 4.4], at: [-11.6, 2.35, 8.4], fov: 50.0, exposure: None },
    View { name: "tracks", scene: Scene::Station, eye: [-26.0, 2.8, -4.4], at: [0.0, 1.6, 2.6], fov: 50.0, exposure: None },
    View { name: "gates", scene: Scene::Station, eye: [8.0, 2.75, 5.9], at: [18.0, 2.5, 7.5], fov: 55.0, exposure: None },
    View { name: "stairs-up", scene: Scene::Station, eye: [14.6, 2.6, 7.5], at: [21.0, 4.7, 7.5], fov: 58.0, exposure: None },
    View { name: "grand", scene: Scene::Grand, eye: [-22.0, 2.85, 4.6], at: [2.0, 3.20, 3.2], fov: 62.0, exposure: None },
    View { name: "grand-vault", scene: Scene::Grand, eye: [-3.0, 2.75, 6.8], at: [-13.0, 5.9, 0.6], fov: 66.0, exposure: None },
    View { name: "grand-wall", scene: Scene::Grand, eye: [-13.2, 2.75, 4.4], at: [-19.0, 2.75, 7.9], fov: 58.0, exposure: None },
    View { name: "grand-lamp", scene: Scene::Grand, eye: [-3.4, 3.9, 4.6], at: [0.0, 4.9, 2.2], fov: 42.0, exposure: None },
    View { name: "grand-floor", scene: Scene::Grand, eye: [-8.0, 2.7, 4.6], at: [-4.0, 1.1, 6.6], fov: 60.0, exposure: None },
    View { name: "grand-train", scene: Scene::Grand, eye: [-13.5, 2.75, 7.2], at: [-2.0, 2.7, 2.0], fov: 60.0, exposure: None },
    View { name: "ride", scene: Scene::Grand, eye: [-10.0, 2.78, 1.85], at: [-2.0, 2.45, 1.75], fov: 66.0, exposure: None },
    View { name: "stair", scene: Scene::Grand, eye: [-1.6, 2.75, 5.2], at: [0.1, 3.3, 10.5], fov: 62.0, exposure: None },
    View { name: "hall", scene: Scene::Grand, eye: [2.3, 5.35, 14.9], at: [-0.9, 5.65, 19.0], fov: 78.0, exposure: None },
    View { name: "booth", scene: Scene::Grand, eye: [0.75, 5.2, 16.7], at: [-2.6, 5.05, 18.35], fov: 58.0, exposure: None },
    View { name: "dome", scene: Scene::Grand, eye: [0.6, 5.0, 15.4], at: [0.0, 9.0, 18.9], fov: 85.0, exposure: None },
    View { name: "bronze", scene: Scene::Grand, eye: [0.9, 5.3, 18.2], at: [0.0, 5.2, 22.0], fov: 62.0, exposure: None },
    View { name: "clock", scene: Scene::Grand, eye: [-7.0, 2.9, 5.0], at: [-3.2, 3.35, 5.95], fov: 50.0, exposure: None },
    View { name: "bench", scene: Scene::Grand, eye: [4.6, 2.5, 5.6], at: [6.8, 1.75, 8.4], fov: 55.0, exposure: None },
    View { name: "coach", scene: Scene::Coach, eye: [11.5, 2.1, 6.0], at: [2.6, 2.1, 0.0], fov: 36.0, exposure: None },
    View { name: "coach-side", scene: Scene::Coach, eye: [4.6, 2.3, 4.8], at: [4.4, 2.2, 0.0], fov: 46.0, exposure: None },
    View { name: "coach-inside", scene: Scene::Coach, eye: [-6.0, 2.78, 0.05], at: [2.0, 2.45, 0.0], fov: 66.0, exposure: None },
    View { name: "coach-seat", scene: Scene::Coach, eye: [-1.7, 2.55, -0.25], at: [0.1, 2.15, 1.1], fov: 62.0, exposure: None },
    View { name: "coach-window", scene: Scene::Coach, eye: [2.8, 2.6, -0.15], at: [2.9, 2.62, 1.3], fov: 56.0, exposure: None },
];

/// Station, tunnels, track and a train at the far platform.
fn line(w: &mut Works, s: &StationSpec) {
    w.append(&station(s), DVec3::ZERO, 0.0);
    let bents = 46;
    let t = tunnel(bents);
    let l = s.half_length();
    let long = bents as f64 * BENT;
    w.append(&both_tracks(-l - long, l + long), DVec3::ZERO, 0.0);
    w.many(&t, [(DVec3::new(l, 0.0, 0.0), 0.0), (DVec3::new(-l, 0.0, 0.0), std::f64::consts::PI)]);
    for x in [-l - long - 0.2, l + long] {
        // the line goes on in the dark
        w.block(DVec3::new(x, -1.0, -4.6), DVec3::new(x + 0.2, 4.7, 4.6), 0.0, coat(Finish::Concrete, 0.01, 0.01, 0.01));
    }
    for i in -1..=1 {
        w.append(&car(&CarSpec { open: [1.0, 0.0], number: 3614 + (i + 1) as u32, ..CarSpec::default() }), DVec3::new(f64::from(i) * 18.36 - 3.0, 0.0, TRACK), 0.0);
    }
}

fn build(scene: Scene) -> (Works, Option<Day>) {
    let mut w = Works::default();
    match scene {
        Scene::Car => {
            w.append(&car(&CarSpec::default()), DVec3::ZERO, 0.0);
            w.block(DVec3::new(-60.0, -0.4, -60.0), DVec3::new(60.0, -0.2, 60.0), 0.01, coat(Finish::Concrete, 0.4, 0.4, 0.39));
        }
        Scene::Houses => {
            let mut x = -19.0;
            for (style, wide, seed) in [(Style::Iron, 11.4, 3), (Style::Tenement, 7.6, 8), (Style::Loft, 11.8, 5), (Style::Iron, 7.4, 11)] {
                let s = BuildingSpec { style, right: if seed == 11 { Side::Street } else { Side::Party }, ..BuildingSpec::pick(seed, wide, 20.0) };
                w.append(&building(&s), DVec3::new(x, 0.0, 0.0), 0.0);
                x += wide;
            }
            w.block(DVec3::new(-80.0, -0.4, -60.0), DVec3::new(80.0, -0.02, 80.0), 0.01, coat(Finish::Concrete, 0.3, 0.3, 0.29));
        }
        Scene::City | Scene::Dusk | Scene::Section => {
            let s = StationSpec::default();
            let c = CitySpec::default();
            line(&mut w, &s);
            let grade = land(&s, c.half + 40.0, 11);
            let town = city(&c, &s, &grade);
            if scene == Scene::Section {
                w.append(&earth(&c, &s, &grade), DVec3::ZERO, 0.0);
            }
            w.append(&town.works, DVec3::ZERO, 0.0);
            for (k, t) in foreplay_metro::trees::street_trees().iter().enumerate() {
                w.many(t, town.trees.iter().skip(k).step_by(2).map(|p| (p.at, p.yaw)));
            }
            let cars: Vec<Works> = (0..CARS.len()).into_par_iter().map(|k| car_at_kerb(k, None)).collect();
            for (k, car) in cars.iter().enumerate() {
                w.many(car, town.parking.iter().skip(k).step_by(CARS.len()).map(|p| (p.at, p.yaw)));
            }
        }
        Scene::Coach => {
            w.append(&coach([0.0, 0.0]), DVec3::ZERO, 0.0);
            w.block(DVec3::new(-60.0, -0.4, -60.0), DVec3::new(60.0, -0.2, 60.0), 0.01, coat(Finish::Concrete, 0.4, 0.4, 0.39));
        }
        Scene::Grand => {
            w.append(&grand::grand("CROWN SQUARE"), DVec3::ZERO, 0.0);
            // the old train stands at the platform
            let car = coach([1.0, 0.0]);
            let long = LENGTH + 0.42;
            w.set(&car, (0..3).map(|i| {
                let (t, r) = ((f64::from(i) - 0.35) * long, grand::BEND + TRACK);
                let a = t / r;
                let sink = r - (r * r - TRUCKS * TRUCKS * 0.25).sqrt();
                (DVec3::new((r - sink) * a.sin(), 0.0, (r - sink) * a.cos() - grand::BEND), DMat3::from_rotation_y(a))
            }));
            // both tracks round the bend and on into the dark
            for (i, z) in [TRACK, -TRACK].into_iter().enumerate() {
                let keys: Vec<Vec3> = (-30..=30).map(|k| { let p = grand::bent(f64::from(k) * 2.0, 0.0, z); Vec3::new(-p.z as f32, p.y as f32, p.x as f32) }).collect();
                let t = Alignment::through(&keys, 9.0);
                w.append(&track_along(&t, 0.0, t.len()), DVec3::ZERO, 0.0);
                let n = (t.len() / 3.048) as usize;
                w.set(&third_rail_unit(3.048, if i == 0 { -1.0 } else { 1.0 }), (0..n).map(|k| ours(t.chord((k as f32 + 0.5) * 3.048, 1.524))));
            }
        }
        Scene::Station => {
            line(&mut w, &StationSpec::default());
        }
    }
    let day = match scene {
        Scene::Dusk | Scene::Section => Day::dusk(Vec3::new(-0.9, 0.06, 0.25)),
        // under ground there is no day
        Scene::Grand => return { w.tidy(); (w, None) },
        _ => Day::afternoon(Vec3::new(0.80, 0.62, 0.24)),
    };
    w.tidy();
    (w, Some(day))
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
        let own: usize = works.model.shapes.iter().map(|s| s.lods[0].mesh.indices.len() / 3).sum();
        println!("{} pieces of {} shapes ({own} triangles), {} drawn, {} lamps: built in {made:.1} s, ready in {:.1} s", works.model.pieces.len(), works.model.shapes.len(), works.model.triangles(0), works.lamps.len(), t.elapsed().as_secs_f32());
        for v in views.iter().filter(|v| v.scene == s) {
            let t = Instant::now();
            let cam = Camera { eye: a.place("--eye")?.unwrap_or(Vec3::from(v.eye)), at: a.place("--at")?.unwrap_or(Vec3::from(v.at)), fov: a.text("--fov").map_or(Ok(v.fov), str::parse)?, cut: (s == Scene::Section).then_some(7.45) };
            let px = stage.shoot(&cam, size, samples, a.text("--exposure").map(str::parse).transpose()?.or(v.exposure));
            let file = std::path::Path::new(dir).join(format!("{}.png", v.name));
            image::RgbImage::from_raw(size.0 as u32, size.1 as u32, px).ok_or("picture size")?.save(&file)?;
            println!("{} in {:.0} s", file.display(), t.elapsed().as_secs_f32());
        }
    }
    Ok(())
}
