// SPDX-License-Identifier: MPL-2.0
//! Draws the invented tomb of the adventure (`foreplay_polyamour::secret_tomb`) by the light of its
//! own lamps.
//!
//! `cargo run --release -p foreplay-tessera-scatter --example tomb -- [--view shut|half|open|hall|machine|wall]
//!  [--size WxH] [--samples S] [--out DIR] [--walls DIR]`
//!
//! `--walls` is a folder with pictures of the painted walls (`room_west_color.png`,
//! `room_west_height.png` and so on). A wall without one is plain stone.

#[allow(dead_code)]
#[path = "../townhouse/house.rs"]
mod house;
mod render;

use bevy_math::DVec3;
use foreplay_polyamour::building_model::Stuff;
use foreplay_polyamour::secret_tomb::{BALL, HEART, LAMPS, TombSpec, secret_tomb};
use foreplay_tessera_scatter::camera::look_at;
use house::Scene;
use render::{Job, Lamp, Res, View, Wall, draw};
use std::path::PathBuf;

fn material(s: Stuff) -> u32 {
    match s {
        Stuff::Granite => 2,
        Stuff::Gilt => 3,
        Stuff::Bronze => 4,
        Stuff::Marble => 5,
        Stuff::Glass => 6,
        Stuff::Cloth => 7,
        Stuff::Earth => 8,
        Stuff::Terracotta => 9,
        _ => 1,
    }
}

/// Metres that a full height stands for.
const ROOM: f32 = 0.1095;
const HALL: f32 = 0.0170;
const WALLS: [Wall; 9] = [
    ("room_west", [4.2, 3.2], ROOM), ("room_north", [7.2, 3.2], ROOM), ("room_south", [7.2, 3.2], ROOM), ("room_east", [4.2, 3.2], ROOM),
    ("hall_west", [10.0, 5.0], HALL), ("hall_north", [10.0, 5.0], HALL), ("hall_south", [10.0, 5.0], HALL), ("hall_east", [10.0, 5.0], HALL), ("hall_ceiling", [10.0, 10.0], HALL),
];

fn main() -> Res<()> {
    let (mut size, mut samples, mut out, mut pages, mut want) = ((1200, 750), 2, PathBuf::from("tomb"), PathBuf::from("walls"), "all".to_owned());
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let v = it.next().ok_or_else(|| format!("{k} needs a value"))?;
        match k.as_str() {
            "--size" => {
                let (w, h) = v.split_once('x').ok_or("--size WxH")?;
                size = (w.parse()?, h.parse()?);
            }
            "--samples" => samples = v.parse::<u32>()?.clamp(1, 4),
            "--out" => out = v.into(),
            "--walls" => pages = v.into(),
            "--view" => want = v,
            _ => return Err(format!("unknown option {k}").into()),
        }
    }
    std::fs::create_dir_all(&out)?;
    let fire = |k: usize| Lamp { at: LAMPS[k], near: 0.062, colour: [4.6, 2.7, 1.28], wide: 0.05 };
    let ball = Lamp { at: HEART + DVec3::Y * BALL.x, near: BALL.y as f32 + 0.05, colour: [16.5, 16.5, 14.5], wide: 0.34 };
    for (name, open, eye, target, fov, exposure) in [
        ("shut", 0.0, [5.3, 1.62, 0.75], [0.0, 1.42, -0.05], 52.0, 0.42),
        ("half", 0.55, [3.7, 1.55, -0.85], [-0.4, 1.12, 0.05], 50.0, 0.42),
        ("open", 1.0, [3.3, 1.62, 0.30], [-6.6, 1.55, -0.1], 56.0, 0.42),
        ("hall", 1.0, [-1.95, 1.72, 0.40], [-7.4, 2.0, -0.35], 70.0, 0.85),
        ("machine", 1.0, [-3.35, 1.50, 0.45], [-6.9, 1.95, -0.10], 62.0, 0.75),
        ("wall", 1.0, [-7.9, 1.68, 2.05], [-11.6, 2.35, -0.55], 74.0, 1.35),
    ] {
        if want != "all" && want != name {
            continue;
        }
        let mut scene = Scene::default();
        scene.model(&secret_tomb(&TombSpec { open })?, material);
        let view = View { name, cam: look_at(eye, target, f32::to_radians(fov), size.0, size.1, 0.05, 60.0), exposure, dust: 0.0035 };
        draw(&Job { scene: &scene, lamps: &[fire(0), fire(1), ball], view, size, samples, out: &out, walls: &WALLS, pages: &pages })?;
    }
    Ok(())
}
