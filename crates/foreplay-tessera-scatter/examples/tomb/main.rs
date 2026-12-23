// SPDX-License-Identifier: MPL-2.0
//! Draws the invented tomb of the adventure (`foreplay_polyamour::secret_tomb`) by the light of its
//! own lamps, and the real, bare rooms of the Great Pyramid (`gallery`, `kings`) by oil lamps.
//!
//! `cargo run --release -p foreplay-tessera-scatter --example tomb -- [--view shut|half|open|hall|machine|wall|gallery|kings]
//!  [--size WxH] [--samples S] [--out DIR] [--walls DIR]`
//!
//! `--walls` is a folder with pictures of the painted walls (`room_west_color.png`,
//! `room_west_height.png` and so on). A wall without one is plain stone.

#[allow(dead_code)]
#[path = "../townhouse/house.rs"]
mod house;
mod render;

use bevy_math::{DMat3, DVec2, DVec3};
use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::classical::turned;
use foreplay_polyamour::giza_khufu::{AXIS, KING, KhufuSpec, khufu};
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

/// Tint of the stones of the real rooms; the shader knows the tomb's parts by lower numbers.
const REAL: f32 = 20.0;

/// The stones of the Great Pyramid round a room, moved by `to`, with an oil lamp on a stand under each flame.
fn real_room(whole: &BuildingModel, room: [DVec3; 2], to: DVec3, flames: &[DVec3]) -> BuildingModel {
    let mut near = whole.clone();
    near.pieces = whole.pieces.iter().zip(whole.boxes()).filter(|(_, b)| (b.center - b.half).cmplt(room[1]).all() && (b.center + b.half).cmpgt(room[0]).all()).map(|(p, _)| *p).collect();
    for p in &mut near.pieces {
        p.tint = REAL;
    }
    let mut m = BuildingModel::default();
    m.append(&near, to, 0.0);
    let round = |p: &[[f64; 2]]| turned(&p.iter().map(|q| DVec2::from(*q)).collect::<Vec<_>>(), 40);
    let bowl = m.shape(round(&[[0.0, 0.0], [0.055, 0.0], [0.10, 0.03], [0.125, 0.075], [0.117, 0.078], [0.09, 0.045], [0.0, 0.035]]), Stuff::Terracotta);
    let fire = m.shape(round(&[[0.0, 0.0], [0.012, 0.012], [0.020, 0.04], [0.015, 0.08], [0.006, 0.12], [0.0, 0.14]]), Stuff::Cloth);
    let foot = m.shape(round(&[[0.0, 0.0], [0.13, 0.0], [0.125, 0.025], [0.035, 0.07], [0.018, 0.16], [0.016, 0.83], [0.035, 0.90], [0.0, 0.90]]), Stuff::Bronze);
    for f in flames {
        m.tint = REAL;
        m.stand(foot, *f - DVec3::Y * 1.12, 0.0);
        m.stand(bowl, *f - DVec3::Y * 0.22, 0.0);
        m.tint = 9.0;
        m.place(fire, *f - DVec3::Y * 0.18, DMat3::IDENTITY, DVec3::new(1.25, 1.9, 1.25));
    }
    m
}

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
    if !["all", "gallery", "kings"].contains(&want.as_str()) {
        return Ok(());
    }
    let whole = khufu(&KhufuSpec::default())?;
    let at = |x: f64, y: f64, z: f64| DVec3::new(x, y, z);
    // the foot of the gallery stands at height 0 with its axis on x = 30; so does the King's Chamber
    let (foot, rise) = (at(AXIS, 21.656, -41.32), 0.4938);
    let bench = |side: f64, z: f64| at(30.0 + side * 0.72, z * rise + 0.606 + 1.12, z);
    let gallery = [bench(-1.0, 4.6), bench(1.0, 10.5), bench(-1.0, 19.5), bench(1.0, 32.0)];
    let floor = at(AXIS, KING, 8.40);
    let kings = [at(21.2, 1.12, 0.85), at(23.9, 1.12, 4.35), at(27.0, 1.12, 0.75), at(29.6, 1.12, 4.4)];
    for (name, from, room, flames, colour, eye, target, fov, exposure) in [
        ("gallery", foot, [at(-1.9, -1.0, -1.2), at(1.9, 34.0, 45.0)], &gallery[..], [11.0, 6.4, 3.0], [30.0, 2.05, 0.45], [30.0, 9.2, 9.0], 76.0, 0.62),
        ("kings", floor, [at(-11.0, -1.0, -1.2), at(1.4, 7.0, 6.5)], &kings[..], [9.0, 5.3, 2.5], [30.2, 1.62, 1.9], [20.5, 2.25, 2.75], 74.0, 0.56),
    ] {
        if want != "all" && want != name {
            continue;
        }
        let mut scene = Scene::default();
        scene.model(&real_room(&whole, room.map(|c| c + from), at(30.0, 0.0, 0.0) - from, flames), material);
        let lamps: Vec<Lamp> = flames.iter().map(|f| Lamp { at: *f, near: 0.085, colour, wide: 0.05 }).collect();
        let view = View { name, cam: look_at(eye, target, f32::to_radians(fov), size.0, size.1, 0.05, 80.0), exposure, dust: 0.0035 };
        draw(&Job { scene: &scene, lamps: &lamps, view, size, samples, out: &out, walls: &WALLS, pages: &pages })?;
    }
    Ok(())
}
