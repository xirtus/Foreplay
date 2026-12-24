// SPDX-License-Identifier: MPL-2.0
//! Small pictures of everything on the shelf, for its cards.

use bevy_math::{Vec2, Vec3};
use foreplay_bouquet::{Draw, Family, Kind, LandChange, Matter, OnLine, Plan, Pick, Shape, Spot, Stroke};
use foreplay_florist::look::{Daylight, Eye, Painter, Ring, Shot, device, read_back};
use foreplay_florist::map::Map;
use foreplay_florist::stock::shelf;
use foreplay_florist::tool::shelf::ROW;
use foreplay_florist::world::{Grower, Job, World};
use std::path::Path;
use std::sync::Arc;

const SIDE: u32 = 132;

/// Ground with a gentle swell for a thing so large.
fn ground(wide: f32, sea: Option<f32>) -> Map {
    let n = 129;
    let mut m = Map::level(wide, n);
    let cell = wide / (n - 1) as f32;
    let wave = |x: f32, z: f32| (x * 7.0 / wide + 1.0).sin() * (z * 5.0 / wide + 2.0).cos() * wide * 0.012;
    m.change(&LandChange {
        width: n,
        depth: n,
        origin_xz: [-wide * 0.5; 2],
        cell,
        height: (0..n * n).map(|i| [wave((i % n) as f32 * cell, (i / n) as f32 * cell), 1.0]).collect(),
        matter: vec![Some(if sea.is_some() { Matter::Sand } else { Matter::Soil }); n * n],
        colour: Some(if sea.is_some() { [0.42, 0.36, 0.26] } else { [0.13, 0.14, 0.055] }),
    });
    m.water_m = sea;
    m
}

/// One of a kind, and how far it reaches and how high.
fn alone(grower: &mut Grower, kind: &dyn Kind) -> (World, f32, f32) {
    let mut pick = Pick::new(kind.card().id.clone());
    let habits = kind.habits(&pick.settings);
    let sea = (kind.card().family == Family::Sea || habits.depth[0] > 0.0).then_some(if habits.floats { 1.2 } else { 7.0 });
    let land = kind.card().family == Family::Land;
    let along = habits.on_line == OnLine::Along;
    let (shape, wide) = if land {
        (Shape::Painted(vec![Stroke { points: vec![Vec2::ZERO], radius: 14.0, amount: 1.0, erase: false }]), 70.0)
    } else if along {
        let l = [[-16.0, 5.0], [-6.0, -2.0], [5.0, 1.5], [17.0, -5.0]];
        (Shape::Line { points: l.map(Vec2::from).to_vec(), width: 5.0 }, 70.0)
    } else {
        // a whole bunch of what is small
        let small = habits.spacing < 0.6 && habits.draws.first() == Some(&Draw::Area);
        let shape = if small {
            Shape::Painted(vec![Stroke { points: vec![Vec2::ZERO], radius: habits.spacing * 2.6, amount: 1.0, erase: false }])
        } else {
            Shape::Spots(vec![Spot { at: Vec2::ZERO, yaw: (kind.card().family == Family::Animals).then_some(68.0), scale: 1.0 }])
        };
        (shape, (habits.spacing * 9.0).clamp(3.0, 900.0))
    };
    if let Some(s) = kind.settings().iter().find(|s| s.key == "act") {
        pick.settings.set(s, &foreplay_bouquet::Value::Choice("rest".into()));
    }
    let mut plan = Plan::default();
    let id = plan.add("card", shape, vec![pick]);
    plan.patches[0].rules.anywhere = true;
    let w = grower.grow(&Job { plan, map: Arc::new(ground(wide, sea)), held: Some(id) });
    let p = &w.planted[0];
    for t in &p.trouble {
        eprintln!("{}: {t}", kind.card().id);
    }
    if land || along {
        return (w, 17.0, 3.0);
    }
    let (mut far, mut high) = (0.05f32, 0.05f32);
    for s in &p.stands {
        let g = &p.models[s.model as usize].grown;
        // how far it goes sideways
        let side = g.parts.iter().flat_map(|q| q.seats.iter().flat_map(|s| q.lods.last().into_iter().flat_map(|l| l.vertices.iter().map(|v| {
            let p = Vec3::from(v.pos).extend(1.0);
            let x = p.dot(s.m[0].into());
            let z = p.dot(s.m[2].into());
            x.hypot(z)
        })))).fold(0.0, f32::max);
        far = far.max(Vec2::new(s.place.at.x, s.place.at.z).length() + side * s.place.size);
        high = high.max(g.height * s.place.size);
    }
    (w, far, high)
}

pub fn run(dir: &Path) {
    std::fs::create_dir_all(dir).expect("make the folder");
    let shelf = shelf();
    let (dev, queue) = device().expect("graphics");
    let mut painter = None;
    let mut names = String::new();
    let mut all = Vec::new();
    for k in shelf.iter() {
        let id = &k.card().id;
        names += id;
        names.push('\n');
        let file = dir.join(format!("{id}.png"));
        if !file.exists() {
            let mut grower = Grower::new(shelf.clone());
            let (w, far, high) = alone(&mut grower, &**k);
            let painter = painter.get_or_insert_with(|| Painter::new(&dev).expect("painter"));
            painter.set_world(&dev, &queue, &w, None).expect("room");
            let foot = w.planted[0].stands.first().map_or(Vec3::ZERO, |s| s.place.at);
            let target = Vec3::new(0.0, foot.y + high * 0.46, 0.0);
            let round = (far * far + high * high * 0.25).sqrt();
            // what is broad is looked at from higher up
            let down = 0.20 + 0.42 * (far / (far + high)).powi(2);
            let away = round * 0.98 / (30f32.to_radians() * 0.5).tan();
            let way = Vec3::new(0.52, 0.0, 0.85) * down.cos() + Vec3::Y * down.sin();
            let mut at = target + way * away;
            if let Some(s) = w.map.water_m.filter(|s| target.y < *s) {
                at.y = at.y.min(s - 0.3);
            }
            let shot = Shot { size: (SIDE, SIDE), samples: 3, eye: Eye { at, target, fov: 30.0 }, day: Daylight { haze: 0.0, ..Daylight::at(9.5) }, ring: Ring::None, seconds: 2.0 };
            let t = painter.draw(&dev, &queue, &w, &shot).expect("picture");
            let px = read_back(&dev, &queue, t);
            image::RgbaImage::from_raw(SIDE, SIDE, px).expect("size").save(&file).expect("write");
            println!("{id}");
        }
        all.push(image::open(&file).expect("card").to_rgb8());
    }
    let mut sheet = image::RgbImage::new(SIDE * ROW as u32, SIDE * all.len().div_ceil(ROW) as u32);
    for (i, c) in all.iter().enumerate() {
        image::imageops::replace(&mut sheet, c, ((i % ROW) as u32 * SIDE).into(), ((i / ROW) as u32 * SIDE).into());
    }
    let out = std::fs::File::create(dir.join("cards.jpg")).expect("sheet");
    image::codecs::jpeg::JpegEncoder::new_with_quality(out, 86).encode_image(&sheet).expect("sheet");
    std::fs::write(dir.join("cards.txt"), names).expect("names");
}
