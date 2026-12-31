// SPDX-License-Identifier: MPL-2.0
//! Small pictures of everything on the shelf, for its cards.

use bevy_math::{Mat4, Vec2, Vec3, Vec4};
use foreplay_bouquet::{Draw, Family, Kind, LandChange, Matter, OnLine, Plan, Pick, Shape, Spot, Stroke};
use foreplay_florist::look::{Daylight, Eye, Painter, Ring, Shot, device, read_back};
use foreplay_florist::map::Map;
use foreplay_florist::stock::shelf;
use foreplay_florist::tool::shelf::ROW;
use foreplay_florist::world::{Grower, Job, World, matrix};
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

/// One of a kind, or a small bunch, and the box round it.
fn alone(grower: &mut Grower, kind: &dyn Kind) -> (World, Vec3, Vec3) {
    let mut pick = Pick::new(kind.card().id.clone());
    let habits = kind.habits(&pick.settings);
    let sea = (kind.card().family == Family::Sea || habits.depth[0] > 0.0).then_some(if habits.floats || kind.card().family == Family::Plants { 0.6 } else { 7.0 });
    let land = kind.card().family == Family::Land;
    let along = habits.on_line == OnLine::Along;
    let (shape, wide) = if land {
        (Shape::Painted(vec![Stroke { points: vec![Vec2::ZERO], radius: 14.0, amount: 1.0, erase: false }]), 70.0)
    } else if along {
        let l = [[-9.0, 3.0], [-3.5, -1.2], [3.0, 1.0], [9.5, -3.0]];
        (Shape::Line { points: l.map(Vec2::from).to_vec(), width: 5.0 }, 70.0)
    } else {
        // a whole bunch of what is small
        let small = kind.card().family != Family::Animals && habits.spacing < 0.6 && habits.draws.first() == Some(&Draw::Area);
        let shape = if small {
            Shape::Painted(vec![Stroke { points: vec![Vec2::ZERO], radius: habits.spacing * 1.5, amount: 1.0, erase: false }])
        } else {
            Shape::Spots(vec![Spot { at: Vec2::ZERO, yaw: (kind.card().family == Family::Animals).then_some(68.0), scale: 1.0 }])
        };
        (shape, (habits.spacing * 9.0).clamp(3.0, 9000.0))
    };
    if let Some(s) = kind.settings().iter().find(|s| s.key == "act") {
        pick.settings.set(s, &foreplay_bouquet::Value::Choice("rest".into()));
    }
    let mut plan = Plan::default();
    plan.add("card", shape, vec![pick]);
    plan.patches[0].rules.anywhere = true;
    let mut w = grower.grow(&Job { plan, map: Arc::new(ground(wide, sea)), held: None, near: None });
    let p = &w.planted[0];
    for t in &p.trouble {
        eprintln!("{}: {t}", kind.card().id);
    }
    // in the air its own colours show
    Arc::make_mut(&mut w.map).water_m = None;
    let p = &w.planted[0];
    if along {
        return (w, Vec3::new(-7.0, -0.5, -4.0), Vec3::new(7.0, 1.5, 4.0));
    }
    if land {
        return (w, Vec3::new(-14.0, -1.0, -10.0), Vec3::new(14.0, 3.0, 10.0));
    }
    // the box round all of it
    let (mut lo, mut hi) = (Vec3::MAX, Vec3::MIN);
    for s in p.stands() {
        let at = matrix(&s.place);
        for q in &p.models()[s.model as usize].grown.parts {
            for seat in &q.seats {
                let [x, y, z] = seat.m.map(Vec4::from);
                let m = at * Mat4::from_cols(x, y, z, Vec4::W).transpose();
                for v in q.lods.iter().find(|l| !l.indices.is_empty()).into_iter().flat_map(|l| &l.vertices) {
                    let x = m.transform_point3(v.pos.into());
                    (lo, hi) = (lo.min(x), hi.max(x));
                }
            }
        }
    }
    (w, lo, hi)
}

/// All of them, or with `only` those whose name has it, and then no sheet.
pub fn run(dir: &Path, only: Option<&str>) {
    std::fs::create_dir_all(dir).expect("make the folder");
    let shelf = shelf();
    let (dev, queue) = device().expect("graphics");
    let mut painter = None;
    let mut names = String::new();
    let mut all = Vec::new();
    // areas show nothing, so the shelf draws a sign for them
    for k in shelf.iter().filter(|k| k.card().family != Family::Areas) {
        let id = &k.card().id;
        if only.is_some_and(|o| !o.split(',').any(|o| id.contains(o))) {
            continue;
        }
        names += id;
        names.push('\n');
        let file = dir.join(format!("{id}.png"));
        if !file.exists() {
            let mut grower = Grower::new(shelf.clone());
            let (w, lo, hi) = alone(&mut grower, &**k);
            let painter = painter.get_or_insert_with(|| Painter::new(&dev).expect("painter"));
            painter.set_world(&dev, &queue, &w, None).expect("room");
            let target = (lo + hi) * 0.5;
            let half = (hi - lo) * 0.5;
            // what is broad is looked at from higher up
            let far = half.x.hypot(half.z);
            let down = 0.16 + 0.42 * (far / (far + 2.0 * half.y)).powi(2);
            let way = Vec3::new(0.52, 0.0, 0.85) * down.cos() + Vec3::Y * down.sin();
            // so far off that every corner is in the picture
            let right = Vec3::Y.cross(way).normalize();
            let up = way.cross(right);
            let open = (30f32.to_radians() * 0.5).tan() * 0.97;
            let away = (0..8)
                .map(|i| half * Vec3::new([-1.0, 1.0][i & 1], [-1.0, 1.0][i >> 1 & 1], [-1.0, 1.0][i >> 2]))
                .map(|c| c.dot(way) + c.dot(right).abs().max(c.dot(up).abs()) / open)
                .fold(0.0, f32::max);
            let at = target + way * away;
            let shot = Shot { size: (SIDE * 4, SIDE * 4), samples: 1, eye: Eye { at, target, fov: 30.0 }, day: Daylight { haze: 0.0, ..Daylight::at(15.0) }, ring: Ring::None, seconds: 2.0 };
            let t = painter.draw(&dev, &queue, &w, &shot).expect("picture");
            let px = read_back(&dev, &queue, t);
            let full = image::RgbaImage::from_raw(SIDE * 4, SIDE * 4, px).expect("size");
            image::imageops::resize(&full, SIDE, SIDE, image::imageops::FilterType::CatmullRom).save(&file).expect("write");
            println!("{id}");
        }
        all.push(image::open(&file).expect("card").to_rgb8());
    }
    if only.is_some() {
        return;
    }
    let mut sheet = image::RgbImage::new(SIDE * ROW as u32, SIDE * all.len().div_ceil(ROW) as u32);
    for (i, c) in all.iter().enumerate() {
        image::imageops::replace(&mut sheet, c, ((i % ROW) as u32 * SIDE).into(), ((i / ROW) as u32 * SIDE).into());
    }
    let out = std::fs::File::create(dir.join("cards.jpg")).expect("sheet");
    image::codecs::jpeg::JpegEncoder::new_with_quality(out, 86).encode_image(&sheet).expect("sheet");
    std::fs::write(dir.join("cards.txt"), names).expect("names");
}
