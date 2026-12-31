// SPDX-License-Identifier: MPL-2.0
//! Draws a plan on a map without a window.
//!
//! `shot OUT.png PLACE SIDE_M EYE_X,EYE_UP,EYE_Z TO_X,TO_UP,TO_Z [PLAN.json] [HOUR]`: heights are above the ground.

use bevy_math::{Vec2, Vec3};
use foreplay_bouquet::{Ground, Plan};
use foreplay_florist::look::{Daylight, Eye, Painter, Ring, Shot, device, read_back};
use foreplay_florist::map::{Map, Start};
use foreplay_florist::stock::shelf;
use foreplay_florist::world::{Grower, Job};
use std::sync::Arc;
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let v = |s: &str| {
        let n: Vec<f32> = s.split(',').map(|n| n.parse().expect("a number")).collect();
        Vec3::new(n[0], n[1], n[2])
    };
    let start = Start::ALL.into_iter().find(|s| format!("{s:?}").eq_ignore_ascii_case(&a[1])).expect("a place");
    let size: f32 = a[2].parse().expect("metres");
    let t = Instant::now();
    let map = Arc::new(Map::grow(start, 7, size, 513).expect("land"));
    eprintln!("land {:?}", t.elapsed());
    let plan: Plan = a.get(5).filter(|p| *p != "-").map_or_else(Plan::default, |p| serde_json::from_str(&std::fs::read_to_string(p).expect("plan")).expect("plan"));
    let world = Grower::new(shelf()).grow(&Job { plan, map, held: None, near: None });
    for p in &world.planted {
        eprintln!("patch {}: {} things, {:?}", p.id, p.stands().len(), p.trouble);
    }
    eprintln!("grown {:?}", t.elapsed());
    let (dev, queue) = device().expect("graphics");
    let mut painter = Painter::new(&dev).expect("painter");
    painter.set_world(&dev, &queue, &world, None).expect("room");
    eprintln!("ready {:?}", t.elapsed());
    let on = |p: Vec3| Vec3::new(p.x, world.map.height(p.x, p.z).max(world.map.water_m.filter(|_| p.y > 0.0).unwrap_or(f32::MIN)) + p.y, p.z);
    let eye = Eye { at: on(v(&a[3])), target: on(v(&a[4])), fov: 45.0 };
    let shot = Shot {
        size: (1200, 720),
        samples: 2,
        eye,
        day: Daylight::at(a.get(6).map_or(10.0, |h| h.parse().expect("hour"))),
        ring: std::env::var("RING").map_or(Ring::None, |r| Ring::Paint(Vec2::new(eye.target.x, eye.target.z), r.parse().expect("metres"))),
        seconds: 3.0,
    };
    let pic = painter.draw(&dev, &queue, &world, &shot).expect("picture");
    let px = read_back(&dev, &queue, pic);
    eprintln!("drawn {:?}", t.elapsed());
    image::RgbaImage::from_raw(shot.size.0, shot.size.1, px).expect("size").save(&a[0]).expect("file");
}
