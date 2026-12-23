// SPDX-License-Identifier: MPL-2.0
//! What to build and where to stand for each picture.

use crate::trace::{Camera, Film, Scene, Solid, Studio};
use crate::{Args, sky};
use bevy_math::{Affine3A, Vec3};
use foreplay_rail::alignment::Alignment;
use foreplay_rail::bogie::BogieSpec;
use foreplay_rail::carriage::{self, Pane, Shell, Window};
use foreplay_rail::engine::{EngineSpec, LENGTH};
use foreplay_rail::model::{Model, boxed, shift, stand, v};
use foreplay_rail::{rooms, tender};
use foreplay_rail::track::{Detail, TrackSpec, bay, bays, rails};

const ALL: &(dyn Fn(&str) -> bool + Sync) = &|_| true;

/// Track in place, near stones where `near` says so.
pub fn lay(s: &mut Scene, t: &TrackSpec, line: &Alignment, from: f32, to: f32, near: std::ops::Range<f32>) {
    let mut kinds = |d: Detail, n: u32| -> Vec<u32> {
        (0..n).map(|k| { let one = Solid::of(&bay(t, k, d), ALL)[0].clone().expect("a bay"); s.add(one) }).collect()
    };
    let (fine, coarse) = (kinds(Detail::Near, 8), kinds(Detail::Middle, 6));
    for (a, b, set) in [(from, near.start, &coarse), (near.start, near.end, &fine), (near.end, to, &coarse)] {
        for (k, at) in bays(t, line, a.max(from), b.min(to), set.len() as u32) {
            s.put(set[k as usize], at);
        }
    }
    let r = Solid::of(&rails(t, line, from, to), ALL);
    s.stand(&r, Affine3A::IDENTITY, &[]);
}

pub fn shoot(name: &str, sky_path: &str, args: &Args, w: usize, h: usize, spp: u32) -> Film {
    let sky = sky(sky_path, args.num("--turn", 0.0), args.num("--gain", 1.0));
    let mut s = Scene::default();
    let cam;
    match name {
        "bogie" | "subway-track" => {
            let t = if name == "bogie" { TrackSpec::express() } else { TrackSpec::subway() };
            let line = Alignment::straight(12.4, 30.0);
            lay(&mut s, &t, &line, 0.0, 42.0, 6.0..18.0);
            if name == "bogie" {
                let b = BogieSpec::grand_express();
                s.stand(&Solid::of(&b.build(), ALL), Affine3A::IDENTITY, &b.pose(0.3));
            }
            cam = Camera { eye: v(3.4, 1.5, 2.7), at: v(0.2, 0.42, 0.0), fov: 42.0, lens: 0.006, focus: 3.6 };
        }
        "engine" | "engine-gear" | "engine-front" | "engine-cab" | "engine-rear" => {
            let line = Alignment::straight(40.0, 90.0);
            lay(&mut s, &TrackSpec::express(), &line, 0.0, 90.0, 34.0..60.0);
            let e = EngineSpec::moire();
            let (eng, ten) = (e.build(), tender::build("DAMASK"));
            println!("engine {} parts, {} triangles; tender {} parts, {}", eng.placed.len(), eng.triangles(), ten.placed.len(), ten.triangles());
            let r = args.num("--rolled", 1.1);
            s.stand(&Solid::of(&eng, ALL), shift(0.0, 0.0, 11.0), &e.pose(r, 0.0));
            s.stand(&Solid::of(&ten, ALL), shift(0.0, 0.0, 11.0 - LENGTH - 0.12), &tender::pose(r, [0.0; 2]));
            cam = match name {
                "engine" => Camera { eye: v(9.8, 2.1, 19.5), at: v(0.3, 1.75, 4.2), fov: 32.0, lens: 0.01, focus: 14.0 },
                "engine-gear" => Camera { eye: v(5.2, 1.35, 5.6), at: v(1.0, 1.35, 4.9), fov: 44.0, lens: 0.004, focus: 4.1 },
                "engine-front" => Camera { eye: v(3.4, 2.0, 15.6), at: v(0.0, 2.05, 10.4), fov: 46.0, lens: 0.005, focus: 5.4 },
                "engine-cab" => Camera { eye: v(0.55, 2.95, 0.15), at: v(-0.05, 2.55, 2.2), fov: 64.0, lens: 0.002, focus: 1.6 },
                _ => Camera { eye: v(8.0, 3.6, -9.0), at: v(0.0, 1.8, 0.0), fov: 42.0, lens: 0.006, focus: 11.0 },
            };
        }
        "furniture" | "table" => {
            use foreplay_rail::furniture::*;
            use foreplay_rail::look::of;
            let mut m = Model::default();
            m.put("floor", boxed(v(-6.0, -0.05, -6.0), v(6.0, 0.0, 6.0), 0.0), of::BOARDS);
            m.append(&set_table(0.95, 0.80, 4, 1), "", shift(0.0, 0.0, 0.0));
            m.append(&dining_chair(), "", stand(v(0.24, 0.0, 0.62), 3.0));
            m.append(&dining_chair(), "", stand(v(-0.24, 0.0, -0.66), 0.1));
            m.append(&armchair(CRIMSON), "", stand(v(1.45, 0.0, 0.1), 0.35));
            m.append(&sofa(1.8, 0.62, 1.05, BOTTLE, true), "", stand(v(1.9, 0.0, -1.5), 0.0));
            m.append(&piano(), "", stand(v(-2.0, 0.0, -1.5), 0.0));
            m.append(&stool(CRIMSON), "", shift(-2.0, 0.0, -0.8));
            m.append(&washstand(0.56), "", stand(v(-1.6, 0.0, 0.5), 0.5));
            m.append(&bookcase(0.9, 1.7, 4), "", shift(0.1, 0.0, -1.7));
            s.stand(&Solid::of(&m, ALL), Affine3A::IDENTITY, &[]);
            cam = if name == "table" { Camera { eye: v(0.95, 1.38, 0.95), at: v(0.0, 0.84, 0.0), fov: 50.0, lens: 0.003, focus: 1.35 } } else { Camera { eye: v(0.6, 1.75, 4.2), at: v(0.1, 0.62, -0.4), fov: 58.0, lens: 0.004, focus: 4.0 } };
        }
        "dining" | "dining-table" | "sleeping-day" | "sleeping-night" | "corridor" | "saloon" | "smoking" | "washroom" => {
            let car = match name { "dining" | "dining-table" => rooms::dining(), "saloon" | "smoking" => rooms::saloon(), _ => rooms::sleeping("3") };
            println!("{name}: {} parts, {} triangles", car.placed.len(), car.triangles());
            s.stand(&Solid::of(&car, ALL), Affine3A::IDENTITY, &carriage::pose(0.4, [0.0; 2]));
            cam = match name {
                "dining" => Camera { eye: v(-0.30, 2.62, 7.35), at: v(0.02, 2.22, 2.0), fov: 66.0, lens: 0.002, focus: 3.6 },
                "dining-table" => Camera { eye: v(-0.28, 2.62, 2.95), at: v(0.92, 2.10, 1.35), fov: 58.0, lens: 0.003, focus: 1.75 },
                "sleeping-day" => Camera { eye: v(-0.42, 2.72, 8.38), at: v(0.75, 2.08, 7.0), fov: 74.0, lens: 0.0015, focus: 1.6 },
                "sleeping-night" => Camera { eye: v(-0.42, 2.80, 5.80), at: v(0.75, 2.15, 4.3), fov: 76.0, lens: 0.0015, focus: 1.6 },
                "corridor" => Camera { eye: v(-0.96, 2.62, 8.35), at: v(-1.0, 2.38, 2.0), fov: 50.0, lens: 0.001, focus: 3.0 },
                "washroom" => Camera { eye: v(-0.45, 2.80, 6.62), at: v(0.80, 2.05, 5.98), fov: 74.0, lens: 0.001, focus: 1.0 },
                "smoking" => Camera { eye: v(0.25, 2.75, -3.05), at: v(-0.05, 2.0, -7.0), fov: 66.0, lens: 0.002, focus: 3.0 },
                _ => Camera { eye: v(-0.25, 2.70, -2.45), at: v(0.10, 2.05, 3.0), fov: 66.0, lens: 0.002, focus: 3.4 },
            };
        }
        "car" | "car-end" => {
            let line = Alignment::straight(40.0, 90.0);
            lay(&mut s, &TrackSpec::express(), &line, 0.0, 90.0, 34.0..60.0);
            let w: Vec<Window> = (0..7).flat_map(|k| { let z = -6.6 + 2.2 * k as f32; [Window { z, wide: 1.20, pane: Pane::Clear }, Window { z: z + 1.1, wide: 0.62, pane: if k == 5 { Pane::Etched } else { Pane::Vented } }] }).filter(|w| w.z < 7.8).collect();
            let car = Shell { left: w.clone(), right: w, board: "DAMASK · GRAND EXPRESS OF EUROPE · PARIS BERLIN ST PETERSBURG", title: "SLEEPING CAR", number: "1896" }.build();
            println!("car {} parts, {} triangles", car.placed.len(), car.triangles());
            s.stand(&Solid::of(&car, ALL), Affine3A::IDENTITY, &carriage::pose(0.4, [0.0; 2]));
            cam = if name == "car" { Camera { eye: v(9.5, 2.6, 15.5), at: v(0.2, 2.0, 2.4), fov: 38.0, lens: 0.008, focus: 14.0 } } else { Camera { eye: v(4.2, 2.6, 13.2), at: v(0.9, 2.2, 7.8), fov: 46.0, lens: 0.005, focus: 5.4 } };
        }
        _ => panic!("no view called {name}"),
    }
    s.finish();
    let _: Vec3 = sky.around;
    Studio { scene: &s, sky: &sky, smoke: None, haze: 0.0, haze_high: 100.0, lamps: args.num("--lamps", 1.0), bounces: 7 }.shoot(&cam, w, h, spp, 1)
}
