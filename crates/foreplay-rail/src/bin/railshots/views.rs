// SPDX-License-Identifier: MPL-2.0
//! What to build and where to stand for each picture.

use crate::trace::{Camera, Film, Scene, Smoke, Solid, Studio};
use crate::{Args, sky};
use bevy_math::{Affine3A, Vec3};
use foreplay_crumple::shape::ease;
use foreplay_crumple::strip::Strip;
use foreplay_rail::alignment::Alignment;
use foreplay_rail::apart::Apart;
use foreplay_rail::bogie::BogieSpec;
use foreplay_rail::carriage::{self, Pane, Shell, Window};
use foreplay_rail::engine::{EngineSpec, LENGTH};
use foreplay_rail::look::{Kind, finish};
use foreplay_rail::model::{Model, boxed, shift, stand, v};
use foreplay_rail::{rooms, tender};
use foreplay_rail::track::{Detail, TrackSpec, bay, bays, rails};
use foreplay_rail::train::{Train, Working, puffs};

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

pub fn shoot(name: &str, sky_path: &str, out: &str, args: &Args, w: usize, h: usize, spp: u32) -> Film {
    let sky = sky(sky_path, args.num("--turn", 0.0), args.num("--gain", 1.0));
    let mut s = Scene::default();
    let cam;
    let mut smoke = None;
    let mut haze = 0.0;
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
        "furniture" | "table" | "velvet" => {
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
            cam = if name == "velvet" { Camera { eye: v(0.35, 1.25, 1.75), at: v(1.55, 0.52, -0.25), fov: 40.0, lens: 0.002, focus: 1.9 } } else if name == "table" { Camera { eye: v(0.95, 1.38, 0.95), at: v(0.0, 0.84, 0.0), fov: 50.0, lens: 0.003, focus: 1.35 } } else { Camera { eye: v(0.6, 1.75, 4.2), at: v(0.1, 0.62, -0.4), fov: 58.0, lens: 0.004, focus: 4.0 } };
        }
        "dining" | "dining-table" | "sleeping-day" | "sleeping-night" | "corridor" | "saloon" | "saloon-seat" | "smoking" | "washroom" => {
            let car = match name { "dining" | "dining-table" => rooms::dining(), "saloon" | "saloon-seat" | "smoking" => rooms::saloon(), _ => rooms::sleeping("3") };
            println!("{name}: {} parts, {} triangles", car.placed.len(), car.triangles());
            s.stand(&Solid::of(&car, ALL), Affine3A::IDENTITY, &carriage::pose(0.4, [0.0; 2]));
            cam = match name {
                "dining" => Camera { eye: v(-0.30, 2.62, 7.35), at: v(0.02, 2.22, 2.0), fov: 66.0, lens: 0.002, focus: 3.6 },
                "dining-table" => Camera { eye: v(-0.28, 2.62, 2.95), at: v(0.92, 2.10, 1.35), fov: 58.0, lens: 0.003, focus: 1.75 },
                "sleeping-day" => Camera { eye: v(-0.42, 2.72, 8.38), at: v(0.75, 2.08, 7.0), fov: 74.0, lens: 0.0015, focus: 1.6 },
                "sleeping-night" => Camera { eye: v(-0.42, 2.80, 5.80), at: v(0.75, 2.15, 4.3), fov: 76.0, lens: 0.0015, focus: 1.6 },
                "corridor" => Camera { eye: v(-0.96, 2.62, 8.35), at: v(-1.0, 2.38, 2.0), fov: 50.0, lens: 0.001, focus: 3.0 },
                "washroom" => Camera { eye: v(-0.45, 2.80, 6.62), at: v(0.80, 2.05, 5.98), fov: 74.0, lens: 0.001, focus: 1.0 },
                "saloon-seat" => Camera { eye: v(0.55, 2.62, -0.05), at: v(-0.98, 1.92, -1.35), fov: 62.0, lens: 0.002, focus: 1.9 },
                "smoking" => Camera { eye: v(0.25, 2.75, -3.05), at: v(-0.05, 2.0, -7.0), fov: 66.0, lens: 0.002, focus: 3.0 },
                _ => Camera { eye: v(-0.25, 2.70, -2.45), at: v(0.10, 2.05, 3.0), fov: 66.0, lens: 0.002, focus: 3.4 },
            };
        }
        "engine-apart" | "engine-apart-gear" | "engine-apart-front" | "engine-apart-cab" => {
            // the yard of the works
            let mut yard = Model::default();
            yard.put("yard", boxed(v(-60.0, -0.3, -60.0), v(60.0, 0.0, 60.0), 0.0), finish(Kind::Masonry, 0.42, 0.38, 0.32));
            s.stand(&Solid::of(&yard, ALL), Affine3A::IDENTITY, &[]);
            let e = EngineSpec::moire();
            let eng = e.opened();
            let a = Apart::new("moire", &eng, &e.pose(1.1, 0.0));
            println!("{} pieces", a.pieces.len());
            // `part` 0 to 1 of the whole job; the engine is lifted while its wheels are off
            let lay_out = |s: &mut Scene, gone: &[f32]| {
                let low = a.places(|k| gone[k]).iter().map(|p| p.y).fold(0.0, f32::min);
                s.stand(&Solid::of(&a.drawn(&eng, &a.places(|k| gone[k])), ALL), shift(0.0, -low, 11.0), &[Affine3A::IDENTITY]);
            };
            let frames = args.num("--frames", 0.0) as u32;
            if frames > 0 {
                let order = Strip::new("moire", &a.pieces, &a.fixes).order;
                for k in 0..frames {
                    let file = format!("{out}/{k:04}");
                    if [".raw", ".png"].iter().any(|e| std::path::Path::new(&format!("{file}{e}")).exists()) {
                        continue;
                    }
                    let t = k as f32 / (frames - 1).max(1) as f32;
                    let mut now = s.clone();
                    lay_out(&mut now, &a.at_time(&order, t, 0.10));
                    now.finish();
                    let (turn, far) = (0.72 + 0.35 * t, 19.0 + 10.0 * ease(0.0, 0.8, t));
                    let at = v(0.0, 1.9 + 2.7 * ease(0.2, 0.9, t), 5.0 - 0.6 * t);
                    let cam = Camera { eye: at + v(turn.sin(), 0.10, turn.cos()) * far, at, fov: 34.0, lens: 0.0, focus: 0.0 };
                    let film = Studio { scene: &now, sky: &sky, smoke: None, haze, haze_high: 350.0, lamps: 1.0, bounces: args.num("--bounces", 3.0) as u32 }.shoot(&cam, w, h, spp, 1 + u64::from(k));
                    crate::raw(&film, &file);
                }
                std::process::exit(0);
            }
            lay_out(&mut s, &vec![1.0; a.pieces.len()]);
            cam = match name {
                "engine-apart" => Camera { eye: v(17.5, 4.6, 20.5), at: v(0.0, 4.6, 4.2), fov: 35.0, lens: 0.003, focus: 22.0 },
                "engine-apart-gear" => Camera { eye: v(9.5, 3.2, 8.5), at: v(1.5, 2.6, 5.4), fov: 44.0, lens: 0.003, focus: 8.0 },
                "engine-apart-front" => Camera { eye: v(6.5, 4.4, 21.5), at: v(0.0, 4.4, 9.4), fov: 46.0, lens: 0.003, focus: 10.0 },
                _ => Camera { eye: v(5.0, 5.8, -6.0), at: v(0.0, 4.4, 1.6), fov: 50.0, lens: 0.003, focus: 8.0 },
            };
        }
        "tender-apart" | "dining-apart" | "sleeping-apart" | "saloon-apart" => {
            let mut yard = Model::default();
            yard.put("yard", boxed(v(-60.0, -0.3, -60.0), v(60.0, 0.0, 60.0), 0.0), finish(Kind::Masonry, 0.42, 0.38, 0.32));
            s.stand(&Solid::of(&yard, ALL), Affine3A::IDENTITY, &[]);
            let (car, pose) = match name {
                "tender-apart" => (tender::build("DAMASK"), tender::pose(0.4, [0.0; 2])),
                "dining-apart" => (rooms::dining(), carriage::pose(0.4, [0.0; 2])),
                "saloon-apart" => (rooms::saloon(), carriage::pose(0.4, [0.0; 2])),
                _ => (rooms::sleeping("1896"), carriage::pose(0.4, [0.0; 2])),
            };
            let a = Apart::new("damask", &car, &pose);
            println!("{} pieces", a.pieces.len());
            let far = a.places(|_| args.num("--open", 1.0));
            let low = far.iter().map(|p| p.y).fold(0.0, f32::min);
            let short = name == "tender-apart";
            s.stand(&Solid::of(&a.drawn(&car, &far), ALL), shift(0.0, -low, if short { 3.65 } else { 0.0 }), &[Affine3A::IDENTITY]);
            cam = if short { Camera { eye: v(11.0, 5.2, -15.5), at: v(0.0, 3.0, 0.0), fov: 36.0, lens: 0.003, focus: 18.0 } } else { Camera { eye: v(21.0, 7.0, 18.0), at: v(-0.4, 6.2, 0.3), fov: 38.0, lens: 0.003, focus: 26.0 } };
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
        "train" => {
            let r = 420.0f32;
            let keys: Vec<Vec3> = (0..30).map(|i| { let a = i as f32 * 0.05; v(r * (1.0 - a.cos()), 0.0, r * a.sin()) }).collect();
            let line = Alignment::through(&keys, 22.0);
            lay(&mut s, &TrackSpec::express(), &line, 100.0, 560.0, 300.0..345.0);
            let head = args.num("--head", 330.0);
            let t = Train::grand_express();
            for c in t.at(&line, head) {
                s.stand(&Solid::of(&c.stock.build(), ALL), c.at, &c.pose);
            }
            let w = Working { speed: 20.0, effort: args.num("--effort", 0.75), coal: args.num("--coal", 0.35), cocks: false, wind: v(-1.5, 0.0, 0.6) };
            smoke = Smoke::of(&puffs(&line, head, &w), 0.22, 40_000_000, sky.sun.0);
            let f = line.at(head);
            cam = Camera { eye: f.transform_point3(v(-9.0, 1.9, 17.0)), at: f.transform_point3(v(1.6, 3.6, -8.0)), fov: 44.0, lens: 0.006, focus: 18.0 };
        }
        #[cfg(feature = "country")]
        "map" | "viaduct" | "run" => {
            let c = std::sync::Arc::new(crate::land::Country::new(args.num("--seed", 1.0) as u64, args.num("--land", 2400.0), args.num("--cells", 1200.0) as u32));
            let line = &c.line;
            let arches = c.works.viaducts.iter().copied().max_by(|a, b| (a[1] - a[0]).total_cmp(&(b[1] - b[0]))).unwrap_or([line.len() * 0.5; 2]);
            let mid = (arches[0] + arches[1]) * 0.5;
            let t = Train::grand_express();
            let head = args.num("--head", mid + 45.0);
            // where to stand: metres ahead of the head, to its left, above the ground there
            let stand_by = |along: f32, off: f32, up: f32| { let p = line.at(head + along).transform_point3(v(off, 0.0, 0.0)); v(p.x, c.height(p.x, p.z).max(-1e9) + up, p.z) };
            let f = line.at(head);
            let (eye, at, fov) = match name {
                "map" => { let m = line.point(line.len() * 0.5); (m + v(-1500.0, 1300.0, -900.0), m, 60.0) }
                "viaduct" => (stand_by(args.num("--along", 70.0), args.num("--off", -95.0), args.num("--up", 4.0)), f.transform_point3(v(0.0, args.num("--aim", 1.0), -25.0)), args.num("--fov", 48.0)),
                _ => (stand_by(args.num("--along", 22.0), args.num("--off", -8.0), args.num("--up", 1.6)), f.transform_point3(v(0.0, args.num("--aim", 3.4), -10.0)), args.num("--fov", 46.0)),
            };
            println!("sun {:?} on {:?} around {:?}", sky.sun.0, sky.sun.1, sky.around);
            println!("eye {eye}, at {at}, head {head:.0} of {:.0}", line.len());
            c.ground(&mut s, eye);
            c.viaducts(&mut s);
            c.woods(&mut s, eye, at, args.num("--spacing", 5.5));
            if name != "map" {
                c.grass(&mut s, eye, at, args.num("--grass", 120.0));
            }
            let (a, b) = ((head - 420.0).max(0.0), (head + 420.0).min(line.len()));
            let by = head + if name == "run" { args.num("--along", 22.0) } else { 0.0 };
            lay(&mut s, &TrackSpec::express(), line, a, b, if name == "run" { by - 30.0..by + 12.0 } else { by..by });
            let parts: Vec<_> = t.stock.iter().map(|c| Solid::of(&c.build(), ALL)).collect();
            let wind = v(args.num("--windx", 1.5), 0.0, args.num("--windz", 1.0));
            let work = Working { speed: args.num("--speed", 17.0), effort: args.num("--effort", 0.8), coal: args.num("--coal", 0.25), cocks: false, wind };
            haze = args.num("--haze", 0.000_22);
            let shot = |s: &mut Scene, head: f32, cell: f32| {
                for (c, p) in t.at(line, head).iter().zip(&parts) {
                    s.stand(p, c.at, &c.pose);
                }
                Smoke::of(&puffs(line, head, &work), cell, 50_000_000, sky.sun.0)
            };
            // a film: the camera stays and turns after the engine; frames that exist are skipped
            let frames = args.num("--frames", 0.0) as u32;
            for k in 0..frames {
                let file = format!("{out}/{k:04}");
                if std::path::Path::new(&format!("{file}.raw")).exists() || std::path::Path::new(&format!("{file}.png")).exists() {
                    continue;
                }
                let go = head + work.speed * k as f32 / args.num("--fps", 24.0);
                let begun = std::time::Instant::now();
                let mut now = s.clone();
                let cloud = shot(&mut now, go, 0.32);
                now.finish();
                let built = begun.elapsed().as_secs_f32();
                let pan = args.num("--pan", 1.0);
                let to = at.lerp(line.at(go).transform_point3(v(0.0, args.num("--aim", 3.4), -10.0)), pan);
                let cam = Camera { eye, at: to, fov, lens: 0.0, focus: 0.0 };
                let film = Studio { scene: &now, sky: &sky, smoke: cloud.as_ref(), haze, haze_high: 350.0, lamps: 1.0, bounces: args.num("--bounces", 3.0) as u32 }.shoot(&cam, w, h, spp, 1 + u64::from(k));
                crate::raw(&film, &file);
                println!("frame {k}: built in {built:.1} s, all {:.1} s", begun.elapsed().as_secs_f32());
            }
            if frames > 0 {
                std::process::exit(0);
            }
            smoke = shot(&mut s, head, 0.25);
            cam = Camera { eye, at, fov, lens: 0.004, focus: 0.0 };
        }
        _ => panic!("no view called {name}"),
    }
    s.finish();
    let _ = out;
    Studio { scene: &s, sky: &sky, smoke: smoke.as_ref(), haze, haze_high: 350.0, lamps: args.num("--lamps", 1.0), bounces: args.num("--bounces", 7.0) as u32 }.shoot(&cam, w, h, spp, 1)
}
