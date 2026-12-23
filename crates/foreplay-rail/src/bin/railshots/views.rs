// SPDX-License-Identifier: MPL-2.0
//! What to build and where to stand for each picture.

use crate::trace::{Camera, Film, Scene, Solid, Studio};
use crate::{Args, sky};
use bevy_math::{Affine3A, Vec3};
use foreplay_rail::alignment::Alignment;
use foreplay_rail::bogie::BogieSpec;
use foreplay_rail::model::v;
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
        _ => panic!("no view called {name}"),
    }
    s.finish();
    let _: Vec3 = sky.around;
    Studio { scene: &s, sky: &sky, smoke: None, haze: 0.0, haze_high: 100.0, lamps: 1.0, bounces: 6 }.shoot(&cam, w, h, spp, 1)
}
