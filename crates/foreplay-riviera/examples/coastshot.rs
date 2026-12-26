// SPDX-License-Identifier: MPL-2.0
//! A quick picture of one thing of the harbour, traced on the processor in a few seconds.
//!
//! `coastshot OUT.png [--what harbour|town|hill|front|arcade|white|hospital|church|chapel|whitechapel|light|bridge|street|rowing|fishing|runabout|sloop|yacht|jetty|boathouse|hut|watch|beach|quay|square|whitelane|buoy|pot|drone|finds|guns|blades|hands|tube] [--seed n] [--plot wide,deep,floors] [--at x,y,z] [--from yaw,pitch,metres] [--lens mm]`

use bevy_math::{DVec3, Vec3};
use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_riviera::bake::{Tree, bake};
use foreplay_riviera::bridge::{CrossingSpec, crossing};
use foreplay_riviera::chapel::{BLUE, ChapelSpec, chapel};
use foreplay_riviera::church::{ChurchSpec, church};
use foreplay_riviera::house::{HouseSpec, Style, house};
use foreplay_riviera::kinds::{GLOW, ICE, LAMP, SIGNAL, plain_colour};
use foreplay_riviera::lighthouse::{LighthouseSpec, lighthouse};
use foreplay_riviera::rampart::{Bit, RampartSpec, rampart};
use foreplay_riviera::street::{StreetSpec, Thing, cloth, street, wood};
use foreplay_riviera::{Fountain, FountainSpec, fountain};
use rayon::prelude::*;

fn color(s: Stuff, tint: f32, paint: &foreplay_riviera::house::Paints) -> (Vec3, f32) {
    match s {
        Stuff::Stucco if tint == BLUE => (Vec3::new(0.03, 0.13, 0.42), 0.04),
        Stuff::Stucco if tint == 1.0 => (Vec3::new(0.82, 0.83, 0.82), 0.02),
        Stuff::Stucco => (Vec3::from(if tint > 0.5 { paint.pale } else { paint.wall }), 0.02),
        Stuff::PaintedWood => (Vec3::from(if tint < 0.25 { paint.shutter } else if tint < 0.55 { paint.door } else { paint.frame }), 0.15),
        Stuff::Glass if tint == GLOW || tint == LAMP => (Vec3::new(1.0, 0.9, 0.6), 0.3),
        Stuff::Glass if tint == ICE => (Vec3::new(0.2, 0.9, 1.0), 0.3),
        Stuff::Glass if tint == SIGNAL => (Vec3::new(0.9, 0.05, 0.03), 0.4),
        Stuff::Steel => (Vec3::from(plain_colour(s, tint)), 0.15),
        Stuff::PaintedSteel => (Vec3::from(plain_colour(s, tint)), 0.35),
        Stuff::Granite => (Vec3::new(0.36, 0.34, 0.31), 0.04),
        Stuff::Paving => (Vec3::new(0.27, 0.27, 0.25), 0.04),
        Stuff::Glass => (Vec3::new(0.02, 0.03, 0.04), 0.9),
        Stuff::Terracotta => (Vec3::new(0.42, 0.17, 0.08) * (0.8 + 0.4 * tint), 0.03),
        Stuff::WroughtIron | Stuff::Dark => (Vec3::splat(0.02), 0.2),
        Stuff::Timber => (Vec3::from(wood(tint)), 0.05),
        Stuff::Aluminium | Stuff::Concrete => (Vec3::from(plain_colour(s, tint)), 0.25),
        Stuff::Rope => (Vec3::new(0.42, 0.34, 0.22), 0.0),
        Stuff::Marble => (Vec3::new(0.74, 0.73, 0.70), 0.1),
        Stuff::CastIron => (Vec3::new(0.022, 0.030, 0.026), 0.25),
        Stuff::Zinc => (Vec3::new(0.25, 0.27, 0.28), 0.3),
        Stuff::Verdigris => (Vec3::new(0.17, 0.33, 0.27), 0.2),
        Stuff::Brick => (Vec3::new(0.33, 0.13, 0.07), 0.03),
        Stuff::Cloth => (Vec3::from(cloth(tint)), 0.02),
        Stuff::GlazedTile => {
            let c = [Vec3::new(0.012, 0.06, 0.16), Vec3::new(0.02, 0.22, 0.32), Vec3::new(0.12, 0.42, 0.44), Vec3::new(0.72, 0.70, 0.62)];
            (c[((tint * 4.0) as usize).min(3)], 0.5)
        }
        Stuff::Bronze => (Vec3::new(0.10, 0.16, 0.12), 0.35),
        Stuff::Lead => (Vec3::new(0.16, 0.17, 0.18), 0.3),
        Stuff::Slate => (Vec3::new(0.15, 0.20, 0.165), 0.06),
        Stuff::StainedGlass => (Vec3::new(0.03, 0.06, 0.09), 0.9),
        Stuff::Travertine => (Vec3::new(0.36, 0.31, 0.25), 0.03),
        Stuff::Mortar => (Vec3::new(0.35, 0.33, 0.29), 0.02),
        _ => (Vec3::new(0.56, 0.49, 0.39), 0.05),
    }
}

fn hash(p: Vec3) -> f32 {
    let q = p.floor().as_ivec3();
    let mut h = (q.x.wrapping_mul(73_856_093) ^ q.y.wrapping_mul(19_349_663) ^ q.z.wrapping_mul(83_492_791)) as u32;
    h = (h ^ (h >> 15)).wrapping_mul(0x2c1b_3c6d);
    h = (h ^ (h >> 12)).wrapping_mul(0x297a_2d39);
    (h ^ (h >> 15)) as f32 / u32::MAX as f32
}

fn noise(p: Vec3) -> f32 {
    let (i, f) = (p.floor(), p - p.floor());
    let f = f * f * (3.0 - 2.0 * f);
    let mut s = 0.0;
    for k in 0..8 {
        let c = Vec3::new((k & 1) as f32, (k >> 1 & 1) as f32, (k >> 2) as f32);
        let w = c * f + (1.0 - c) * (1.0 - f);
        s += w.x * w.y * w.z * hash(i + c + 0.5);
    }
    s
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let get = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let list = |k: &str, d: [f32; 3]| get(k).map_or(d, |s| {
        let v: Vec<f32> = s.split(',').map(|x| x.parse().unwrap()).collect();
        [v[0], v[1], v[2]]
    });
    let what = get("--what").unwrap_or_else(|| "harbour".into());
    let seed: u64 = get("--seed").map_or(1, |s| s.parse().unwrap());
    let plot = list("--plot", [7.0, 8.0, 3.0]);
    let holy = std::cell::RefCell::new(None);
    let built = std::cell::RefCell::new(None);
    let grow = |style| {
        let s = HouseSpec::new(style, f64::from(plot[0]), f64::from(plot[1]), plot[2] as u32, seed);
        println!("{s:?}");
        let h = house(&s);
        let model = h.model.clone();
        built.replace(Some(h));
        Fountain { model, ..Fountain::default() }
    };
    let t = std::time::Instant::now();
    let f = match what.as_str() {
        "town" => fountain(&FountainSpec::hill_town()),
        "harbour" => fountain(&FountainSpec::harbour()),
        "hospital" | "church" | "chapel" | "whitechapel" | "light" | "bridge" | "bunker" | "spire" | "lookout" | "mill" | "wall" | "tower" | "rooftower" | "gate" | "boathouse" | "hut" | "watch" => {
            let c = match what.as_str() {
                "hospital" => {
                    let mut c = foreplay_riviera::hospital::hospital(&foreplay_riviera::hospital::HospitalSpec { seed, ..Default::default() });
                    c.model.pieces.iter_mut().for_each(|p| p.m[1][3] += 0.1);
                    c
                }
                "church" => church(&ChurchSpec::default()),
                "light" => lighthouse(&LighthouseSpec::default()),
                "lookout" => foreplay_riviera::lookout::lookout(&foreplay_riviera::lookout::LookoutSpec::default()),
                "boathouse" => foreplay_riviera::jetty::boathouse(&foreplay_riviera::jetty::BoathouseSpec { seed, ..Default::default() }),
                "hut" => {
                    let mut c = foreplay_riviera::beach::hut(&foreplay_riviera::beach::HutSpec { seed, ..Default::default() });
                    c.model.pieces.iter_mut().for_each(|p| p.m[1][3] += 0.7);
                    c
                }
                "watch" => foreplay_riviera::beach::watchtower(&foreplay_riviera::beach::WatchSpec { seed, ..Default::default() }),
                "bunker" => foreplay_riviera::bunker::bunker(&foreplay_riviera::bunker::BunkerSpec::default()),
                "spire" => foreplay_riviera::spire::spire(&foreplay_riviera::spire::SpireSpec::default()),
                "mill" => foreplay_riviera::mill::mill(&foreplay_riviera::mill::MillSpec { seed, ..Default::default() }),
                "wall" => rampart(&RampartSpec::new(Bit::Bay)),
                "tower" => rampart(&RampartSpec::new(Bit::Tower)),
                "rooftower" => rampart(&RampartSpec { sides: 4, radius: 3.8, roof: true, ..RampartSpec::new(Bit::Tower) }),
                "gate" => rampart(&RampartSpec::new(Bit::Gate)),
                "bridge" => crossing(&CrossingSpec::default()).unwrap(),
                _ => chapel(&ChapelSpec::new(what == "whitechapel")),
            };
            let model = c.model.clone();
            holy.replace(Some(c));
            Fountain { model, ..Fountain::default() }
        }
        "terrace" => {
            let mut model = foreplay_riviera::terrace::terrace(&foreplay_riviera::terrace::TerraceSpec::default());
            // clear of the ground of the picture
            model.pieces.iter_mut().for_each(|p| p.m[1][3] += 0.4);
            Fountain { model, ..Fountain::default() }
        }
        "rowing" | "fishing" | "runabout" | "sloop" | "yacht" => {
            use foreplay_riviera::boat::{BoatSpec, Sort, boat};
            let k = ["rowing", "fishing", "runabout", "sloop", "yacht"].iter().position(|n| *n == what).unwrap();
            let mut model = boat(&BoatSpec { seed, paint: seed as u32 - 1, ..BoatSpec::new(Sort::ALL[k]) });
            // out of the water
            let low = model.bounds().map_or(0.0, |b| b.0.y) as f32;
            model.pieces.iter_mut().for_each(|p| p.m[1][3] -= low);
            Fountain { model, ..Fountain::default() }
        }
        "beach" => {
            use foreplay_riviera::beach::{lounger, rack, standing_board, towel};
            let mut model = rack(seed);
            for k in 0..3u32 {
                let x = f64::from(k) * 1.6 - 1.6;
                let n = seed + u64::from(k);
                model.append(&standing_board(n), DVec3::new(x, 0.0, 1.6), 0.0);
                model.append(&lounger(n), DVec3::new(x, 0.0, 4.0), 0.0);
                model.append(&towel(n), DVec3::new(x, 0.0, 6.4), 0.2);
            }
            Fountain { model, ..Fountain::default() }
        }
        "quay" => {
            use foreplay_riviera::quay::{Bay, Left, QuaySpec, left, quay};
            let mut model = BuildingModel::default();
            let mut x = 0.0;
            for (k, bay) in [Bay::Plain, Bay::Steps, Bay::Plain, Bay::Landing].into_iter().enumerate() {
                let long = if bay == Bay::Plain { 6.0 } else { 3.3 };
                model.append(&quay(&QuaySpec { bay, long, seed: seed + k as u64, ends: [k == 0, k == 3], ..Default::default() }), DVec3::new(x - 9.0, 0.0, 0.0), 0.0);
                x += long;
            }
            for (k, what) in [Left::Coil, Left::Line, Left::Net].into_iter().enumerate() {
                model.append(&left(what, 1.7, seed), DVec3::new(k as f64 * 3.0 - 7.0, 0.0, if k == 2 { -1.2 } else { 1.2 }), 0.0);
            }
            model.pieces.iter_mut().for_each(|p| p.m[1][3] += 2.6);
            Fountain { model, ..Fountain::default() }
        }
        "square" => {
            use foreplay_riviera::paving::{lane, sun_square};
            let mut model = sun_square(15.8, 3.0, seed);
            model.append(&lane(9.0, 5.2, seed), DVec3::new(0.0, 0.0, 15.6), 0.0);
            model.pieces.iter_mut().for_each(|p| p.m[1][3] += 0.1);
            Fountain { model, ..Fountain::default() }
        }
        "pot" => {
            // ten times their size, for the light's fine steps
            use foreplay_riviera::pot::{Pot, pot};
            let mut model = BuildingModel::default();
            for (what, x, z) in [(Pot::Flower, -5.4, 3.0), (Pot::Belly, -1.4, 4.2), (Pot::Garland, 0.0, 0.0), (Pot::Jar, -6.0, -1.4), (Pot::Trough, 7.6, 0.0)] {
                let mut m = pot(what, seed);
                m.pieces.iter_mut().for_each(|p| p.m.iter_mut().flatten().for_each(|v| *v *= 10.0));
                model.append(&m, DVec3::new(x, 0.0, z), 0.0);
            }
            Fountain { model, ..Fountain::default() }
        }
        "buoy" => {
            use foreplay_riviera::buoy::{Mark, buoy};
            let mut model = BuildingModel::default();
            for (k, mark) in [Mark::Port, Mark::Special, Mark::Starboard].into_iter().enumerate() {
                model.append(&buoy(mark, seed), DVec3::new(k as f64 * 1.7 - 1.7, 1.64, 0.0), 0.0);
            }
            Fountain { model, ..Fountain::default() }
        }
        "blades" => {
            // lying one above the other, seen from the side
            let mut model = BuildingModel::default();
            for (k, g) in foreplay_armory::Blade::ALL.into_iter().enumerate() {
                let mut m = foreplay_armory::blade(g);
                m.pieces.iter_mut().for_each(|p| {
                    let [a, b, c] = p.m;
                    p.m = [c.map(|v| -v * 10.0), b.map(|v| v * 10.0), a.map(|v| v * 10.0)];
                    p.m[1][3] += 1.2 + 1.9 * k as f32;
                });
                model.append(&m, DVec3::ZERO, 0.0);
            }
            Fountain { model, ..Fountain::default() }
        }
        "hands" => {
            let mut model = BuildingModel::default();
            for (k, (r, trigger)) in [(0.019, true), (0.030, false)].into_iter().enumerate() {
                for turn in 0..2 {
                    let mut m = foreplay_armory::hands::right_hand(r, trigger);
                    m.pieces.iter_mut().for_each(|p| p.m.iter_mut().for_each(|r| r.iter_mut().for_each(|v| *v *= 20.0)));
                    model.append(&m, DVec3::new(4.0 * turn as f64 - 2.0, 1.6 + 2.9 * k as f64, 0.0), 0.5 + std::f64::consts::PI * turn as f64);
                }
            }
            Fountain { model, ..Fountain::default() }
        }
        "spot" => {
            // the skaters' ledge, bar and kicker, twice their size
            use foreplay_armory::spot::{flat_bar, kicker, ledge};
            let mut model = BuildingModel::default();
            model.append(&ledge(0.5, 6.4, 0.42), DVec3::X * 1.7, 0.0);
            model.append(&flat_bar(6.0, 0.41, 0.03), DVec3::ZERO, 0.0);
            model.append(&kicker(2.6, 0.5, 0.65), DVec3::new(-1.6, 0.0, 0.0), 0.0);
            model.pieces.iter_mut().for_each(|p| p.m.iter_mut().flatten().for_each(|v| *v *= 2.0));
            Fountain { model, ..Fountain::default() }
        }
        "smash" => {
            // things to run over, twice their size; with --pieces, what they fall into
            use foreplay_armory::smash::{Smashable, smashable};
            let mut model = BuildingModel::default();
            let step = get("--step").map_or(0, |s| s.parse().unwrap());
            let only = get("--only").map(|k| k.parse::<usize>().unwrap());
            for (k, (what, x)) in Smashable::ALL.into_iter().zip([-6.0, -4.4, -2.6, -0.8, 7.6, -7.4, 3.2]).enumerate() {
                if only.is_some_and(|o| o != k) {
                    continue;
                }
                let (whole, pieces) = smashable(what, seed, step);
                let x = if only.is_some() { 0.0 } else { x };
                if get("--pieces").is_some() {
                    for p in pieces {
                        model.append(&p.model, p.mid * 1.5 + DVec3::X * x, 0.0);
                    }
                } else {
                    model.append(&whole, DVec3::X * x, 0.0);
                }
            }
            model.pieces.iter_mut().for_each(|p| p.m.iter_mut().flatten().for_each(|v| *v *= 2.0));
            Fountain { model, ..Fountain::default() }
        }
        "laundry" => {
            // four times its size
            use foreplay_armory::laundry::{PEGGED, Wash, hook, peg, wash};
            let mut model = BuildingModel::default();
            let mut put = |mut m: BuildingModel, x: f64, big: f32| {
                m.pieces.iter_mut().for_each(|p| {
                    p.m.iter_mut().flatten().for_each(|v| *v *= big);
                    p.m[1][3] += 5.0;
                });
                model.append(&m, DVec3::new(x * 4.0, 0.0, 0.0), 0.0);
            };
            let mut x = -1.4;
            for k in 0..5 {
                let (m, wide) = wash([Wash::Trousers, Wash::Shirt, Wash::Socks, Wash::Towel, Wash::Shirt][k], seed + k as u64, get("--step").map_or(0, |s| s.parse().unwrap()));
                put(m, x, 4.0);
                put(peg(0), x + PEGGED, 4.0);
                put(peg(0), x + wide - PEGGED, 4.0);
                x += wide + 0.16;
            }
            put(peg(0), -1.9, 30.0);
            put(hook(), 2.0, 30.0);
            Fountain { model, ..Fountain::default() }
        }
        "finds" => {
            // ten times their size
            use foreplay_armory::finds::{Find, find};
            let mut model = BuildingModel::default();
            let only = get("--only").map(|k| k.parse::<usize>().unwrap());
            for (k, (what, (x, z, big))) in Find::ALL.into_iter().zip([(-9.0, 0.0, 10.0), (-3.5, 0.5, 10.0), (-6.4, 4.6, 26.0), (3.5, 1.0, 10.0), (0.0, 5.2, 16.0), (4.6, 5.4, 16.0), (9.5, -1.0, 6.0), (1.0, -7.0, 6.0)]).enumerate() {
                if only.is_some_and(|o| o != k) {
                    continue;
                }
                let mut m = find(what, seed, 0);
                m.pieces.iter_mut().for_each(|p| {
                    p.m.iter_mut().flatten().for_each(|v| *v *= big);
                    p.m[1][3] += if what == Find::Cooler { 11.4 } else { 0.05 };
                });
                model.append(&m, if only.is_some() { DVec3::ZERO } else { DVec3::new(x, 0.0, z) }, 0.0);
            }
            Fountain { model, ..Fountain::default() }
        }
        "drone" => {
            // ten times its size, its rotors in place
            use foreplay_armory::drone::{drone, outward, rotor, AXLE};
            let mut m = drone();
            for k in 0..4 {
                m.append(&rotor(k % 2 == 1), outward(k) * AXLE.0 + DVec3::Y * AXLE.1, 0.3 + 0.7 * k as f64);
            }
            m.pieces.iter_mut().for_each(|p| {
                p.m.iter_mut().flatten().for_each(|v| *v *= 10.0);
                p.m[1][3] += 3.2;
            });
            Fountain { model: m, ..Fountain::default() }
        }
        "guns" => {
            // ten times their size, on their left and right sides
            let mut model = BuildingModel::default();
            let only = get("--only").map(|k| k.parse::<usize>().unwrap());
            for (k, g) in foreplay_armory::Gun::ALL.into_iter().enumerate().filter(|(k, _)| only.is_none_or(|o| o == *k)) {
                let (mut m, _) = foreplay_armory::gun(g);
                let [y, x] = if only.is_some() { [1.6, 0.0] } else { [[8.6, 0.0], [5.4, -4.6], [5.4, 4.4], [1.9, -4.9], [1.9, 4.9]][k] };
                // the barrel along x
                m.pieces.iter_mut().for_each(|p| {
                    let [a, b, c] = p.m;
                    p.m = [c.map(|v| -v * 10.0), b.map(|v| v * 10.0), a.map(|v| v * 10.0)];
                    p.m[0][3] += x as f32;
                    p.m[1][3] += y as f32;
                });
                model.append(&m, DVec3::ZERO, 0.0);
            }
            Fountain { model, ..Fountain::default() }
        }
        "seadoor" => {
            use foreplay_riviera::sea_door::{sea_door, passage};
            let mut model = sea_door(4.8, seed);
            model.append(&passage(6.0, seed), DVec3::new(0.0, -4.41, 4.62), 0.0);
            model.pieces.iter_mut().for_each(|p| p.m[1][3] += 4.7);
            Fountain { model, ..Fountain::default() }
        }
        "tube" => {
            use foreplay_riviera::tube::{Part, part};
            let mut model = BuildingModel::default();
            for k in 0..3 {
                model.append(&part(Part::Rib, 1.0, 2 - k, seed), DVec3::new(0.0, 4.1, 5.0 * f64::from(k) - 5.0), 0.0);
            }
            for k in 0..4 {
                model.append(&part(Part::Bench, 1.0, 2, seed), DVec3::new(0.0, 4.1, 2.5 * f64::from(k) - 3.75), 0.0);
            }
            model.append(&part(Part::Collar, 1.0, 2, seed), DVec3::new(0.0, 4.1, -6.5), 0.0);
            model.append(&part(Part::Saddle, 1.0, 2, seed), DVec3::new(0.0, 4.1, 2.5), 0.0);
            Fountain { model, ..Fountain::default() }
        }
        "whitelane" => {
            use foreplay_riviera::paving::{tread, white_square};
            let mut model = BuildingModel::default();
            for k in 0..9 {
                model.append(&tread(0.88, 3.0, 0.5, seed + k % 5), DVec3::new(0.0, 0.4 + k as f64 * 0.16, k as f64 * -0.88), 0.0);
            }
            model.append(&white_square(3.5, seed), DVec3::new(5.5, 0.35, -2.0), 0.0);
            Fountain { model, ..Fountain::default() }
        }
        "jetty" => {
            // its deck at 5.0 over the sea bed
            let mut model = foreplay_riviera::jetty::jetty(&foreplay_riviera::jetty::JettySpec { long: 26.0, head: 9.0, seed, ..Default::default() });
            model.pieces.iter_mut().for_each(|p| p.m[1][3] += 5.0);
            Fountain { model, ..Fountain::default() }
        }
        "pathwall" => Fountain { model: foreplay_riviera::terrace::path_wall(6.0, 0.8, 0.7, 0.6, seed), ..Fountain::default() },
        "street" => {
            // all the small things in two rows
            let mut all = BuildingModel::default();
            let only = get("--only");
            for (i, t) in Thing::ALL.into_iter().filter(|t| only.is_none() || only.as_deref() == Some(&*format!("{t:?}"))).enumerate() {
                let m = street(&StreetSpec { seed, ..StreetSpec::new(t) });
                let base = all.shapes.len() as u32;
                all.shapes.extend(m.shapes);
                let lift = match t { Thing::WallLamp => 2.2, Thing::Lifebuoy => 0.5, Thing::HangingLamp => 1.0, _ => 0.0 };
                let at = [[-4.6, -2.6], [-3.4, -2.6], [-2.2, -2.2], [-2.6, 0.9], [0.0, 0.8], [0.6, -2.7], [4.2, -2.4], [2.0, 1.2], [3.1, 1.3], [4.1, 1.4], [5.1, 1.2], [0.0, -6.0], [1.6, -1.0], [-1.0, 3.4]][i];
                let at = if only.is_some() { [0.0, 0.0] } else { at };
                all.pieces.extend(m.pieces.into_iter().map(|mut p| { p.shape += base; p.m[0][3] += at[0]; p.m[1][3] += lift; p.m[2][3] += at[1]; p }));
            }
            Fountain { model: all, ..Fountain::default() }
        }
        "hill" => grow(Style::Hill),
        "front" => grow(Style::Harbour),
        "arcade" => grow(Style::Arcade),
        _ => grow(Style::White),
    };
    let mut b = if let Some(c) = &holy.take() { c.baked() } else if let Some(h) = &built.take() { h.baked() } else { bake(&f.model, 1.2) };
    if what == "hospital" {
        // one looks through its windows
        b.drop_where(|t| t.iter().all(|p| p.stuff == Stuff::Glass && p.tint == foreplay_riviera::kinds::CLEAR));
    }
    let paint = foreplay_riviera::house::paints(if what == "white" { Style::White } else { Style::Harbour }, seed);
    println!("{} pieces, {} triangles, {:.1} s", f.model.pieces.len(), b.indices.len() / 3, t.elapsed().as_secs_f32());
    if get("--count").is_some() {
        let mut by = std::collections::BTreeMap::new();
        for t in b.indices.chunks_exact(3) {
            let p = &b.points[t[0] as usize];
            *by.entry(format!("{:?} {:.1}", p.stuff, if p.stuff == Stuff::Terracotta { 0.0 } else { p.tint })).or_insert(0usize) += 1;
        }
        println!("{by:?}");
        // what costs most: by shape, how often it stands and its size
        let mut n = vec![0usize; f.model.shapes.len()];
        f.model.pieces.iter().for_each(|p| n[p.shape as usize] += 1);
        let mut all: Vec<(usize, usize, String)> = f.model.shapes.iter().zip(&n).map(|(s, n)| {
            let t = s.lods[0].mesh.indices.len() / 3;
            (t * n, *n, format!("{t} {:?} {:.2}", s.stuff, s.hi - s.lo))
        }).collect();
        all.sort_by(|a, b| b.cmp(a));
        println!("one-offs {}", all.iter().filter(|a| a.1 == 1).map(|a| a.0).sum::<usize>());
        all.iter().take(24).for_each(|a| println!("{} x{} {}", a.0, a.1, a.2));
        return;
    }
    let tree = Tree::new(b.triangles());
    // the tree sorted its triangles: find each one's corners again by position
    let mut find = std::collections::HashMap::new();
    let key = |t: &[Vec3; 3]| t.map(|p| p.to_array().map(f32::to_bits));
    for (i, t) in b.triangles().iter().enumerate() {
        find.insert(key(t), i);
    }
    let mut water = BuildingModel::default();
    for s in &f.streams {
        let mut line = s.line.clone();
        line.truncate(line.len());
        water.once(foreplay_polyamour::building_trim::tube(&line, s.radius, 8), Stuff::Glass);
    }
    let wet = Tree::new(bake(&water, 0.0).triangles());
    let (w, h) = get("--size").map_or((1100usize, 800usize), |s| {
        let v: Vec<usize> = s.split('x').map(|x| x.parse().unwrap()).collect();
        (v[0], v[1])
    });
    let at = Vec3::from(list("--at", [0.0, 1.2, 0.0]));
    let [yaw, pitch, far] = list("--from", [30.0, 14.0, 8.5]);
    let (yaw, pitch) = (yaw.to_radians(), pitch.to_radians());
    let back = Vec3::new(yaw.sin() * pitch.cos(), pitch.sin(), yaw.cos() * pitch.cos());
    let eye = at + back * far;
    let right = Vec3::Y.cross(back).normalize();
    let up = back.cross(right);
    let zoom = get("--lens").map_or(45.0, |s| s.parse::<f32>().unwrap()) / 18.0;
    let sun = Vec3::from(list("--sun", [-0.62, 0.55, 0.52])).normalize();
    let sky = |d: Vec3| Vec3::new(0.38, 0.55, 0.85).lerp(Vec3::new(0.80, 0.84, 0.88), (1.0 - d.y.max(0.0)).powi(4)) * 0.95;
    let lit = |p: Vec3, n: Vec3| if n.dot(sun) > 0.0 && tree.hit(p + n * 0.003, sun, 50.0, true).is_none() { n.dot(sun) } else { 0.0 };
    let pool = |p: Vec3, y: f32| f.pools.iter().any(|q| {
        (q.level as f32 - y).abs() < 1e-4 && {
            let k = q.outline.len();
            let z = DVec3::new(f64::from(p.x), f64::from(-p.z), 0.0).truncate();
            let mut inside = false;
            for i in 0..k {
                let (a, c) = (q.outline[i], q.outline[(i + 1) % k]);
                if (a.y > z.y) != (c.y > z.y) && z.x < (c.x - a.x) * (z.y - a.y) / (c.y - a.y) + a.x {
                    inside = !inside;
                }
            }
            inside
        }
    });
    let solid = |from: Vec3, d: Vec3| -> (f32, Vec3) {
        let ground = if d.y < 0.0 { -from.y / d.y } else { f32::MAX };
        let hit = tree.hit(from, d, ground.min(200.0), false);
        if let Some((t, k)) = hit {
            let p = from + d * t;
            let tri = tree.triangle(k);
            let i = find[&key(&tri)];
            let c = [0, 1, 2].map(|j| b.points[b.indices[i * 3 + j] as usize]);
            let area = |a: Vec3, b: Vec3, c: Vec3| (b - a).cross(c - a).length();
            let q = [area(p, tri[1], tri[2]), area(tri[0], p, tri[2]), area(tri[0], tri[1], p)];
            let all = (q[0] + q[1] + q[2]).max(1e-12);
            let mut n = Vec3::ZERO;
            let mut open = 0.0;
            for j in 0..3 {
                n += c[j].normal * (q[j] / all);
                open += c[j].open * (q[j] / all);
            }
            let n = n.normalize_or(Vec3::Y);
            let (mut a, shine) = if what == "guns" || what == "drone" || what == "finds" || what == "laundry" || what == "smash" || what == "spot" || what == "blades" || what == "hands" {
                use foreplay_armory::Finish as F;
                let (rgb, f) = foreplay_armory::colour(c[0].stuff, c[0].tint);
                // broken edges are rubbed bright
                let worn = if f == F::Metal && c.iter().all(|c| c.edge > 0.5) { 2.2 } else { 1.0 };
                (Vec3::from(rgb) * worn, match f { F::Metal => 0.5, F::Matt | F::Rusted | F::Board(_) | F::Cast | F::Worn | F::Painted(_) => 0.08, F::Glows => 0.0, _ => 0.35 })
            } else {
                color(c[0].stuff, c[0].tint, &paint)
            };
            let rough = noise(p * 9.0) * 0.5 + noise(p * 38.0) * 0.3 + noise(p * 160.0) * 0.2;
            a *= (0.80 + 0.40 * rough) * (0.92 + 0.16 * c[0].own);
            // dirt where the light is low, damp near the water
            if shine < 0.1 {
                a = a.lerp(a * Vec3::new(0.55, 0.50, 0.42), ((0.75 - open) * 1.3).clamp(0.0, 0.8));
            }
            let s = lit(p, n);
            let amb = sky(n) * open * (0.6 + 0.4 * n.y) * 0.55 + Vec3::new(0.30, 0.25, 0.19) * open * (0.5 - 0.5 * n.y) * 0.6;
            let hv = (sun - d).normalize();
            let spec = shine * s.signum().max(0.0) * n.dot(hv).max(0.0).powf(60.0) * 3.0;
            return (t, a * (Vec3::new(2.5, 2.25, 1.9) * s + amb * 1.25) + spec);
        }
        if ground < 200.0 {
            let p = from + d * ground;
            // dark and light pebbles set on edge
            let r = Vec3::new(p.x, 0.0, p.z).length();
            let g = Vec3::new(0.34, 0.30, 0.25) * (0.7 + 0.5 * hash(Vec3::new(p.x * 28.0, 0.0, p.z * 28.0)));
            let g = if r > f.reach as f32 { g } else { g * 0.6 };
            let s = lit(p, Vec3::Y);
            return (ground, g * (Vec3::new(2.5, 2.25, 1.9) * s + sky(Vec3::Y) * 0.6));
        }
        (f32::MAX, sky(d))
    };
    let shade = |from: Vec3, d: Vec3| -> Vec3 {
        let (t, mut c) = solid(from, d);
        let mut near = t;
        for q in &f.pools {
            let y = q.level as f32;
            let k = (y - from.y) / d.y;
            if d.y < 0.0 && k > 0.0 && k < near && pool(from + d * k, y) {
                let p = from + d * k;
                let e = 0.03;
                let hgt = |p: Vec3| noise(p * 13.0) * 0.02 + noise(p * 31.0) * 0.006;
                let n = Vec3::new(hgt(p) - hgt(p + Vec3::X * e), e * 1.8, hgt(p) - hgt(p + Vec3::Z * e)).normalize();
                let into = (d * 0.75 - n * 0.35).normalize();
                let (deep, under) = solid(p, into);
                let r = d - 2.0 * d.dot(n) * n;
                let (_, mirror) = solid(p + Vec3::Y * 0.002, r.with_y(r.y.max(0.02)));
                let fres = 0.02 + 0.98 * (1.0 + d.dot(n)).clamp(0.0, 1.0).powi(5);
                let fade = Vec3::new(-1.5, -0.35, -0.25) * deep.min(3.0);
                c = under * Vec3::new(fade.x.exp(), fade.y.exp(), fade.z.exp()) * (1.0 - fres) + mirror * fres;
                near = k;
            }
        }
        if let Some((k, _)) = wet.hit(from, d, near, false) {
            let p = from + d * k;
            let s = noise(p * Vec3::new(90.0, 14.0, 90.0));
            c = c.lerp(Vec3::splat(1.15), 0.25 + 0.5 * s);
        }
        c
    };
    let n = get("--aa").map_or(2usize, |s| s.parse().unwrap());
    let px: Vec<[u8; 3]> = (0..w * h)
        .into_par_iter()
        .map(|i| {
            let mut c = Vec3::ZERO;
            for k in 0..n * n {
                let x = (i % w) as f32 + ((k % n) as f32 + 0.5) / n as f32;
                let y = (i / w) as f32 + ((k / n) as f32 + 0.5) / n as f32;
                let d = (right * ((x / w as f32 - 0.5) * 2.0) + up * ((0.5 - y / h as f32) * 2.0 * h as f32 / w as f32) - back * zoom).normalize();
                let v = shade(eye, d);
                c += v / (v + 0.65) * 1.25;
            }
            (c / (n * n) as f32).to_array().map(|v| (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8)
        })
        .collect();
    let out = args.first().expect("a file to write");
    image::save_buffer(out, px.as_flattened(), w as u32, h as u32, image::ColorType::Rgb8).unwrap();
}
