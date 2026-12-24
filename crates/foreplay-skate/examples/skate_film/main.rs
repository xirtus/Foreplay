// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Films a Genny person skating a grown park, on the processor alone.
//!
//! ```sh
//! cargo run --release -p foreplay-skate --example skate_film -- park OUT 1 2 3
//! cargo run --release -p foreplay-skate --example skate_film -- sheet OUT SHOT [EVERY_S] [WIDTH]
//! cargo run --release -p foreplay-skate --example skate_film -- film OUT WIDTH [SHOT..]
//! cargo run --release -p foreplay-skate --example skate_film -- still OUT WIDTH SHOT SECOND..
//! ```
//! `feet` is `still` close on the feet, `slow` the same five times slower.
//! `park` draws parks from above, `sheet` small stills of one shot side by
//! side, `still` single pictures, `film` numbered frames for ffmpeg.

mod camera;
mod people;
mod shots;
mod trace;
mod world;

use bevy_math::{Quat, Vec2, Vec3};
use camera::{Eye, Lens};
use foreplay_people::{Person, PersonRecipe};
use foreplay_skate::board::{BoardPart, board_mesh, wheel_mesh};
use foreplay_skate::park::{Park, ParkSpec};
use foreplay_skate::{Rider, SkaterBody};
use people::{Drawn, Skater, Stuff};
use shots::{Shot, Take};
use std::path::Path;
use trace::{Placed, Scene, Solid};
use world::{World, spread};

pub const FPS: f32 = 30.0;
/// Share of a frame the shutter is open, and the moments drawn in it.
const SHUTTER: f32 = 0.45;
const MOMENTS: usize = 6;

/// A skater with everything needed to draw them.
struct Actor {
    skater: Skater,
    body: SkaterBody,
    /// Head parts, board parts and the wheel: rigid.
    rigid: Vec<Drawn>,
    solids: Vec<Solid>,
    wheels: [Vec3; 4],
    soft: Vec<Solid>,
}

/// One moment of the skater: what is where.
struct Moment {
    soft: Vec<Drawn>,
    solids: Vec<Solid>,
    placed: Vec<Placed>,
}

impl Actor {
    fn new(name: &str, colours: people::Colours, strands: usize) -> Self {
        let skater = Skater::new(name, colours, strands).expect("a cast member");
        let body = SkaterBody::new(&skater.person).expect("a whole skeleton");
        let mut rigid = skater.head.to_vec();
        for (part, m) in board_mesh() {
            let (stuff, colour) = match part {
                BoardPart::Grip => (Stuff::Grip, Vec3::splat(0.03)),
                BoardPart::Edge => (Stuff::Wood, Vec3::new(0.62, 0.40, 0.22)),
                BoardPart::Graphic => (Stuff::Paint, Vec3::ONE),
                BoardPart::Truck | BoardPart::Wheel => (Stuff::Steel, Vec3::splat(0.60)),
            };
            let colour = m
                .positions
                .iter()
                .map(|p| match part {
                    // Slanted neon bars on the bottom, plies on the edge.
                    BoardPart::Graphic => {
                        let k = (p.z * 9.0 + p.x * 6.0).rem_euclid(3.0) as usize;
                        [
                            Vec3::new(0.90, 0.02, 0.30),
                            Vec3::new(0.0, 0.62, 0.78),
                            Vec3::new(0.62, 0.90, 0.02),
                        ][k.min(2)]
                    }
                    _ => colour,
                })
                .collect();
            rigid.push(Drawn::new(
                stuff,
                m.positions,
                m.normals,
                colour,
                m.triangles,
            ));
        }
        let (m, wheels) = wheel_mesh();
        let n = m.positions.len();
        rigid.push(Drawn::new(
            Stuff::Rubber,
            m.positions,
            m.normals,
            vec![Vec3::new(0.80, 0.78, 0.70); n],
            m.triangles,
        ));
        let solids = spread(rigid.len(), |i| Solid::new(&rigid[i].at, &rigid[i].tris));
        Self {
            skater,
            body,
            rigid,
            solids,
            wheels,
            soft: Vec::new(),
        }
    }

    /// `first` is where this moment's solids start in the scene's list: rigid
    /// parts, then soft ones.
    fn moment(&mut self, rider: &Rider, dt: f32, first: usize) -> Moment {
        let (spec, skull, turn) = self.body.pose(rider);
        let skin = self.skater.wear(&spec, dt);
        let soft = self.skater.draw(&skin);
        if self.soft.is_empty() {
            self.soft = spread(soft.len(), |i| Solid::new(&soft[i].at, &soft[i].tris));
        } else {
            for (s, d) in self.soft.iter_mut().zip(&soft) {
                s.moved(&d.at, &d.tris);
            }
        }
        let (at, head) = self.skater.head_at(skull, turn);
        let (deck, lie, spun) = rider.board();
        let put = |solid: usize, at: Vec3, turn: Quat| Placed {
            solid: first + solid,
            at,
            turn,
            scale: 1.0,
        };
        let mut placed = vec![put(0, at, head), put(1, at, head)];
        let wheel = self.rigid.len() - 1;
        placed.extend((2..wheel).map(|i| put(i, deck, lie)));
        placed.extend(
            self.wheels
                .iter()
                .map(|w| put(wheel, deck + lie * *w, lie * Quat::from_rotation_x(spun))),
        );
        placed
            .extend((0..soft.len()).map(|i| put(self.rigid.len() + i, Vec3::ZERO, Quat::IDENTITY)));
        Moment {
            soft,
            solids: self.soft.clone(),
            placed,
        }
    }
}

struct Frame {
    wide: usize,
    high: usize,
    samples: usize,
}

/// Draws the world, and the skater's moments when there is one.
fn draw(
    w: &World,
    still: &Scene,
    actor: Option<&Actor>,
    moments: &mut [Moment],
    eyes: &[Eye],
    f: &Frame,
    seed: usize,
) -> Vec<Vec3> {
    let base = w.solids.len();
    // Light on the skater, once a frame.
    let mut head_light = [Vec3::ZERO; 6];
    if let Some(actor) = actor {
        let m = &moments[moments.len() / 2];
        let mut solids: Vec<&Solid> = w.solids.iter().collect();
        solids.extend(&actor.solids);
        solids.extend(&m.solids);
        let near = Scene::new(&solids, m.placed.clone());
        let light: Vec<Vec<Vec3>> = m
            .soft
            .iter()
            .map(|d| w.ambient(d, Some((&near, &solids))))
            .collect();
        // Six ways round head and board, for the parts that do not bend.
        let at = m.placed[0].at + m.placed[0].turn * (actor.rigid[0].at[0]);
        let ways = [
            Vec3::X,
            Vec3::NEG_X,
            Vec3::Y,
            Vec3::NEG_Y,
            Vec3::Z,
            Vec3::NEG_Z,
        ];
        let probe = Drawn::new(
            Stuff::Hair,
            ways.iter().map(|d| at + *d * 0.12).collect(),
            ways.to_vec(),
            vec![Vec3::ONE; 6],
            vec![],
        );
        head_light.copy_from_slice(&w.ambient(&probe, None));
        for m in moments.iter_mut() {
            for (d, l) in m.soft.iter_mut().zip(&light) {
                d.ambient.clone_from(l);
            }
        }
    }
    let about = |n: Vec3| {
        let k = n * n;
        let pick = |i: usize, v: f32| head_light[if v >= 0.0 { i } else { i + 1 }];
        pick(0, n.x) * k.x + pick(2, n.y) * k.y + pick(4, n.z) * k.z
    };
    let scenes: Vec<(Vec<&Solid>, Scene)> = moments
        .iter()
        .map(|m| {
            let mut solids: Vec<&Solid> = w.solids.iter().collect();
            solids.extend(&actor.expect("a skater").solids);
            solids.extend(&m.solids);
            let s = Scene::new(&solids, m.placed.clone());
            (solids, s)
        })
        .collect();
    let fixed: Vec<&Solid> = w.solids.iter().collect();
    let middle = moments
        .get(moments.len() / 2)
        .map(|m| m.placed[2].at + Vec3::Y * 0.4);
    let rows = spread(f.high, |y| {
        let mut row = Vec::with_capacity(f.wide);
        for x in 0..f.wide {
            let mut sum = Vec3::ZERO;
            // The concrete's fine detail is looked up once a pixel.
            let mut kept: Option<(u32, world::Surface)> = None;
            for s in 0..f.samples {
                let g = |k: u32| {
                    // R2 sequence, shifted per pixel.
                    let i = (s + seed * f.samples) as f32;
                    let h = pixel_noise(x as u32, y as u32, k);
                    (h + i * [0.754_877_7, 0.569_840_3, 0.618_034, 0.362_345][k as usize % 4])
                        .fract()
                };
                let t = s % eyes.len();
                let eye = &eyes[t];
                let p = Vec2::new(
                    (x as f32 + g(0)) / f.wide as f32 * 2.0 - 1.0,
                    1.0 - (y as f32 + g(1)) / f.high as f32 * 2.0,
                );
                let Some((dir, dim)) = eye.ray(p, f.wide as f32 / f.high as f32) else {
                    continue;
                };
                let px = eye.spread(f.high as f32);
                let far = still.hit(&fixed, eye.at, dir, 400.0, false);
                let near = scenes
                    .get(t.min(scenes.len().max(1) - 1))
                    .and_then(|(solids, sc)| {
                        let upto = far.map_or(400.0, |h| h.t);
                        let mut start = 0.0;
                        loop {
                            let from = eye.at + dir * start;
                            let mut h = sc.hit(solids, from, dir, upto - start, false)?;
                            h.t += start;
                            // The own head, and the neck under it, are not in the way.
                            let head = moments[t].placed[h.placed as usize].solid - base < 2;
                            if h.t > eye.clear * if head { 1.0 } else { 0.3 } {
                                return Some(h);
                            }
                            start = h.t + 1e-4;
                        }
                    });
                let sun = (w.light.sun + jitter(g(2), g(3)) * 0.0075).normalize();
                let c = if let (Some(h), Some(actor)) = (near, actor) {
                    let m = &moments[t];
                    let place = &m.placed[h.placed as usize];
                    let k = place.solid - base;
                    let d = if k < actor.rigid.len() {
                        &actor.rigid[k]
                    } else {
                        &m.soft[k - actor.rigid.len()]
                    };
                    let mut s = w.surface(d, place, &h, eye.at, dir, px * h.t);
                    if k < actor.rigid.len() {
                        s.ambient = about(s.normal) * if k < 2 { 1.0 } else { 0.55 };
                    }
                    let lit = lit(&fixed, still, Some(&scenes[t]), &s, sun);
                    w.shade(&s, dir, lit)
                } else if let Some(h) = far {
                    let place = &still.placed[h.placed as usize];
                    let d = &w.drawn[place.solid];
                    let same = matches!(d.stuff, Some(Stuff::Ground | Stuff::Block));
                    let mut s = match kept.take() {
                        Some((id, k))
                            if same
                                && id == h.placed
                                && k.at.distance(eye.at + dir * h.t) < px * h.t * 6.0 =>
                        {
                            k
                        }
                        _ => w.surface(d, place, &h, eye.at, dir, px * h.t),
                    };
                    let flat = s.ambient;
                    // The skater takes some of the sky away from the ground near by.
                    if let (Some(mid), Some((solids, sc))) = (middle, scenes.get(t))
                        && mid.distance(s.at) < 1.5
                    {
                        let mut open = 0.0;
                        for k in 0..2 {
                            let (a, b) = (g(2 + k) * std::f32::consts::TAU, g(k + 1).sqrt());
                            let q = Quat::from_rotation_arc(Vec3::Y, s.normal)
                                * Vec3::new(b * a.cos(), (1.0 - b * b).sqrt(), b * a.sin());
                            open += if sc
                                .hit(solids, s.at + s.normal * 0.003, q, 1.5, true)
                                .is_some()
                            {
                                0.12
                            } else {
                                0.5
                            };
                        }
                        s.ambient *= open;
                    }
                    let lit = lit(&fixed, still, scenes.get(t), &s, sun);
                    let c = w.shade(&s, dir, lit);
                    s.ambient = flat;
                    if same {
                        kept = Some((h.placed, s));
                    }
                    // Haze.
                    let k = 1.0 - (-h.t * 0.0035).exp();
                    c.lerp(
                        w.light.sky(
                            Vec3::new(dir.x, dir.y.abs() * 0.3 + 0.03, dir.z).normalize(),
                            false,
                        ) * 0.85,
                        k,
                    )
                } else {
                    // Glare in the lens hides the edge of the disc.
                    let disc = w.light.sun_colour * 9.0 * dir.dot(w.light.sun).max(0.0).powi(4000);
                    w.light.sky(dir, true) + disc
                };
                sum += c.min(Vec3::splat(12.0)) * dim;
            }
            row.push(sum / f.samples as f32);
        }
        row
    });
    rows.concat()
}

fn lit(
    fixed: &[&Solid],
    still: &Scene,
    near: Option<&(Vec<&Solid>, Scene)>,
    s: &world::Surface,
    sun: Vec3,
) -> f32 {
    if s.normal.dot(sun) <= -0.2 && s.through < 0.5 {
        return 0.0;
    }
    let from = s.at + s.normal * 0.0025;
    if near.is_some_and(|(solids, sc)| sc.hit(solids, from, sun, 30.0, true).is_some())
        || still.hit(fixed, from, sun, 120.0, true).is_some()
    {
        0.0
    } else {
        1.0
    }
}

fn pixel_noise(x: u32, y: u32, k: u32) -> f32 {
    // Interleaved gradient noise: even over neighbours.
    let (x, y) = (x as f32 + 5.588 * k as f32, y as f32 + 3.17 * k as f32);
    (52.982_918 * (0.067_110_56 * x + 0.005_837_15 * y).fract()).fract()
}

fn jitter(a: f32, b: f32) -> Vec3 {
    let (s, c) = (a * std::f32::consts::TAU).sin_cos();
    Vec3::new(c, s * 0.7, -s) * b.sqrt()
}

/// Bloom, film curve, a little grain; 8-bit sRGB.
fn develop(light: &[Vec3], f: &Frame, seed: usize) -> image::RgbImage {
    let (w, h) = (f.wide / 4, f.high / 4);
    let mut glow = vec![Vec3::ZERO; w * h];
    for (i, g) in glow.iter_mut().enumerate() {
        let (x, y) = (i % w * 4, i / w * 4);
        let c = (light[y * f.wide + x] + light[(y + 2) * f.wide + x + 2]) * 0.5;
        *g = (c - 1.3).max(Vec3::ZERO).min(Vec3::splat(6.0));
    }
    for _ in 0..3 {
        for axis in [1, w] {
            let from = glow.clone();
            let r = (f.high / 120).max(1);
            for (i, g) in glow.iter_mut().enumerate() {
                let mut s = Vec3::ZERO;
                for k in 0..=2 * r {
                    let j = (i + k * axis).wrapping_sub(r * axis);
                    s += from.get(j).copied().unwrap_or(Vec3::ZERO);
                }
                *g = s / (2 * r + 1) as f32;
            }
        }
    }
    image::RgbImage::from_fn(f.wide as u32, f.high as u32, |x, y| {
        let c = light[y as usize * f.wide + x as usize];
        let g = glow[(y as usize / 4).min(h - 1) * w + (x as usize / 4).min(w - 1)];
        let c = (c + g * 0.10) * 0.72;
        // A film curve on brightness with a gentle shoulder, colours kept bright.
        let grey = c.dot(Vec3::new(0.25, 0.60, 0.15));
        let c = (c * 1.10 - grey * 0.10).max(Vec3::ZERO);
        let curve = |x: f32| (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
        let grain = (world::noise(Vec3::new(x as f32 * 0.9, y as f32 * 0.9, seed as f32 * 7.3))
            - 0.5)
            * 0.022;
        let out = [c.x, c.y, c.z].map(|v| {
            let v = curve(v * 0.80).clamp(0.0, 1.0);
            let v = if v <= 0.003_130_8 {
                v * 12.92
            } else {
                1.055 * v.powf(1.0 / 2.4) - 0.055
            };
            ((v + grain * (1.0 - v)).clamp(0.0, 1.0) * 255.0 + 0.5) as u8
        });
        image::Rgb(out)
    })
}

/// Frames of a shot, `every` seconds of film apart.
fn film(
    w: &World,
    still: &Scene,
    actor: &mut Actor,
    take: &Take,
    every: f32,
    wanted: impl Fn(usize, f32) -> bool,
    f: &Frame,
    mut out: impl FnMut(usize, image::RgbImage),
) {
    let first = w.solids.len();
    let frames = (take.seconds() / every).floor() as usize;
    actor.soft.clear();
    // Clothes settle before the first frame.
    let mut clock = take.at(0.0);
    for i in 0..frames {
        let start = i as f32 * every;
        if !wanted(i, start) {
            continue;
        }
        let mut moments = Vec::new();
        let mut eyes = Vec::new();
        for k in 0..MOMENTS {
            let film_s = start + SHUTTER / FPS * k as f32 / MOMENTS as f32;
            let t = take.at(film_s);
            // Big gaps (stills) let the clothes run through what happens between.
            let mut dt = t - clock;
            while dt > 1.0 / 45.0 && !actor.soft.is_empty() {
                clock += 1.0 / 60.0;
                dt -= 1.0 / 60.0;
                let (spec, _, _) = actor.body.pose(&take.rider(clock));
                actor.skater.wear(&spec, 1.0 / 60.0);
            }
            moments.push(actor.moment(
                &take.rider(t),
                if actor.soft.is_empty() {
                    0.0
                } else {
                    dt.max(1e-4)
                },
                first,
            ));
            clock = t;
            eyes.push(take.eye(film_s));
        }
        let light = draw(w, still, Some(actor), &mut moments, &eyes, f, i);
        out(i, develop(&light, f, i));
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (what, dir) = (
        args.first().map_or("", String::as_str),
        Path::new(args.get(1).map_or("out", String::as_str)),
    );
    std::fs::create_dir_all(dir).expect("a folder to write to");
    let number = |i: usize, or: f32| {
        args.get(i)
            .and_then(|a| a.parse::<f32>().ok())
            .unwrap_or(or)
    };
    let clock = std::time::Instant::now();
    match what {
        "park" => {
            for a in &args[2..] {
                let park = Park::grow(&ParkSpec {
                    seed: a.parse().expect("a seed"),
                    ..ParkSpec::default()
                });
                let w = World::new(park, true);
                let still = Scene::new(&w.solids.iter().collect::<Vec<_>>(), w.placed.clone());
                let f = Frame {
                    wide: 960,
                    high: 540,
                    samples: 4,
                };
                let eye = Eye::new(
                    Vec3::new(-3.0, 23.0, -25.0),
                    Vec3::new(0.0, -2.0, 0.5),
                    0.0,
                    Lens::Long(46.0),
                );
                let light = draw(&w, &still, None, &mut [], &[eye], &f, 0);
                develop(&light, &f, 0)
                    .save(dir.join(format!("park{a}.png")))
                    .expect("a picture");
            }
        }
        "plan" => {
            let parks = [shots::spec(), shots::big()].map(|s| Park::grow(&s));
            let mut fell = false;
            let person = Person::new(&PersonRecipe::woman(3, 1.70, 62.0)).expect("a person");
            let mut body = SkaterBody::new(&person).expect("a whole skeleton");
            for s in shots::all(&parks) {
                let take = Take::new(&parks[usize::from(s.big)], &s, body.scale);
                println!("{}\n{}", take.report(&s), take.jerks(&mut body));
                fell |= take.fell() && !s.is_study();
            }
            assert!(!fell, "somebody falls: move the shot");
        }
        "sheet" | "film" | "still" | "feet" | "slow" => {
            let parks = [shots::spec(), shots::big()].map(|s| Park::grow(&s));
            let list = shots::all(&parks);
            let quick = what == "sheet" && number(5, 0.0) > 0.0;
            let mut cast: Vec<Actor> = shots::cast()
                .into_iter()
                .map(|(n, c)| Actor::new(n, c, if quick { 1500 } else { 6000 }))
                .collect();
            eprintln!("people {:.1} s", clock.elapsed().as_secs_f32());
            let picked = |i: usize, s: &Shot| {
                let from = if what == "sheet" {
                    args.get(2..3)
                } else if ["still", "feet", "slow"].contains(&what) {
                    args.get(3..4)
                } else {
                    args.get(3..)
                }
                .unwrap_or(&[]);
                from.is_empty() && !s.is_study()
                    || from.iter().any(|a| *a == s.name || a.parse() == Ok(i))
            };
            // Only the parks that are ridden are built.
            let parks = parks.map(|park| {
                let big = park.shape.spec.gap > 0.0;
                let used = list
                    .iter()
                    .enumerate()
                    .any(|(i, s)| s.big == big && picked(i, s));
                used.then(|| {
                    let w = World::new(park, quick);
                    let still = Scene::new(&w.solids.iter().collect::<Vec<_>>(), w.placed.clone());
                    (w, still)
                })
            });
            eprintln!("parks {:.1} s", clock.elapsed().as_secs_f32());
            for (i, s) in list.iter().enumerate().filter(|(i, s)| picked(*i, s)) {
                let (w, still) = parks[usize::from(s.big)].as_ref().expect("a park");
                let actor = &mut cast[s.who];
                let mut take = Take::new(&w.park, s, actor.body.scale);
                if what == "feet" || what == "slow" {
                    take.view = shots::View::Feet;
                }
                if what == "slow" {
                    take.slow(5.0);
                }
                eprintln!("{}", take.report(s));
                if what == "film" {
                    let wide = number(2, 1280.0) as usize;
                    let f = Frame {
                        wide,
                        high: wide * 9 / 16,
                        samples: 6,
                    };
                    // Frames that are there already are kept: a stopped film goes on.
                    let name = |k: usize| dir.join(format!("{i:02}_{k:04}.png"));
                    let all = (take.seconds() * FPS).floor() as usize;
                    let left = (0..all).filter(|k| !name(*k).exists()).count();
                    let (began, mut drawn) = (std::time::Instant::now(), 0);
                    film(
                        w,
                        still,
                        actor,
                        &take,
                        1.0 / FPS,
                        |k, _| !name(k).exists(),
                        &f,
                        |k, p| {
                            // Under another name first: a picture is whole or not there.
                            let half = dir.join(format!("{i:02}_{k:04}.part"));
                            p.save_with_format(&half, image::ImageFormat::Png)
                                .and_then(|()| Ok(std::fs::rename(&half, name(k))?))
                                .expect("a picture");
                            drawn += 1;
                            if drawn == 4 || drawn % 20 == 0 || drawn == left {
                                let each = began.elapsed().as_secs_f32() / drawn as f32;
                                eprintln!(
                                    "{} {drawn} of {left}, {each:.1} s a frame, {:.0} min left",
                                    s.name,
                                    each * (left - drawn) as f32 / 60.0
                                );
                            }
                        },
                    );
                } else if ["still", "feet", "slow"].contains(&what) {
                    let wide = number(2, 1280.0) as usize;
                    let f = Frame {
                        wide,
                        high: wide * 9 / 16,
                        samples: 6,
                    };
                    let when: Vec<f32> = args[4..].iter().filter_map(|a| a.parse().ok()).collect();
                    film(
                        w,
                        still,
                        actor,
                        &take,
                        1.0 / FPS,
                        |_, t| when.iter().any(|s| (s - t).abs() < 0.5 / FPS),
                        &f,
                        |k, p| {
                            p.save(dir.join(format!("{}-{what}_{k:04}.png", s.name)))
                                .expect("a picture")
                        },
                    );
                } else {
                    let wide = number(4, 384.0) as usize;
                    let f = Frame {
                        wide,
                        high: wide * 9 / 16,
                        samples: 3,
                    };
                    let mut all = Vec::new();
                    film(
                        w,
                        still,
                        actor,
                        &take,
                        number(3, 0.1),
                        |_, _| true,
                        &f,
                        |_, p| all.push(p),
                    );
                    let across = (1920 / wide).max(1);
                    let mut sheet = image::RgbImage::new(
                        (across * f.wide) as u32,
                        (all.len().div_ceil(across) * f.high) as u32,
                    );
                    for (k, p) in all.iter().enumerate() {
                        image::imageops::replace(
                            &mut sheet,
                            p,
                            (k % across * f.wide) as i64,
                            (k / across * f.high) as i64,
                        );
                    }
                    sheet
                        .save(dir.join(format!("{}.png", s.name)))
                        .expect("a picture");
                }
                eprintln!("{} {:.1} s", s.name, clock.elapsed().as_secs_f32());
            }
        }
        _ => eprintln!("park | plan | sheet | film"),
    }
}
