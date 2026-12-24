// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Films people whose every move Instinct (`foreplay_motion`) works out in
//! code: no motion clips and no trained file. On the processor alone.
//!
//! ```sh
//! F="cargo run --release -p foreplay-skate --example instinct_film --"
//! $F list
//! $F sheet OUT SHOT [EVERY_S] [WIDTH]    # small pictures side by side
//! $F still OUT WIDTH SHOT SECOND..       # finished pictures
//! $F film OUT WIDTH [SHOT..]             # numbered frames; goes on where it stopped
//! ```

#[path = "../skate_film/camera.rs"]
mod camera;
#[path = "../skate_film/people.rs"]
#[allow(dead_code)]
mod people;
mod moves;
mod shots;
#[path = "../skate_film/trace.rs"]
mod trace;
#[allow(dead_code)]
mod world;

use bevy_math::{Quat, Vec2, Vec3};
use camera::Eye;
use moves::Shown;
use people::{Drawn, Skater, Stuff};
use shots::Take;
use std::path::Path;
use trace::{Placed, Scene, Solid};
use world::{World, spread};

pub const FPS: f32 = 30.0;
/// Share of a frame the shutter is open, and the moments drawn in it.
const SHUTTER: f32 = 0.45;
const MOMENTS: usize = 4;
/// Steps a second for the clothes: as far apart as two moments are.
const CLOTH: f32 = FPS * MOMENTS as f32 / SHUTTER;

/// Somebody or something of a take, ready to be drawn.
struct Cast {
    people: Vec<Skater>,
    /// Heads (eyes and hair, two each), then things held.
    rigid: Vec<Drawn>,
    solids: Vec<Solid>,
    /// Which person each rigid part goes with.
    of: Vec<usize>,
    soft: Vec<Solid>,
    bands: Vec<bool>,
    /// The skin's colour, bare where a cuff or a hem ends.
    skin: Vec<Vec<Vec3>>,
}

/// One moment: what is where.
struct Moment {
    soft: Vec<Drawn>,
    solids: Vec<Solid>,
    placed: Vec<Placed>,
    /// Middle of each person.
    mid: Vec<Vec3>,
}

/// The skin under the clothes is dyed like them, so nothing shines through. Near
/// cuffs and ankles that dye would peep out: there it is skin again.
fn bare(p: &Skater) -> Vec<Vec3> {
    let skin = p.person.pose(&foreplay_people::PoseSpec::rest()).expect("a rest pose");
    let d = p.draw(&skin).swap_remove(0);
    let c = p.colours();
    let dyed = |k: Vec3| [c.shirt, c.trousers, c.shoes].iter().any(|d| d.distance(k) < 0.004);
    let open: Vec<(Vec3, Vec3)> = d.at.iter().zip(&d.colour).filter(|(a, k)| !dyed(**k) && (a.x.abs() > 0.22 || a.y < 0.30)).map(|(a, k)| (*a, *k)).collect();
    let any = open.first().map_or(Vec3::new(0.45, 0.28, 0.20), |o| o.1);
    spread(d.at.len(), |i| {
        let (a, k) = (d.at[i], d.colour[i]);
        if !dyed(k) {
            return k;
        }
        if k.distance(c.shirt) < 0.004 && a.x.abs() > 0.22 {
            let near = open.iter().min_by(|x, y| x.0.distance_squared(a).total_cmp(&y.0.distance_squared(a)));
            return near.filter(|n| n.0.distance(a) < 0.075).map_or(k, |n| n.1);
        }
        if a.y < 0.24 && k.distance(c.trousers) < 0.004 { any } else { k }
    })
}

impl Cast {
    fn new(take: &mut Take) -> Self {
        let people = std::mem::take(&mut take.people);
        let (mut rigid, mut of) = (vec![], vec![]);
        for (i, p) in people.iter().enumerate() {
            rigid.extend(p.head.iter().cloned());
            of.extend([i, i]);
        }
        for (who, thing) in take.things.drain(..) {
            rigid.push(thing);
            of.push(who);
        }
        let solids = spread(rigid.len(), |i| Solid::new(&rigid[i].at, &rigid[i].tris));
        let skin = people.iter().map(bare).collect();
        Self { people, rigid, solids, of, soft: vec![], bands: take.bands.clone(), skin }
    }

    fn wear(&mut self, shown: &[Shown], dt: f32) -> Vec<Vec<[f32; 3]>> {
        std::thread::scope(|s| {
            let all: Vec<_> = self.people.iter_mut().zip(shown).map(|(p, m)| s.spawn(move || p.wear(&m.spec, dt))).collect();
            all.into_iter().map(|h| h.join().expect("a worker")).collect()
        })
    }

    /// `first`: where this moment's solids start in the scene's list.
    fn moment(&mut self, shown: &[Shown], dt: f32, first: usize) -> Moment {
        let skins = self.wear(shown, dt);
        let drawn = spread(self.people.len(), |i| {
            let mut all = self.people[i].draw(&skins[i]);
            all[0].colour.clone_from(&self.skin[i]);
            let c = self.people[i].colours();
            if !self.bands[i] {
                for d in all.iter_mut().filter(|d| d.stuff == Some(Stuff::Cloth) && d.colour.contains(&c.shirt)) {
                    d.colour.fill(c.shirt);
                }
            }
            // A shirt hangs outside the trousers and the arm, by a clear bit.
            for d in all.iter_mut().filter(|d| d.stuff == Some(Stuff::Cloth) && d.colour.contains(&c.shirt)) {
                for (p, n) in d.at.iter_mut().zip(&d.normal) {
                    *p += *n * 0.009;
                }
            }
            // Which shoe, and how high on it: the sole's edge is found per pixel.
            for d in all.iter_mut().filter(|d| d.stuff == Some(Stuff::Rubber)) {
                d.colour = self.people[i].soles().iter().map(|h| Vec3::new(*h, i as f32, -1.0)).collect();
            }
            all
        });
        let soft: Vec<Drawn> = drawn.into_iter().flatten().collect();
        if self.soft.is_empty() {
            self.soft = spread(soft.len(), |i| Solid::new(&soft[i].at, &soft[i].tris));
        } else {
            std::thread::scope(|sc| {
                for (s, d) in self.soft.iter_mut().zip(&soft) {
                    sc.spawn(move || s.moved(&d.at, &d.tris));
                }
            });
        }
        let mut placed = vec![];
        for i in 0..self.rigid.len() {
            let who = self.of[i];
            let m = &shown[who];
            let (at, turn) = if i < 2 * self.people.len() {
                self.people[who].head_at(m.skull.0, m.skull.1)
            } else if let Some(t) = m.thing {
                t
            } else {
                continue;
            };
            placed.push(Placed { solid: first + i, at, turn, scale: 1.0 });
        }
        let r = self.rigid.len();
        placed.extend((0..soft.len()).map(|i| Placed { solid: first + r + i, at: Vec3::ZERO, turn: Quat::IDENTITY, scale: 1.0 }));
        Moment { soft, solids: self.soft.clone(), placed, mid: shown.iter().map(|s| s.mid).collect() }
    }
}

struct Frame {
    wide: usize,
    high: usize,
    samples: usize,
}

/// What the samples of a pixel add up to. The shares of sun and sky are kept
/// apart so that they can be smoothed over neighbours of the same thing.
#[derive(Clone, Copy, Default)]
struct Pixel {
    always: Vec3,
    by_sun: Vec3,
    by_sky: Vec3,
    sun: f32,
    sky: f32,
    n: f32,
    took: f32,
    id: u32,
    far: f32,
    normal: Vec3,
}

fn draw(w: &World, still: &Scene, cast: &Cast, moments: &mut [Moment], eyes: &[Eye], f: &Frame, seed: usize) -> Vec<Vec3> {
    let base = w.solids.len();
    let rigid = cast.rigid.len();
    let ways = [Vec3::X, Vec3::NEG_X, Vec3::Y, Vec3::NEG_Y, Vec3::Z, Vec3::NEG_Z];
    let mut head_light = vec![[Vec3::ZERO; 6]; cast.people.len()];
    {
        // Light from all round, once a frame.
        let m = &moments[moments.len() / 2];
        let mut solids: Vec<&Solid> = w.solids.iter().collect();
        solids.extend(&cast.solids);
        solids.extend(&m.solids);
        let near = Scene::new(&solids, m.placed.clone());
        let light: Vec<Vec<Vec3>> = m.soft.iter().map(|d| w.ambient(d, Some((&near, &solids)))).collect();
        for (who, l) in head_light.iter_mut().enumerate() {
            let p = m.placed.iter().find(|p| p.solid == base + 2 * who).expect("a head");
            let at = p.at + p.turn * cast.rigid[2 * who].at[0];
            let probe = Drawn::new(Stuff::Hair, ways.iter().map(|d| at + *d * 0.12).collect(), ways.to_vec(), vec![Vec3::ONE; 6], vec![]);
            l.copy_from_slice(&w.ambient(&probe, None));
        }
        for m in moments.iter_mut() {
            for (d, l) in m.soft.iter_mut().zip(&light) {
                d.ambient.clone_from(l);
            }
        }
    }
    let about = |who: usize, n: Vec3| {
        let k = n * n;
        let pick = |i: usize, v: f32| head_light[who][if v >= 0.0 { i } else { i + 1 }];
        pick(0, n.x) * k.x + pick(2, n.y) * k.y + pick(4, n.z) * k.z
    };
    let scenes: Vec<(Vec<&Solid>, Scene)> = moments
        .iter()
        .map(|m| {
            let mut solids: Vec<&Solid> = w.solids.iter().collect();
            solids.extend(&cast.solids);
            solids.extend(&m.solids);
            let s = Scene::new(&solids, m.placed.clone());
            (solids, s)
        })
        .collect();
    let fixed: Vec<&Solid> = w.solids.iter().collect();
    let mids = &moments[moments.len() / 2].mid;
    let rows = spread(f.high, |y| {
        let mut row = Vec::with_capacity(f.wide);
        for x in 0..f.wide {
            let mut sum = Pixel::default();
            let mut kept: Option<(u32, world::Surface)> = None;
            // Two looks are enough where both meet the same still thing.
            let mut met = [u32::MAX; 2];
            for s in 0..f.samples {
                if s == 2 && f.samples == 4 && met[0] == met[1] && met[0] != u32::MAX - 1 && met[0] != u32::MAX {
                    break;
                }
                sum.took += 1.0;
                let g = |k: u32| {
                    let i = (s + seed * f.samples) as f32;
                    (pixel_noise(x as u32, y as u32, k) + i * [0.754_877_7, 0.569_840_3, 0.618_034, 0.362_345][k as usize % 4]).fract()
                };
                let t = if f.samples == 4 { [0, 2, 1, 3][s] % eyes.len() } else { s % eyes.len() };
                let eye = &eyes[t];
                // The same places in every pixel: edges come out clean, not dotted.
                let (sx, sy) = [(0.375, 0.125), (0.625, 0.875), (0.875, 0.375), (0.125, 0.625)][s % 4];
                let p = Vec2::new((x as f32 + sx) / f.wide as f32 * 2.0 - 1.0, 1.0 - (y as f32 + sy) / f.high as f32 * 2.0);
                let Some((dir, dim)) = eye.ray(p, f.wide as f32 / f.high as f32) else {
                    continue;
                };
                let px = eye.spread(f.high as f32);
                let (solids, sc) = &scenes[t];
                let near = sc.hit(solids, eye.at, dir, 400.0, false);
                let far = still.hit(&fixed, eye.at, dir, near.map_or(400.0, |h| h.t), false);
                let near = near.filter(|_| far.is_none());
                let sun = (w.light.sun + jitter(g(2), g(3)) * 0.0075).normalize();
                let mut put = |s: &world::Surface, sun: f32, sky: f32, h: f32, id: u32| {
                    // Haze.
                    let k = (-h * 0.0042).exp();
                    let air = w.light.sky(Vec3::new(dir.x, dir.y.abs() * 0.3 + 0.03, dir.z).normalize(), false) * 0.85 * (1.0 - k);
                    let shut = world::Surface { ambient: Vec3::ZERO, ..*s };
                    let none = w.shade(&shut, dir, 0.0);
                    let open = w.shade(s, dir, 0.0) - none;
                    let lit = w.shade(&shut, dir, 1.0) - none;
                    sum.always += ((none + s.glow) * k + air) * dim;
                    sum.by_sky += (open * k).min(Vec3::splat(8.0)) * dim;
                    sum.by_sun += (lit * k).min(Vec3::splat(12.0)) * dim;
                    sum.sun += sun;
                    sum.sky += sky;
                    if sum.n == 0.0 {
                        (sum.id, sum.far, sum.normal) = (id, h, s.normal);
                    }
                    sum.n += 1.0;
                };
                if s < 2 {
                    met[s] = if near.is_some() {
                        u32::MAX - 1
                    } else {
                        far.as_ref().map_or(u32::MAX - 2, |h| h.placed)
                    };
                }
                if let Some(h) = near {
                    let m = &moments[t];
                    let place = &m.placed[h.placed as usize];
                    let k = place.solid - base;
                    let d = if k < rigid { &cast.rigid[k] } else { &m.soft[k - rigid] };
                    let mut s = w.surface(d, place, &h, eye.at, dir, px * h.t);
                    if k < rigid {
                        s.ambient = about(cast.of[k], s.normal) * if k < 2 * cast.people.len() { 1.0 } else { 0.8 };
                    }
                    let lit = lit(&fixed, still, Some(&scenes[t]), &s, sun);
                    put(&s, lit, 1.0, h.t, 1_000_000 + h.placed);
                } else if let Some(h) = far {
                    let place = &still.placed[h.placed as usize];
                    let d = &w.drawn[place.solid];
                    let same = matches!(d.stuff, Some(Stuff::Ground));
                    let s = match kept.take() {
                        // The stone is looked at twice a pixel, for thin joints.
                        Some((id, k)) if s == 3 && same && id == h.placed && k.at.distance(eye.at + dir * h.t) < px * h.t * 6.0 => k,
                        _ => w.surface(d, place, &h, eye.at, dir, px * h.t),
                    };
                    // People take some of the sky away from the ground near by.
                    let mut open: f32 = 1.0;
                    if mids.iter().any(|m| m.distance_squared(s.at) < 2.2) {
                        open = 0.0;
                        for k in 0..2 {
                            let (a, b) = (g(2 + k) * std::f32::consts::TAU, g(k + 1).sqrt());
                            let q = Quat::from_rotation_arc(Vec3::Y, s.normal) * Vec3::new(b * a.cos(), (1.0 - b * b).sqrt(), b * a.sin());
                            open += if sc.hit(solids, s.at + s.normal * 0.003, q, 1.5, true).is_some() { 0.10 } else { 0.5 };
                        }
                    }
                    let close = mids.iter().any(|m| m.distance_squared(s.at) < 100.0);
                    let lit = lit(&fixed, still, close.then_some(&scenes[t]), &s, sun);
                    put(&s, lit, open, h.t, h.placed);
                    if same {
                        kept = Some((h.placed, s));
                    }
                } else {
                    let disc = w.light.sun_colour * 9.0 * dir.dot(w.light.sun).max(0.0).powi(4000);
                    sum.always += (w.light.sky(dir, true) + disc).min(Vec3::splat(12.0)) * dim;
                }
            }
            row.push(sum);
        }
        row
    });
    let all = rows.concat();
    spread(f.high, |y| {
        (0..f.wide)
            .map(|x| {
                let me = all[y * f.wide + x];
                let one = 1.0 / me.took.max(1.0);
                if me.n == 0.0 {
                    return me.always * one;
                }
                let (mut sun, mut sky, mut n) = (0.0, 0.0, 0.0);
                for dy in -3i32..=3 {
                    for dx in -3i32..=3 {
                        let (i, j) = (x as i32 + dx, y as i32 + dy);
                        if i < 0 || j < 0 || i >= f.wide as i32 || j >= f.high as i32 {
                            continue;
                        }
                        let p = &all[j as usize * f.wide + i as usize];
                        if p.id != me.id || p.n == 0.0 || (p.far - me.far).abs() > 0.03 * me.far {
                            continue;
                        }
                        let k = (-0.17 * (dx * dx + dy * dy) as f32).exp() * p.normal.dot(me.normal).max(0.0).powi(6);
                        sun += p.sun * k;
                        sky += p.sky * k;
                        n += p.n * k;
                    }
                }
                let n = n.max(1e-6);
                (me.always + me.by_sun * (sun / n) + me.by_sky * (sky / n)) * one
            })
            .collect::<Vec<_>>()
    })
    .concat()
}

fn lit(fixed: &[&Solid], still: &Scene, near: Option<&(Vec<&Solid>, Scene)>, s: &world::Surface, sun: Vec3) -> f32 {
    if s.normal.dot(sun) <= -0.2 && s.through < 0.5 {
        return 0.0;
    }
    let from = s.at + s.normal * 0.0025;
    if near.is_some_and(|n| n.1.hit(&n.0, from, sun, 30.0, true).is_some()) || still.hit(fixed, from, sun, 120.0, true).is_some() {
        0.0
    } else {
        1.0
    }
}

fn pixel_noise(x: u32, y: u32, k: u32) -> f32 {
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
                    s += from.get((i + k * axis).wrapping_sub(r * axis)).copied().unwrap_or(Vec3::ZERO);
                }
                *g = s / (2 * r + 1) as f32;
            }
        }
    }
    image::RgbImage::from_fn(f.wide as u32, f.high as u32, |x, y| {
        let c = light[y as usize * f.wide + x as usize];
        let g = glow[(y as usize / 4).min(h - 1) * w + (x as usize / 4).min(w - 1)];
        let c = (c + g * 0.14) * 0.72;
        let grey = c.dot(Vec3::new(0.25, 0.60, 0.15));
        let c = (c * 1.10 - grey * 0.10).max(Vec3::ZERO);
        let curve = |x: f32| (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
        let grain = (world::noise(Vec3::new(x as f32 * 0.9, y as f32 * 0.9, seed as f32 * 7.3)) - 0.5) * 0.020;
        image::Rgb([c.x, c.y, c.z].map(|v| {
            let v = curve(v * 0.80).clamp(0.0, 1.0);
            let v = if v <= 0.003_130_8 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
            ((v + grain * (1.0 - v)).clamp(0.0, 1.0) * 255.0 + 0.5) as u8
        }))
    })
}

fn film(w: &mut World, still: &Scene, cast: &mut Cast, take: &mut Take, every: f32, wanted: impl Fn(usize, f32) -> bool, f: &Frame, mut out: impl FnMut(usize, image::RgbImage)) {
    let first = w.solids.len();
    let frames = (take.seconds / every + 1e-3).floor() as usize;
    w.marks = take.marks.clone();
    // Clothes hang still before the first frame.
    let mut clock = take.warp(0.0);
    let rest = take.at(clock);
    for _ in 0..40 {
        cast.wear(&rest, 1.0 / 60.0);
    }
    for i in 0..frames {
        let start = i as f32 * every;
        if !wanted(i, start) {
            continue;
        }
        let (mut moments, mut eyes) = (vec![], vec![]);
        for k in 0..MOMENTS {
            let film_s = start + SHUTTER / FPS * k as f32 / MOMENTS as f32;
            let t = take.warp(film_s);
            // Gaps let the clothes run through what happens between, always in
            // steps of one length: cloth that takes a short step and then a
            // long one shakes itself to rags.
            let n = ((t - clock) * CLOTH - 0.01).ceil().max(1.0);
            let step = (t - clock) / n;
            for _ in 1..n as usize {
                clock += step;
                let between = take.at(clock);
                cast.wear(&between, step);
            }
            let shown = take.at(t);
            moments.push(cast.moment(&shown, (t - clock).max(1e-4), first));
            clock = t;
            eyes.push((take.eye)(film_s));
        }
        w.now = take.warp(start);
        w.shoes = cast.people.iter().map(|p| p.colours().shoes).collect();
        let light = draw(w, still, cast, &mut moments, &eyes, f, i);
        out(i, develop(&light, f, i));
    }
}

/// How far each shoe is above the stone, cm, ten times a second.
fn feet(w: &World, cast: &mut Cast, take: &mut Take) {
    let mut low: Vec<Vec<f32>> = vec![];
    for i in 0..(take.seconds * 60.0) as usize {
        let shown = take.at(i as f32 / 60.0);
        let m = cast.moment(&shown, 1.0 / 60.0, 0);
        let mut row = vec![];
        for d in m.soft.iter().filter(|d| d.stuff == Some(Stuff::Rubber)) {
            let mut root: Vec<usize> = (0..d.at.len()).collect();
            fn top(r: &mut [usize], mut i: usize) -> usize {
                while r[i] != i {
                    r[i] = r[r[i]];
                    i = r[i];
                }
                i
            }
            for t in &d.tris {
                let a = top(&mut root, t[0] as usize);
                for k in 1..3 {
                    let b = top(&mut root, t[k] as usize);
                    root[b] = a;
                }
            }
            let mut found: std::collections::BTreeMap<usize, (f32, usize)> = std::collections::BTreeMap::new();
            for (v, p) in d.at.iter().enumerate() {
                let r = top(&mut root, v);
                let e = found.entry(r).or_insert((f32::MAX, 0));
                e.0 = e.0.min(p.y - w.shape.base(Vec2::new(p.x, p.z)));
                e.1 += 1;
            }
            row.extend(found.values().filter(|e| e.1 > 60).map(|e| e.0 * 100.0));
        }
        if i % 6 == 0 {
            println!("{:.1}: {}", i as f32 / 60.0, row.iter().map(|h| format!("{h:5.1}")).collect::<Vec<_>>().join(" "));
        }
        low.push(row);
    }
    for k in 0..low.iter().map(Vec::len).min().unwrap_or(0) {
        let mut v: Vec<f32> = low.iter().map(|r| r[k]).collect();
        v.sort_by(f32::total_cmp);
        println!("shoe {k}: least {:.1}, a tenth under {:.1}, middle {:.1}", v[0], v[v.len() / 10], v[v.len() / 2]);
    }
}

/// Things to stand on the walk, from a text file: `v` place, normal and colour
/// (nine numbers), `f` three corners from nought, `o` starts another thing.
fn props(path: &Path) -> Vec<Drawn> {
    let text = std::fs::read_to_string(path).expect("a file of props");
    let mut all: Vec<Drawn> = vec![];
    for line in text.lines() {
        let mut w = line.split_ascii_whitespace();
        let kind = w.next().unwrap_or("");
        if kind == "o" {
            all.push(Drawn::new(Stuff::Paint, vec![], vec![], vec![], vec![]));
            continue;
        }
        let Some(d) = all.last_mut() else { continue };
        let n: Vec<f32> = w.filter_map(|x| x.parse().ok()).collect();
        match (kind, n.len()) {
            ("v", 9) => {
                d.at.push(Vec3::new(n[0], n[1], n[2]));
                d.normal.push(Vec3::new(n[3], n[4], n[5]));
                d.colour.push(Vec3::new(n[6], n[7], n[8]));
            }
            ("f", 3) => d.tris.push([n[0] as u32, n[1] as u32, n[2] as u32]),
            _ => {}
        }
    }
    all
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let what = args.first().map_or("", String::as_str);
    let dir = Path::new(args.get(1).map_or("out", String::as_str));
    let number = |i: usize, or: f32| args.get(i).and_then(|a| a.parse::<f32>().ok()).unwrap_or(or);
    let clock = std::time::Instant::now();
    if what == "list" {
        for n in shots::ALL {
            let t = Take::new(n).expect("a shot");
            println!("{n}: {}", t.report);
            let down: Vec<String> = t.marks.iter().filter_map(|m| if let world::Mark::Print { born, .. } = m { Some(format!("{born:.3}")) } else { None }).collect();
            if !down.is_empty() {
                println!("  feet land at {}", down.join(" "));
            }
        }
        return;
    }
    let names: Vec<String> = match what {
        "sheet" => vec![args[2].clone()],
        "still" => vec![args[3].clone()],
        "feet" => vec![args[2].clone()],
        "film" if args.len() > 3 => args[3..].to_vec(),
        "film" => shots::ALL.iter().map(|s| (*s).to_string()).collect(),
        _ => {
            eprintln!("list | sheet | still | film");
            return;
        }
    };
    std::fs::create_dir_all(dir).expect("a folder to write to");
    let quick = matches!(what, "sheet" | "feet");
    let mut w = World::new(quick, std::env::var("INSTINCT_PROPS").map(|p| props(Path::new(&p))).unwrap_or_default());
    let still = Scene::new(&w.solids.iter().collect::<Vec<_>>(), w.placed.clone());
    eprintln!("the walk {:.1} s", clock.elapsed().as_secs_f32());
    for name in names {
        // `name:seconds` stops early.
        let (name, short) = name.split_once(':').map_or((name.clone(), f32::MAX), |(n, s)| (n.to_string(), s.parse().expect("seconds")));
        let mut take = Take::new(&name).expect("a shot of that name");
        take.seconds = take.seconds.min(short);
        eprintln!("{name}: {}", take.report);
        let mut cast = Cast::new(&mut take);
        let wide = number(if quick { 4 } else { 2 }, if quick { 384.0 } else { 1280.0 }) as usize;
        let f = Frame { wide, high: wide * 9 / 16, samples: if quick { 2 } else { MOMENTS } };
        match what {
            "feet" => feet(&w, &mut cast, &mut take),
            "sheet" => {
                let mut all = vec![];
                film(&mut w, &still, &mut cast, &mut take, number(3, 0.25), |_, _| true, &f, |_, p| all.push(p));
                let across = (1920 / wide).max(1);
                let mut sheet = image::RgbImage::new((across * f.wide) as u32, (all.len().div_ceil(across) * f.high) as u32);
                for (k, p) in all.iter().enumerate() {
                    image::imageops::replace(&mut sheet, p, (k % across * f.wide) as i64, (k / across * f.high) as i64);
                }
                sheet.save(dir.join(format!("{name}.png"))).expect("a picture");
            }
            "still" => {
                let when: Vec<f32> = args[4..].iter().filter_map(|a| a.parse().ok()).collect();
                film(&mut w, &still, &mut cast, &mut take, 1.0 / FPS, |_, t| when.iter().any(|s| (s - t).abs() < 0.5 / FPS), &f, |k, p| {
                    p.save(dir.join(format!("{name}_{k:04}.png"))).expect("a picture");
                });
            }
            _ => {
                let file = |k: usize| dir.join(format!("{name}_{k:04}.png"));
                let left = (0..(take.seconds * FPS + 0.01) as usize).filter(|k| !file(*k).exists()).count();
                let (began, mut drawn) = (std::time::Instant::now(), 0);
                film(&mut w, &still, &mut cast, &mut take, 1.0 / FPS, |k, _| !file(k).exists(), &f, |k, p| {
                    // Under another name first: a picture is whole or not there.
                    let half = dir.join(format!("{name}_{k:04}.part"));
                    p.save_with_format(&half, image::ImageFormat::Png).and_then(|()| Ok(std::fs::rename(&half, file(k))?)).expect("a picture");
                    drawn += 1;
                    if drawn == 4 || drawn % 20 == 0 || drawn == left {
                        let each = began.elapsed().as_secs_f32() / drawn as f32;
                        eprintln!("{name} {drawn} of {left}, {each:.1} s a frame, {:.0} min left", each * (left - drawn) as f32 / 60.0);
                    }
                });
            }
        }
        eprintln!("{name} {:.1} s", clock.elapsed().as_secs_f32());
    }
}
