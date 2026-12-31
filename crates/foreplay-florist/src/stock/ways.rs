// SPDX-License-Identifier: MPL-2.0
//! What follows a line: roads and trails, walls of field stones, fences.

use super::{Stock, bar, card, chance, mix, painted, shade};
use crate::map::wave;
use bevy_math::{Vec2, Vec3};
use foreplay_bouquet::{Ask, Draw, Family, Grown, Habits, LandChange, Lod, Matter, OnLine, Part, Seat, Setting, Shelf, Skin, Vertex, grain};
use foreplay_quarry::{Lithology, StoneSpec, quarry};
use std::sync::Arc;

pub fn put(shelf: &mut Shelf) {
    shelf.add(road("asphalt", "Paved road", "street asphalt highway car", Top::Asphalt, 7.0));
    shelf.add(road("dirt", "Dirt road", "track farm mud country", Top::Dirt, 3.6));
    shelf.add(road("trail", "Footpath", "trail walk hike bike", Top::Trail, 1.2));
    shelf.add(wall());
    shelf.add(fence());
}

fn habits() -> Habits {
    Habits { draws: &[Draw::Line], on_line: OnLine::Along, rank: 900, variants: 1, slope: [0.0, 90.0], depth: [f32::NEG_INFINITY, f32::INFINITY], ..Habits::default() }
}

/// Along the line: place, way to the right, and metres from the start.
struct Track {
    at: Vec<Vec3>,
    right: Vec<Vec2>,
    along: Vec<f32>,
}

/// Evenly spaced stations every `step` metres.
fn track(line: &[Vec3], step: f32) -> Option<Track> {
    let mut at = vec![*line.first()?];
    let mut left = step;
    for w in line.windows(2) {
        let long = Vec2::new(w[1].x - w[0].x, w[1].z - w[0].z).length();
        let mut t = left;
        while t <= long {
            at.push(w[0].lerp(w[1], t / long));
            t += step;
        }
        left = t - long;
    }
    if at.len() < 3 {
        return None;
    }
    let n = at.len();
    let right = (0..n)
        .map(|i| {
            let d = at[(i + 1).min(n - 1)] - at[i.saturating_sub(1)];
            Vec2::new(-d.z, d.x).normalize_or(Vec2::X)
        })
        .collect();
    let along = (0..n).map(|i| i as f32 * step).collect();
    Some(Track { at, right, along })
}

#[derive(Clone, Copy, PartialEq)]
enum Top {
    Asphalt,
    Dirt,
    Trail,
}

const LINES: &[(&str, &str)] = &[("none", "None"), ("middle", "Middle"), ("all", "Middle and sides")];

fn road(id: &str, name: &str, words: &str, top: Top, usual: f32) -> Stock {
    let mut settings = vec![
        Setting::dial("wide", "Width", "how wide it is", [usual * 0.4, usual * 3.0], usual, "m").front(),
        Setting::colour("colour", "Colour", "any colour for its surface"),
        Setting::dial("even", "Ups and downs", "0 follows every bump, 1 runs smoothly through them", [0.0, 1.0], if top == Top::Asphalt { 0.8 } else { 0.35 }, "").front(),
        Setting::dial("worn", "Worn", "from new to full of holes and ruts", [0.0, 1.0], if top == Top::Asphalt { 0.3 } else { 0.5 }, "").front(),
    ];
    if top == Top::Asphalt {
        settings.push(Setting::choice("lines", "Painted lines", "the lines on the road", LINES, "all").front());
    }
    Stock {
        card: card(format!("way.{id}"), name, Family::Ways, format!("road {words}")),
        settings,
        habits: Box::new(|_, _| habits()),
        grow: Box::new(move |ask, of| lay(ask, of, top)),
    }
}

/// A road: the land is evened out under it, and its surface is a sheet of its own, fine enough
/// for ruts, patches and crumbled edges.
fn lay(ask: &Ask<'_>, of: &[Setting], top: Top) -> Result<Grown, String> {
    let n = |k| ask.settings.number(of, k);
    let ground = ask.ground.ok_or("Draw it on a map")?;
    let (half, even, worn) = (n("wide") * 0.5, n("even"), n("worn"));
    let step = if ask.draft { 1.0 } else { 0.4 };
    let Some(t) = track(ask.line, step) else { return Ok(Grown::default()) };
    let count = t.at.len();
    let s = (ask.seed % 997) as f32 * 0.37;
    // its height: the ground, evened over a stretch that grows with the dial
    let reach = ((2.0 + even * 38.0) / step) as usize;
    let mut sum = vec![0.0f64; count + 1];
    for (i, p) in t.at.iter().enumerate() {
        sum[i + 1] = sum[i] + f64::from(ground.height(p.x, p.z));
    }
    let run = |sum: &[f64], i: usize| {
        let r = reach.min(i).min(count - 1 - i);
        ((sum[i + r + 1] - sum[i - r]) / (2 * r + 1) as f64) as f32
    };
    let once: Vec<f32> = (0..count).map(|i| run(&sum, i)).collect();
    let mut sum = vec![0.0f64; count + 1];
    for (i, h) in once.iter().enumerate() {
        sum[i + 1] = sum[i] + f64::from(*h);
    }
    let level: Vec<f32> = (0..count).map(|i| run(&sum, i)).collect();
    // the shape across: crown, ruts, holes
    let shape = |x: f32, a: f32| {
        let q = x / half;
        let swell = 0.05 * wave(a * 0.11 + s, x * 0.2) + 0.012 * wave(a * 0.9, x * 0.8 + s);
        let holes = (wave(a * 0.31 + s, x * 0.55) * wave(a * 0.23, x * 0.7 - s) - 0.42).max(0.0) * worn;
        match top {
            Top::Asphalt => 0.02 * half * (1.0 - q * q) + 0.35 * swell - holes * 0.10,
            Top::Dirt => {
                let rut = |c: f32| (-((x - c - 0.09 * wave(a * 0.13, c + s)) / 0.24).powi(2)).exp();
                0.05 * (1.0 - q * q) - (rut(-0.78) + rut(0.78)) * (0.05 + 0.13 * worn) + swell - holes * 0.22
            }
            Top::Trail => 1.3 * swell - 0.07 * (1.0 - q * q) - holes * 0.08,
        }
    };
    // the land under it, a little lower than its sheet, with a bank on both sides
    let bank = (half * 0.9).clamp(1.0, 6.0) + 2.0 * even;
    let lo = t.at.iter().map(|p| Vec2::new(p.x, p.z)).fold(Vec2::INFINITY, Vec2::min) - half - bank - 1.0;
    let hi = t.at.iter().map(|p| Vec2::new(p.x, p.z)).fold(Vec2::NEG_INFINITY, Vec2::max) + half + bank + 1.0;
    let cell = ((hi - lo).max_element() / 1400.0).max(0.4);
    let size = ((hi - lo) / cell).ceil().as_uvec2() + 2;
    let (width, depth) = (size.x as usize, size.y as usize);
    let mut near = vec![(f32::MAX, 0.0f32, 0.0f32); width * depth];
    let r = half + bank;
    let every = ((cell * 0.8 / step) as usize).max(1);
    for i in (0..count).step_by(every) {
        let p = Vec2::new(t.at[i].x, t.at[i].z);
        let (a, b) = (((p - r - lo) / cell).floor().max(Vec2::ZERO).as_uvec2(), ((p + r - lo) / cell).ceil().as_uvec2().min(size - 1));
        for z in a.y..=b.y {
            for x in a.x..=b.x {
                let q = lo + Vec2::new(x as f32, z as f32) * cell;
                let d = q.distance(p);
                let c = &mut near[z as usize * width + x as usize];
                if d < c.0 {
                    *c = (d, level[i], t.along[i]);
                }
            }
        }
    }
    let mut height = Vec::with_capacity(near.len());
    let mut matter = Vec::with_capacity(near.len());
    for (d, h, a) in near {
        let share = 1.0 - ((d - half - 0.3) / bank).clamp(0.0, 1.0);
        // hidden under the sheet, and level with it at the edge
        let under = 0.16 * (1.0 - (d / (half * 0.82)).clamp(0.0, 1.0));
        height.push([h - under, share * share * (3.0 - 2.0 * share)]);
        matter.push((d < half + 0.22 * wave(a * 0.6, s)).then_some(Matter::Way));
    }
    let verge = match top {
        Top::Asphalt => [0.13, 0.11, 0.085],
        _ => [0.20, 0.145, 0.095],
    };
    let land = LandChange { width, depth, origin_xz: lo.into(), cell, height, matter, colour: Some(verge) };

    let strips = if ask.draft { 10 } else { ((half * 2.0 / 0.16) as usize).clamp(8, 90) };
    let lines = if top == Top::Asphalt { ask.settings.choice(of, "lines") } else { String::new() };
    let paint = [0.62, 0.60, 0.54];
    let part = |keep: usize, thin: usize| {
        let stations: Vec<usize> = (0..count).step_by(keep).chain([count - 1]).collect();
        let strips = (strips / thin).max(4);
        let mut l = Lod::default();
        let point = |i: usize, k: usize| {
            let x = (k as f32 / strips as f32 * 2.0 - 1.0) * half;
            let a = t.along[i];
            // the edge crumbles in and out, and dives under the grass
            let end = k == 0 || k == strips;
            let crumble = 1.0 + (0.05 + 0.09 * worn) * wave(a * 0.9 + s, x) * f32::from(u8::from(x.abs() > half * 0.7));
            let p = Vec2::new(t.at[i].x, t.at[i].z) + t.right[i] * x * crumble;
            let fade = (i.min(count - 1 - i) as f32 * step / 1.5).min(1.0);
            Vec3::new(p.x, level[i] + shape(x, a) * fade + if end { -0.12 } else { 0.035 * fade - 0.05 * (1.0 - fade) }, p.y)
        };
        for (j, &i) in stations.iter().enumerate() {
            for k in 0..=strips {
                let p = point(i, k);
                let x = (k as f32 / strips as f32 * 2.0 - 1.0) * half;
                let a = t.along[i];
                let blotch = 1.0 + 0.16 * wave(a * 0.19, x * 0.5 + s) + 0.08 * wave(a * 1.7, x * 1.9);
                let low = (-shape(x, a) * 5.0).clamp(0.0, 1.0);
                let c = match top {
                    Top::Asphalt => {
                        // wheels polish two tracks a lane; a patch here and there is newer
                        let patch = f32::from(u8::from(wave(a * 0.05 + s, (x * 0.4).floor()) > 1.0 - 0.6 * worn));
                        shade(mix([0.060, 0.060, 0.062], [0.026, 0.026, 0.028], patch), blotch)
                    }
                    _ => shade(mix([0.27, 0.20, 0.13], [0.15, 0.10, 0.062], low), blotch),
                };
                l.vertices.push(painted(p, Vec3::Y, c));
                if j > 0 && k > 0 {
                    let q = l.vertices.len() as u32 - 1;
                    let row = strips as u32 + 1;
                    l.indices.extend([q - row - 1, q - 1, q, q - row - 1, q, q - row]);
                }
            }
        }
        smooth(&mut l);
        l
    };
    let lods = vec![part(1, 1), part(4, 3), part(14, 8)];
    let g = if top == Top::Asphalt { grain::ASPHALT } else { grain::EARTH };
    let mut parts = vec![Part::once(lods, Skin { rough: 0.9, ..Skin::new(Skin::PAINT, g).dyed("colour") })];
    if top == Top::Asphalt && lines != "none" {
        let mut l = Lod::default();
        let mut stripe = |x: f32, from: usize, to: usize| {
            let first = l.vertices.len() as u32;
            for (i, &lvl) in level.iter().enumerate().take(to + 1).skip(from) {
                for (k, side) in [-0.06f32, 0.06].into_iter().enumerate() {
                    let q = Vec2::new(t.at[i].x, t.at[i].z) + t.right[i] * (x + side);
                    let gone = worn * 0.6 * (0.5 + 0.5 * wave(t.along[i] * 2.3, x + s));
                    let y = lvl + shape(x + side, t.along[i]) + 0.047;
                    l.vertices.push(painted(Vec3::new(q.x, y, q.y), Vec3::Y, mix(paint, [0.07, 0.07, 0.072], gone)));
                    if i > from && k == 1 {
                        let q = l.vertices.len() as u32 - 1;
                        l.indices.extend([q - 3, q - 1, q, q - 3, q, q - 2]);
                    }
                }
            }
            debug_assert!(first < l.vertices.len() as u32);
        };
        let (dash, gap) = ((3.0 / step) as usize, (9.0 / step) as usize);
        let inset = (2.0 / step) as usize;
        let mut i = inset;
        while i + dash + inset < count {
            stripe(0.0, i, i + dash);
            i += gap;
        }
        if lines == "all" && count > 2 * inset + 2 {
            stripe(half - 0.32, inset, count - 1 - inset);
            stripe(0.32 - half, inset, count - 1 - inset);
        }
        smooth(&mut l);
        if !l.indices.is_empty() {
            parts.push(Part::once(vec![l], Skin { rough: 0.7, ..Skin::new(Skin::PAINT, grain::PLAIN) }));
        }
    }
    let mut g = Grown::of(parts, 0.0);
    g.land = Some(Arc::new(land));
    Ok(g)
}

/// Normals from the triangles; they all look up.
fn smooth(l: &mut Lod) {
    let mut n = vec![Vec3::ZERO; l.vertices.len()];
    for t in l.indices.chunks_exact_mut(3) {
        let p = [t[0], t[1], t[2]].map(|i| Vec3::from(l.vertices[i as usize].pos));
        let mut c = (p[1] - p[0]).cross(p[2] - p[0]);
        if c.y < 0.0 {
            t.swap(1, 2);
            c = -c;
        }
        t.iter().for_each(|i| n[*i as usize] += c);
    }
    for (v, n) in l.vertices.iter_mut().zip(n) {
        v.normal = n.normalize_or(Vec3::Y).into();
    }
}

const STONES: &[(&str, &str)] = &[("limestone", "Limestone"), ("granite", "Granite"), ("sandstone", "Sandstone"), ("slate", "Slate"), ("basalt", "Basalt"), ("gneiss", "Gneiss")];

/// A dry stone wall: real stones, laid in courses that follow the land.
fn wall() -> Stock {
    Stock {
        card: card("way.stone_wall", "Stone wall", Family::Ways, "fence dry field garden rock"),
        settings: vec![
            Setting::dial("height", "Height", "how high it is", [0.3, 4.0], 1.1, "m").front(),
            Setting::dial("stone", "Stone size", "how large each stone is", [0.15, 0.9], 0.36, "m").front(),
            Setting::choice("kind", "Stone", "what it is built of", STONES, "limestone").front(),
            Setting::colour("colour", "Colour", "any colour for the stones"),
            Setting::dial("ruin", "Fallen", "from freshly built to tumbled down", [0.0, 1.0], 0.15, ""),
        ],
        habits: Box::new(|_, _| habits()),
        grow: Box::new(|ask, of| {
            let n = |k| ask.settings.number(of, k);
            let ground = ask.ground.ok_or("Draw it on a map")?;
            let (tall, big, ruin) = (n("height"), n("stone"), n("ruin"));
            let Some(t) = track(ask.line, big * 0.5) else { return Ok(Grown::default()) };
            let kind = Lithology::ALL[STONES_AT.iter().position(|k| *k == ask.settings.choice(of, "kind")).unwrap_or(0)];
            let mut parts = Vec::new();
            for k in 0..if ask.draft { 3u64 } else { 9 } {
                let flat = 0.42 + 0.25 * chance(k as u32, ask.seed);
                let size = Vec3::new(big * (0.9 + 0.5 * chance(k as u32 + 20, ask.seed)), big * flat, big * 0.95);
                let spec = StoneSpec { cells: if ask.draft { 26 } else { 48 }, buried: 0.0, wear: 0.35, cracks: 0, ..StoneSpec::new(kind, size, ask.seed ^ (k * 77)) };
                let rock = quarry(&spec)?;
                let lods = rock
                    .lods
                    .iter()
                    .map(|l| Lod { vertices: l.vertices.iter().map(|v| Vertex { pos: v.pos, normal: v.normal, uv: v.uv, aux: v.aux }).collect(), indices: l.indices.clone() })
                    .collect();
                parts.push(Part { lods, skin: Skin::new("rock", kind as u32).dyed("colour"), two_sided: false, seats: Vec::new() });
            }
            let course = big * 0.46;
            let rows = (tall / course).round().max(1.0) as usize;
            let mut i = 0u32;
            for side in [-1.0f32, 1.0] {
                for r in 0..rows {
                    // half a stone further in each course, so that no joint runs through
                    let mut a = if r % 2 == 0 { 0.0 } else { big * 0.55 };
                    let end = *t.along.last().unwrap_or(&0.0);
                    while a < end {
                        i += 1;
                        let c = |k: u32| chance(i * 7 + k, ask.seed);
                        let long = big * (0.9 + 0.35 * c(0));
                        let at = (a / (big * 0.5)) as usize;
                        a += long;
                        let gap = 0.5 + 0.5 * wave(a * 0.35, ask.seed as f32 % 13.0);
                        if at >= t.at.len() || (r as f32 + 1.0) / rows as f32 > 1.0 - ruin * gap * 0.9 {
                            continue;
                        }
                        // it leans in towards the top
                        let out = side * big * (0.50 - 0.16 * r as f32 / rows as f32);
                        let q = Vec2::new(t.at[at].x, t.at[at].z) + t.right[at] * out;
                        let y = ground.height(t.at[at].x, t.at[at].z).min(ground.height(q.x, q.y)) - 0.10 + r as f32 * course;
                        let way = Vec3::new(t.right[at].y, 0.0, -t.right[at].x);
                        let turn = bevy_math::Quat::from_rotation_y((-way.z).atan2(way.x) + (c(1) - 0.5) * 0.22 + if c(2) > 0.5 { std::f32::consts::PI } else { 0.0 })
                            * bevy_math::Quat::from_rotation_x((c(3) - 0.5) * 0.16)
                            * bevy_math::Quat::from_rotation_z((c(4) - 0.5) * 0.14);
                        let m = bevy_math::Mat3::from_quat(turn) * (0.92 + 0.22 * c(5));
                        let p = Vec3::new(q.x, y + (c(6) - 0.5) * 0.03, q.y);
                        let seat = Seat { m: [0, 1, 2].map(|k| [m.x_axis[k], m.y_axis[k], m.z_axis[k], p[k]]), seed: i, tint: (c(7) - 0.5) * 0.2 };
                        let which = (c(8) * parts.len() as f32) as usize % parts.len();
                        parts[which].seats.push(seat);
                    }
                }
            }
            parts.retain(|p| !p.seats.is_empty());
            Ok(Grown::of(parts, 0.0))
        }),
    }
}

const STONES_AT: [&str; 6] = ["granite", "sandstone", "limestone", "basalt", "slate", "gneiss"];

fn fence() -> Stock {
    Stock {
        card: card("way.fence", "Wooden fence", Family::Ways, "rails farm garden post"),
        settings: vec![
            Setting::dial("height", "Height", "how high it is", [0.4, 3.0], 1.2, "m").front(),
            Setting::count("rails", "Rails", "how many bars it has", [1, 7], 3).front(),
            Setting::colour("colour", "Colour", "any colour for the wood"),
            Setting::dial("gap", "Post distance", "metres from post to post", [1.0, 5.0], 2.6, "m"),
            Setting::dial("old", "Old", "from new and straight to grey and crooked", [0.0, 1.0], 0.5, ""),
        ],
        habits: Box::new(|_, _| habits()),
        grow: Box::new(|ask, of| {
            let n = |k| ask.settings.number(of, k);
            let ground = ask.ground.ok_or("Draw it on a map")?;
            let (tall, old) = (n("height"), n("old"));
            let Some(t) = track(ask.line, n("gap")) else { return Ok(Grown::default()) };
            let wood = |k: u64| {
                let tone = 0.8 + 0.4 * chance(k as u32, ask.seed);
                move |t: f32, _: f32| shade(mix([0.30, 0.18, 0.09], [0.24, 0.225, 0.20], old), tone * (0.86 + 0.28 * (t * 19.0).sin().abs()))
            };
            let posts: Vec<(Vec3, Vec3)> = t
                .at
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let c = |k| chance(i as u32 * 5 + k, ask.seed) - 0.5;
                    let lean = Vec3::new(c(0), 0.0, c(1)) * 0.16 * old;
                    let foot = Vec3::new(p.x, ground.height(p.x, p.z), p.z);
                    (foot, (Vec3::Y + lean) * (tall * 1.06 + c(2) * 0.12 * old))
                })
                .collect();
            let level = |sides: u32, bits: usize| {
                let mut l = Lod::default();
                for (i, (foot, up)) in posts.iter().enumerate() {
                    let line: Vec<_> = (0..=bits).map(|k| (*foot + *up * (k as f32 / bits as f32 * 1.35 - 0.35), 0.075 - 0.012 * k as f32 / bits as f32)).collect();
                    bar(&mut l, &line, sides, ask.seed ^ i as u64, wood(i as u64));
                }
                let rails = n("rails") as usize;
                for (i, w) in posts.windows(2).enumerate() {
                    for r in 0..rails {
                        let c = |k: usize| chance((i * 31 + r * 7 + k) as u32, ask.seed ^ 9) - 0.5;
                        let h = (r as f32 + 0.75) / (rails as f32 + 0.35);
                        let (a, b) = (w[0].0 + w[0].1 * (h + 0.04 * c(0) * old), w[1].0 + w[1].1 * (h + 0.04 * c(1) * old));
                        let way = (b - a).normalize_or(Vec3::X);
                        let sag = 0.05 * old * (0.6 + c(2));
                        let line: Vec<_> = (0..=bits)
                            .map(|k| {
                                let t = k as f32 / bits as f32;
                                let bow = (t * std::f32::consts::PI).sin();
                                (a - way * 0.09 + (b - a + way * 0.18) * t - Vec3::Y * sag * bow + way.cross(Vec3::Y) * 0.05 * c(3) * bow, 0.042 + 0.01 * c(4))
                            })
                            .collect();
                        bar(&mut l, &line, sides, ask.seed ^ (i * 101 + r) as u64, wood((i * 9 + r) as u64 + 1000));
                    }
                }
                l
            };
            let lods = if ask.draft { vec![level(6, 3), level(3, 1)] } else { vec![level(12, 8), level(7, 4), level(4, 1)] };
            Ok(Grown::of(vec![Part::once(lods, Skin { rough: 0.9, ..Skin::new(Skin::PAINT, grain::WOOD).dyed("colour") })], 0.0))
        }),
    }
}
