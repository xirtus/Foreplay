// SPDX-License-Identifier: MPL-2.0
//! Land that is pushed up, dug out, levelled or covered.

use super::{Stock, card};
use crate::map::wave;
use bevy_math::{Vec2, Vec3};
use foreplay_bouquet::{Ask, Draw, Family, Ground, Grown, Habits, LandChange, Matter, Setting, Shape, Shelf};
use std::sync::Arc;

pub fn put(shelf: &mut Shelf) {
    let edge = || Setting::dial("edge", "Soft edge", "how gently it runs out into the land around it", [0.5, 60.0], 12.0, "m").front();
    let rough = |usual| Setting::dial("rough", "Bumps", "from smooth to rugged", [0.0, 1.0], usual, "").front();
    shelf.add(land(
        "hill",
        "Hill",
        "raise mound mountain",
        vec![Setting::dial("height", "Height", "how high it rises", [0.5, 120.0], 12.0, "m").front(), edge(), rough(0.35)],
        |ask, of, _, p, inside| {
            let n = |k| ask.settings.number(of, k);
            let s = seed(ask);
            let t = smooth(inside / n("edge").max(inside_most(ask) * 0.75));
            let bumps = 1.0 + n("rough") * (0.45 * wave(p.x * 0.045 + s, p.y * 0.045) + 0.18 * wave(p.x * 0.13, p.y * 0.13 + s));
            Some((None, n("height") * t * bumps, 1.0))
        },
    ));
    shelf.add(land(
        "mountain",
        "Rocky mountain",
        "peak ridge raise cliff",
        vec![Setting::dial("height", "Height", "how high it rises", [5.0, 300.0], 55.0, "m").front(), rough(0.7)],
        |ask, of, _, p, inside| {
            let n = |k| ask.settings.number(of, k);
            let s = seed(ask);
            let most = inside_most(ask).max(1.0);
            let t = (inside / most).clamp(0.0, 1.0).powf(1.25);
            // ridges: folded waves, finer ones on the flanks of the larger
            let (mut ridge, mut a, mut f, mut on) = (0.0, 0.5, 3.2 / most, 1.0);
            for k in 0..5 {
                let r = 1.0 - wave(p.x * f + s + k as f32 * 7.3, p.y * f - s).abs();
                ridge += r * r * a * on;
                on = r;
                a *= 0.5;
                f *= 2.1;
            }
            Some((None, n("height") * t * (1.0 - n("rough") * 0.75 + n("rough") * 1.25 * ridge), 1.0))
        },
    ));
    shelf.add(land(
        "dig",
        "Hollow",
        "dig hole pond valley lower",
        vec![Setting::dial("depth", "Depth", "how deep it is dug", [0.3, 60.0], 5.0, "m").front(), edge(), rough(0.25)],
        |ask, of, _, p, inside| {
            let n = |k| ask.settings.number(of, k);
            let s = seed(ask);
            let bumps = 1.0 + n("rough") * 0.4 * wave(p.x * 0.07 + s, p.y * 0.07 - s);
            Some((None, -n("depth") * smooth(inside / n("edge")) * bumps, 1.0))
        },
    ));
    shelf.add(land(
        "level",
        "Even ground",
        "flatten level field plot smooth",
        vec![Setting::dial("raise", "Raise", "lift it above the land, or sink it", [-20.0, 20.0], 0.0, "m").front(), edge()],
        |ask, of, ground, p, inside| {
            let n = |k| ask.settings.number(of, k);
            // even is not flat: it keeps a slow swell, as a mown field has
            let swell = 0.22 * wave(p.x * 0.05, p.y * 0.05) + 0.05 * wave(p.x * 0.33, p.y * 0.33);
            Some((Some(middle(ask, ground) + swell), n("raise"), smooth(inside / n("edge"))))
        },
    ));
    for (id, name, words, m) in [
        ("sand", "Sand", "beach desert cover", Matter::Sand),
        ("soil", "Soil", "earth mud dirt cover", Matter::Soil),
        ("gravel", "Gravel", "pebbles stones cover", Matter::Gravel),
        ("snow", "Snow", "winter ice cover", Matter::Snow),
        ("rock", "Bare rock", "stone cliff cover", Matter::Rock),
    ] {
        shelf.add(cover(id, name, words, m));
    }
}

const fn smooth(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn seed(ask: &Ask<'_>) -> f32 {
    (ask.seed % 1000) as f32 * 0.731
}

/// The middle height of the ground under a drawing.
fn middle(ask: &Ask<'_>, ground: &dyn Ground) -> f32 {
    let Some([lo, hi]) = ask.shape.and_then(Shape::bounds) else { return 0.0 };
    let (mut sum, mut n) = (0.0, 0.0f32);
    for k in 0..400u32 {
        let p = lo + (hi - lo) * Vec2::new((k % 20) as f32 + 0.5, (k / 20) as f32 + 0.5) / 20.0;
        if ask.shape.is_some_and(|s| s.edge(p) < 0.0) {
            sum += ground.height(p.x, p.y);
            n += 1.0;
        }
    }
    sum / n.max(1.0)
}

/// How far its innermost point is from the edge.
fn inside_most(ask: &Ask<'_>) -> f32 {
    let Some([lo, hi]) = ask.shape.and_then(Shape::bounds) else { return 1.0 };
    (0..400u32)
        .map(|k| lo + (hi - lo) * Vec2::new((k % 20) as f32 + 0.5, (k / 20) as f32 + 0.5) / 20.0)
        .filter_map(|p| ask.shape.map(|s| -s.edge(p)))
        .fold(0.5, f32::max)
}

fn habits() -> Habits {
    Habits { draws: &[Draw::Area, Draw::Line, Draw::Spot], rank: 1000, variants: 1, depth: [f32::NEG_INFINITY, f32::INFINITY], slope: [0.0, 90.0], ..Habits::default() }
}

type SheetSample<'a> = dyn Fn(&dyn Ground, Vec2, f32) -> Option<([f32; 2], Option<Matter>)> + 'a;

/// Lays a grid over the drawing. `at` gets the point and how far inside the edge it is, and gives
/// a height to start from (else the ground), what is added, and how much of it counts.
fn sheet(ask: &Ask<'_>, margin: f32, at: &SheetSample<'_>) -> Result<Grown, String> {
    let (Some(shape), Some(ground)) = (ask.shape, ask.ground) else { return Err("Draw it on a map".into()) };
    let Some([lo, hi]) = shape.bounds() else { return Ok(Grown::default()) };
    let (lo, hi) = (lo - margin, hi + margin);
    let cell = ((hi - lo).max_element() / 700.0).max(0.5);
    let n = ((hi - lo) / cell).ceil().as_uvec2() + 2;
    let (width, depth) = (n.x as usize, n.y as usize);
    let mut height = Vec::with_capacity(width * depth);
    let mut matter = Vec::with_capacity(width * depth);
    for z in 0..depth {
        for x in 0..width {
            let p = lo + Vec2::new(x as f32, z as f32) * cell;
            let (h, m) = at(ground, p, -shape.edge(p)).unwrap_or(([0.0; 2], None));
            height.push(h);
            matter.push(m);
        }
    }
    if matter.iter().all(Option::is_none) {
        matter.clear();
    }
    let land = LandChange { width, depth, origin_xz: lo.into(), cell, height, matter, colour: None };
    Ok(Grown { land: Some(Arc::new(land)), ..Grown::default() })
}

type Shaping = fn(&Ask<'_>, &[Setting], &dyn Ground, Vec2, f32) -> Option<(Option<f32>, f32, f32)>;

fn land(id: &str, name: &str, words: &str, settings: Vec<Setting>, how: Shaping) -> Stock {
    Stock {
        card: card(format!("land.{id}"), name, Family::Land, words),
        settings,
        habits: Box::new(|_, _| habits()),
        grow: Box::new(move |ask, of| {
            sheet(ask, 1.0, &|ground, p, inside| {
                if inside <= 0.0 {
                    return None;
                }
                let (from, add, share) = how(ask, of, ground, p, inside)?;
                Some(([from.unwrap_or_else(|| ground.height(p.x, p.y)) + add, share], None))
            })
        }),
    }
}

fn cover(id: &str, name: &str, words: &str, m: Matter) -> Stock {
    let snow = m == Matter::Snow;
    Stock {
        card: card(format!("land.{id}"), name, Family::Land, words),
        settings: vec![
            Setting::dial("thick", "Thickness", "how high it lies on the land", [0.0, 3.0], if snow { 0.35 } else { 0.05 }, "m").front(),
            Setting::colour("colour", "Colour", "any colour for the ground"),
            Setting::dial("ragged", "Ragged edge", "how far the edge wanders", [0.0, 12.0], 3.0, "m"),
        ],
        habits: Box::new(|_, _| habits()),
        grow: Box::new(move |ask, of| {
            let n = |k| ask.settings.number(of, k);
            let (thick, ragged, s) = (n("thick"), n("ragged"), seed(ask));
            let mut g = sheet(ask, 1.0, &|ground, p, inside| {
                let wander = 0.5 + 0.35 * wave(p.x * 0.21 + s, p.y * 0.21) + 0.15 * wave(p.x * 0.83, p.y * 0.83 - s);
                let inside = inside - ragged * wander;
                if inside < 0.0 {
                    return None;
                }
                let drift = 1.0 + 0.5 * wave(p.x * 0.12, p.y * 0.12 + s);
                Some(([ground.height(p.x, p.y) + thick * drift * smooth(inside / (0.6 + 2.0 * thick)), 1.0], Some(m)))
            })?;
            let natural = match m {
                Matter::Sand => Vec3::new(0.47, 0.38, 0.25),
                Matter::Gravel => Vec3::new(0.27, 0.25, 0.22),
                Matter::Snow => Vec3::new(0.82, 0.86, 0.90),
                Matter::Rock => Vec3::new(0.25, 0.235, 0.215),
                _ => Vec3::new(0.115, 0.078, 0.047),
            };
            if let Some(l) = g.land.as_mut().and_then(Arc::get_mut) {
                l.colour = Some(ask.settings.colour(of, "colour").unwrap_or(natural.into()));
            }
            Ok(g)
        }),
    }
}
