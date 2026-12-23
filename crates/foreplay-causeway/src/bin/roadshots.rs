// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Pictures of the three roads: `roadshots DIR [--only NAME] [--size 1920x1080] [--samples 2]
//! [--ground 2048]`. Works without a window.
use foreplay_causeway::pieces::{Litter, Things, scatter};
use foreplay_causeway::render::{Renderer, View};
use foreplay_causeway::{Build, Lie, Road};
use std::error::Error;
use std::time::Instant;

struct Shot {
    name: &'static str,
    road: &'static str,
    /// Depth of the deepest puddle (m); 0 is a dry day.
    rain: f32,
    litter: Litter,
    view: View,
    /// Where a spinning wheel ends up.
    wheel: Option<[f32; 2]>,
}

/// Run a wheel up to `end` and give the road's stones, those in the air, the tyre, and the dust.
#[cfg(feature = "iguazu")]
fn spin(
    card: &Renderer,
    things: &Things,
    road: &mut Road,
    end: [f32; 2],
    s: &Shot,
) -> Result<(Vec<foreplay_tessera_scatter::ScatterInstance>, foreplay_tessera_scatter::ScatterInstance, Vec<foreplay_causeway::render::Dust>), Box<dyn Error>> {
    use foreplay_causeway::pieces::{stone_in_air, tyre_at};
    use foreplay_causeway::render::Dust;
    use foreplay_causeway::wheel::{Spray, Wheel};
    const DT: f32 = 1.0 / 120.0;
    let steps = 100;
    let mut w = Wheel { x: end[0], z: 0.0, radius: 0.33, half: 0.11, speed: 4.5, slip: 1.5 };
    w.z = end[1] - w.speed * DT * steps as f32;
    let had = road.loose.len();
    let mut spray = Spray::new(&card.dev, &card.queue, road, 4096)?;
    for _ in 0..steps {
        spray.step(&card.dev, &card.queue, road, &mut w, DT)?;
    }
    let (air, gone) = spray.away();
    println!("wheel: {had} stones before, {} dug up, {} on the road, {air} in the air, {gone} gone", spray.freed(), road.loose.len());
    let (mut solid, _) = scatter(road, things, &Litter { grass: 0.0, leaves: 0.0, ..s.litter });
    solid.extend(spray.flying(&card.dev, &card.queue).iter().map(|f| stone_in_air(things, f.at, f.r, f.age, f.slot)));
    // the map of heights that shades the ground knows no overhangs, so the tyre is shaded by the
    // map seen from the sun, like the grass
    let tyre = tyre_at(things, [w.x, road.height(w.x, w.z) + w.radius * 0.975, w.z], w.radius, w.z / w.radius * 2.5);
    let clouds: Vec<_> = spray.puffs(&card.dev, &card.queue).iter().map(|p| (p.at, p.r, p.thick)).collect();
    Ok((solid, tyre, Dust::lit(&clouds, s.view.sun)))
}

fn shots() -> Vec<Shot> {
    let litter = Litter { span: [-3.0, 100.0], leaves: 0.6, grass: 1.0, tall: 0.42, seed: 3 };
    // from a rise down into a dip and up the next one
    let v = View { lie: Lie { hills: 1.0, bends: 6.0, from: 11.0, ..Lie::FLAT }, ..View::default() };
    let street = Lie { hills: 0.8, verge: 6.6, ..v.lie };
    let wet = View {
        wet: true,
        clouds: 0.55,
        sun: [-0.35, 0.30, 0.90],
        sun_strength: 3.6,
        sky_colour: [0.50, 0.56, 0.64],
        exposure: 0.52,
        haze: 0.002,
        ..v
    };
    vec![
        Shot { name: "asphalt-low", road: "country", rain: 0.0, litter, view: View { eye: [-0.9, 0.55, 1.0], target: [0.35, 0.0, 5.2], fov: 38.0, blur: 0.010, focus: 2.6, ..v }, wheel: None },
        Shot { name: "asphalt-close", road: "country", rain: 0.0, litter, view: View { eye: [2.05, 0.42, 6.2], target: [2.45, 0.0, 6.85], fov: 36.0, texel: 0.000_15, blur: 0.006, ..v }, wheel: None },
        Shot { name: "asphalt-edge", road: "country", rain: 0.0, litter, view: View { eye: [2.2, 0.75, 9.0], target: [3.35, 0.0, 10.8], fov: 42.0, texel: 0.000_35, blur: 0.006, ..v }, wheel: None },
        Shot { name: "asphalt-wet", road: "country", rain: 0.012, litter, view: View { eye: [-0.9, 0.70, 1.0], target: [0.35, 0.0, 5.6], fov: 40.0, blur: 0.006, focus: 3.0, ..wet }, wheel: None },
        Shot { name: "pavement", road: "street", rain: 0.0, litter: Litter { leaves: 9.0, grass: 0.5, ..litter }, view: View { lie: street, eye: [2.35, 0.62, 1.7], target: [4.05, 0.04, 4.6], fov: 44.0, texel: 0.000_4, tree_shade: 0.9, blur: 0.005, ..v }, wheel: None },
        Shot { name: "pavement-close", road: "street", rain: 0.0, litter: Litter { leaves: 9.0, grass: 0.5, ..litter }, view: View { lie: street, eye: [4.35, 0.62, 5.0], target: [3.85, 0.05, 5.85], fov: 38.0, texel: 0.000_2, blur: 0.006, ..v }, wheel: None },
        Shot { name: "dirt", road: "dirt", rain: 0.0, litter: Litter { tall: 0.5, ..litter }, view: View { eye: [0.25, 0.85, 1.0], target: [-0.25, 0.0, 5.4], fov: 42.0, blur: 0.008, focus: 3.2, ..v }, wheel: None },
        Shot { name: "dirt-close", road: "dirt", rain: 0.0, litter, view: View { eye: [-0.35, 0.42, 6.6], target: [-0.75, 0.0, 7.3], fov: 38.0, texel: 0.000_15, blur: 0.006, ..v }, wheel: None },
        Shot { name: "wheel", road: "dirt", rain: 0.0, litter: Litter { tall: 0.5, ..litter }, view: View { eye: [-1.62, 0.30, 5.05], target: [-0.86, 0.22, 6.45], fov: 40.0, texel: 0.000_25, blur: 0.010, focus: 1.55, sun: [0.75, 0.42, 0.50], tallest: 0.72, ..v }, wheel: Some([-0.78, 6.75]) },
        Shot { name: "dirt-wet", road: "dirt", rain: 0.05, litter: Litter { tall: 0.5, ..litter }, view: View { eye: [0.25, 0.85, 1.0], target: [-0.25, 0.0, 5.4], fov: 42.0, blur: 0.005, focus: 3.2, ..wet }, wheel: None },
    ]
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let after = |key: &str| args.iter().position(|a| a == key).and_then(|i| args.get(i + 1)).cloned();
    let dir = args.first().filter(|a| !a.starts_with("--")).cloned().unwrap_or_else(|| "roadshots".into());
    std::fs::create_dir_all(&dir)?;
    let only = after("--only");
    let t = Instant::now();
    let things = Things::grow(7);
    let mut card = Renderer::new(&things)?;
    println!("card ready after {:.1?}", t.elapsed());
    let mut kept: Option<(&str, Road)> = None;
    for mut s in shots() {
        if only.as_ref().is_some_and(|o| !o.split(',').any(|o| o == s.name)) {
            continue;
        }
        let t = Instant::now();
        let road = match kept.take() {
            Some((name, r)) if name == s.road => r,
            _ => Road::new(match s.road {
                "country" => Build::country(4),
                "street" => Build::street(4),
                _ => Build::dirt(4),
            }),
        };
        let built = t.elapsed();
        if let Some((w, h)) = after("--size").as_deref().and_then(|a| a.split_once('x')) {
            (s.view.width, s.view.height) = (w.parse()?, h.parse()?);
        }
        if let Some(n) = after("--samples") {
            s.view.samples = n.parse()?;
        }
        if let Some(n) = after("--ground") {
            // the same reach with fewer texels
            let n: u32 = n.parse()?;
            s.view.texel *= s.view.ground as f32 / n as f32;
            s.view.ground = n;
        }
        let mut wet = road.clone();
        if s.rain > 0.0 {
            wet.rain(s.rain);
        }
        let (mut solid, mut thin) = scatter(&wet, &things, &s.litter);
        if s.rain > 0.0 {
            for i in solid.iter_mut().chain(&mut thin) {
                i.sat = 0.85;
            }
        }
        #[allow(unused_mut)]
        let mut dust = Vec::new();
        #[cfg(feature = "iguazu")]
        if let Some(w) = s.wheel {
            let tyre;
            (solid, tyre, dust) = spin(&card, &things, &mut wet, w, &s)?;
            thin.push(tyre);
        }
        let loaded = card.load(&wet);
        let t = Instant::now();
        let rgba = card.draw(&loaded, &solid, &thin, &dust, &s.view)?;
        let file = format!("{dir}/{}.png", s.name);
        let rgb: Vec<u8> = rgba.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
        image::save_buffer(&file, &rgb, s.view.width, s.view.height, image::ColorType::Rgb8)?;
        println!("{file}: road {built:.1?}, picture {:.1?}, {} stones, {} thin", t.elapsed(), solid.len(), thin.len());
        kept = Some((s.road, road));
    }
    Ok(())
}
