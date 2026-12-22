// SPDX-License-Identifier: MPL-2.0
//! Draws the White House on its lawn and a Doric temple on a rock, built stone by stone.
//!
//! `cargo run --release -p foreplay-tessera-scatter --example classical -- [--view south|north|closeup|temple|roman|all]
//!  [--size WxH] [--samples S] [--out DIR]`

#[allow(dead_code)]
#[path = "../townhouse/house.rs"]
mod house;
mod land;
#[path = "../townhouse/render.rs"]
mod render;

use std::time::Instant;

use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::temple::{TempleSpec, temple};
use foreplay_polyamour::white_house::{WhiteHouseSpec, white_house};
use house::Scene;
use land::mat;
use render::{Options, Res, View, draw, look};

fn material(s: Stuff) -> u32 {
    match s {
        Stuff::Marble => mat::MARBLE,
        Stuff::Stucco => mat::PAINTED,
        Stuff::PaintedWood => mat::JOINERY,
        Stuff::Glass => mat::GLASS,
        Stuff::WroughtIron | Stuff::CastIron | Stuff::Steel => mat::IRON,
        Stuff::Lead => mat::LEAD,
        Stuff::Slate => mat::SLATE,
        Stuff::Terracotta => mat::CLAY,
        Stuff::Paving | Stuff::Granite => mat::PAVING,
        Stuff::Limestone | Stuff::Travertine | Stuff::Sandstone => mat::LIMESTONE,
        Stuff::Bronze => mat::BRASS,
        Stuff::Timber => mat::BARK,
        _ => mat::DARK,
    }
}

fn load(m: &BuildingModel, name: &str, t: Instant) -> Scene {
    println!("{name}: {} pieces, {} shapes, {} triangles at full detail, built in {:.2} s", m.pieces.len(), m.shapes.len(), m.triangles(0), t.elapsed().as_secs_f32());
    let mut s = Scene::default();
    s.model(m, material);
    s
}

fn main() -> Res<()> {
    let opt = Options::from_args("classical")?;
    let wants = |v: &View| opt.view == "all" || v.name.ends_with(&opt.view);
    let cam = |eye, target, fov, rise, near, far| look(opt.size, eye, target, fov, rise, near, far);
    let shader = include_str!("material.wgsl");

    let views = [
        View { name: "whitehouse_south", cam: cam([-10.5, 3.4, 84.0], [-1.6, 3.4, 12.0], 32.0, 0.46, 0.5, 600.0), sun: ([0.0, 6.0, 14.0], 52.0), reach: 120.0, exposure: 0.50 },
        View { name: "whitehouse_closeup", cam: cam([-7.4, 12.2, 30.0], [-1.5, 14.75, 19.5], 27.0, 0.0, 0.2, 400.0), sun: ([-1.5, 14.5, 18.0], 9.0), reach: 60.0, exposure: 0.50 },
    ];
    if views.iter().any(wants) {
        let t = Instant::now();
        let mut s = load(&white_house(&WhiteHouseSpec::default())?, "white house", t);
        land::lawn(&mut s, [-10.5, 84.0]);
        draw(&s, shader, &views, &opt)?;
    }
    let views = [View { name: "whitehouse_north", cam: cam([-15.0, 1.7, 64.0], [-2.4, 1.7, 10.0], 38.0, 0.50, 0.5, 600.0), sun: ([0.0, 6.0, 14.0], 45.0), reach: 120.0, exposure: 0.50 }];
    if views.iter().any(wants) {
        let t = Instant::now();
        let spec = WhiteHouseSpec::default();
        let mut turned = BuildingModel::default();
        turned.append(&white_house(&spec)?, bevy_math::DVec3::new(0.0, -spec.plan().north_lawn, 0.0), std::f64::consts::PI);
        let mut s = load(&turned, "white house", t);
        land::forecourt(&mut s, [-15.0, 64.0]);
        draw(&s, shader, &views, &opt)?;
    }
    let views = [View { name: "temple", cam: cam([-44.0, -4.6, 80.0], [-3.6, 1.2, 14.0], 34.0, 0.24, 0.5, 900.0), sun: ([-4.0, 4.0, 14.0], 58.0), reach: 140.0, exposure: 0.47 }];
    if views.iter().any(wants) {
        let t = Instant::now();
        let mut s = load(&temple(&TempleSpec::default())?, "temple", t);
        land::rock(&mut s, [30.88 * 0.5 + 1.6, 69.5 * 0.5 + 1.6], [-44.0, 80.0]);
        draw(&s, shader, &views, &opt)?;
    }
    let views = [View { name: "temple_roman", cam: cam([-16.5, 1.7, 39.0], [-1.0, 4.0, 8.0], 37.0, 0.50, 0.3, 600.0), sun: ([0.0, 6.0, 4.0], 26.0), reach: 80.0, exposure: 0.48 }];
    if views.iter().any(wants) {
        let t = Instant::now();
        let mut s = load(&temple(&TempleSpec::roman())?, "roman temple", t);
        land::square(&mut s);
        draw(&s, shader, &views, &opt)?;
    }
    Ok(())
}
