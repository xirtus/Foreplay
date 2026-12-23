// SPDX-License-Identifier: MPL-2.0
//! Draws San Francisco City Hall, Civic Center Plaza and United Nations Plaza, built stone by
//! stone by `foreplay_polyamour::sf_civic`, on flat ground (a check of the buildings only; the
//! city's real ground comes from TerrainForge in the map).
//!
//! `cargo run --release -p foreplay-tessera-scatter --example sf_civic -- [--view
//!  plaza|dome|un|all] [--size WxH] [--samples S] [--out DIR]`
//!
//! The recipes use X east along Fulton Street and Z south. The renderer's sun stands in the
//! south-west of its own frame, so the whole scene is turned half round here: City Hall's east
//! front gets the morning sun, as it does in the real city.

#[allow(dead_code)]
#[path = "../townhouse/house.rs"]
mod house;
#[path = "../iron_glass/render.rs"]
mod render;

use std::f64::consts::PI;
use std::time::Instant;

use bevy_math::{DVec2, DVec3};
use foreplay_polyamour::building_model::{BuildingModel, ModelPiece, Stuff};
use foreplay_polyamour::building_trim::lathe;
use foreplay_polyamour::sf_civic::{
    CityHallSpec, city_hall, civic_center_plaza, un_plaza, un_plaza_trees,
};
use house::Scene;
use render::{Options, Res, View, draw, look};

/// Numbers used in `material.wgsl`.
fn material(s: Stuff) -> u32 {
    match s {
        Stuff::Concrete | Stuff::Mortar | Stuff::Paving => 0,
        Stuff::Granite | Stuff::Stucco | Stuff::Marble => 1,
        Stuff::Timber => 2,
        Stuff::Lead | Stuff::Verdigris => 8,
        Stuff::Gilt => 12,
        Stuff::Glass => 20,
        Stuff::Water => 21,
        Stuff::Brick => 33,
        Stuff::Earth => 34,
        Stuff::Dark => 35,
        Stuff::Bronze | Stuff::Steel | Stuff::CastIron | Stuff::WroughtIron => 36,
        _ => 13,
    }
}

const ASPHALT: u32 = 37;
const LEAVES: u32 = 38;
const BARK: u32 = 39;

/// The frame of the pictures: the recipes' frame turned half round.
fn turn(p: [f64; 3]) -> [f32; 3] {
    [-p[0] as f32, p[1] as f32, -p[2] as f32]
}

/// Glass and water go into the clear layer.
fn layers(m: &BuildingModel) -> [Scene; 2] {
    let clear = |s: Stuff| matches!(s, Stuff::Glass | Stuff::Water);
    [false, true].map(|want| {
        let mut part = BuildingModel::default();
        let mut slot = vec![u32::MAX; m.shapes.len()];
        for p in &m.pieces {
            let s = &m.shapes[p.shape as usize];
            if clear(s.stuff) != want {
                continue;
            }
            let id = &mut slot[p.shape as usize];
            if *id == u32::MAX {
                *id = part.shapes.len() as u32;
                part.shapes.push(s.clone());
            }
            part.pieces.push(ModelPiece { shape: *id, ..*p });
        }
        let mut s = Scene::default();
        s.model(&part, material);
        s
    })
}

/// A round-headed street tree: trunk and a few overlapping crowns.
fn trees(s: &mut Scene, at: &[(f64, f64)], height: f64, spread: f64) {
    let trunk: Vec<DVec2> = [
        (0.0, 0.0),
        (0.22, 0.0),
        (0.16, 0.5),
        (0.12, height * 0.55),
        (0.0, height * 0.6),
    ]
    .iter()
    .map(|p| DVec2::new(p.0, p.1))
    .collect();
    let crown: Vec<DVec2> = (0..=10)
        .map(|i| {
            let a = PI * (f64::from(i) / 10.0 - 0.5);
            DVec2::new(a.cos(), a.sin())
        })
        .collect();
    let t = s.proto(&lathe(&trunk, DVec3::ZERO, 8), BARK);
    let c = s.proto(&lathe(&crown, DVec3::ZERO, 12), LEAVES);
    for (i, &(x, z)) in at.iter().enumerate() {
        let p = DVec3::new(-x, 0.0, -z);
        s.put(t, p, 0.0, DVec3::ONE, 0.0);
        let r = spread;
        for k in 0..3 {
            let a = (i * 7 + k * 5) as f64;
            let o = DVec3::new(
                a.sin() * r * 0.35,
                height * (0.62 + 0.08 * k as f64),
                a.cos() * r * 0.35,
            );
            s.put(c, p + o, a, DVec3::new(r, r * 0.8, r), 0.0);
        }
    }
}

fn main() -> Res<()> {
    let opt = Options::from_args("sf_civic")?;
    let size = opt.size;
    let t = Instant::now();
    let hall = city_hall(&CityHallSpec::default())?;
    let un = un_plaza()?;
    let (cc, cc_trees) = civic_center_plaza()?;
    println!(
        "city hall: {} pieces, {} shapes, {} triangles; UN plaza: {} pieces, {} triangles; Civic Center: {} pieces; built in {:.2} s",
        hall.pieces.len(),
        hall.shapes.len(),
        hall.triangles(0),
        un.pieces.len(),
        un.triangles(0),
        cc.pieces.len(),
        t.elapsed().as_secs_f32()
    );
    let mut all = BuildingModel::default();
    for m in [&hall, &un, &cc] {
        all.append(m, DVec3::ZERO, PI);
    }
    let [mut solid, clear] = layers(&all);
    // ground: streets round the blocks, a little under the paving
    solid.block(
        DVec3::new(-700.0, -0.6, -500.0),
        DVec3::new(250.0, -0.16, 500.0),
        0.0,
        ASPHALT,
        0.0,
    );
    // sidewalk round City Hall
    solid.block(
        DVec3::new(-52.0, -0.6, -70.0),
        DVec3::new(52.0, -0.01, 70.0),
        0.0,
        0,
        0.0,
    );
    trees(&mut solid, &cc_trees, 9.0, 2.7);
    trees(&mut solid, &un_plaza_trees(), 8.0, 1.7);
    let away = (
        [1.0e6, 1.0e6, 1.0e6],
        [1.0e6 + 1.0, 1.0e6 + 1.0, 1.0e6 + 1.0],
    );
    let view = |name, eye: [f64; 3], at: [f64; 3], fov: f32, reach: f32| View {
        name,
        cam: look(size, turn(eye), turn(at), fov, 0.0, 0.3, 4000.0),
        sun: (turn([at[0] * 0.5, 40.0, at[2] * 0.5]), reach),
        reach: 300.0,
        exposure: 0.44,
        mirror: 0.0,
        hall: away,
        haze: 0.00012,
    };
    let views = [
        // from Civic Center Plaza on the Fulton axis, eye height, looking west at the Polk front
        view(
            "sf_civic_plaza",
            [150.0, 1.7, 8.0],
            [0.0, 38.0, 0.0],
            58.0,
            260.0,
        ),
        // close under the dome from the roof terrace of the east wing, looking up
        view(
            "sf_civic_dome",
            [44.0, 31.0, 22.0],
            [0.0, 66.0, 0.0],
            60.0,
            120.0,
        ),
        // from the Market Street end of UN Plaza, past the fountain, west along Fulton Street to the dome
        view(
            "sf_civic_un",
            [560.0, 2.0, -24.0],
            [0.0, 38.0, -30.0],
            40.0,
            600.0,
        ),
    ];
    let wanted: Vec<View> = views
        .into_iter()
        .filter(|v| opt.view == "all" || v.name.ends_with(&opt.view))
        .collect();
    draw(&solid, &clear, include_str!("material.wgsl"), &wanted, &opt)?;
    Ok(())
}
