// SPDX-License-Identifier: MPL-2.0
//! San Francisco from Golden Gate Park's east end to UN Plaza, at true size on the real ground:
//! the USGS 1 m lidar survey of the city (public domain), its hills, and the street grid read
//! from the survey itself. Row houses of `foreplay_polyamour::sf_victorian` stand on 25 ft lots
//! along every street, the Painted Ladies on Steiner Street face Alamo Square, and City Hall,
//! Civic Center Plaza and UN Plaza of `foreplay_polyamour::sf_civic` stand where they are.
//!
//! `cargo run --release -p foreplay-tessera-scatter --example san_francisco -- [--view
//!  postcard|ladies|haight|hill|cityhall|park|grove|circle|mlk|all] [--size WxH] [--samples S] [--out DIR]`
//!
//! Map frame: x east along the streets of the Western Addition, z south, y up, metres; the
//! origin is the middle of Alamo Square. The ground data is made by `data/make_ground.py`.
//! Elevation data: U.S. Geological Survey, 3D Elevation Program, CA_SanFrancisco_B23.

#[allow(dead_code)]
#[path = "../townhouse/house.rs"]
mod house;
#[path = "../iron_glass/render.rs"]
mod render;

mod city;
mod ground;
mod park;
mod trees;

use std::time::Instant;

use foreplay_polyamour::building_model::{BuildingModel, ModelPiece, Stuff};
use render::{Options, Res, View, draw, look};

/// Material numbers of `material.wgsl`.
pub mod mat {
    pub const GROUND: u32 = 30;
    pub const SIDEWALK: u32 = 42;
    pub const FOOTING: u32 = 43;
    pub const ASPHALT: u32 = 45;
    pub const LEAF: u32 = 38;
    pub const BARK: u32 = 39;
    pub const NEEDLES: u32 = 44;
    pub const PATH: u32 = 46;
    pub const FLAGSTONE: u32 = 47;
    pub const REDWOOD: u32 = 48;
    pub const FROND: u32 = 49;
}

pub fn material(s: Stuff) -> u32 {
    match s {
        Stuff::Concrete | Stuff::Mortar | Stuff::Paving => 0,
        Stuff::Granite | Stuff::Stucco | Stuff::Marble | Stuff::Limestone => 1,
        Stuff::Timber => 2,
        Stuff::Lead | Stuff::Verdigris | Stuff::Zinc => 8,
        Stuff::Gilt => 12,
        Stuff::Glass => 20,
        Stuff::Water => 21,
        Stuff::Brick => 33,
        Stuff::Earth => 34,
        Stuff::Dark => 35,
        Stuff::Bronze | Stuff::Steel | Stuff::CastIron | Stuff::WroughtIron => 36,
        Stuff::PaintedWood => 40,
        Stuff::Slate => 41,
        _ => 13,
    }
}

/// A model's solid pieces and its glass and water, apart.
pub fn split(m: &BuildingModel) -> [BuildingModel; 2] {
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
        part
    })
}

fn main() -> Res<()> {
    let opt = Options::from_args("san_francisco")?;
    let size = opt.size;
    let t = Instant::now();
    let g = ground::load()?;
    let mut solid = house::Scene::default();
    let mut clear = house::Scene::default();
    ground::draw(&mut solid, &g);
    ground::streets(&mut solid, &g);
    println!("streets: {} lines from the survey", g.streets.len());
    park::drives(&mut solid, &g);
    let grove = park::grove(&g);
    park::grove_paths(&mut solid, &g, &grove);
    println!("park: {} drives; grove {} redwoods, {} ferns", g.drives.len(), grove.redwoods.len(), grove.ferns.len());
    let built = city::houses(&mut solid, &mut clear, &g)?;
    println!("houses: {} on {} lots", built.houses, built.lots);
    let mut civic_trees = city::civic(&mut solid, &mut clear, &g)?;
    let (mut street, park) = city::tree_spots(&g, &grove);
    street.extend(civic_trees.drain(..).map(|(x, z)| (x, z, 0.55)));
    trees::plant(&mut solid, &g, &street, &park, &grove)?;
    println!(
        "trees: {} street, {} park; scene {} prototypes, {} instances, built in {:.1} s",
        street.len(),
        park.len(),
        solid.protos.len(),
        solid.instances.len(),
        t.elapsed().as_secs_f32()
    );

    let away = ([1.0e6, 1.0e6, 1.0e6], [1.0e6 + 1.0, 1.0e6 + 1.0, 1.0e6 + 1.0]);
    let eye = |x: f32, z: f32, up: f32| [x, g.at(f64::from(x), f64::from(z)) as f32 + up, z];
    let at = |x: f32, z: f32, up: f32| [x, g.survey_at(f64::from(x), f64::from(z)) as f32 + up, z];
    let [hx, hz] = city::CITY_HALL.map(|v| v as f32);
    let view = |name: &'static str, e: [f32; 3], t: [f32; 3], fov: f32, sun: [f32; 3], r: f32, haze: f32| View {
        name,
        cam: look(size, e, t, fov, 0.0, 0.3, 9000.0),
        sun: (sun, r),
        reach: 500.0,
        exposure: 0.55,
        mirror: -1000.0,
        hall: away,
        haze,
    };
    let (cx, cz) = (grove.circle.0 as f32, grove.circle.1 as f32);
    let floor = |x: f64| grove.path.iter().min_by(|a, b| (a.0 - x).abs().total_cmp(&(b.0 - x).abs())).map_or(0.0, |p| p.1) as f32;
    let mlk = g.drives.iter().find(|d| d.name == "kezar_mlk").map(|d| d.pts.clone()).unwrap_or_default();
    let on_mlk = |k: usize| mlk.get(k.min(mlk.len().saturating_sub(1))).map_or((0.0, 0.0), |p| (p.0 as f32, p.1 as f32));
    let ((m0x, m0z), (m1x, m1z)) = (on_mlk(118), on_mlk(132));
    let views = [
        // the postcard: from the top of Alamo Square over the Painted Ladies to City Hall's dome
        view("sf_postcard", eye(100.0, 25.0, 1.7), at(175.0, 150.0, 9.0), 46.0, [200.0, 60.0, 120.0], 260.0, 0.00025),
        // close, across Steiner Street
        view("sf_ladies", at(128.0, 118.0, 1.7), at(160.0, 140.0, 8.0), 60.0, [160.0, 50.0, 140.0], 90.0, 0.0002),
        // the hills of the Western Addition from above Alamo Square, east to downtown
        view("sf_hill", eye(-120.0, -40.0, 60.0), [700.0, 60.0, 80.0], 62.0, [400.0, 60.0, 50.0], 900.0, 0.0003),
        // Haight Street, west towards the park
        view("sf_haight", at(-1240.0, 535.0, 1.7), at(-1420.0, 519.0, 7.0), 54.0, [-1400.0, 60.0, 528.0], 300.0, 0.0003),
        // City Hall from Civic Center Plaza
        view("sf_cityhall", at(hx + 230.0, hz + 30.0, 1.7), at(hx, hz, 40.0), 60.0, [hx + 60.0, 20.0, hz], 260.0, 0.0002),
        // over the east end of Golden Gate Park
        view("sf_park", eye(-1650.0, 200.0, 70.0), [-2600.0, 40.0, 450.0], 62.0, [-2200.0, 60.0, 350.0], 700.0, 0.0003),
        // the AIDS Memorial Grove: down the path in the dell, redwoods and ferns either side
        view("sf_grove", at(cx - 75.0, floor(f64::from(cx) - 75.0), 1.7), at(cx - 15.0, floor(f64::from(cx) - 15.0), 3.0), 62.0, [-2520.0, 30.0, 360.0], 90.0, 0.0006),
        // the Circle of Friends at the east end of the Grove
        view("sf_circle", at(cx + 14.0, cz + 6.0, 2.2), at(cx, cz, 0.0), 58.0, [cx, 30.0, cz], 40.0, 0.0004),
        // Martin Luther King Jr Drive curving through the south of the park
        view("sf_mlk", at(m0x, m0z + 2.5, 1.5), at(m1x, m1z, 2.5), 60.0, [m1x, 40.0, m1z], 160.0, 0.0005),
    ];
    let wanted: Vec<View> = views.into_iter().filter(|v| opt.view == "all" || v.name.ends_with(&opt.view)).collect();
    // the grove path is Causeway's gravel bed, which reads the soil crate's noise
    let look = include_str!("../../../foreplay-soil/shaders/piece_look.wgsl");
    let noise = &look[look.find("fn hu(").ok_or("piece_look noise")?..look.find("struct Surf").ok_or("piece_look noise end")?];
    let stone = include_str!("../../../foreplay-causeway/shaders/road_stone.wgsl");
    let material = format!("{noise}\n{stone}\n{}", include_str!("material.wgsl"));
    draw(&solid, &clear, &material, &wanted, &opt)?;
    Ok(())
}
