// SPDX-License-Identifier: MPL-2.0
//! Draws the Golden Gate Bridge, built member by member by
//! `foreplay_polyamour::suspension_bridge`, over the strait grown by TerrainForge.
//!
//! `cargo run --release -p foreplay-tessera-scatter --example golden_gate -- [--view
//!  vista|tower|shore|all] [--size WxH] [--samples S] [--out DIR]`
//!
//! The city side is +x, Marin -x; the bay is towards -z, the ocean towards +z.

#[allow(dead_code)]
#[path = "../townhouse/house.rs"]
mod house;
mod land;
#[path = "../iron_glass/render.rs"]
mod render;

use std::time::Instant;

use foreplay_polyamour::building_model::{BuildingModel, ModelPiece, Stuff};
use foreplay_polyamour::suspension_bridge::{golden_gate, suspension_bridge};
use house::Scene;
use render::{Options, Res, View, draw, look};

/// Numbers used in `material.wgsl`.
fn material(s: Stuff) -> u32 {
    match s {
        Stuff::Concrete | Stuff::Mortar => 0,
        Stuff::Granite | Stuff::Stucco => 1,
        Stuff::PaintedSteel | Stuff::CastIron | Stuff::Rope | Stuff::Steel => 31,
        Stuff::Paving => 32,
        Stuff::Glass => 20,
        Stuff::Water => 21,
        _ => 13,
    }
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

fn main() -> Res<()> {
    let opt = Options::from_args("golden_gate")?;
    let size = opt.size;
    let t = Instant::now();
    let spec = golden_gate();
    let (m, f) = suspension_bridge(&spec)?;
    println!(
        "golden gate: {} pieces, {} shapes, {} triangles, {} contacts, built in {:.2} s",
        m.pieces.len(),
        m.shapes.len(),
        m.triangles(0),
        m.contacts.len(),
        t.elapsed().as_secs_f32()
    );
    println!(
        "  {:.0} m between pylons, towers {:.1} m above the road, clearance {:.1} m, {} suspender ropes, cable {:.0} m",
        f.suspended_length,
        f.towers_above_road,
        f.clearance,
        f.ropes,
        f.cable_length / 2.0
    );
    let [mut solid, mut clear] = layers(&m);
    let land = land::strait(&mut solid, &spec, 6000.0, 1537)?;
    land::sea(&mut clear, &land);
    let road = spec.road_at(spec.main_span * 0.5) as f32;
    let tower = (spec.main_span * 0.5) as f32;
    // no hall here: the box of soft light is put out of the way
    let away = ([1.0e6, 1.0e6, 1.0e6], [1.0e6 + 1.0, 1.0e6 + 1.0, 1.0e6 + 1.0]);
    let eye = |x: f32, z: f32, up: f32| [x, land.at(f64::from(x), f64::from(z)) as f32 + up, z];
    let views = [
        // from the battery on the Marin side, above the north end, looking over the bridge to the city
        View {
            name: "golden_gate_vista",
            cam: look(size, eye(-930.0, -400.0, 4.0), [260.0, 118.0, 40.0], 54.0, 0.04, 1.0, 9000.0),
            sun: ([0.0, 80.0, 0.0], 1250.0),
            reach: 900.0,
            exposure: 0.52,
            mirror: 0.0,
            hall: away,
            haze: 0.00016,
        },
        // on the footway by the city tower, looking up its legs
        View {
            name: "golden_gate_tower",
            cam: look(size, [tower - 62.0, road + 1.9, -11.6], [tower, road + 95.0, -6.0], 62.0, 0.0, 0.2, 6000.0),
            sun: ([tower, road + 60.0, 0.0], 140.0),
            reach: 400.0,
            exposure: 0.52,
            mirror: 0.0,
            hall: away,
            haze: 0.00012,
        },
        // close under a leg from the footway, past the suspender ropes, as in a visitor's photo
        View {
            name: "golden_gate_leg",
            cam: look(size, [tower - 26.0, road + 1.7, -11.2], [tower - 3.0, road + 140.0, -15.5], 58.0, 0.0, 0.1, 6000.0),
            sun: ([tower, road + 60.0, 0.0], 140.0),
            reach: 400.0,
            exposure: 0.52,
            mirror: 0.0,
            hall: away,
            haze: 0.00012,
        },
        // from the water off the city shore, on the bay side
        View {
            name: "golden_gate_shore",
            cam: look(size, [870.0, 7.0, -560.0], [-150.0, 105.0, 0.0], 48.0, 0.05, 1.0, 9000.0),
            sun: ([200.0, 80.0, 0.0], 1250.0),
            reach: 900.0,
            exposure: 0.52,
            mirror: 0.0,
            hall: away,
            haze: 0.00016,
        },
    ];
    let wanted: Vec<View> = views.into_iter().filter(|v| opt.view == "all" || v.name.ends_with(&opt.view)).collect();
    draw(&solid, &clear, include_str!("material.wgsl"), &wanted, &opt)?;
    Ok(())
}
