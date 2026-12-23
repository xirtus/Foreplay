// SPDX-License-Identifier: MPL-2.0
//! Draws San Francisco row houses built piece by piece by `foreplay_polyamour::sf_victorian`:
//! the Painted Ladies at 710-722 Steiner from Alamo Square, a close view of a stoop and bay,
//! and a street of mixed Italianate, Stick and Queen Anne houses.
//!
//! `cargo run --release -p foreplay-tessera-scatter --example sf_houses -- [--view
//!  postcard|stoop|street|all] [--size WxH] [--samples S] [--out DIR]`
//!
//! The row runs along x from Hayes (x = 0) to Grove; the fronts face +z, across Steiner to the
//! square. Flat-sloped ground only: this is a check picture for the houses.

#[allow(dead_code)]
#[path = "../townhouse/house.rs"]
mod house;
#[path = "../iron_glass/render.rs"]
mod render;

use std::time::Instant;

use bevy_math::DVec3;
use foreplay_polyamour::building_model::{BuildingModel, ModelPiece, Stuff};
use foreplay_polyamour::sf_victorian::{
    RowHouseSpec, RowStyle, painted_ladies_lots, painted_ladies_on, row_house, row_house_city,
};
use foreplay_polyamour::skyline_kit::Mesher;
use house::Scene;
use render::{Options, Res, View, draw, look};

const GRADE: f64 = 0.044;
const ROW: f64 = 7.0 * 25.0 * 0.3048;
/// Where the street of mixed houses stands, away from the row.
const STREET_Z: f64 = -400.0;
/// A Haight Street block of flats over shops, flat.
const SHOP_Z: f64 = -800.0;

/// Numbers used in `material.wgsl`.
fn material(s: Stuff) -> u32 {
    match s {
        Stuff::PaintedWood => 3,
        Stuff::Timber => 2,
        Stuff::Slate => 6,
        Stuff::Lead | Stuff::Zinc => 8,
        Stuff::Bronze => 4,
        Stuff::CastIron => 5,
        Stuff::Brick => 11,
        Stuff::Glass => 20,
        _ => 13,
    }
}

/// Glass goes into the clear layer.
fn layers(m: &BuildingModel, solid: &mut Scene, clear: &mut Scene) {
    for (want, scene) in [(false, solid), (true, clear)] {
        let mut part = BuildingModel::default();
        let mut slot = vec![u32::MAX; m.shapes.len()];
        for p in &m.pieces {
            let s = &m.shapes[p.shape as usize];
            if (s.stuff == Stuff::Glass) != want {
                continue;
            }
            let id = &mut slot[p.shape as usize];
            if *id == u32::MAX {
                *id = part.shapes.len() as u32;
                part.shapes.push(s.clone());
            }
            part.pieces.push(ModelPiece { shape: *id, ..*p });
        }
        scene.model(&part, material);
    }
}

fn ground_y(x: f64) -> f64 {
    GRADE * (ROW - x)
}

/// A slab between `z0` and `z1` from `x0` to `x1` whose top follows `top(x, z)`.
fn slab(
    s: &mut Scene,
    x0: f64,
    x1: f64,
    z0: f64,
    z1: f64,
    top: impl Fn(f64, f64) -> f64,
    mat: u32,
    a: f32,
) {
    let nx = ((x1 - x0) / 20.0).ceil().max(1.0) as usize;
    for i in 0..nx {
        let (a0, a1) = (
            x0 + (x1 - x0) * i as f64 / nx as f64,
            x0 + (x1 - x0) * (i + 1) as f64 / nx as f64,
        );
        let mut k = Mesher::default();
        let q = [
            DVec3::new(a0, 0.0, z0),
            DVec3::new(a1, 0.0, z0),
            DVec3::new(a1, 0.0, z1),
            DVec3::new(a0, 0.0, z1),
        ];
        let t: Vec<DVec3> = q
            .iter()
            .map(|p| DVec3::new(p.x, top(p.x, p.z), p.z))
            .collect();
        let b: Vec<DVec3> = t.iter().map(|p| *p - DVec3::Y * 1.5).collect();
        k.face(&[t[3], t[2], t[1], t[0]].map(|p| p), 0.0);
        k.face(&[b[0], b[1], b[2], b[3]], 0.0);
        for j in 0..4 {
            let (u, v) = (j, (j + 1) % 4);
            k.face(&[b[v], b[u], t[u], t[v]], 0.3);
        }
        s.once(&k.done(), mat, DVec3::ZERO, a);
    }
}

fn main() -> Res<()> {
    let opt = Options::from_args("sf_houses")?;
    let size = opt.size;
    let t = Instant::now();
    let row = painted_ladies_on(GRADE)?;
    println!(
        "painted ladies: {} pieces, {} shapes, {} triangles, {} contacts, built in {:.2} s",
        row.pieces.len(),
        row.shapes.len(),
        row.triangles(0),
        row.contacts.len(),
        t.elapsed().as_secs_f32()
    );
    for style in [
        RowStyle::Italianate,
        RowStyle::Stick,
        RowStyle::QueenAnne,
        RowStyle::QueenAnneTower,
    ] {
        let s = RowHouseSpec::new(style, 1);
        let m = row_house(&s)?;
        let c = row_house_city(&s);
        let tris = |l: usize| {
            c.iter()
                .map(|p| p.lods[l].mesh.indices.len() / 3)
                .sum::<usize>()
        };
        let mut stuffs: Vec<Stuff> = m.shapes.iter().map(|s| s.stuff).collect();
        stuffs.sort();
        stuffs.dedup();
        println!(
            "  {style:?}: {} pieces, {} / {} triangles; city {} parts, LOD triangles {} / {} / {}; stuff {stuffs:?}",
            m.pieces.len(),
            m.triangles(0),
            m.triangles(1),
            c.len(),
            tris(0),
            tris(1),
            tris(2)
        );
    }
    let (mut solid, mut clear) = (Scene::default(), Scene::default());
    layers(&row, &mut solid, &mut clear);
    // yards, sidewalk, kerb, Steiner, the far sidewalk and the lawn of Alamo Square rising west
    for lot in painted_ladies_lots(GRADE) {
        slab(
            &mut solid,
            lot.x,
            lot.x + lot.width,
            -16.0,
            0.0,
            |_, _| lot.y - 0.02,
            14,
            0.0,
        );
    }
    let sw = 12.0 * 0.3048;
    let road = 68.75 * 0.3048;
    slab(
        &mut solid,
        -60.0,
        ROW + 60.0,
        0.0,
        sw - 0.15,
        |x, _| ground_y(x),
        12,
        0.0,
    );
    slab(
        &mut solid,
        -60.0,
        ROW + 60.0,
        sw - 0.15,
        sw,
        |x, _| ground_y(x),
        15,
        0.0,
    );
    slab(
        &mut solid,
        -60.0,
        ROW + 60.0,
        sw,
        road - sw,
        |x, _| ground_y(x) - 0.15,
        13,
        (road * 0.5) as f32,
    );
    slab(
        &mut solid,
        -60.0,
        ROW + 60.0,
        road - sw,
        road,
        |x, _| ground_y(x),
        12,
        0.0,
    );
    slab(
        &mut solid,
        -60.0,
        ROW + 60.0,
        road,
        road + 140.0,
        |x, z| ground_y(x) + 0.3 + (z - road) * 0.2,
        14,
        0.0,
    );

    // a street of mixed houses, flat
    let styles = [
        (RowStyle::Italianate, false, false),
        (RowStyle::Stick, false, true),
        (RowStyle::QueenAnne, false, false),
        (RowStyle::QueenAnne, true, false),
        (RowStyle::Italianate, true, true),
        (RowStyle::QueenAnneTower, false, false),
        (RowStyle::Stick, true, false),
        (RowStyle::QueenAnne, false, true),
    ];
    let mut x = 0.0;
    for (i, (style, mirror, garage)) in styles.iter().enumerate() {
        let s = RowHouseSpec {
            mirror: *mirror,
            garage: *garage,
            ..RowHouseSpec::new(*style, 40 + i as u64)
        };
        let mut m = row_house(&s)?;
        for p in &mut m.pieces {
            p.tint += 8.0 * (8 + i) as f32;
        }
        let mut placed = BuildingModel::default();
        placed.append(&m, DVec3::new(x, 0.0, STREET_Z), 0.0);
        layers(&placed, &mut solid, &mut clear);
        x += s.lot_width;
    }
    slab(
        &mut solid,
        -20.0,
        x + 20.0,
        STREET_Z - 16.0,
        STREET_Z,
        |_, _| -0.02,
        14,
        0.0,
    );
    slab(
        &mut solid,
        -20.0,
        x + 20.0,
        STREET_Z,
        STREET_Z + sw,
        |_, _| 0.0,
        12,
        0.0,
    );
    slab(
        &mut solid,
        -20.0,
        x + 20.0,
        STREET_Z + sw,
        STREET_Z + 60.0,
        |_, _| -0.15,
        13,
        (STREET_Z + road * 0.5) as f32,
    );

    // flats over shops, like Haight Street
    let shops = [
        RowStyle::Italianate,
        RowStyle::QueenAnne,
        RowStyle::Stick,
        RowStyle::Italianate,
        RowStyle::QueenAnne,
        RowStyle::Stick,
    ];
    let mut sx = 0.0;
    for (i, style) in shops.iter().enumerate() {
        let s = RowHouseSpec {
            mirror: i % 2 == 1,
            ..RowHouseSpec::over_shop(*style, 70 + i as u64)
        };
        let mut m = row_house(&s)?;
        for p in &mut m.pieces {
            p.tint += 8.0 * (2 + 2 * i) as f32;
        }
        let mut placed = BuildingModel::default();
        placed.append(&m, DVec3::new(sx, 0.0, SHOP_Z), 0.0);
        layers(&placed, &mut solid, &mut clear);
        sx += s.lot_width;
    }
    slab(
        &mut solid,
        -20.0,
        sx + 20.0,
        SHOP_Z - 16.0,
        SHOP_Z + 0.02,
        |_, _| -0.02,
        14,
        0.0,
    );
    slab(
        &mut solid,
        -20.0,
        sx + 20.0,
        SHOP_Z,
        SHOP_Z + sw,
        |_, _| 0.0,
        12,
        0.0,
    );
    slab(
        &mut solid,
        -20.0,
        sx + 20.0,
        SHOP_Z + sw,
        SHOP_Z + 60.0,
        |_, _| -0.15,
        13,
        (SHOP_Z + road * 0.5) as f32,
    );

    let away = (
        [1.0e6, 1.0e6, 1.0e6],
        [1.0e6 + 1.0, 1.0e6 + 1.0, 1.0e6 + 1.0],
    );
    let yl = |x: f64| ground_y(x) as f32;
    let hill = |x: f64, z: f64| ground_y(x) as f32 + 0.3 + ((z - road) * 0.2) as f32;
    let views = [
        // the postcard: from the slope of Alamo Square across Steiner, looking east and down a little
        View {
            name: "sf_houses_postcard",
            cam: look(
                size,
                [17.0, hill(17.0, 74.0) + 1.7, 74.0],
                [28.5, yl(28.5) + 6.5, 0.0],
                33.0,
                0.0,
                0.5,
                2000.0,
            ),
            sun: ([27.0, 8.0, 10.0], 70.0),
            reach: 120.0,
            exposure: 0.48,
            mirror: 0.0,
            hall: away,
            haze: 0.0006,
        },
        // close: the stoop and bay of 714
        View {
            name: "sf_houses_stoop",
            cam: look(
                size,
                [32.0, yl(32.0) + 1.65, 9.0],
                [35.2, yl(35.0) + 4.0, -3.0],
                55.0,
                0.05,
                0.2,
                500.0,
            ),
            sun: ([34.0, 6.0, -3.0], 16.0),
            reach: 40.0,
            exposure: 0.48,
            mirror: 0.0,
            hall: away,
            haze: 0.0004,
        },
        // a street of mixed styles, looking along the fronts
        View {
            name: "sf_houses_street",
            cam: look(
                size,
                [x as f32 + 6.0, 1.7, STREET_Z as f32 + 14.0],
                [x as f32 * 0.45, 6.0, STREET_Z as f32 - 2.0],
                52.0,
                0.05,
                0.3,
                1000.0,
            ),
            sun: ([x as f32 * 0.5, 6.0, STREET_Z as f32], 45.0),
            reach: 80.0,
            exposure: 0.48,
            mirror: 0.0,
            hall: away,
            haze: 0.0006,
        },
        // Haight Street: storefronts under the bays, from across the street
        View {
            name: "sf_houses_shops",
            cam: look(
                size,
                [sx as f32 * 0.62, 1.65, SHOP_Z as f32 + 16.0],
                [sx as f32 * 0.4, 4.5, SHOP_Z as f32],
                50.0,
                0.05,
                0.3,
                1000.0,
            ),
            sun: ([sx as f32 * 0.5, 6.0, SHOP_Z as f32], 40.0),
            reach: 70.0,
            exposure: 0.48,
            mirror: 0.0,
            hall: away,
            haze: 0.0006,
        },
    ];
    let wanted: Vec<View> = views
        .into_iter()
        .filter(|v| opt.view == "all" || v.name.ends_with(&opt.view))
        .collect();
    draw(&solid, &clear, include_str!("material.wgsl"), &wanted, &opt)?;
    Ok(())
}
