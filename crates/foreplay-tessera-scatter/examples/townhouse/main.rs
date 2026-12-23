// SPDX-License-Identifier: MPL-2.0
//! Draws a brick townhouse whose every brick, slate and moulding is a real piece.
//!
//! `cargo run --release -p foreplay-tessera-scatter --example townhouse -- [--view front|closeup|roof|all]
//!  [--size WxH] [--samples S] [--out DIR]`

mod house;
mod render;

use std::time::Instant;

use house::{House, Scene, Shared};
use render::{Options, Res, View, draw, look};

fn views(size: (u32, u32)) -> Vec<View> {
    let look = |eye, target, fov, rise| look(size, eye, target, fov, rise, 0.1, 120.0);
    vec![
        View { name: "townhouse_front", cam: look([1.3, 3.4, 17.5], [3.4, 3.4, 0.0], 56.0, 0.44), sun: ([3.6, 6.5, 0.0], 13.0), reach: 30.0, exposure: 0.70 },
        View { name: "townhouse_closeup", cam: look([1.62, 2.35, 4.0], [2.78, 2.34, 0.0], 42.0, 0.0), sun: ([2.8, 2.6, 0.5], 4.6), reach: 30.0, exposure: 0.76 },
        View { name: "townhouse_roof", cam: look([0.15, 13.1, 5.9], [2.75, 12.25, 0.0], 47.0, 0.0), sun: ([3.0, 12.5, -0.5], 6.5), reach: 30.0, exposure: 0.70 },
    ]
}

fn main() -> Res<()> {
    let opt = Options::from_args("townhouse")?;
    let t = Instant::now();
    let mut s = Scene::default();
    let shared = Shared::new(&mut s);
    let main = House { x0: 0.0, modules: 21, bays: vec![1.32, 3.65, 5.98], door_bay: 1, up: 0.0, tint: 0.0, seed: 11 };
    let wide = main.width();
    house::build(&mut s, &shared, &main)?;
    let own = s.instances.len();
    let cook_main = t.elapsed();
    let left = House { x0: -1.05 - 6.29, modules: 18, bays: vec![1.25, 3.145, 5.04], door_bay: 0, up: 0.3, tint: 1.0, seed: 500 };
    let right = House { x0: wide + 1.05, modules: 18, bays: vec![1.25, 3.145, 5.04], door_bay: 2, up: -0.45, tint: 2.0, seed: 900 };
    house::build(&mut s, &shared, &left)?;
    house::build(&mut s, &shared, &right)?;
    house::ground(&mut s, &[(-1.05, 0.0), (wide, wide + 1.05)], -8.0, 16.0)?;
    let cook = t.elapsed();
    let full = |i: &[foreplay_tessera_scatter::ScatterInstance]| -> usize { i.iter().map(|i| s.protos[i.proto as usize].lods[0].indices.len() / 3).sum() };
    println!(
        "townhouse: {own} pieces, {} triangles at full detail, cooked in {:.2} s; whole street: {} pieces, {} shapes, {} triangles, {:.2} s",
        full(&s.instances[..own]), cook_main.as_secs_f32(), s.instances.len(), s.protos.len(), full(&s.instances), cook.as_secs_f32()
    );
    draw(&s, include_str!("material.wgsl"), &views(opt.size), &opt)
}
