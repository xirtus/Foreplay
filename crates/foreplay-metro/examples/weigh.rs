// SPDX-License-Identifier: MPL-2.0
//! Prints what shops, parked cars and bicycles weigh: distinct triangles, drawn ones, seconds.
use foreplay_metro::building::{BuildingSpec, building};
use foreplay_metro::goods::SHOPS;
use foreplay_metro::works::Works;
use std::time::Instant;

fn tell(name: &str, make: impl FnOnce() -> Works) {
    let t = Instant::now();
    let w = make();
    let tris = |s: usize| w.model.shapes[s].lods[0].mesh.indices.len() / 3;
    let own: usize = (0..w.model.shapes.len()).map(tris).sum();
    let drawn: usize = w.model.pieces.iter().map(|p| tris(p.shape as usize)).sum();
    println!("{name:24} {own:8} distinct {drawn:9} drawn, {} shapes, {} pieces, {:.1} s", w.model.shapes.len(), w.model.pieces.len(), t.elapsed().as_secs_f32());
}

fn main() {
    let what = std::env::args().nth(1).unwrap_or_default();
    if what != "cars" {
        for shop in SHOPS {
            tell(shop.0, || building(&BuildingSpec { shop, ..BuildingSpec::pick(5, 11.4, 18.0) }));
        }
    }
    if what != "shops" {
        for (k, c) in foreplay_crumple::CARS.iter().enumerate() {
            tell(c.name, || foreplay_metro::parked::car_at_kerb(k, None));
        }
    }
}
