// SPDX-License-Identifier: MPL-2.0
//! Prints what every kind of house with its shop weighs: distinct triangles, and drawn ones.
use foreplay_metro::building::{BuildingSpec, building};
use foreplay_metro::goods::SHOPS;

fn main() {
    for (k, shop) in SHOPS.iter().enumerate() {
        let w = building(&BuildingSpec { shop: *shop, ..BuildingSpec::pick(5, 11.4, 18.0) });
        let m = &w.model;
        let tris = |s: usize| m.shapes[s].lods[0].mesh.indices.len() / 3;
        let own: usize = (0..m.shapes.len()).map(tris).sum();
        let drawn: usize = m.pieces.iter().map(|p| tris(p.shape as usize)).sum();
        println!("{k:2} {:24} {:8} distinct {:9} drawn, {} shapes, {} pieces", shop.0, own, drawn, m.shapes.len(), m.pieces.len());
    }
}
