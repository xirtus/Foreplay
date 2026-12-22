// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Tells every other system what has happened to a [`Soil`]: writes it into the shared
//! [`GroundMap`], one map cell per column.

use crate::{Horizon, Soil};
use foreplay_ground::GroundMap;

/// A soil's side of the shared map: the map, and the surface it was untouched with.
#[derive(Clone, Debug)]
pub struct SoilMap {
    pub map: GroundMap,
    rest: Vec<f32>,
}

impl SoilMap {
    /// Takes the soil as it is now for untouched.
    #[must_use]
    pub fn new(soil: &Soil) -> SoilMap {
        let map = GroundMap::new([soil.n; 2], soil.cell, [soil.origin.0, soil.origin.1]);
        let mut s = SoilMap { map, rest: soil.top.clone() };
        s.update(soil);
        s
    }

    /// Writes what has changed. Readers find it with [`GroundMap::changed_since`].
    pub fn update(&mut self, soil: &Soil) {
        let rest = &self.rest;
        self.map.update(|k, c| {
            let moss = Horizon::Moss.index();
            let natural = soil.kg[k][moss] / Horizon::Moss.stuff().rho;
            // how flat a foot has pressed the moss, and how hard the turned soil is packed
            let crushed = if natural > 1e-4 { 1.0 - (soil.t[k][moss] / natural).min(1.0) } else { 0.0 };
            c.height = soil.top[k] - rest[k];
            c.loose = soil.turned[k].total();
            c.sat = soil.wet[k].surface(0.0);
            c.film = soil.wet[k].film + soil.pond[k];
            c.wear = if soil.dug[k] { 1.0 } else { crushed.max(soil.packed[k] / 0.2).clamp(0.0, 1.0) };
            // moss a centimetre thick covers the ground, unless soil has been thrown over it
            let buried = (soil.turned_depth(k) / 0.01).min(1.0);
            c.growth = (natural / 0.01).min(1.0) * (1.0 - buried);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_map_shows_the_hole_the_heap_and_the_footprint_and_only_there() {
        let mut soil = Soil::forest(160, 0.02, 5, false);
        let mut shared = SoilMap::new(&soil);
        assert!(shared.map.cells().iter().all(|c| c.height == 0.0 && c.loose == 0.0));
        let mut seen = shared.map.version();
        let column = |soil: &Soil, x, z| soil.at(x, z).map(|(i, j)| soil.idx(i, j)).expect("inside");
        let (hole, heap) = (column(&soil, -1.0, -1.0), column(&soil, -0.6, -1.0));
        let spoil = soil.dig(-1.0, -1.0, 0.12, 0.10);
        soil.spill(-0.6, -1.0, 0.12, &spoil);
        shared.update(&soil);
        let c = shared.map.cells();
        assert!(c[hole].height < -0.05 && c[hole].wear == 1.0, "{:?}", c[hole]);
        assert!(c[heap].height > 0.02 && c[heap].loose > 1.0 && c[heap].growth < 0.1, "{:?}", c[heap]);
        // every kilogram of the heap is in the map
        let kg = c.iter().map(|c| f64::from(c.loose)).sum::<f64>() * f64::from(soil.cell * soil.cell);
        assert!((kg - f64::from(spoil.total())).abs() < 0.01 * kg, "{kg} of {}", spoil.total());
        let tiles = shared.map.changed_since(&mut seen);
        assert!((1..=4).contains(&tiles.len()), "{} of 25 tiles are sent", tiles.len());

        let walked = (0..160 * 160).max_by(|a, b| soil.t[*a][0].total_cmp(&soil.t[*b][0])).expect("moss");
        let (x, z) = soil.centre(walked % 160, walked / 160);
        let before = shared.map.cells()[walked].wear;
        soil.press(x, z, 0.14, 0.05, 0.3, 80.0);
        shared.update(&soil);
        assert!(shared.map.cells()[walked].wear > before + 0.1, "a step leaves its mark");
    }
}
