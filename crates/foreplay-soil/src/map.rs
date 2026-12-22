// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Tells every other system what has happened to a [`Soil`]: writes it into the shared
//! [`GroundMap`], one map cell per column.

use crate::{Horizon, Soil};
use foreplay_ground::GroundMap;

/// A soil's side of the shared map: the map, and what it was like untouched.
#[derive(Clone, Debug)]
pub struct SoilMap {
    pub map: GroundMap,
    /// Height, living cover and wear per column.
    rest: Vec<[f32; 3]>,
}

impl SoilMap {
    /// Takes the soil as it is now for untouched.
    #[must_use]
    pub fn new(soil: &Soil) -> SoilMap {
        let map = GroundMap::new([soil.n; 2], soil.cell, [soil.origin.0, soil.origin.1]);
        let mut s = SoilMap { map, rest: (0..soil.top.len()).map(|k| [soil.top[k], cover(soil, k), worn(soil, k)]).collect() };
        s.update(soil);
        s
    }

    /// Writes what has changed. Readers find it with [`GroundMap::changed_since`].
    pub fn update(&mut self, soil: &Soil) {
        let rest = &self.rest;
        self.map.update(|k, c| {
            c.height = soil.top[k] - rest[k][0];
            c.loose = soil.turned[k].total();
            c.sat = soil.wet[k].surface(0.0);
            c.film = soil.wet[k].film + soil.pond[k];
            c.wear = (worn(soil, k) - rest[k][2]).max(0.0);
            c.growth = cover(soil, k) - rest[k][1];
        });
    }
}

/// How worn column `k` is, 0..1: dug, its moss pressed flat by a foot, or its turned soil packed.
fn worn(soil: &Soil, k: usize) -> f32 {
    let moss = Horizon::Moss.index();
    let natural = soil.kg[k][moss] / Horizon::Moss.stuff().rho;
    let crushed = if natural > 1e-4 { 1.0 - (soil.t[k][moss] / natural).min(1.0) } else { 0.0 };
    if soil.dug[k] { 1.0 } else { crushed.max(soil.packed[k] / 0.2).clamp(0.0, 1.0) }
}

/// Living cover of column `k`, 0..1: moss a centimetre thick covers the ground, unless soil has
/// been thrown over it.
fn cover(soil: &Soil, k: usize) -> f32 {
    let thick = soil.kg[k][Horizon::Moss.index()] / Horizon::Moss.stuff().rho;
    let buried = (soil.turned_depth(k) / 0.01).min(1.0);
    (thick / 0.01).min(1.0) * (1.0 - buried)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_map_shows_the_hole_the_heap_and_the_footprint_and_only_there() {
        let mut soil = Soil::forest(160, 0.02, 5, false);
        let mut shared = SoilMap::new(&soil);
        assert!(shared.map.cells().iter().all(|c| c.height == 0.0 && c.loose == 0.0 && c.wear == 0.0 && c.growth == 0.0));
        let mut seen = shared.map.version();
        let column = |soil: &Soil, x, z| soil.at(x, z).map(|(i, j)| soil.idx(i, j)).expect("inside");
        // dig where the moss is thickest, away from the border
        let inner = (40 * 160..120 * 160).filter(|k| (40..120).contains(&(k % 160)));
        let mossy = inner.max_by(|a, b| soil.kg[*a][0].total_cmp(&soil.kg[*b][0])).expect("columns");
        let (x, z) = soil.centre(mossy % 160, mossy / 160);
        let (hole, heap) = (column(&soil, x, z), column(&soil, x + 0.4, z));
        let spoil = soil.dig(x, z, 0.12, 0.10);
        soil.spill(x + 0.4, z, 0.12, &spoil);
        shared.update(&soil);
        let c = shared.map.cells();
        assert!(c[hole].height < -0.05 && c[hole].wear > 0.99 && c[hole].growth < -0.5, "{:?}", c[hole]);
        assert!(c[heap].height > 0.02 && c[heap].loose > 1.0 && c[heap].growth <= 0.0, "{:?}", c[heap]);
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
