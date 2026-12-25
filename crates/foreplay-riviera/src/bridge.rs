// SPDX-License-Identifier: MPL-2.0
//! A low stone bridge with a level road, laid by Polymour's bridge mason.
//!
//! The water is height 0 and the road runs along z, as roads do in a level.

use crate::church::{PALE, Structure};
use crate::house::block;
use crate::sculpt::v3;
use bevy_math::{DMat3, DVec3};
use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::handmade_kit::Rng;
use foreplay_polyamour::stone_bridge::{BridgeSpec, stone_bridge};

#[derive(Clone, Debug, PartialEq)]
pub struct CrossingSpec {
    /// Between the banks, and of the walls beyond them on each side.
    pub long: f64,
    pub approach: f64,
    /// Over the parapets.
    pub wide: f64,
    /// Road over the water.
    pub high: f64,
    /// How far the piers go down under the water.
    pub sunk: f64,
    pub seed: u64,
}

impl Default for CrossingSpec {
    fn default() -> Self {
        Self { long: 29.5, approach: 6.0, wide: 8.8, high: 3.0, sunk: 2.6, seed: 1 }
    }
}

/// Builds the bridge: as few arches as fit under the road, which spring a little under the water
/// when it lies low.
///
/// # Errors
/// Names the measure that makes no bridge.
pub fn crossing(s: &CrossingSpec) -> Result<Structure, String> {
    let (ring, hood, cover, pier) = (0.46, 0.09, 0.30, 1.8);
    let over = ring + hood + cover;
    let spring = 0.25;
    // the springing may lie 1.2 m under the water
    let largest = (s.high + 1.2 - spring - over).max(1.2);
    let n = (1..20).find(|n| (s.long - f64::from(n - 1) * pier) / f64::from(*n) * 0.5 <= largest).unwrap_or(20);
    let span = (s.long - f64::from(n - 1) * pier) / f64::from(n);
    // the middle arches are a little wider, as over the deep of the river
    let share = |k: i32| 1.0 + 0.10 * (0.5 - (f64::from(k) + 0.5 - f64::from(n) * 0.5).abs() / f64::from(n)) * f64::from(i32::from(n > 2));
    let sum: f64 = (0..n).map(share).sum();
    let spans: Vec<f64> = (0..n).map(|k| span * f64::from(n) * share(k) / sum).collect();
    let r = spans.iter().fold(0.0f64, |a, b| a.max(b * 0.5));
    let zero = s.high - (spring + r + over);
    let spec = BridgeSpec { seed: s.seed, spans, pier, width: s.wide, spring, foot: (s.sunk + zero).clamp(0.4, 6.0), ring: [ring, hood], cover, slope: 0.0, approach: s.approach, parapet: 0.80, cutwater: 1.35 };
    let mut all = stone_bridge(&spec)?;
    // nobody sees the earth inside; the road gets larger, flatter stones than its cobbles
    let shapes = std::mem::take(&mut all.shapes);
    all.pieces.retain(|p| p.bears && shapes[p.shape as usize].stuff != Stuff::Earth);
    all.shapes = shapes;
    // a level is one mesh, so it takes the middle one of the three levels of every stone; the walls
    // are of field stones, browner and paler ones mixed
    let mut rng = Rng::new(s.seed ^ 0xB41D);
    for q in &mut all.shapes {
        if q.lods.len() > 2 {
            q.lods.remove(0);
        }
        q.stuff = match q.stuff {
            Stuff::Granite if rng.next() < 0.62 => Stuff::Travertine,
            Stuff::Granite | Stuff::Sandstone => PALE,
            s => s,
        };
    }
    let (half, side) = (spec.half_length() - 0.02, s.wide * 0.5 - 0.38);
    let road = spec.road(0.0);
    let mut x = -half;
    while x < half - 0.05 {
        let row = (0.30 + 0.12 * rng.next()).min(half - x);
        let mut z = -side;
        while z < side - 0.02 {
            let mut long = 0.42 + 0.42 * rng.next();
            if side - z - long < 0.30 {
                long = side - z;
            }
            // worn ruts
            let mid = z + long * 0.5;
            let rut = [-2.3f64, -0.9, 0.9, 2.3].iter().map(|c| (-((mid - c) / 0.22).powi(2)).exp()).sum::<f64>();
            let top = road - 0.012 * rut + rng.pm(0.006);
            all.once(block(v3(x + 0.004, road - 0.16, z + 0.004), v3(x + row - 0.004, top, z + long - 0.004), 0.018), if rng.next() < 0.16 { Stuff::Travertine } else { PALE });
            z += long;
        }
        x += row;
    }
    // the mason works along x
    let turn = DMat3::from_rotation_y(std::f64::consts::FRAC_PI_2);
    let mut model = BuildingModel { shapes: all.shapes.clone(), ..BuildingModel::default() };
    for p in &all.pieces {
        let at = |c: usize| v3(f64::from(p.m[0][c]), f64::from(p.m[1][c]), f64::from(p.m[2][c]));
        let (cols, pos) = ([at(0), at(1), at(2)].map(|c| turn * c), turn * at(3) + DVec3::Y * zero);
        let mut q = *p;
        for (r, row) in q.m.iter_mut().enumerate() {
            *row = [cols[0][r] as f32, cols[1][r] as f32, cols[2][r] as f32, pos[r] as f32];
        }
        model.pieces.push(q);
    }
    Ok(Structure { model, eave: s.high, ..Structure::default() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_road_lies_where_it_should() {
        for (long, high) in [(29.5, 3.0), (12.0, 6.0), (60.0, 4.0)] {
            let c = crossing(&CrossingSpec { long, high, ..CrossingSpec::default() }).unwrap();
            let (lo, hi) = c.model.bounds().unwrap();
            // the parapet stands 0.95 m over the road
            assert!((hi.y - high - 0.95).abs() < 0.10, "{hi}");
            assert!((hi.z - (long * 0.5 + 6.0)).abs() < 0.2 && hi.x < 6.0 && lo.y < -1.5, "{lo} {hi}");
        }
    }
}
