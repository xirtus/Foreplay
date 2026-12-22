// SPDX-License-Identifier: MPL-2.0
//! A static drainage bake with cheap analytic weather queries.
//!
//! Clean-room technique references: RainGame's `fillBasins` (pavement.js) and
//! `poolAt` / `tireWetness` (waterfield.js). Fluid Flux's material-function
//! reuse and render-target dependencies are inventoried in
//! docs/ports/rewrite-source-audit. This CPU approximation uses an open
//! rectangular catchment, independent of the material or mesh renderer.
//! It models equilibrium wetness, not conservation over a sequence of storms.

use bevy_math::{Vec2, Vec3};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaterSample {
    /// Dimensionless tire contact and surface sheen, 0..1.
    pub wetness: f32,
    /// Mean water film plus trapped depth, metres.
    pub depth: f32,
    /// Downhill XZ surface velocity in metres per second.
    pub flow: Vec2,
    /// Wave displacement from mean depth, metres.
    pub ripple: f32,
    /// Unit Y-up normal of the local wave perturbation.
    pub normal: Vec3,
}

const DRY: WaterSample = WaterSample {
    wetness: 0.,
    depth: 0.,
    flow: Vec2::ZERO,
    ripple: 0.,
    normal: Vec3::Y,
};

#[derive(Clone, Copy, Debug)]
struct Cell {
    basin: f32,
    slope: Vec2,
    catchment: f32,
}

#[derive(Clone, Debug)]
pub struct SurfaceWater {
    width: usize,
    depth: usize,
    origin: Vec2,
    spacing: f32,
    cells: Vec<Cell>,
}

// Levels enter the heap only after finite-height checks. Stable cell IDs
// break ties on flat saddles so the same terrain yields the same watershed.
#[derive(PartialEq, Clone, Copy)]
struct Spill(f32, usize);
impl Eq for Spill {}
impl PartialOrd for Spill {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Spill {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .0
            .partial_cmp(&self.0)
            .unwrap()
            .then(other.1.cmp(&self.1))
    }
}

fn neighbours(i: usize, w: usize, n: usize) -> impl Iterator<Item = (usize, Vec2)> {
    let x = i % w;
    [
        (x > 0, i.wrapping_sub(1), Vec2::NEG_X),
        (x + 1 < w, i + 1, Vec2::X),
        (i >= w, i.wrapping_sub(w), Vec2::NEG_Y),
        (i + w < n, i + w, Vec2::Y),
    ]
    .into_iter()
    .filter_map(|(valid, j, d)| valid.then_some((j, d)))
}

impl SurfaceWater {
    /// Sample a regular XZ grid with open perimeter drains. Coordinates,
    /// uniform sample spacing and elevations use metres. O(N log N) once.
    pub fn bake(
        width: usize,
        depth: usize,
        origin: Vec2,
        spacing: f32,
        height: impl Fn(f32, f32) -> f32,
    ) -> Result<Self, &'static str> {
        let n = width.checked_mul(depth).ok_or("drainage grid overflow")?;
        if width < 2
            || depth < 2
            || n > 4_194_304
            || !origin.is_finite()
            || !spacing.is_finite()
            || spacing < 0.001
        {
            return Err("invalid drainage grid");
        }
        let mut terrain = Vec::with_capacity(n);
        let mut order = Vec::with_capacity(n);
        let mut level = vec![f32::INFINITY; n];
        let mut parent = vec![usize::MAX; n];
        let mut queue = BinaryHeap::new();
        for (i, spill) in level.iter_mut().enumerate() {
            let (x, z) = (i % width, i / width);
            let p = origin + Vec2::new(x as f32, z as f32) * spacing;
            if !p.is_finite() {
                return Err("non-finite drainage coordinates");
            }
            let y = height(p.x, p.y);
            if !y.is_finite() || y.abs() > 1e7 {
                return Err("invalid ground elevation");
            }
            terrain.push(y);
            if x == 0 || x + 1 == width || z == 0 || z + 1 == depth {
                *spill = y;
                queue.push(Spill(y, i));
            }
        }
        // Minimax path to an open edge. The first visit is optimal because
        // a later frontier can only offer a level at least as high.
        while let Some(Spill(h, i)) = queue.pop() {
            order.push(i);
            for (j, _) in neighbours(i, width, n) {
                if level[j].is_infinite() {
                    parent[j] = i;
                    level[j] = h.max(terrain[j]);
                    queue.push(Spill(level[j], j));
                }
            }
        }
        let mut cells = vec![
            Cell {
                basin: 0.,
                slope: Vec2::ZERO,
                catchment: 1.
            };
            n
        ];
        // Descending order lets all upstream contributors reach each cell
        // before routing to the steepest lower outlet. Flats use flood parents.
        for &i in order.iter().rev() {
            cells[i].basin = level[i] - terrain[i];
            if parent[i] == usize::MAX {
                continue;
            }
            let mut outlet = parent[i];
            let mut gradient = Vec2::ZERO;
            for (j, direction) in neighbours(i, width, n) {
                if level[j] < level[outlet] {
                    outlet = j;
                }
                gradient += direction * (level[i] - level[j]).max(0.);
            }
            cells[i].slope = gradient / spacing;
            cells[outlet].catchment += cells[i].catchment;
        }
        Ok(Self {
            width,
            depth,
            origin,
            spacing,
            cells,
        })
    }

    fn film(&self, x: f32, z: f32, rain: f32) -> WaterSample {
        let uv = (Vec2::new(x, z) - self.origin) / self.spacing;
        if !rain.is_finite()
            || rain <= 0.
            || !uv.is_finite()
            || uv.min_element() < 0.
            || uv.x > (self.width - 1) as f32
            || uv.y > (self.depth - 1) as f32
        {
            return DRY;
        }
        let rain = rain.min(1.);
        let i = (uv.x as usize).min(self.width - 2);
        let j = (uv.y as usize).min(self.depth - 2);
        let a = uv.x - i as f32;
        let b = uv.y - j as f32;
        let k = i + j * self.width;
        let mut water = DRY;
        for (idx, w) in [
            (k, (1. - a) * (1. - b)),
            (k + 1, a * (1. - b)),
            (k + self.width, (1. - a) * b),
            (k + self.width + 1, a * b),
        ] {
            let c = self.cells[idx];
            // Calibrated wet-film model: a thin sheet, up to 2 mm in drainage
            // channels, and up to 25 mm of standing water at full rain.
            let channel = (c.catchment.sqrt() - 1.).clamp(0., 12.) / 12.;
            let sheet = rain * (0.00025 + 0.00175 * channel);
            let pool = c.basin.min(0.025) * rain;
            water.depth += w * (sheet + pool);
            water.wetness += w * (rain * 0.18 + sheet * 140. + pool * 95.).min(1.);
            // Wide shallow sheet approximation, effective roughness n=0.025.
            let slope = c.slope.length();
            if slope > 0. && pool == 0. {
                let speed = (sheet.powf(2. / 3.) * slope.sqrt() / 0.025).min(2.);
                water.flow += c.slope / slope * (w * speed);
            }
        }
        water.wetness = water.wetness.clamp(0., 1.);
        water
    }

    /// Continuous wheel contact at one suspension socket, independent of
    /// visual animation time. Call per tire, rather than at the chassis centre.
    pub fn tire_wetness(&self, x: f32, z: f32, rain: f32) -> f32 {
        self.film(x, z, rain).wetness
    }

    /// Bilinear sample at world XZ. Rain is clamped to 0..1. Outside the
    /// catchment returns dry. Phase is in seconds and never changes tire grip.
    pub fn sample(&self, x: f32, z: f32, rain: f32, time: f32) -> WaterSample {
        let mut water = self.film(x, z, rain);
        if water.depth <= 0. || !time.is_finite() {
            return water;
        }
        // Two crossed, advected finite-depth capillary-gravity waves.
        // Hold local depth and flow fixed for the analytic normal.
        let mut gradient = Vec2::ZERO;
        let p = Vec2::new(x, z) - self.origin;
        let amplitude = (0.09 * water.depth).min(0.00075);
        for (direction, k) in [(Vec2::new(0.8, 0.6), 47.), (Vec2::new(-0.6, 0.8), 79.)] {
            let omega = ((9.81 * k + 0.000073 * k * k * k) * (k * water.depth).tanh()).sqrt();
            let phase = k * p.dot(direction) - (omega + k * water.flow.dot(direction)) * time;
            if phase.is_finite() {
                let (s, c) = phase.sin_cos();
                water.ripple += amplitude * s;
                gradient += direction * (amplitude * k * c);
            }
        }
        water.normal = Vec3::new(-gradient.x, 1., -gradient.y).normalize();
        water
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spill_matches_independent_threshold_reachability() {
        // Flood outward from the query at each possible water level. Unlike
        // the bake this oracle has no priority queue or stored flow paths.
        let (w, h) = (9, 7);
        let y = |x: usize, z: usize| ((x * 13 + z * 5 + x * z * 7) % 11) as f32;
        let field =
            SurfaceWater::bake(w, h, Vec2::ZERO, 1., |x, z| y(x as usize, z as usize)).unwrap();
        for x in 0..w {
            for z in 0..h {
                let spill = (y(x, z) as usize..=10)
                    .find(|&level| {
                        let mut stack = vec![(x, z)];
                        let mut seen = [[false; 9]; 7];
                        while let Some((a, b)) = stack.pop() {
                            if seen[b][a] || y(a, b) > level as f32 {
                                continue;
                            }
                            if a == 0 || b == 0 || a == w - 1 || b == h - 1 {
                                return true;
                            }
                            seen[b][a] = true;
                            stack.extend([(a - 1, b), (a + 1, b), (a, b - 1), (a, b + 1)]);
                        }
                        false
                    })
                    .unwrap();
                assert_eq!(field.cells[x + z * w].basin, spill as f32 - y(x, z));
            }
        }
    }

    #[test]
    fn tire_contacts_follow_basin_and_drain() {
        let road = |drain: bool| {
            SurfaceWater::bake(7, 7, Vec2::splat(-3.), 1., |x, z| {
                if z == 0. && (x == 0. || drain && x > 0.) {
                    0.
                } else {
                    0.018
                }
            })
            .unwrap()
        };
        let wet = road(false);
        let open = road(true);
        let wheel = wet.tire_wetness(0., 0., 1.);
        assert!(wheel > 0.95 && wet.tire_wetness(-1., 0., 1.) < 0.5);
        assert!(open.tire_wetness(0., 0., 1.) < 0.5);
        assert!(wet.sample(0., 0., 1., 0.).depth > 0.018);
        assert!(open.sample(0., 0., 1., 0.).depth < 0.0021);
        let mid = wet.tire_wetness(-0.5, 0., 1.);
        assert!((mid - (wheel + wet.tire_wetness(-1., 0., 1.)) * 0.5).abs() < 1e-6);
    }

    #[test]
    fn flow_moves_down_grade_and_animation_cannot_pump_grip() {
        let grid = SurfaceWater::bake(17, 9, Vec2::ZERO, 0.5, |x, _| 0.02 * x).unwrap();
        let a = grid.sample(2., 2., 0.85, 0.);
        let b = grid.sample(2., 2., 0.85, 1.);
        assert!(a.flow.x < 0. && a.flow.y.abs() < 1e-6);
        assert!(a.depth > grid.sample(7., 2., 0.85, 0.).depth);
        assert_eq!(a.wetness, b.wetness);
        assert_eq!(a.wetness, grid.tire_wetness(2., 2., 0.85));
        assert_ne!(a.ripple, b.ripple);
        assert_ne!(a.normal, b.normal);
        assert!(b.ripple.abs() < b.depth && (b.normal.length() - 1.).abs() < 1e-6);
        assert_eq!(grid.sample(2., 2., 0., 1.), DRY);
        assert_eq!(grid.sample(-0.1, 2., 1., 1.), DRY);
        assert_eq!(grid.sample(8., 4., 2., 1.), grid.sample(8., 4., 1., 1.));
    }

    #[test]
    fn rejects_invalid_bakes_before_allocation() {
        for (w, h, s) in [
            (usize::MAX, 2, 1.),
            (1, 2, 1.),
            (2, 2, f32::NAN),
            (3, 3, -1.),
        ] {
            assert!(SurfaceWater::bake(w, h, Vec2::ZERO, s, |_, _| panic!()).is_err());
        }
        assert!(SurfaceWater::bake(2, 2, Vec2::ZERO, 1., |_, _| f32::NAN).is_err());
    }
}
