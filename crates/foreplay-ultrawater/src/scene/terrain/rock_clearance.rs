//! Port of `src/scene/rockClearance.js`: conservative eight-sided footprints
//! of the placed rocks, so vegetation never grows through a boulder.

use super::js;

#[derive(Clone, Copy, Debug)]
struct Bounds {
    west: f64,
    east: f64,
    bottom: f64,
    top: f64,
    south: f64,
    north: f64,
    lo_sum: f64,
    hi_sum: f64,
    lo_diff: f64,
    hi_diff: f64,
}

/// The `clear(p, radius, height, dx, dz)` predicate `rockClearance` returns.
pub struct RockClearance {
    bounds: Vec<Bounds>,
}

/// `rockClearance(base, models, meshes)`: project every rock (model `m` uses
/// `meshes[m]` when given, else `base`).
pub fn rock_clearance(base: &[f32], models: &[f32], meshes: Option<&[&[f32]]>) -> RockClearance {
    let mut bounds = Vec::new();
    for (mi, m) in models.chunks_exact(16).enumerate() {
        let positions = meshes.map_or(base, |ms| ms[mi]);
        let mut b = Bounds {
            west: f64::INFINITY,
            east: f64::NEG_INFINITY,
            bottom: f64::INFINITY,
            top: f64::NEG_INFINITY,
            south: f64::INFINITY,
            north: f64::NEG_INFINITY,
            lo_sum: f64::INFINITY,
            hi_sum: f64::NEG_INFINITY,
            lo_diff: f64::INFINITY,
            hi_diff: f64::NEG_INFINITY,
        };
        let md = |i: usize| m[i] as f64;
        for p in positions.chunks_exact(3) {
            let (a, bb, c) = (p[0] as f64, p[1] as f64, p[2] as f64);
            let x = md(12) + a * md(0) + bb * md(4) + c * md(8);
            let y = md(13) + a * md(1) + bb * md(5) + c * md(9);
            let z = md(14) + a * md(2) + bb * md(6) + c * md(10);
            b.west = js::min(b.west, x);
            b.east = js::max(b.east, x);
            b.bottom = js::min(b.bottom, y);
            b.top = js::max(b.top, y);
            b.south = js::min(b.south, z);
            b.north = js::max(b.north, z);
            b.lo_sum = js::min(b.lo_sum, x + z);
            b.hi_sum = js::max(b.hi_sum, x + z);
            b.lo_diff = js::min(b.lo_diff, x - z);
            b.hi_diff = js::max(b.hi_diff, x - z);
        }
        bounds.push(b);
    }
    RockClearance { bounds }
}

impl RockClearance {
    /// `clear({ x, y, z }, radius, height, dx = 0, dz = 0)`: true when the
    /// leaning segment of `radius` clears every rock.
    pub fn clear(&self, x: f64, y: f64, z: f64, radius: f64, height: f64, dx: f64, dz: f64) -> bool {
        let west = js::min(x, x + dx) - radius;
        let east = js::max(x, x + dx) + radius;
        let south = js::min(z, z + dz) - radius;
        let north = js::max(z, z + dz) + radius;
        let r = radius * std::f64::consts::SQRT_2;
        for b in &self.bounds {
            if east < b.west || west > b.east || south > b.north || north < b.south {
                continue;
            }
            if y - 0.05 > b.top || y + height < b.bottom {
                continue;
            }
            if x + z + js::max(0.0, dx + dz) + r < b.lo_sum || x + z + js::min(0.0, dx + dz) - r > b.hi_sum {
                continue;
            }
            if x - z + js::max(0.0, dx - dz) + r < b.lo_diff || x - z + js::min(0.0, dx - dz) - r > b.hi_diff {
                continue;
            }
            return false;
        }
        true
    }
}
