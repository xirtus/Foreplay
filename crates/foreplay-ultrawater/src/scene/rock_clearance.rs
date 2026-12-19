//! Port of `src/scene/rockClearance.js` (Ultra Water, MIT, (c) 2026 Humpalumps):
//! conservative eight-sided footprints of the placed rock meshes, used to keep
//! vegetation out of the boulders.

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

/// The closure returned by `rockClearance`.
#[derive(Clone, Debug)]
pub struct RockClearance {
    bounds: Vec<Bounds>,
}

/// `rockClearance(base, models, meshes)`: `models` holds column-major 4x4
/// matrices (16 floats each); `meshes[m]` (if given) replaces `base` as the
/// position array of model `m`.
pub fn rock_clearance(base: &[f32], models: &[f32], meshes: Option<&[&[f32]]>) -> RockClearance {
    let mut bounds = Vec::new();
    for (k, m) in (0..models.len() / 16 * 16).step_by(16).enumerate() {
        let positions = meshes.map_or(base, |ms| ms[k]);
        let md = |i: usize| models[m + i] as f64;
        let mut b = Bounds {
            west: f64::INFINITY, bottom: f64::INFINITY, south: f64::INFINITY, lo_sum: f64::INFINITY, lo_diff: f64::INFINITY,
            east: f64::NEG_INFINITY, top: f64::NEG_INFINITY, north: f64::NEG_INFINITY, hi_sum: f64::NEG_INFINITY,
            hi_diff: f64::NEG_INFINITY,
        };
        for p in positions.chunks_exact(3) {
            let (a, bb, c) = (p[0] as f64, p[1] as f64, p[2] as f64);
            let x = md(12) + a * md(0) + bb * md(4) + c * md(8);
            let y = md(13) + a * md(1) + bb * md(5) + c * md(9);
            let z = md(14) + a * md(2) + bb * md(6) + c * md(10);
            b.west = b.west.min(x);
            b.east = b.east.max(x);
            b.bottom = b.bottom.min(y);
            b.top = b.top.max(y);
            b.south = b.south.min(z);
            b.north = b.north.max(z);
            b.lo_sum = b.lo_sum.min(x + z);
            b.hi_sum = b.hi_sum.max(x + z);
            b.lo_diff = b.lo_diff.min(x - z);
            b.hi_diff = b.hi_diff.max(x - z);
        }
        bounds.push(b);
    }
    RockClearance { bounds }
}

impl RockClearance {
    /// `clear({x, y, z}, radius, height, dx = 0, dz = 0)`: true when the
    /// (possibly leaning) cylinder misses every rock footprint.
    pub fn clear(&self, x: f64, y: f64, z: f64, radius: f64, height: f64, dx: f64, dz: f64) -> bool {
        let west = x.min(x + dx) - radius;
        let east = x.max(x + dx) + radius;
        let south = z.min(z + dz) - radius;
        let north = z.max(z + dz) + radius;
        let r = radius * std::f64::consts::SQRT_2;
        for b in &self.bounds {
            if east < b.west || west > b.east || south > b.north || north < b.south {
                continue;
            }
            if y - 0.05 > b.top || y + height < b.bottom {
                continue;
            }
            if x + z + (dx + dz).max(0.0) + r < b.lo_sum || x + z + (dx + dz).min(0.0) - r > b.hi_sum {
                continue;
            }
            if x - z + (dx - dz).max(0.0) + r < b.lo_diff || x - z + (dx - dz).min(0.0) - r > b.hi_diff {
                continue;
            }
            return false;
        }
        true
    }
}
