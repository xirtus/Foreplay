//! Port of `src/scene/islandHeight.js`: the procedural caldera island. The
//! terrain mesh, the shore bake, the breaker field and buoyancy contacts all
//! sample this one surface. All maths in `f64` like the JS.

// Index loops and min/max chains mirror the JS line by line (and keep its
// NaN behaviour, which `clamp` would not).
#![allow(clippy::manual_clamp, clippy::needless_range_loop)]

use super::noise::{fbm, ridged, value_noise};

/// `ISLAND_SIZE`: island footprint in metres (terrain mesh and shore heightmap).
pub const ISLAND_SIZE: f64 = 2400.0;

/// `smooth(a, b, x)` (smoothstep that also accepts a > b).
#[inline]
pub fn smooth(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).max(0.0).min(1.0);
    t * t * (3.0 - 2.0 * t)
}

/// `ridge(a, b, width)`: smooth max of two signed distances.
#[inline]
fn ridge(a: f64, b: f64, width: f64) -> f64 {
    let overlap = (width - (a - b).abs()).max(0.0);
    a.max(b) + overlap * overlap / (4.0 * width)
}

/// `oval(x, z, rx, rz)`.
#[inline]
fn oval(x: f64, z: f64, rx: f64, rz: f64) -> f64 {
    let u = x / rx;
    let v = z / rz;
    (1.0 - (u * u + v * v).sqrt()) * rx.min(rz)
}

/// JS `Math.max` of two numbers (NaN-propagating, unlike `f64::max`).
#[inline]
fn jmax(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) }
}

/// `weatherBluff(x, z, span, h, relief, crags)`: fractured headland faces.
fn weather_bluff(x: f64, z: f64, span: f64, h: f64, relief: f64, crags: f64) -> f64 {
    let exposed = smooth(11.0, 31.0, h) * smooth(151.0, 172.0, span) * smooth(246.0, 216.0, span) * smooth(0.0, 77.0, z);
    if exposed == 0.0 {
        return h;
    }
    let r = span - 185.0;
    let joint = value_noise(x * 0.045, z * 0.039, 701);
    let seam = z + r * 0.23 + 5.0 * joint;
    let cleft = value_noise(seam * 0.079, x * 0.018 + z * 0.013, 311);
    let pillar = value_noise(seam * 0.043, x * 0.027, 177);
    let channel = 1.0 - smooth(0.02, 0.47, cleft.abs());
    let fault = value_noise(seam * 0.118 - r * 0.073, x * 0.071, 827);
    let crest = smooth(27.0, 61.0, h);
    let fluting = 2.0 * cleft - (channel - 0.28) * 10.0 + fault * 4.3;
    let wall = h + 4.0 * pillar + fluting * (1.0 - crest * 0.46) - crest * (0.71 * relief + 13.0 * (crags - 0.48));
    let layer = (wall + 4.0 * joint - 5.0 * pillar + 4.0 * fault) * 0.1;
    let lip = layer - layer.floor();
    let chips = value_noise(r * 0.174 - z * 0.081, seam * 0.158 + r * 0.027, 941);
    let weathered = wall + 6.0 * (smooth(0.3, 0.62, lip) - lip) + 2.1 * chips;
    let mut y = jmax(11.0, h + exposed * (weathered - h));
    let flank = smooth(19.0, 31.0, y) * smooth(68.0, 47.0, y) * smooth(162.0, 175.0, -x) * smooth(225.0, 199.0, -x)
        * smooth(48.0, 76.0, z) * smooth(209.0, 179.0, z);
    if flank != 0.0 && !flank.is_nan() {
        let dip = z + 0.16 * x + 2.8 * joint + 1.8 * fault;
        let ribs = value_noise(0.117 * dip, 0.019 * x, 831);
        let chutes = value_noise(0.052 * dip, 0.035 * x, 658);
        let split = 1.0 - smooth(0.06, 0.46, ribs.abs());
        let fracture = value_noise(0.21 * x + 0.11 * z, 0.24 * dip, 117);
        let stones = value_noise(dip * 0.24 + 0.14 * x, x * 0.26, 231);
        let cut = 3.0 * chutes + 2.0 * ribs - 6.0 * split + 3.0 * fracture + 2.1 * stones;
        let layers = (y + cut * 0.48 + 0.12 * z + 4.5 * chutes + 1.2 * fracture) / 11.0;
        let slab = layers - layers.floor();
        y += jmax(0.85 * (19.0 - y), flank * (cut + 7.0 * (smooth(0.28, 0.58, slab) - slab)));
    }
    let lip_zone = smooth(29.0, 52.0, y) * exposed * smooth(35.0, 100.0, z);
    let profile = (if x < 0.0 { 59.0 - 25.0 * smooth(155.0, 236.0, z) } else { 57.0 - 24.0 * smooth(130.0, 282.0, z) })
        + 8.0 * value_noise(z * 0.032, r * 0.026, 516);
    y += 0.65 * lip_zone * (-ridge(-y, -profile, 10.0) - y);
    y
}

/// `coastline(x, z)`: signed distance (positive inland) of the breached caldera.
fn coastline(x: f64, z: f64) -> f64 {
    let u = x + 32.0 * fbm(x * 0.009, z * 0.009, 3, 8);
    let v = z + 26.0 * fbm(x * 0.011, z * 0.011, 3, 43);
    let mut d = oval(u + 20.0, v + 68.0, 338.0, 210.0);
    d = ridge(d, oval(u - 211.0, v - 82.0, 110.0, 241.0), 60.0);
    d = ridge(d, oval(u + 219.0, v - 96.0, 116.0, 193.0), 50.0);
    d = ridge(d, oval(u - 142.0, v + 161.0, 110.0, 188.0), 32.0);
    d = ridge(d, oval(u + 178.0, v + 154.0, 145.0, 170.0), 45.0);
    d = ridge(d, oval(u - 354.0, v - 186.0, 32.0, 57.0), 14.0);
    d = ridge(d, oval(u + 140.0, v - 324.0, 37.0, 26.0), 18.0);
    d
}

#[inline]
fn sq(x: f64) -> f64 {
    x * x
}

/// `islandHeight(x, z)`: height above sea level in metres.
pub fn island_height(x: f64, z: f64) -> f64 {
    let d = coastline(x, z);
    let detail = value_noise(x * 0.071, z * 0.071, 9);
    if d < 0.0 {
        let shelf = (-d * 0.067 + 15.0 * smooth(135.0, 360.0, -d)).min(42.0);
        let banks = value_noise(x * 0.027, z * 0.027, 42);
        return -shelf + (0.33 * detail + 1.3 * banks * smooth(15.0, 120.0, -d)) * smooth(42.0, 18.0, shelf);
    }
    let mountain = smooth(28.0, 142.0, d);
    let mut h = d * 0.096 + 0.33 * detail;
    if d > 3.0 {
        let crags = ridged(x * 0.013, z * 0.013, 4, 1);
        let west = (-(sq((x + 103.0) / 110.0) + sq((z + 64.0) / 155.0))).exp();
        let east = (-(sq((x - 130.0) / 81.0) + sq((z + 101.0) / 143.0))).exp();
        h += mountain * (9.0 + 74.0 * west + 51.0 * east + 54.0 * crags);
        let bluff = smooth(130.0, 194.0, x.abs()) * smooth(-20.0, 212.0, z);
        h += smooth(3.0, 34.0, d) * (bluff * (11.0 + 26.0 * crags) + 6.0 * crags);
        if h > 3.0 {
            let span = x.abs();
            let shoulder = smooth(55.0, 160.0, z);
            let across = z + shoulder * (span - 185.0) * 0.36 + fbm(x * 0.018, z * 0.021, 2, 911) * 11.0;
            let face = value_noise(across * 0.048, x * 0.015, 983);
            let ribs = ridged(across * 0.044, x * 0.013, 2, 614);
            let gully = 1.0 - smooth(0.02, 0.43, face.abs());
            let strata = h + 3.2 * value_noise(x * 0.025, z * 0.026, 517);
            let step = strata * 0.115 - (strata * 0.115).floor();
            let bench = (smooth(0.24, 0.69, step) - step) * 5.8;
            let relief = (ribs - 0.47) * 11.2 - gully * 4.8 + bench;
            h += jmax(3.0 - h, smooth(3.0, 22.0, h) * relief);
            if h > 11.0 {
                h = weather_bluff(x, z, span, h, relief, crags);
            }
        }
    }
    h
}

/// `heroRock` (`src/scene/terrain.js`): the surf rock on the swell-exposed
/// coast (-15 deg), first point outwards from r = 100 m in ~2.5 m of water.
pub fn hero_rock() -> (f64, f64) {
    let a = (-15.0 * std::f64::consts::PI) / 180.0;
    let mut r = 100.0;
    while r < 900.0 && island_height(a.cos() * r, a.sin() * r) > -2.5 {
        r += 1.0;
    }
    (a.cos() * r, a.sin() * r)
}
