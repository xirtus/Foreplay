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

/// `islandHeight(x, z)`: height above sea level in metres. uw5-rocks: the
/// build the frame host was created for ([`crate::build::current`]) picks
/// the src surface or the live one ([`island_height_live`]).
pub fn island_height(x: f64, z: f64) -> f64 {
    if crate::build::current().is_live() { island_height_live(x, z) } else { unweathered_height(x, z) }
}

/// The src `islandHeight(x, z)` (the live build renames it
/// `unweatheredHeight`).
pub fn unweathered_height(x: f64, z: f64) -> f64 {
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

// ---- uw5-rocks: the live build's islandHeight (native/realism/rocks.mjs
// `islandHeight` -> `continentalHeight`, scripts/island/cave-scene.mjs `inletHeight`).

/// Live `islandHeight(x, z)`: `inletHeight(z - 186, -104 - x, continentalHeight(x, z))`.
pub fn island_height_live(x: f64, z: f64) -> f64 {
    inlet_height(z - 186.0, -104.0 - x, continental_height(x, z))
}

/// native/realism/rocks.mjs `islandHeight` (live name `continentalHeight`):
/// a rotated stencil wears down exposed ridgelines above 22 m.
pub fn continental_height(x: f64, z: f64) -> f64 {
    let h = unweathered_height(x, z);
    if h <= 22.0 {
        return h;
    }
    let exposure = smooth(22.0, 42.0, h) * smooth(0.0, 30.0, jmax(x.abs() - 92.0, 72.0 - z));
    if exposure <= 0.0 {
        return h;
    }
    let fracture = value_noise(0.031 * x, 0.042 * z, 292);
    let u = 3.25 + 0.92 * fracture;
    let v = 1.12 - 0.44 * fracture;
    let crest = 0.25 * (unweathered_height(x + u, z + v) + unweathered_height(x - u, z - v) + unweathered_height(x - v, z + u) + unweathered_height(x + v, z - u));
    let delta = crest - h;
    let wear = 0.68 - 0.34 * smooth(-1.0, 2.0, delta);
    h + exposure * wear * delta / (1.0 + 0.012 * delta * delta).sqrt()
}

/// scripts/island/cave-scene.mjs `inletHeight(across, depth, h)`: the tidal-cave
/// inlet cut into the western headland (channel, ledges, submerged sill).
pub fn inlet_height(across: f64, depth: f64, h: f64) -> f64 {
    use super::js_math::{cos, sin};
    if depth < -76.0 || depth > 77.0 || across.abs() > 63.0 {
        return h;
    }
    let s = smooth;
    let offset = across + 1.06 * sin(0.28 * depth + 0.09 * across);
    let flank = offset.abs();
    let behind = depth + 0.14 * across;
    let spur = s(-21.0, 23.0, across);
    let sweep = 4.6 * sin(0.13 * across) + 2.4 * sin(0.35 * across + 0.7);
    let shelf = s(-74.0 + sweep, -20.0, depth) * (1.0 - s(19.0, 49.0, flank)) * (1.0 - s(-0.72, -0.05, h));
    let apron = s(-29.0, -18.0, depth);
    let coast = (apron + (1.0 - apron) * shelf) * (1.0 - s(48.0, 77.0, depth)) * (1.0 - s(42.0, 63.0, flank));
    let pitch = 0.21 * depth + 0.38 * across;
    let joint = 1.08 * sin(pitch) + 0.74 * sin(0.68 * depth - 0.31 * across);
    let cleft = sin(0.37 * depth - 0.181 * across + 0.5 * joint).abs();
    let bed = sin(0.74 * depth + 0.29 * across + 0.59 * joint);
    let folded = 1.48 * joint + 0.94 * bed + 0.66 * sin(0.75 * across + 0.54 * depth) - 1.46 * (1.0 - s(0.1, 0.75, cleft));
    let crest = s(5.0, 48.0, depth - 0.12 * across);
    let roll = 2.4 * sin(0.128 * across + 0.19 * depth) + 1.33 * cos(0.27 * across - 0.08 * depth);
    let high = 12.94 + 14.3 * spur + 3.7 * s(25.0, 39.0, across) + (12.2 - 12.9 * spur) * crest + 0.34 * folded + 0.49 * roll;
    let shoulder = 1.0 - s(29.0, 48.0, flank + 2.8 * joint) * (1.0 - crest) * (0.33 + 0.49 * (1.0 - spur));
    let toe = -5.4 - 6.34 * spur + 1.36 * sin(0.29 * across) + 1.14 * joint + 4.7 * s(38.0, 51.0, flank);
    let notch = s(9.0, 14.0, across) * (1.0 - s(17.5, 23.0, across));
    let limit = jmax(toe, -11.83 + 3.18 * notch);
    let front = s(limit, jmax(limit + 7.4, toe + 14.5 - 6.2 * spur), depth);
    let waterbed = -3.73 + (0.036 + 0.224 * s(-22.0, -9.0, depth)) * joint;
    let recede = s(39.0, 50.0, across) * (1.0 - s(-1.0, 31.0, depth));
    let terrace = high * shoulder * (1.0 - 0.94 * recede);
    let seam = front * (1.0 - front) * 4.0;
    let cliff = waterbed + front * (terrace - waterbed) + 0.6 * seam * folded;
    let natural = h + coast * (jmax(h * crest + (1.0 - crest) * waterbed, cliff) - h);
    let back = s(40.0, 50.0, behind);
    let alcove = s(18.0, 28.0, depth) * (1.0 - s(41.0, 46.0, depth)) * s(2.0, 10.0, -across);
    let recess = 1.0 - s(1.0, 8.0, depth);
    let banks = s(12.64 - 3.08 * recess + 6.6 * alcove, 20.28 - 2.5 * recess + 7.2 * alcove, flank);
    let channel = s(-29.0, -9.0, depth) * (1.0 - banks) * (1.0 - back);
    natural + channel * (jmin(natural, -3.87 + 0.17 * joint) - natural)
}

/// JS `Math.min` of two numbers (NaN-propagating).
#[inline]
fn jmin(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.min(b) }
}
