//! The live build's rainforest canopy (worker uw5-canopy): the parts of
//! `src/scene/groves.js` that the web stages (`rainforest`, `canopy`,
//! `leaf-light`, `grove-blend`, photo `bark`/`leaves`, realism `foliage`)
//! rewrite or add. Ultra Water (MIT, (c) 2026 Humpalumps / Ian Cadle).
//!
//! Every template keeps upstream's `leafUV` (vertex, t, side, seed) and the
//! palm stem's `barkUV`, which `uploadScenery` packs into the colour channel
//! for the photo leaf and bark plates of the live `TERRAIN_WGSL`.
//! [`build_groves_for`](super::groves::build_groves_for) and
//! [`settle_groves_for`](super::groves::settle_groves_for) call in here when
//! the build is `Live`; arithmetic is `f64` in upstream order.

#![allow(clippy::approx_constant, clippy::too_many_arguments, clippy::needless_range_loop, clippy::manual_range_contains, clippy::neg_cmp_op_on_partial_ord)]
use super::groves::{Geo, Groves, HeightAt, Plant, PlantMesh};
use super::js_math::{cos, hypot2, hypot3, pow, round, sign, sin, Lcg};
use super::noise::value_noise;
use super::terrain::headwaters::{Channel, LIP_HALF_WIDTH, LIP_LEVEL};
use super::terrain::js::smooth;
use super::terrain::valley::{river_center, river_half_width};
use std::collections::HashMap;
use std::f64::consts::PI;

#[inline]
fn sq(x: f64) -> f64 {
    x * x
}

/// A blank plant (all tags off) for the struct literals below.
fn plant(x: f64, y: f64, z: f64, yaw: f64, size: f64, height: f64) -> Plant {
    Plant { x, y, z, yaw, size, height, bracken: None, forest: false, upland: false, canopy: false }
}

// ---------------------------------------------------------------- palms

/// `palmBlade(geo, blade, detailed, origin, age, dx, dz, size, lift, curl, twist, sweep, folded, width, green)`.
fn palm_blade(
    geo: &mut Geo, blade: &mut Lcg, detailed: bool, origin: f64, age: f64, dx: f64, dz: f64, size: f64, lift: f64, curl: f64, twist: f64, sweep: f64,
    folded: f64, width: f64, green: [f64; 3],
) {
    let count: i32 = if detailed { 30 - 5 * round(2.0 * folded) as i32 } else { 8 };
    let phase = 8.2 * age + 3.7 * dx;
    let fall = 0.18 + age * 0.71;
    let yellow = 0f64.max(age - 0.59);
    let bone = [green[0] * 1.27, green[1] * 1.04, green[2] * 0.74];
    let width_scale = width * ((if detailed { 0.946 } else { 1.01 }) + 0.09 * dz + 0.13 * age);
    let downturn = 0.5 - age * 0.19;
    let joint = |geo: &mut Geo, t: f64, side: f64, sag: f64, light: f64, tip: f64| -> u32 {
        let fold = folded * (1.0 - 0.36 * t);
        let bow = sin(t * PI);
        let cross = side + sweep * t * t + 0.19 * bow * dz;
        let roll = twist * t + 0.17 * sin(5.0 * t + phase);
        let height = 11.14 - age * 0.43 + lift * t - curl * t * t - age * pow(t, 4.0) * 0.51 + side * roll + 0.37 * fold * side.abs() - sag;
        let sy = sign(side) * (0.53 + 0.8 * fall - 0.93 * fold) - roll;
        let slope = (2.0 * curl * t + 2.04 * age * pow(t, 3.0) - lift - (2.0 * sweep * t + 0.19 * PI * dz * cos(PI * t)) * sy) / size;
        let dry = yellow * t * t * (0.35 + 0.65 * tip);
        let tint = if tip == 0.0 { bone } else { [green[0] + 0.145 * dry, green[1] * (1.0 - dry * 0.5), green[2] * (1.0 - 0.6 * dry)] };
        let ao = (0.24 + 0.91 * t.sqrt()) * (1.0 - 0.24 * age * (1.0 - t));
        geo.leaf(
            origin + dx * size * t - dz * cross,
            height,
            dz * size * t + dx * cross,
            slope * dx - dz * sy,
            1.0,
            slope * dz + dx * sy,
            tint,
            ao * light,
            t,
            side / width_scale,
            age,
        )
    };
    let mut prev = joint(geo, 0.0, 0.0, 0.0, 0.56, 0.0);
    let mut start = 0.0;
    for k in 1..=count {
        let t = if k == count { 1.0 } else { (k as f64 + (blade.next() - 0.5) * (if detailed { 0.56 } else { 0.23 })) / count as f64 };
        let u = (start + t) * 0.5;
        let light = 0.82 + 0.19 * blade.next();
        let rib = joint(geo, t, 0.0, 0.0, light, 0.0);
        let span = width_scale * pow(sin(PI * u), 0.59 + 0.43 * folded);
        let axis = sin(u * 16.0 + phase);
        for sgn in [-1.0f64, 1.0] {
            let tuft = sin(u * 43.0 + phase + sgn * 1.37);
            let split = detailed && k % 5 == if sgn < 0.0 { 2 } else { 4 };
            let fraction = (0.87 + 0.24 * blade.next()) * (1.0 + 0.065 * axis * sgn + 0.069 * tuft);
            let torn = detailed && age > 0.36 && blade.next() < age * 0.12;
            let w = span * fraction * if torn { 0.31 + 0.32 * blade.next() } else { 1.0 };
            let reach = (1.018 - u).min(w * (0.044 + 0.19 * u + 0.032 * axis * sgn + 0.022 * tuft + 0.027 * blade.next()));
            let droop = w * (downturn + 0.48 * fall + 0.18 * axis * sgn + 0.31 * blade.next() + 0.071 * tuft) * (1.0 - folded);
            let value = 0.74 + 0.39 * blade.next() + 0.088 * tuft;
            let (a, b) = if sgn < 0.0 { (rib, prev) } else { (prev, rib) };
            if split {
                let f = 0.36 + 0.16 * blade.next();
                let half = (t - start) * (0.26 + 0.19 * blade.next());
                let fork = joint(geo, u + reach * f, sgn * w * f, droop * f * 0.87, value, f);
                let first = joint(geo, u + reach - half, sgn * w * 0.91, droop * 0.92, value * 0.89, 1.0);
                let last = joint(geo, u + reach + half, sgn * w, droop * 1.04, value, 1.0);
                geo.cap(a, b, fork);
                geo.cap(a, fork, if sgn < 0.0 { last } else { first });
                geo.cap(fork, b, if sgn < 0.0 { first } else { last });
            } else {
                let tip = joint(geo, u + reach, sgn * w, droop, value, 1.0);
                geo.cap(a, b, tip);
            }
        }
        prev = rib;
        start = t;
    }
}

/// The palm stem's `point(x, y, z, nx, ny, nz, light, u, v)`: bark tone and `barkUV`.
fn stem_point(geo: &mut Geo, uv: &mut Vec<f32>, x: f64, y: f64, z: f64, nx: f64, ny: f64, nz: f64, light: f64, u: f64, v: f64) -> u32 {
    let vertex = geo.point(x, y, z, nx, ny, nz, [0.243, 0.189, 0.147], light);
    let at = 2 * vertex as usize;
    if uv.len() < at + 2 {
        uv.resize(at + 2, 0.0);
    }
    uv[at] = u as f32;
    uv[at + 1] = v as f32;
    vertex
}

/// `rootCollar(point, geo, bend)`: 18 stout roots turning down into the bank.
fn root_collar(geo: &mut Geo, uv: &mut Vec<f32>, bend: &dyn Fn(f64) -> f64) {
    let sides = 6u32;
    for i in 0..18 {
        let fi = i as f64;
        let angle = fi * 2.39996 + 0.13 * sin(fi * 7.7);
        let dx = cos(angle);
        let dz = sin(angle);
        let spread = 0.5 + 0.5 * sin(7.99 * fi);
        let curl = 0.049 * cos(3.47 * fi);
        let base = 0.063 + 0.03 * cos(5.34 * fi);
        let y0 = 0.068 + 0.103 * spread;
        let reach = 0.204 + 0.168 * spread;
        let root_x = bend((y0 + 0.5) / 11.5);
        let mut start: Option<u32> = None;
        for t in [0.0, 0.26, 0.51, 0.74, 1.0] {
            let s = 0.213 + reach * (t * (2.0 - t));
            let lateral = curl * sin(5.0 * t);
            let y = y0 * (1.0 - 0.67 * t) - 0.74 * t * t * t;
            let r = base * (1.0 - 0.87 * t);
            let rise = 0.67 * y0 + 2.22 * t * t;
            let run = 2.0 * reach * (1.0 - t);
            let inv = 1.0 / hypot2(run, rise);
            let bright = (0.41 + 0.16 * spread) * (1.0 - 0.75 * t);
            let mut ring = 0;
            for k in 0..=sides {
                let a = 2.0 * PI * (k % sides) as f64 / sides as f64;
                let cross = sin(a);
                let radial = cos(a);
                let u = radial * rise * inv;
                let ny = radial * run * inv;
                let nx = dx * u - dz * cross;
                let nz = dz * u + dx * cross;
                let p = stem_point(
                    geo,
                    uv,
                    root_x + dx * s - dz * lateral + r * nx,
                    y + r * ny,
                    dz * s + dx * lateral + r * nz,
                    nx,
                    ny,
                    nz,
                    bright * (1.0 + 0.31 * radial),
                    0.621 * fi + 0.073 * cross,
                    0.317 * fi + t * 0.68,
                );
                if k == 0 {
                    ring = p;
                } else if let Some(st) = start {
                    geo.quad(st + k - 1, p - 1, p, st + k);
                }
            }
            start = Some(ring);
        }
        let st = start.unwrap();
        for k in 1..sides - 1 {
            geo.cap(st, st + k, st + k + 1);
        }
    }
}

/// `palmStem(geo, bend, detailed, close)`: fluted trunk with leaf scars and
/// `barkUV`; `close` adds the root collar.
fn palm_stem(geo: &mut Geo, bend: &dyn Fn(f64) -> f64, detailed: bool, close: bool) -> Vec<f32> {
    let sides: usize = if detailed { 14 } else { 5 };
    let heights: &[f64] = if detailed {
        &[-0.59, 0.117, 0.432, 0.729, 0.773, 1.184, 1.23, 1.735, 1.778, 2.491, 2.534, 3.024, 3.065, 3.818, 3.866, 4.904, 6.19, 7.605, 8.945, 10.06, 10.654, 11.0]
    } else {
        &[-0.59, 0.36, 2.85, 5.97, 9.35, 11.0]
    };
    let mut uv: Vec<f32> = Vec::new();
    let mut prior = 0usize;
    for j in 0..heights.len() {
        let h = heights[j];
        let t = 0f64.max((h + 0.5) / 11.5);
        let old = detailed && j >= 3 && j <= 14;
        let scar = if old { ((j as f64 - 1.0) / 2.0).floor() } else { j as f64 };
        let groove = old && j % 2 == 1;
        let lip = old && !groove;
        let radius = 0.245 - 0.118 * t + 0.20 * pow(1.0 - t, 10.0) + 0.19 * pow(t, 13.0);
        let taper = (0.118 + 2.0 * pow(1.0 - t, 9.0) - 2.47 * pow(t, 12.0)) / 11.5;
        let axis = (3.45 - 2.68 * t + 1.351 * cos(t * PI) - 0.49 * cos(t * 2.0 * PI)) / 11.5;
        let light = if j != 0 { 0.82 + 0.177 * 1f64.min(h * 0.95) - 0.36 * pow(t, 7.0) } else { 0.28 };
        let count = if detailed && j < 2 { 2 * sides } else { sides };
        let start = uv.len() / 2;
        for i in 0..=count {
            let a = 2.0 * PI * (i % count) as f64 / count as f64;
            let x = cos(a);
            let z = sin(a);
            let swell = 0.039 * cos(a * 2.0 + 0.28 * h) + 0.024 * sin(3.0 * a - 0.59 * h);
            let flutes = cos(5.0 * a + 0.38 * h) * (0.009 + 0.034 * pow(1.0 - t, 12.0))
                + 0.091 * cos(7.0 * a + 0.51 * h) * 0f64.max(1.0 - (h - 0.02).abs() * 2.2);
            let chip = 0.60 + 0.25 * sin(a * 2.0 + scar * 1.87) + 0.14 * cos(a * 5.0 - scar * 1.56);
            let r = radius * (1.0 + swell + flutes) + chip * (if lip { 0.006 } else if groove { -0.005 } else { 0.0 });
            let waviness = 0.024 * sin(a + scar * 1.79) + 0.008 * cos(3.0 * a - 0.7 * scar);
            let y = h + if j == 0 || j == heights.len() - 1 { 0.0 } else { waviness };
            let center = bend(0f64.max((y + 0.5) / 11.5));
            let ny = taper - x * axis + chip * (if groove { -0.128 } else if lip { 0.048 } else { 0.0 });
            let age_tone = 0.083 * sin(a * 2.0 + 1.54 * h) + 0.061 * cos(3.0 * a - 0.82 * h);
            let k = light * (1.0 - 0.24 * chip * (groove as u8 as f64) + 0.073 * chip * (lip as u8 as f64) + age_tone);
            let p = stem_point(
                geo,
                &mut uv,
                center + x * r,
                y,
                z * r,
                x,
                ny,
                z,
                k,
                i as f64 / count as f64 + 0.009 * sin(0.83 * h) + 0.002 * sin(3.0 * a + 1.4 * h),
                -h - 0.009 * cos(2.0 * a + 0.67 * h) - 0.008 * sin(a),
            );
            if i != 0 && j != 0 {
                let i = i as u32;
                let prior = prior as u32;
                if detailed && j == 2 {
                    let mid = prior + 2 * i - 1;
                    geo.cap(mid - 1, p - 1, mid);
                    geo.cap(p - 1, p, mid);
                    geo.cap(mid, p, mid + 1);
                } else {
                    geo.quad(prior + i - 1, p - 1, p, prior + i);
                }
            }
        }
        prior = start;
    }
    if close {
        root_collar(geo, &mut uv, bend);
    }
    uv
}

/// `palm(detailed, close = false)`: the live fluted palm with its split pinnae.
pub fn palm(detailed: bool, close: bool) -> PlantMesh {
    let mut geo = Geo::default();
    let mut random = Lcg::new(130);
    let mut blade = Lcg::new(239);
    let bend = |t: f64| 3.45 * t - 1.34 * t * t + 0.43 * sin(t * PI) - 0.078 * sin(t * PI * 2.0);
    let bark_uv = palm_stem(&mut geo, &bend, detailed, close);
    let fronds = 18;
    for j in 0..fronds {
        let age = j as f64 / (fronds - 1) as f64;
        let a = j as f64 * 2.39996 + random.next() * 0.39;
        let dx = cos(a);
        let dz = sin(a);
        let size = 1.48 + 3.43 * sin(age * 2.72) + random.next() * 0.39;
        let lift = 5.02 - 4.75 * age + random.next() * 0.93;
        let curl = 1.45 + 2.72 * age + random.next() * 0.85;
        let twist = (random.next() - 0.5) * 0.83;
        let sweep = (random.next() - 0.5) * 0.94;
        let folded = 0f64.max(1.0 - age * 4.4);
        let width = (0.64 + random.next() * 0.27) * (1.0 - 0.6 * folded);
        let green = if age > 0.95 {
            [0.163, 0.097, 0.032]
        } else {
            [0.029 + 0.042 * pow(1.0 - age, 2.0), 0.074 + 0.064 * (1.0 - age) + 0.052 * random.next(), 0.022 + 0.015 * age]
        };
        palm_blade(&mut geo, &mut blade, detailed, bend(1.0), age, dx, dz, size, lift, curl, twist, sweep, folded, width, green);
    }
    let mut mesh = geo.mesh();
    mesh.bark_uv = bark_uv;
    mesh
}

// ------------------------------------------------------- understorey

/// `littoralLeaves(round, detail)`: sea grape (`round`) and the broad fan
/// thicket; detail 2 is the close cut with ribs and roots for `fitLeaves`.
pub fn littoral_leaves(round: bool, detail: u32) -> PlantMesh {
    let mut geo = Geo::default();
    let mut random = Lcg::new(if round { 2481 } else { 132 });
    let colours: [[f64; 3]; 3] = if round {
        [[0.034, 0.119, 0.046], [0.024, 0.085, 0.035], [0.071, 0.151, 0.051]]
    } else {
        [[0.046, 0.136, 0.033], [0.084, 0.172, 0.045], [0.028, 0.088, 0.036]]
    };
    let mut ribs: Vec<u32> = Vec::new();
    let mut roots: Vec<u32> = Vec::new();
    for j in 0..3usize {
        let jf = j as f64;
        let x = 0.37 * cos(2.4 * jf);
        let z = 0.37 * sin(2.4 * jf);
        let root = geo.leaf(x, -0.27, z, x, 0.4, z, colours[2], 0.09, 0.0, 0.0, 0.5);
        roots.push(root);
        for i in 0..(if round { 4 } else { 2 }) {
            let fi = i as f64;
            let age = (jf + 0.66 * fi) / 4.0;
            let a = if round { jf * 2.13 + (fi - 1.5) * 0.65 + random.next() * 0.22 } else { jf * 2.13 + (fi - 0.5) * 1.09 + random.next() * 0.19 };
            let dx = cos(a);
            let dz = sin(a);
            let length = if round { 1.05 + 0.78 * random.next() + jf * 0.12 } else { 1.22 + 0.27 * fi + 0.77 * random.next() };
            let tip_y = if round { 0.58 + (1.12 - 0.22 * jf) * random.next() } else { 1.63 - 0.24 * jf - 0.77 * fi + 0.53 * random.next() };
            let arch = if round { 0.5 + 0.27 * random.next() } else { 0.64 + 0.3 * random.next() };
            let width = if round { 0.162 + 0.102 * random.next() } else { 0.257 + 0.137 * random.next() };
            let sweep = (random.next() - 0.5) * (if round { 0.38 } else { 0.61 });
            let roll = (random.next() - 0.5) * 0.93;
            let seed = random.next();
            let ripple = seed * 6.28;
            let colour = colours[(i + 2 * j) % 3];
            let camber = if round { 0.24 } else { 0.33 };
            let mut point = |geo: &mut Geo, t: f64, side: f64, torn: f64| -> u32 {
                let v = 0f64.max((t - 0.17) / 0.83);
                let fullness = pow(sin(PI * v), if round { 0.54 } else { 0.76 });
                let w = side
                    * width
                    * ((0.103 + 0.055 * seed) * (1.0 - t)).max(fullness)
                    * (1.0 + 0.067 * sin(12.0 * t + ripple + side * 2.4) + 0.03 * sin(27.0 * t - 2.11 * side));
                let offset = sweep * t * t + w;
                let tilt = roll * t + 0.105 * sin(7.0 * t + ripple) + 0.115 * sin(13.0 * t + ripple) * t + 0.19 * torn;
                let hang = (0.067 + 0.24 * age) * pow(t, 4.0);
                let y = -0.27 + (tip_y + 0.27) * t + 4.0 * t * (1.0 - t) * arch + w * (tilt - camber * w / width) - hang;
                let across = 2.0 * camber * w / width - tilt;
                let slope = ((8.0 * t - 4.0) * arch - tip_y - 0.27 + 4.0 * (0.067 + 0.24 * age) * pow(t, 3.0)
                    - w * (roll + 0.735 * cos(7.0 * t + ripple) + 0.115 * sin(13.0 * t + ripple) + 1.495 * t * cos(13.0 * t + ripple))
                    - 2.0 * t * sweep * across)
                    / length;
                let base = 0.11 + 0.89 * 1f64.min(t * 1.67);
                let occlusion = base * (0.85 + 0.21 * seed) * (1.0 - 0.19 * age) * (1.0 - 0.13 * side * side);
                let fray = 0f64.max(t - 0.65) * side.abs() * (0.63 + age) + 0.91 * torn;
                let tint = [colour[0] + age * 0.075 * pow(t, 5.0) + 0.105 * fray, colour[1] * (1.0 - age * 0.42 * pow(t, 5.0) - 0.26 * fray), colour[2] * (1.0 - 0.24 * fray)];
                let idx = geo.leaf(
                    x + dx * t * length - dz * offset,
                    y,
                    z + dz * t * length + dx * offset,
                    dx * slope - dz * across,
                    1.0,
                    dz * slope + dx * across,
                    tint,
                    occlusion,
                    t,
                    w / width,
                    seed,
                );
                if t >= 0.23 {
                    ribs.push(idx);
                }
                idx
            };
            let tip = point(&mut geo, 1.0, 0.0, 0.0);
            if detail == 2 {
                let rows: &[f64] = if round {
                    &[0.18, 0.25, 0.36, 0.47, 0.58, 0.69, 0.79, 0.89, 0.953]
                } else {
                    &[0.17, 0.2, 0.23, 0.265, 0.3, 0.35, 0.39, 0.435, 0.48, 0.525, 0.57, 0.616, 0.66, 0.705, 0.75, 0.795, 0.84, 0.88, 0.92, 0.95, 0.973, 0.987]
                };
                let (mut l, mut r, mut m) = (root, root, root);
                for k in 0..rows.len() {
                    let t = rows[k];
                    let mid = point(&mut geo, t, 0.0, 0.0);
                    let mut margin = |geo: &mut Geo, sgn: i32| {
                        let nick = !round && k > 6 && k < 18 && (j as i32 * 4 + i as i32 + k as i32 + sgn) % 13 == 0;
                        point(geo, t, sgn as f64 * if nick { 0.805 } else { 1.0 }, 0.0)
                    };
                    let left = margin(&mut geo, -1);
                    let right = margin(&mut geo, 1);
                    if k == 0 {
                        geo.cap(root, left, mid);
                        geo.cap(root, mid, right);
                    } else {
                        let mut tear = |geo: &mut Geo, side: i32, from: u32, to: u32| -> bool {
                            let open = !round && k > 5 && k < rows.len() - 3 && (k as i32 * 7 + i as i32 * 5 + j as i32 * 3 + side + 29) % 19 == 0;
                            if !open {
                                return false;
                            }
                            let sf = side as f64;
                            let prev = rows[k - 1];
                            let span = t - prev;
                            let base = prev + span * 0.26;
                            let end = prev + span * 0.74;
                            let cut = 0.18 + 0.29 * seed + 0.12 * age;
                            let a = point(geo, base, sf, 0.36);
                            let b = point(geo, prev + span * 0.43, sf * (1.0 - cut), 0.86);
                            let c = point(geo, end, sf, 0.24);
                            if side < 0 {
                                geo.cap(from, a, m);
                                geo.cap(a, b, m);
                                geo.cap(b, mid, m);
                                geo.cap(b, c, mid);
                                geo.cap(c, to, mid);
                            } else {
                                geo.cap(m, a, from);
                                geo.cap(m, b, a);
                                geo.cap(m, mid, b);
                                geo.cap(mid, c, b);
                                geo.cap(mid, to, c);
                            }
                            true
                        };
                        if !tear(&mut geo, -1, l, left) {
                            geo.quad(l, left, mid, m);
                        }
                        if !tear(&mut geo, 1, r, right) {
                            geo.quad(m, mid, right, r);
                        }
                    }
                    l = left;
                    r = right;
                    m = mid;
                }
                geo.cap(l, tip, m);
                geo.cap(m, tip, r);
            } else if round {
                let l = point(&mut geo, 0.58, -1.0, 0.0);
                let r = point(&mut geo, 0.58, 1.0, 0.0);
                geo.cap(root, l, r);
                if detail == 0 {
                    geo.cap(l, tip, r);
                } else {
                    let a = point(&mut geo, 0.89, -1.0, 0.0);
                    let b = point(&mut geo, 0.89, 1.0, 0.0);
                    geo.quad(l, a, b, r);
                    geo.cap(a, tip, b);
                }
            } else {
                let rows: &[f64] = if detail != 0 { &[0.17, 0.3, 0.48, 0.57, 0.75, 0.84, 0.92] } else { &[0.3, 0.57, 0.84] };
                let (mut l, mut r) = (root, root);
                for &t in rows {
                    let a = point(&mut geo, t, -1.0, 0.0);
                    let b = point(&mut geo, t, 1.0, 0.0);
                    if l == root {
                        geo.cap(root, a, b);
                    } else {
                        geo.quad(l, a, b, r);
                    }
                    l = a;
                    r = b;
                }
                geo.cap(l, tip, r);
            }
        }
    }
    let mut mesh = geo.mesh();
    if detail == 1 {
        mesh.close_leaves = Some(Box::new(littoral_leaves(round, 2)));
    }
    if detail == 2 {
        mesh.ribs = ribs;
        mesh.roots = roots;
    }
    mesh
}

/// `thicket(detailed)`.
pub fn thicket(detailed: bool) -> PlantMesh {
    littoral_leaves(false, if detailed { 1 } else { 0 })
}

/// `seaGrape(detailed)`.
pub fn sea_grape(detailed: bool) -> PlantMesh {
    littoral_leaves(true, if detailed { 1 } else { 0 })
}

/// `duneGrass(near)`: marram; the far cut carries the near cut as `closeLeaves`.
pub fn dune_grass(near: bool) -> PlantMesh {
    let mut geo = Geo::default();
    let mut random = Lcg::new(773);
    let mut ribs: Vec<u32> = Vec::new();
    let mut roots: Vec<u32> = Vec::new();
    for i in 0..16 {
        let age = i as f64 / 15.0;
        let a = i as f64 * 2.39996 + random.next() * 0.43;
        let dx = cos(a);
        let dz = sin(a);
        let h = 0.54 + random.next() * 0.29 - 0.19 * age;
        let root = 0.067 * age + 0.034 * random.next();
        let bend = 0.054 + 0.21 * age + 0.096 * random.next();
        let fall = 0.835 * age * age;
        let colour = if random.next() > age * 0.56 { [0.093, 0.174, 0.043] } else { [0.258, 0.217, 0.086] };
        let twist = 1.44 * (random.next() - 0.5);
        let width = 0.006 + 0.008 * random.next();
        let seed = random.next();
        let rows = if near { 10 } else { 3 };
        for j in 0..=rows {
            let t = j as f64 / rows as f64;
            let r = root + bend * t * t;
            let angle = a + t * twist;
            let hh = h * (t + fall * t * (0.59 - t)) - 0.123;
            let w = width * (1.0 - pow(t, 1.4));
            let x = dx * r + 0.082 * t * t;
            let z = dz * r;
            let nx = cos(angle);
            let nz = sin(angle);
            let rise = h * (1.0 + fall * (0.59 - 2.0 * t));
            let side_slope = -2.0 * t * (nx * (dx * bend + 0.082) + nz * dz * bend);
            let light = (0.81 + 0.33 * seed) * (0.032 + 1.13 * t * t * (2.0 - t));
            let left = geo.leaf(x + nz * w, hh, z - nx * w, nx * rise, side_slope, nz * rise, colour, light, t, -w * 6.0, seed);
            if j == 0 {
                roots.push(left);
                roots.push(left + 1);
            }
            if near && t >= 0.6 {
                ribs.push(left);
            }
            if j == rows {
                geo.cap(left - 2, left - 1, left);
                break;
            }
            geo.leaf(x - nz * w, hh, z + nx * w, nx * rise, side_slope, nz * rise, colour, light * 1.07, t, w * 6.0, seed);
            if j != 0 {
                geo.quad(left - 2, left - 1, left + 1, left);
            }
        }
    }
    let mut mesh = geo.mesh();
    if !near {
        mesh.close_leaves = Some(Box::new(dune_grass(true)));
    } else {
        mesh.ribs = ribs;
        mesh.roots = roots;
    }
    mesh
}

/// `marram()`.
pub fn marram() -> PlantMesh {
    dune_grass(false)
}

// ------------------------------------------------------------ uplands

/// `coloniseRim(heightAt, scrub)`: brush on the windward rim; tags every
/// scrub plant above 6 m outside the valley mouth as `upland`.
fn colonise_rim(height_at: HeightAt, scrub: &mut Vec<Plant>) {
    let mut r = Lcg::new(990113);
    for k in 0..390 {
        let x = if k < 220 { 550.0 * r.next() - 275.0 } else { 285.0 * r.next() - 160.0 };
        let z = if k < 220 { 390.0 * r.next() - 143.0 } else { 138.0 * r.next() - 53.0 };
        let height = height_at(x, z);
        if height < 9.0 || height > 107.0 || value_noise(x * 0.033, z * 0.029, 557) < -0.45 {
            continue;
        }
        let shelter = 0.6 + 0.4 * r.next();
        for j in 0..6 {
            let a = 2.4 * j as f64 + r.next();
            let d = r.next() * 11.0;
            let u = x + cos(a) * d;
            let v = z + sin(a) * d;
            if u > -173.0 && u < -71.0 && v > 114.0 && v < 258.0 {
                continue;
            }
            let y = height_at(u, v);
            if y < 7.0 || y > 105.0 || (y - height).abs() > 7.0 {
                continue;
            }
            let size = (1.36 + 2.38 * r.next()) * shelter;
            let tall = (0.69 + 0.67 * r.next()) * size;
            let bracken = r.next() > 0.28;
            let yaw = r.next() * 6.283;
            scrub.push(Plant { bracken: Some(bracken), ..plant(u, y - 0.22 * tall, v, yaw, size, tall) });
        }
    }
    for p in scrub.iter_mut() {
        if p.y <= 6.0 || (p.x > -173.0 && p.x < -71.0 && p.z > 114.0 && p.z < 258.0) {
            continue;
        }
        p.upland = true;
        p.height *= 0.75 + 0.15 * r.next();
        p.size *= 0.81 + 0.24 * r.next();
    }
}

/// `uplandBrush(detail)`: eleven arching branches of small leaf pairs.
pub fn upland_brush(detail: bool) -> PlantMesh {
    let mut geo = Geo::default();
    let mut rng = Lcg::new(73822);
    let green = [[0.012, 0.043, 0.014], [0.018, 0.056, 0.021], [0.046, 0.105, 0.026], [0.031, 0.083, 0.038]];
    for j in 0..11 {
        let jf = j as f64;
        let seed = rng.next();
        let a = jf * 2.4 + 0.25 * seed;
        let dx = cos(a);
        let dz = sin(a);
        let layer = jf / 11.0;
        let reach = 0.63 + layer * 0.82 + 0.34 * rng.next();
        let top = 1.86 - 0.88 * layer + 0.42 * rng.next();
        let bend = 0.56 + 0.3 * seed;
        let shade = green[j % 4];
        let shift = 0.42 * (rng.next() - 0.5);
        let point = |geo: &mut Geo, t: f64, w: f64, h: f64, turn: f64, tone: f64, s: f64| {
            let u = t * reach;
            let v = w + shift * t * t;
            let y = -0.29 + t * (top * (2.0 - t) + 0.37) - bend * t * t * t + h;
            geo.leaf(dx * u - dz * v, y, dz * u + dx * v, dx * (t - 0.4) - dz * turn, 0.82, dz * (t - 0.4) + dx * turn, shade, tone, t, s, seed)
        };
        let mut m = point(&mut geo, 0.0, 0.0, 0.0, 0.0, 0.18, 0.0);
        let steps = if detail { 6 } else { 2 };
        for k in 1..=steps {
            let t = k as f64 / steps as f64;
            let branch = point(&mut geo, t, 0.0, 0.0, 0.0, 0.31 + 0.51 * t, 0.0);
            for sgn in [-1.0f64, 1.0] {
                let spread = cos(11.0 * jf + 2.0 * k as f64 + sgn);
                let w = sgn * (0.16 + 0.33 * sin(2.98 * t) + 0.086 * spread) * (if detail { 0.80 } else { 1.26 });
                let h = 0.12 * spread;
                let tone = 0.31 + 0.62 * t + 0.08 * sgn;
                let tip = point(&mut geo, t + 0.062, w, -0.11 + h, 0.64 * sgn, tone, sgn);
                geo.cap(m, branch, tip);
                if detail {
                    let flank = point(&mut geo, t - 0.047, w * 0.66, 0.01 + h, 0.34 * sgn, tone - 0.18, 0.66 * sgn);
                    geo.cap(m, tip, flank);
                }
            }
            m = branch;
        }
    }
    geo.mesh()
}

/// `coastalTree(near)`: wind-pruned broadleaf of the western shelf.
pub fn coastal_tree(near: bool) -> PlantMesh {
    let mut geo = Geo::default();
    let mut rng = Lcg::new(11021);
    let bark = [0.094, 0.064, 0.043];
    let ring = |geo: &mut Geo, x: f64, y: f64, z: f64, r: f64, axis: Option<u32>, light: f64| -> u32 {
        let start = geo.point(x + r, y, z, 1.0, 0.0, 0.0, bark, light);
        for i in 1..5 {
            let a = i as f64 * 1.256637;
            let dx = cos(a);
            let dz = sin(a);
            geo.point(x + dx * r, y, z + dz * r, dx, 0.12, dz, bark, light);
        }
        if let Some(axis) = axis {
            for i in 0..5 {
                let j = (i + 1) % 5;
                geo.quad(axis + i, axis + j, start + j, start + i);
            }
        }
        start
    };
    let s0 = ring(&mut geo, 0.0, -0.47, 0.0, 0.186, None, 0.37);
    let s1 = ring(&mut geo, 0.138, 0.49, 0.061, 0.116, Some(s0), 0.57);
    let _s2 = ring(&mut geo, 0.047, 1.07, 0.139, 0.071, Some(s1), 0.72);
    for k in 0..9 {
        let angle = k as f64 * 2.4;
        let reach = 0.48 + 0.66 * rng.next();
        let size = 0.63 + 0.39 * rng.next();
        let x = 0.18 + reach * cos(angle);
        let z = reach * sin(angle);
        let y = 1.42 + 0.74 * rng.next() - 0.42 * reach;
        let limb = if near { ring(&mut geo, 0.38 * x + 0.16, 0.93, 0.51 * z, 0.059, Some(s1), 0.43) } else { s1 };
        ring(&mut geo, x, y, z, 0.035, Some(limb), 0.67);
        let green = [[0.017, 0.071, 0.023], [0.063, 0.128, 0.026], [0.024, 0.090, 0.033], [0.048, 0.099, 0.017]][k % 4];
        let base = geo.leaf(x, y - 0.093, z, 0.0, 1.0, 0.0, green, 0.17, 0.0, 0.0, 0.45);
        for t in 0..(if near { 16 } else { 7 }) {
            let a = angle + 2.4 * t as f64;
            let dx = cos(a);
            let dz = sin(a);
            let seed = 0.5 + 0.5 * cos(a * 4.73);
            let h = (0.31 + 0.31 * seed) * size;
            let length = (0.62 + 0.41 * (1.0 - seed)) * size;
            let width = if near { 0.264 } else { 0.377 };
            let light = 0.51 + 0.4 * seed;
            let leaf = |geo: &mut Geo, s: f64, w: f64, rise: f64, c: f64| {
                geo.leaf(
                    x + dx * length * s - dz * width * w,
                    y + h * rise,
                    z + dz * length * s + dx * width * w,
                    dx * (s - 0.35) - dz * w * 0.51,
                    0.74,
                    dz * (s - 0.35) + dx * w * 0.51,
                    green,
                    c,
                    s,
                    w,
                    seed,
                )
            };
            let left = leaf(&mut geo, 0.59, -1.0, 0.62, light);
            let right = leaf(&mut geo, 0.68, 1.0, 0.51, light * 0.78);
            let tip = leaf(&mut geo, 1.0, 0.17, 0.82 * seed - 0.32, light * 0.85);
            if near {
                let mid = leaf(&mut geo, 0.66, 0.0, 1.0, light + 0.31);
                geo.quad(base, left, mid, right);
                geo.quad(mid, left, tip, right);
            } else {
                geo.quad(base, left, tip, right);
            }
        }
    }
    geo.mesh()
}

/// `cloudForest(detail)`: the broadleaf canopy tree. Detail 2 (close
/// leaves): bent boughs, twigs and petiolate leaflets; 1: tubes and arched
/// sprays; 0: ribbons and single-quad sprays. Wood vertices carry bark
/// coordinates in the colour (`[-1 - u, v, -tone]`), sprays `[t, side - 2, light]`.
pub fn cloud_forest(detail: u32) -> PlantMesh {
    let mut g = Geo::default();
    let close = detail == 2;
    let mid = detail >= 1;
    let mut rand = Lcg::new(17175);
    let mut botany = Lcg::new(11566);
    let tau = PI * 2.0;
    let wood = |g: &mut Geo, a: [f64; 3], b: [f64; 3], ra: f64, rb: f64, n: u32, offset: f64, flute: f64| -> u32 {
        let vx = b[0] - a[0];
        let vy = b[1] - a[1];
        let vz = b[2] - a[2];
        let length = hypot3(vx, vy, vz);
        let mut len = hypot2(vy, vx);
        if len == 0.0 || len.is_nan() {
            len = 1.0;
        }
        let ux = vy / len;
        let uy = -vx / len;
        let wx = uy * vz / length;
        let wy = -ux * vz / length;
        let wz = len / length;
        let mut prev = 0u32;
        for j in 0..=n {
            let alpha = j as f64 * tau / n as f64;
            let s = sin(alpha);
            let c = cos(alpha);
            let x = ux * c + wx * s;
            let y = uy * c + wy * s;
            let z = wz * s;
            let r = ra * (1.0 + flute * (0.5 + 0.5 * cos(alpha * 5.0)));
            let u = -1.0 - j as f64 / n as f64;
            let i = g.point(a[0] + r * x, a[1] + r * y, a[2] + r * z, x, y, z, [u, offset, -0.49], 1.0);
            g.point(b[0] + rb * x, b[1] + rb * y, b[2] + rb * z, x, y, z, [u, offset + length, -0.68], 1.0);
            if j != 0 {
                g.quad(prev, i, i + 1, prev + 1);
            }
            prev = i;
        }
        prev + 1 - 2 * n
    };
    let bough = |g: &mut Geo, p: [f64; 3], m: [f64; 3], q: [f64; 3]| {
        let sx = q[2] - p[2];
        let sz = p[0] - q[0];
        let mut s = hypot2(sx, sz);
        if s == 0.0 || s.is_nan() {
            s = 1.0;
        }
        let ux = sx / s;
        let uz = sz / s;
        let c: [f64; 3] = std::array::from_fn(|j| 2.0 * m[j] - 0.5 * (p[j] + q[j]));
        let n = 8u32;
        let steps = 6;
        let mut last = p;
        let mut v = 1.4;
        for k in 0..=steps {
            let t = k as f64 / steps as f64;
            let h = 1.0 - t;
            let pos: [f64; 3] = std::array::from_fn(|j| p[j] * h * h + 2.0 * c[j] * t * h + q[j] * t * t);
            let [x, y, z]: [f64; 3] = std::array::from_fn(|j| h * (c[j] - p[j]) + t * (q[j] - c[j]));
            let bx = y * uz;
            let by = z * ux - x * uz;
            let bz = -y * ux;
            let mut norm = hypot3(bx, by, bz);
            if norm == 0.0 || norm.is_nan() {
                norm = 1.0;
            }
            let r = 0.019 + 0.037 * h * (1.0 + 0.28 * h) + 0.004 * sin(t * PI);
            v += hypot3(pos[0] - last[0], pos[1] - last[1], pos[2] - last[2]);
            last = pos;
            for i in 0..=n {
                let angle = tau * i as f64 / n as f64;
                let ca = cos(angle);
                let sa = sin(angle) / norm;
                let dx = ux * ca + bx * sa;
                let dy = by * sa;
                let dz = uz * ca + bz * sa;
                let index = g.point(pos[0] + r * dx, pos[1] + r * dy, pos[2] + r * dz, dx, dy, dz, [-1.0 - i as f64 / n as f64, v, -0.53 - 0.14 * t], 1.0);
                if i != 0 && k != 0 {
                    g.quad(index - n - 2, index - n - 1, index, index - 1);
                }
            }
        }
    };
    let root = [0.0, -0.45, 0.0];
    let base = [0.019, 0.28, 0.017];
    let knuckle = [-0.102, 0.84, 0.036];
    let fork = [-0.084, 1.17, -0.114];
    let mut trunk = 0u32;
    if !mid {
        trunk = wood(&mut g, root, fork, 0.129, 0.072, 3, 0.0, 0.0);
    } else {
        let n = if close { 15 } else { 5 };
        wood(&mut g, root, base, 0.174, 0.124, n, 0.0, 0.39);
        wood(&mut g, base, knuckle, 0.124, 0.092, n, 0.72, 0.095);
        wood(&mut g, knuckle, fork, 0.092, 0.075, n, 1.29, 0.0);
        if close {
            for j in 0..7 {
                let a = tau * j as f64 / 7.0;
                let dx = cos(a);
                let dz = sin(a);
                wood(&mut g, [0.07 * dx, 0.36, 0.07 * dz], [0.47 * dx, -0.51, 0.47 * dz], 0.075, 0.035, 5, 0.07, 0.0);
            }
        }
    }
    let leaf = |g: &mut Geo, botany: &mut Lcg, x: f64, y: f64, z: f64, a: f64, r: f64, tan: f64, light: f64| {
        let dx = cos(a);
        let dz = sin(a);
        let width = r * (0.19 + 0.095 * botany.next());
        let droop = 0.39 + 0.33 * botany.next();
        let hue = [0.018 + 0.018 * botany.next(), 0.071 + 0.061 * botany.next(), 0.021 + 0.026 * botany.next()];
        let seed = botany.next();
        let at = |g: &mut Geo, t: f64, side: f64| {
            let bend = tan + droop * (0.5 - t);
            let u = width * side * if t < 0.5 { 0.84 } else { 1.0 };
            g.leaf(
                x + r * dx * t - u * dz,
                y + r * (tan * t + droop * t * (1.0 - t) - 0.038 * side.abs()),
                z + r * dz * t + u * dx,
                -dx * bend - 0.35 * side * dz,
                1.0,
                -dz * bend + 0.35 * side * dx,
                hue,
                light * (0.73 + 0.4 * t),
                t,
                side,
                seed,
            )
        };
        let start = at(g, 0.0, 0.0);
        let l = at(g, 0.31, -1.0);
        let m = at(g, 0.48, 0.0);
        let r0 = at(g, 0.31, 1.0);
        let l1 = at(g, 0.69, -0.83);
        let r1 = at(g, 0.69, 0.83);
        let tip = at(g, 1.0, 0.0);
        g.cap(start, l, m);
        g.cap(start, m, r0);
        g.cap(m, l, l1);
        g.cap(m, r1, r0);
        g.cap(m, l1, tip);
        g.cap(m, tip, r1);
    };
    let spray = |g: &mut Geo, botany: &mut Lcg, origin: [f64; 3], a: f64, length: f64, tilt: f64, light: f64, width: f64, count: u32| {
        let [x, y, z] = origin;
        let dx = cos(a);
        let dz = sin(a);
        let slope = 0.35 + 0.19 * cos(a * 5.0);
        let roll = 0.51 * sin(a * 3.4);
        let rise = |t: f64| length * t * (tilt + slope * (1.0 - t));
        let at = |g: &mut Geo, t: f64, side: f64| {
            let bend = tilt + slope * (1.0 - 2.0 * t);
            let w = width * side;
            g.point(
                x + dx * length * t - dz * w,
                y + rise(t) + roll * w,
                z + dz * length * t + dx * w,
                dx * (0.44 - bend) - (0.4 * side - roll) * dz,
                0.72,
                dz * (0.44 - bend) + (0.4 * side - roll) * dx,
                [t, side - 2.0, light * (0.57 + 0.54 * t)],
                1.0,
            )
        };
        let mut left = at(g, 0.0, -1.0);
        let mut right = at(g, 0.0, 1.0);
        for i in 1..=count {
            let l = at(g, i as f64 / count as f64, -1.0);
            let r = at(g, i as f64 / count as f64, 1.0);
            g.quad(left, l, r, right);
            left = l;
            right = r;
        }
        if close {
            for i in 0..8 {
                let t = 0.09 + 0.104 * i as f64 + 0.073 * botany.next();
                let u = a + (if i & 1 != 0 { 1.0 } else { -1.0 }) * (0.49 + 0.84 * botany.next());
                let f = t * count as f64;
                let at = f.floor();
                let a0 = rise(at / count as f64);
                let a1 = rise((at + 1.0) / count as f64);
                let r = (0.107 + 0.103 * botany.next()) * length;
                let tan = -0.64 + 0.99 * botany.next();
                leaf(g, botany, x + dx * length * t, y + a0 + (a1 - a0) * (f - at), z + dz * length * t, u, r, tan, light * (0.63 + 0.45 * t));
            }
        }
    };
    for i in 0..6 {
        let fi = i as f64;
        let a = fi * 2.39996 + 0.47 * rand.next();
        let reach = 0.19 + 0.16 * fi + 0.16 * rand.next();
        let x = reach * cos(a);
        let z = reach * sin(a);
        let y = 2.55 - 0.15 * fi + 0.24 * rand.next();
        let shoulder = [x * 0.62 - 0.117, y * 0.47 + 0.44, z * 0.57 - 0.12];
        let crown = [x, y, z];
        let start = if i > 3 { knuckle } else { fork };
        let mut end = 0u32;
        if close {
            bough(&mut g, start, shoulder, crown);
        } else if mid {
            wood(&mut g, start, shoulder, 0.056, 0.039, 3, 1.4, 0.0);
            end = wood(&mut g, shoulder, crown, 0.041, 0.019, 3, 2.08, 0.0);
        } else {
            let anchor = trunk + 2 * (i % 3);
            let dx = sin(a);
            let dz = -cos(a);
            let edge = |g: &mut Geo, p: [f64; 3], r: f64, v: f64| g.point(p[0] + dx * r, p[1], p[2] + dz * r, dz, 0.23, -dx, [-1.5, v, -0.53], 1.0);
            let elbow = edge(&mut g, shoulder, -0.048, 2.08);
            edge(&mut g, shoulder, 0.048, 2.08);
            end = edge(&mut g, crown, -0.022, 2.65);
            edge(&mut g, crown, 0.022, 2.65);
            g.quad(anchor, anchor + 2, elbow + 1, elbow);
            g.quad(elbow, elbow + 1, end + 1, end);
        }
        for j in 0..4u32 {
            let az = a + 1.571 * j as f64 + 0.49 * rand.next();
            let d = 0.22 + 0.29 * rand.next();
            let py = y + 0.54 * rand.next() - 0.32;
            let point = [x + d * cos(az), py, z + d * sin(az)];
            if close {
                wood(&mut g, crown, point, 0.023, 0.009, 4, 2.4, 0.0);
            } else {
                let k = if mid { end + 2 * (j % 3) } else { end };
                let tip = g.point(point[0], point[1], point[2], cos(az), 0.5, sin(az), [-1.5, 3.4, -0.57], 1.0);
                g.cap(k, k + if mid { 2 } else { 1 }, tip);
            }
            for k in 0..7 {
                let fk = k as f64;
                let phi = az + fk * 2.39996 + 0.55 * rand.next();
                let span = 0.57 + 0.36 * rand.next();
                let tilt = 0.83 * rand.next() - 0.39 + 0.42 * cos(4.53 * fk);
                let reach_light = 1f64.min(hypot2(point[0] + 0.6 * cos(phi), point[2] + 0.6 * sin(phi)));
                let exposure = 1.14f64.min(0.33 + 0.56 * (point[1] - 1.77) + 0.31 * reach_light);
                let tone = (1.20 - 0.051 * fi) * (0.49 + 0.77 * rand.next()) * (1.0 + 0.37 * tilt) * 0.38f64.max(exposure);
                let width = span * (0.28 + 0.17 * rand.next());
                if k < (if close { 7 } else if mid { 4 } else { 3 }) {
                    spray(&mut g, &mut botany, point, phi, span, tilt, tone, width, if close { 3 } else if k == 3 { 2 } else { 1 });
                }
            }
        }
    }
    g.mesh()
}

// ------------------------------------------------------------- forest

/// Live `channel(s)` (`headwaters.js` after the web stages): one more
/// bedrock step and the throat above the falls.
pub fn channel(s: f64) -> Channel {
    const STEPS: [[f64; 3]; 9] = [
        [4.8, 8.3, 3.7], [12.3, 15.6, 6.6], [23.0, 29.0, 2.5], [34.0, 40.0, 8.1],
        [61.0, 70.0, 7.2], [92.0, 107.0, 10.9], [119.5, 121.5, 1.45], [133.0, 147.0, 8.6], [172.0, 186.0, 7.3],
    ];
    let bend = smooth(0.0, 9.0, s);
    let center = bend
        * (1.32 * sin(s * 0.39 - 1.85) + 6.3 * sin(s * 0.096 - 1.14) * smooth(9.0, 32.0, s) + 9.8 * sin(s * 0.048 + 0.67) * smooth(27.0, 77.0, s));
    let mut level = LIP_LEVEL + 0.034 * s;
    let (mut grade, mut foam) = (0.034, 0.09);
    for [foot, top, h] in STEPS {
        if s >= top {
            level += h;
            continue;
        }
        let t = 0f64.max((s - foot) / (top - foot));
        let drop = t * t * (3.0 - 2.0 * t);
        let slope = 6.0 * t * (1.0 - t) * h / (top - foot);
        grade += slope;
        level += h * drop;
        let toe = smooth(foot - 3.8, foot + 0.2, s) * (1.0 - smooth(0.08, 0.58, t));
        let white = smooth(0.0, 0.28, t) * (1.0 - smooth(0.44, 1.0, t));
        foam += 0.86 * toe + 0.54 * white * (1.0 - toe);
        break;
    }
    let reach = LIP_HALF_WIDTH + smooth(0.0, 4.0, s) * (0.52 * sin(s * 0.61) + 0.59 * sin(s * 0.32) - 0.76 * smooth(0.3, 1.4, grade));
    let throat = smooth(117.8, 121.7, s) * (1.0 - smooth(127.0, 133.0, s));
    let width = reach + (1.98 + 0.09 * sin(1.35 * s) - reach) * throat;
    Channel { center, level, width, grade, foam, speed: 2.0 + 4.6 * smooth(0.06, 1.55, grade) }
}

/// Live `riverCenter(z)`: the src centreline plus the mouth's drift east
/// (`localCenter(z) + delta(z)`, `delta = 54 * smooth(65, 125, z)`).
pub fn live_river_center(z: f64) -> f64 {
    river_center(z) + 54.0 * smooth(65.0, 125.0, z)
}

/// `riverRoom(p, woodland = false)`: keeps plants off the live river and its banks.
pub fn river_room(p: &Plant, woodland: bool) -> bool {
    let (x, z, size) = (p.x, p.z, p.size);
    if z < -151.0 || z > 140.0 || x < -44.0 || x > 100.0 {
        return true;
    }
    let upper = if z < 0.0 { Some(channel(-z)) } else { None };
    let center = upper.map_or_else(|| live_river_center(z), |c| c.center);
    let width = upper.map_or_else(|| river_half_width(z), |c| c.width);
    let margin = if woodland { 4.6 + 1.41 * size } else { 1.35 + 0.68 * size };
    (x - center).abs() > width + margin
}

/// `growForest(heightAt, scrub)`: up to 5800 cloud-forest trees, spaced in
/// 9 m cells, biased to the beach- and valley-facing slopes.
fn grow_forest(height_at: HeightAt, scrub: &mut Vec<Plant>) {
    let mut rng = Lcg::new(771183);
    let cells_key = |x: f64, z: f64| (x / 9.0).floor() as i64 + 128 * (z / 9.0).floor() as i64;
    let mut cells: HashMap<i64, Vec<Plant>> = HashMap::new();
    let mut total = 0;
    let mut j = 0;
    while j < 23500 && total < 5800 {
        let inner = j % 3 == 1;
        j += 1;
        let x = (rng.next() - 0.5) * if inner { 346.0 } else { 698.0 };
        let z = if inner { 132.0 * rng.next() - 26.0 } else { 569.0 * rng.next() - 300.0 };
        let h = height_at(x, z);
        if h < 6.15 || h > 141.0 || (x > -174.0 && x < -70.0 && z > 111.0 && z < 259.0) {
            continue;
        }
        let moisture = value_noise(x * 0.021, z * 0.026, 1752) + 0.42 * value_noise(x * 0.073, z * 0.061, 513);
        let cliff = smooth(79.0, 143.0, h);
        if moisture < -0.68 + cliff * 0.89 {
            continue;
        }
        let dx = height_at(x + 1.6, z) - height_at(x - 1.6, z);
        let dz = height_at(x, z + 1.6) - height_at(x, z - 1.6);
        let slope = hypot2(dx, dz) / 3.2;
        if slope > 1.34 + 0.34 * moisture || rng.next() < cliff * 0.74 {
            continue;
        }
        let vigour = (1.0 - 0.36 * smooth(0.57, 1.54, slope)) * (1.0 - 0.29 * cliff) * (0.67 + 0.33 * smooth(6.0, 15.0, h)) * (1.0 + 0.16 * moisture);
        let size = (1.75 + 2.67 * rng.next()) * vigour;
        let height = size * (0.64 + 0.58 * rng.next());
        if size < 0.98 || !river_room(&plant(x, 0.0, z, 0.0, size, 0.0), true) {
            continue;
        }
        let key = cells_key(x, z);
        let mut crowded = false;
        'scan: for a in -1..=1i64 {
            for b in -1..=1i64 {
                let Some(list) = cells.get(&(key + a + b * 128)) else { continue };
                for p in list {
                    if sq(p.x - x) + sq(p.z - z) + 0.27 * sq(p.y - h) < 0.72 * sq(size + p.size) {
                        crowded = true;
                        break 'scan;
                    }
                }
            }
        }
        if crowded {
            continue;
        }
        let yaw = rng.next() * 6.283185;
        let tree = Plant { forest: true, ..plant(x, h - 0.095 * height, z, yaw, size, height) };
        cells.entry(key).or_default().push(tree);
        total += 1;
        let foot = 0.195 * size;
        let fall = hypot2(height_at(x + foot, z) - height_at(x - foot, z), height_at(x, z + foot) - height_at(x, z - foot));
        if fall <= 3.30 * foot {
            scrub.push(tree);
        }
    }
}

/// `coastalLayers(heightAt, clear, palms, scrub, grass)`: bracken mix,
/// palm understorey and the two wind-shaped dune palms.
fn coastal_layers(height_at: HeightAt, clear: &dyn Fn(f64, f64) -> bool, palms: &mut Vec<Plant>, scrub: &mut Vec<Plant>, grass: &mut Vec<Plant>) {
    let mut rand = Lcg::new(9126);
    let original = scrub.len();
    for i in 0..original {
        let p = &mut scrub[i];
        if p.bracken == Some(true) {
            continue;
        }
        let habitat = value_noise(0.114 * p.x, 0.116 * p.z, 427);
        p.bracken = Some(habitat + rand.next() * 0.92 > 0.54);
        if p.size > 1.3 {
            p.size *= 0.79 + 0.14 * rand.next();
            p.height *= 0.74 + 0.32 * rand.next();
        }
    }
    for k in 0..palms.len() {
        let palm = &mut palms[k];
        if palm.z < 95.0 || palm.z > 138.0 || palm.x < -93.0 || palm.x > 126.0 {
            continue;
        }
        let exposed = 0f64.max(1f64.min((palm.z - 114.0) * 0.115));
        palm.height *= 0.94 + 0.21 * rand.next() - 0.11 * exposed;
        palm.yaw += 0.25 * (rand.next() - 0.5);
        palm.size *= 1.0 + exposed * 0.15;
        let (px, pz) = (palm.x, palm.z);
        let density = 2 + (4.0 * rand.next()).floor() as i32;
        for j in 0..density {
            let a = 2.4 * j as f64 + 0.68 * rand.next();
            let d = 0.56 + rand.next() * 2.46;
            let x = px + d * cos(a);
            let z = pz + d * sin(a);
            let y = height_at(x, z);
            if y < 1.23 || y > 12.0 || !clear(x, z) {
                continue;
            }
            let size = 0.34 + 0.66 * rand.next();
            let yaw = 6.28 * rand.next();
            let height = size * (0.55 + 0.42 * rand.next());
            let bracken = rand.next() < 0.45;
            scrub.push(Plant { bracken: Some(bracken), ..plant(x, y - 0.12 * size, z, yaw, size, height) });
            if y < 3.5 && rand.next() < 0.49 {
                let yaw = 6.28 * rand.next();
                let size = 0.79 + rand.next();
                let height = 0.51 + 0.68 * rand.next();
                grass.push(plant(x, y, z, yaw, size, height));
            }
        }
    }
    for [x, size, height, yaw] in [[-16.7, 0.96, 0.56, -1.49], [2.6, 0.72, 0.60, -1.22]] {
        let mut z = 127.0;
        while z > 120.0 && height_at(x, z) < 1.65 {
            z -= 0.12;
        }
        if z <= 120.0 || !clear(x, z) || palms.iter().any(|p| hypot2(p.x - x, p.z - z) < 3.6) {
            continue;
        }
        let y = height_at(x, z);
        palms.push(plant(x, y, z, yaw, size, height));
        for j in 0..6 {
            let a = 2.4 * j as f64 + 0.33 * rand.next();
            let d = 0.7 + 0.89 * rand.next();
            let u = x + d * cos(a);
            let v = z + d * sin(a);
            let ground = height_at(u, v);
            if ground < 1.27 || !clear(u, v) {
                continue;
            }
            let r = 0.28 + 0.49 * rand.next();
            let height = r * (0.5 + 0.28 * rand.next());
            scrub.push(Plant { bracken: Some(j % 3 == 0), ..plant(u, ground - 0.09 * r, v, a, r, height) });
        }
    }
}

/// The live hooks of `buildGroves`: `coastalLayers` + `coloniseRim` after
/// `windwardGroves`.
pub(crate) fn after_windward(height_at: HeightAt, clear: &dyn Fn(f64, f64) -> bool, palms: &mut Vec<Plant>, scrub: &mut Vec<Plant>, grass: &mut Vec<Plant>) {
    coastal_layers(height_at, clear, palms, scrub, grass);
    colonise_rim(height_at, scrub);
}

/// The live hooks of `buildGroves` after the scrub sink: `riverRoom` on
/// every layer, then `growForest`.
pub(crate) fn after_sink(height_at: HeightAt, palms: &mut Vec<Plant>, scrub: &mut Vec<Plant>, grass: &mut Vec<Plant>) {
    palms.retain(|p| river_room(p, false));
    scrub.retain(|p| river_room(p, false));
    grass.retain(|p| river_room(p, false));
    grow_forest(height_at, scrub);
}

/// The live templates `buildGroves` returns besides the src set.
#[derive(Clone, Debug, PartialEq)]
pub struct CanopyTemplates {
    /// `cloudForest(1)` with `closeLeaves: cloudForest(2)`.
    pub forest: PlantMesh,
    pub low_forest: PlantMesh,
    pub brush: PlantMesh,
    pub low_brush: PlantMesh,
    pub canopy: PlantMesh,
    pub low_canopy: PlantMesh,
}

impl CanopyTemplates {
    pub fn build() -> Self {
        let mut forest = cloud_forest(1);
        forest.close_leaves = Some(Box::new(cloud_forest(2)));
        CanopyTemplates {
            forest,
            low_forest: cloud_forest(0),
            brush: upland_brush(true),
            low_brush: upland_brush(false),
            canopy: coastal_tree(true),
            low_canopy: coastal_tree(false),
        }
    }
}

// --------------------------------------------------------- settling

/// `fitLeaves(groves, heightAt)`: lifts and trims the close-leaf shrubs and
/// grass so no blade passes through the soil.
pub(crate) fn fit_leaves(groves: &mut Groves, height_at: HeightAt) {
    fn fit(p: &mut Plant, mesh: &PlantMesh, grass: bool, height_at: HeightAt) {
        if p.y > 8.0 {
            return;
        }
        let v = &mesh.positions;
        for attempt in 0..=6 {
            let c = cos(p.yaw) * p.size;
            let s = sin(p.yaw) * p.size;
            let mut low = f64::INFINITY;
            for &at in &mesh.roots {
                let dx = v[3 * at as usize] as f64;
                let dz = v[3 * at as usize + 2] as f64;
                low = low.min(height_at(p.x + c * dx + s * dz, p.z - s * dx + c * dz));
            }
            let cap = low + (if grass { 0.073 } else { 0.14 }) * p.height;
            let mut lift = p.y;
            let mut height = p.height;
            for &k in &mesh.ribs {
                let x = v[3 * k as usize] as f64;
                let y = v[3 * k as usize + 1] as f64;
                let z = v[3 * k as usize + 2] as f64;
                let surface = height_at(p.x + c * x + s * z, p.z - s * x + c * z) + if grass { 0.009 } else { 0.035 };
                lift = lift.max(surface - p.height * y);
                height = height.max((surface - cap) / y);
            }
            if height <= 1.32 * p.height || attempt == 6 {
                p.y = lift.min(cap);
                p.height = (p.height * 1.32).min(height);
                return;
            }
            p.size *= 0.84;
        }
    }
    let thicket = groves.thicket.close_leaves.as_deref().expect("live thicket");
    let bracken = groves.bracken.close_leaves.as_deref().expect("live sea grape");
    for p in groves.scrub.iter_mut() {
        if !p.forest {
            fit(p, if p.bracken == Some(true) { bracken } else { thicket }, false, height_at);
        }
    }
    let marram = groves.marram.close_leaves.as_deref().expect("live marram");
    for p in groves.grass.iter_mut() {
        fit(p, marram, true, height_at);
    }
}

// ------------------------------------------------------------ litter

/// `fallLeaves(groves, heightAt)` result: the leaf-litter mesh, its contact
/// shade list (x, z, radius) and padded bounds.
pub struct Litter {
    pub mesh: PlantMesh,
    pub shade: Vec<f64>,
    pub bounds: [f64; 6],
}

/// `fallLeaves(groves, heightAt)`: dry fronds and leaves under the beach palms.
pub fn fall_leaves(groves: &Groves, height_at: HeightAt) -> Option<Litter> {
    let mut mesh = Geo::default();
    let mut rng = Lcg::new(632944);
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    let mut shade: Vec<f64> = Vec::new();
    let mut lay = |rng: &mut Lcg, x: f64, z: f64, heading: f64| {
        let seed = rng.next();
        let length = 0.17 + 0.60 * seed;
        let curl = 0.009 + 0.087 * rng.next();
        let width = 0.012 + 0.064 * rng.next();
        let bend = (rng.next() - 0.5) * 0.26;
        let dx = cos(heading);
        let dz = sin(heading);
        let rusty = rng.next();
        let colour = [0.113 + 0.19 * rusty, 0.064 + 0.059 * rusty, 0.019 + 0.036 * rusty];
        let mut sample = |mesh: &mut Geo, t: f64, k: f64| -> u32 {
            let arc = sin(t * PI);
            let across = k * width * arc;
            let offset = across + bend * t * t;
            let u = x + dx * t * length - dz * offset;
            let v = z + dz * t * length + dx * offset;
            let h = 0.003 + curl * pow(t, 5.0) + 0.006 * arc + across.abs() * (0.24 + 0.19 * seed);
            let y = height_at(u, v) + h;
            let a = -5.0 * curl * pow(t, 4.0) / length;
            let b = -k * (0.24 + 0.19 * seed);
            if k == 0.0 && h < 0.024 {
                shade.extend([u, v, 0.03f64.max(0.74 * width * arc)]);
            }
            let light = (0.31 + 0.66 * arc) * (0.86 + 0.21 * seed - 0.19 * k.abs());
            let i = mesh.leaf(u, y, v, dx * a - dz * b, 1.0, dz * a + dx * b, colour, light, t, k * arc, seed);
            lo[0] = lo[0].min(u);
            lo[1] = lo[1].min(y);
            lo[2] = lo[2].min(v);
            hi[0] = hi[0].max(u);
            hi[1] = hi[1].max(y);
            hi[2] = hi[2].max(v);
            i
        };
        let mut m = sample(&mut mesh, 0.0, 0.0);
        let (mut l, mut r) = (m, m);
        for j in 1..=5 {
            let t = 0.17 * j as f64;
            let a = sample(&mut mesh, t, -1.0);
            let mid = sample(&mut mesh, t, 0.0);
            let b = sample(&mut mesh, t, 1.0);
            if j == 1 {
                mesh.cap(m, a, mid);
                mesh.cap(m, mid, b);
            } else {
                mesh.quad(l, a, mid, m);
                mesh.quad(m, mid, b, r);
            }
            l = a;
            m = mid;
            r = b;
        }
        let tip = sample(&mut mesh, 1.0, 0.0);
        mesh.cap(l, tip, m);
        mesh.cap(m, tip, r);
    };
    for tree in &groves.palms {
        if tree.z < 110.0 || tree.z > 130.0 || tree.y > 7.0 || tree.x.abs() > 52.0 {
            continue;
        }
        let n = 10 + (rng.next() * 18.0).floor() as i32;
        let bend = rng.next() * 6.28;
        for j in 0..n {
            let theta = bend + 2.4 * j as f64 + 0.36 * rng.next();
            let r = 0.33 * tree.size + 2.25 * pow(rng.next(), 2.0);
            let x = tree.x + r * cos(theta);
            let z = tree.z + r * sin(theta);
            if z < 112.45 || z > 130.4 || x.abs() > 50.3 || height_at(x, z) < 0.75 {
                continue;
            }
            let heading = theta + 0.92 * (rng.next() - 0.5);
            lay(&mut rng, x, z, heading);
        }
    }
    drop(lay);
    if shade.is_empty() {
        return None;
    }
    let pad = |v: f64, d: f64| v + d;
    Some(Litter {
        mesh: mesh.mesh(),
        shade,
        bounds: [pad(lo[0], -0.03), pad(lo[1], -0.03), pad(lo[2], -0.03), pad(hi[0], 0.03), pad(hi[1], 0.03), pad(hi[2], 0.03)],
    })
}

// ---------------------------------------------------------- headland

/// The gallery anchors the live `TerrainSystem` passes to `headlandGroves`
/// (centimetres: u, y, d, kind, size; `tools/live/canopy.mjs` extracts them).
pub fn headland_roof() -> Vec<i32> {
    include_bytes!("terrain/data/headland_roof.bin").chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect()
}

/// `headlandGroves(groves, heightAt, west, north, roof = [])` (live
/// terrain.js): palms, coastal trees and upland brush on the western shelf
/// and under the gallery roof.
pub fn headland_groves(groves: &mut Groves, height_at: HeightAt, west: f64, north: f64, roof: &[i32]) {
    let mut r = Lcg::new(937);
    let mut trees: Vec<Plant> = Vec::new();
    let mut plant_at = |r: &mut Lcg, groves: &mut Groves, u: f64, d: f64, size: f64, kind: u32| {
        if u.abs() < 17.15 {
            return;
        }
        let x = west - d;
        let z = north + u;
        let base = height_at(x, z);
        if base < 2.5 || base > 45.0 {
            return;
        }
        let w = if kind == 2 { 0.47 } else { 0.21 * size };
        let foot = [height_at(x + w, z), height_at(x - w, z), height_at(x, z + w), height_at(x, z - w)].into_iter().fold(base, f64::min);
        let step = base - foot;
        if foot < 1.8 || step > (if kind == 2 { 0.42 } else if kind == 1 { 0.71 } else { 0.82 * size }) {
            return;
        }
        let yaw = r.next() * 6.283;
        if kind == 2 {
            if groves.palms.iter().any(|p| sq(p.x - x) + sq(p.z - z) < 17.0) {
                return;
            }
            let height = size * (0.81 + 0.38 * r.next());
            groves.palms.push(plant(x, foot - 0.07, z, yaw, size, height));
        } else if kind == 1 {
            if trees.iter().any(|p| sq(p.x - x) + sq(p.z - z) < 0.89 * sq(size + p.size)) {
                return;
            }
            let height = size * (0.77 + 0.48 * r.next());
            let p = Plant { canopy: true, ..plant(x, foot - 0.16, z, yaw, size, height) };
            trees.push(p);
            groves.scrub.push(p);
        } else {
            let upland = r.next() < 0.76;
            let height = size * (0.47 + 0.58 * r.next());
            let bracken = !upland && r.next() > 0.38;
            groves.scrub.push(Plant { upland, bracken: Some(bracken), ..plant(x, base - 0.24 * size - 0.35 * step, z, yaw, size, height) });
        }
    };
    for side in [1.0f64, -1.0] {
        let lush = side > 0.0;
        for _ in 0..(if lush { 52 } else { 13 }) {
            let u = side * (19.0 + 25.0 * r.next());
            let d = (if lush { -2.0 } else { 1.0 }) + 20.0 * r.next();
            let size = (if lush { 0.65 } else { 0.49 }) + 0.41 * r.next();
            plant_at(&mut r, groves, u, d, size, 2);
        }
        for _ in 0..(if lush { 152 } else { 36 }) {
            let u = side * (18.0 + 29.0 * r.next());
            let d = (if lush { -3.0 } else { -1.0 }) + 21.0 * pow(r.next(), 1.48);
            let size = (if lush { 1.06 } else { 0.71 }) + 1.24 * r.next();
            plant_at(&mut r, groves, u, d, size, 1);
        }
        for _ in 0..(if lush { 100 } else { 43 }) {
            let u = side * (17.4 + 32.0 * r.next());
            let d = -3.8 + 25.0 * pow(r.next(), 1.86);
            let size = 0.56 + 1.31 * r.next();
            for j in 0..4 {
                let a = j as f64 * 2.4 + r.next();
                let rad = r.next() * 2.41;
                let s = size * (0.53 + 0.61 * r.next());
                plant_at(&mut r, groves, u + rad * sin(a), d + rad * cos(a), s, 0);
            }
        }
    }
    for j in (0..roof.len()).step_by(5) {
        let x = west - roof[j + 2] as f64 * 0.01;
        let z = north + roof[j] as f64 * 0.01;
        let y = roof[j + 1] as f64 * 0.01;
        let kind = roof[j + 3];
        let size = roof[j + 4] as f64 * 0.01;
        if height_at(x, z) > y + 0.32 {
            continue;
        }
        let yaw = r.next() * 6.283;
        if kind == 2 {
            let height = size * (0.86 + 0.23 * r.next());
            groves.palms.push(plant(x, y - 0.14, z, yaw, size, height));
        } else {
            let height = size * (0.68 + 0.49 * r.next());
            groves.scrub.push(Plant { canopy: kind == 1, upland: kind == 0, bracken: Some(kind == 3), ..plant(x, y - 0.14 - 0.13 * size, z, yaw, size, height) });
        }
    }
}
