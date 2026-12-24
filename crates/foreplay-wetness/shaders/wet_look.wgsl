// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// foreplay-wetness: the look of wet surfaces, from foreplay-sand's light.wgsl.
// Two layers: pore saturation darkens early and gives a broad, grainy damp sheen;
// a surface film is a true mirror on a smoothed normal (F0 0.025).
// All colours linear. No globals: callers pass light and sky.

fn wet_ss(a: f32, b: f32, x: f32) -> f32 {
    let t = clamp((x - a) / (b - a), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// How damp the surface reads (0..1): darkening happens EARLY (sand: by s 0.15 it is mostly dark).
fn wet_damp(sat: f32, dark_k: f32) -> f32 {
    return 1.0 - exp(-max(sat - 0.05, 0.0) * dark_k);
}

// Wet albedo: water in the pores darkens and saturates the colour, then a second, deeper
// darkening as the pores fill (sand: x0.68 at full pores).
fn wet_albedo(albedo: vec3<f32>, sat: f32, dark_k: f32, dark_full: f32) -> vec3<f32> {
    let w = wet_damp(sat, dark_k);
    let l = dot(albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
    var c = mix(vec3<f32>(l), albedo, 1.0 + 0.35 * w) * mix(1.0, 0.62, w);
    c = c * mix(1.0, dark_full, wet_ss(0.45, 1.0, sat));
    return max(c, vec3<f32>(0.0));
}

fn wet_ggx(nh: f32, r: f32) -> f32 {
    let a = r * r;
    let d = nh * nh * (a * a - 1.0) + 1.0;
    return a * a / (3.14159265 * d * d);
}

// Damp sheen: every damp grain wears a skin of water, a broad graphite lobe (rough 0.5)
// plus sky on many small facets. `facet_n` is a per-grain jittered normal (pass `n` if none).
// Returns light to ADD (linear).
fn wet_sheen(n: vec3<f32>, facet_n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, sat: f32, film_cover: f32,
             dark_k: f32, strength: f32, sun_c: vec3<f32>, sky_r: vec3<f32>) -> vec3<f32> {
    let sheen = wet_damp(sat, dark_k) * (1.0 - 0.5 * film_cover) * strength;
    if (sheen <= 0.0) { return vec3<f32>(0.0); }
    let h = normalize(v + l);
    let fr = pow(1.0 - max(dot(n, v), 0.0), 5.0);
    let lit = wet_ss(-0.05, 0.25, dot(n, l));
    var c = sun_c * lit * wet_ggx(max(dot(normalize(mix(n, facet_n, 0.55)), h), 0.0), 0.5) * (0.0042 + 0.16 * fr) * sheen;
    c = c + sky_r * (0.020 + 0.22 * pow(1.0 - max(dot(facet_n, v), 0.0), 4.0)) * sheen * 0.35;
    return c;
}

// How much of a mirror the film makes (0..1) from its depth in metres: grains or texture
// stick through a film thinner than ~0.05 mm; by ~0.6 mm it is a sheet.
fn wet_film_cover(film_m: f32) -> f32 {
    return wet_ss(0.00005, 0.0006, film_m);
}

// Mirror weight of the film: Fresnel (F0 0.025) times its cover. Shade as
// c * (1 - f) + reflection * f, with the reflection taken about a smoothed normal.
fn wet_film(n: vec3<f32>, v: vec3<f32>, film_m: f32) -> f32 {
    return (0.025 + 0.975 * pow(1.0 - max(dot(n, v), 0.0), 5.0)) * wet_film_cover(film_m);
}
