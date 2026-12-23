// SPDX-License-Identifier: MPL-2.0
// What Veil's passes share: the box, the light on it, and what gas looks like.

struct Shot {
    inv_view_proj: mat4x4f,
    eye: vec4f,             // w = time
    origin: vec4f,          // w = cell size
    n: vec4u,               // cells; w = number of the picture
    sun: vec4f,             // towards the sun; w = 1 if the nearest depth is 1
    sun_colour: vec4f,      // radiance of a white wall facing it; w = steps across a cell
    sky: vec4f,             // radiance from above; w = how much detail is added
    ground: vec4f,          // radiance from below; w = size of that detail in metres
    soot: vec4f,            // share of light scattered; w = m²/g
    dust: vec4f,            // the same; w = m²/kg
    fire: vec4f,            // brightness, contrast, seconds a layer of detail lasts, forward scattering
    wind: vec4f,            // y = height; w = screen pixels a pixel here stands for
};
struct Lamp { at: vec4f, colour: vec4f };   // w = size; colour = watts per steradian, red green blue

const T0 = 0.293;

/// Light given off by soot at `t` thousand kelvin, following Planck's law at 620, 545 and 460 nm,
/// 1 in red at 1500 K.
fn glowing(t: f32, contrast: f32) -> vec3f {
    if (t < 0.65) { return vec3f(0.0); }
    let x = 1.0 / t - 1.0 / 1.5;
    // measured against red; green and blue lag behind it in cooler flames
    let red = exp(-23.2 * contrast * x);
    return red * vec3f(1.0, 0.19 * exp(-3.2 * x), 0.012 * exp(-8.1 * x));
}
/// Light stopped a metre by soot and by dust. Hot gas is thin. A simulation lets the last trace go
/// at once, a whole block at a time, so that trace is left out here or its edge would be seen.
fn thick(q: vec4f, soot: f32, dust: f32) -> vec2f {
    let rho = 1.2 * T0 / (q.x + T0);
    return vec2f(max(q.y - 0.005, 0.0) * soot, max(q.w - 2.5e-5, 0.0) * dust) * rho;
}
/// Soot that is glowing inside the flame before it can be seen as smoke.
fn young(q: vec4f) -> f32 { return min(q.z, 1.0) * smoothstep(0.5, 1.0, q.x) * 0.6; }
