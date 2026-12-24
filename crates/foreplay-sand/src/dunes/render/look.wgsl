// SPDX-License-Identifier: MPL-2.0
// What every part of the desert shares: the camera, the sky, the ground's height, the dust in the
// air and how sand takes the light.
struct G {
    vp: mat4x4f, back: mat4x4f, sun_vp: mat4x4f, dome_vp: array<mat4x4f, 4>,
    eye: vec4f,      // w: seconds
    sun: vec4f,      // towards the sun; w: tangent of its height
    sun_c: vec4f,    // w: haze of the clear air near the ground, 1/m
    above: vec4f,    // light of the whole sky on a floor; w: exposure
    side: vec4f,     // the same on a wall; w: how much sand lies on cloth
    field: vec4f,    // metres after which the dunes repeat, cell, x and z of the field's corner
    drift: vec4f,    // the fine square round the camp: corner x, z, side in metres, 1 = there is one
    wind: vec4f,     // way it blows (x, z), strength of the drifting sand 0..1, metres the ripples have walked
    storm_lo: vec4f, // box of the storm: corner in its own axes, 1 = there is one
    storm_n: vec4f,  // its size in metres, thickness of full dust 1/m
    storm_w: vec4f,  // its wind (x, z), seconds of its clock, cell
    res: vec4f,      // size of the picture, samples, metres one pixel covers at one metre
    ripple: vec4f,   // side of a patch of ripples, height scale, metres the drifting sand has travelled, flap
    sand: vec4f,     // colour of the sand
}
@group(0) @binding(0) var<uniform> g: G;
@group(0) @binding(1) var lin_s: sampler;             // repeats
@group(0) @binding(2) var edge_s: sampler;            // stops at the edge
@group(0) @binding(3) var land_t: texture_2d<f32>;    // height of the dunes, with halvings
@group(0) @binding(4) var state_t: texture_2d<f32>;   // sand in the air, still air above, fresh slides, depth
@group(0) @binding(5) var flow_t: texture_2d<f32>;    // turn of the wind, height of the shade, plume, its height
@group(0) @binding(6) var drift_t: texture_2d<f32>;   // height on top of the dunes, sand in the air, slides, still air
@group(0) @binding(7) var ripple_t: texture_2d<f32>;  // height, slope x, slope z, how near a crest
@group(0) @binding(8) var noise_t: texture_2d<f32>;   // four kinds of smooth noise
@group(0) @binding(9) var puff_t: texture_3d<f32>;    // billows
@group(0) @binding(10) var sky_t: texture_2d<f32>;
@group(0) @binding(11) var storm_t: texture_3d<f32>;  // velocity, dust
@group(0) @binding(12) var shine_t: texture_3d<f32>;  // dust towards the sun, towards the sky
@group(0) @binding(13) var sun_t: texture_depth_2d;
@group(0) @binding(14) var dome_t: texture_depth_2d_array;
@group(0) @binding(15) var cmp_s: sampler_comparison;

const PI = 3.14159265;
const GOLD = 2.39996323;
fn sat(x: f32) -> f32 { return clamp(x, 0., 1.); }
fn h21(p: vec2f) -> f32 { var q = fract(p.xyx * .1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
fn h31(p: vec3f) -> f32 { var q = fract(p * .1031); q += dot(q, q.zyx + 31.32); return fract((q.x + q.y) * q.z); }
fn ign(p: vec2f) -> f32 { return fract(52.9829189 * fract(dot(p, vec2f(.06711056, .00583715)))); }
fn noise(x: vec2f) -> vec4f { return textureSampleLevel(noise_t, lin_s, x, 0.); }
// noise with a pattern `s` metres wide seen by a pixel `px` metres wide, laid twice so that no repeat shows
fn grainy(x: vec2f, s: f32, px: f32) -> vec4f {
    let l = log2(max(px / s * 256., 1.)); let y = vec2f(x.x * .8 - x.y * .6, x.x * .6 + x.y * .8);
    return .5 + ((textureSampleLevel(noise_t, lin_s, x / s, l) - .5) + (textureSampleLevel(noise_t, lin_s, y / (s * 1.371) + .37, l) - .5)) * .75;
}

fn sky_at(d: vec3f) -> vec3f {
    let u = atan2(d.z, d.x) / (2. * PI); let y = clamp(d.y, -.999, .999); let v = sign(y) * sqrt(abs(y)) * .5 + .5;
    let n = vec2f(textureDimensions(sky_t)); let c = textureSampleLevel(sky_t, lin_s, vec2f(u, clamp(v, .5 + .75 / n.y, 1. - .5 / n.y)), 0.).rgb;
    // film shows a clear sky deeper than it is
    let l = dot(c, vec3f(.2126, .7152, .0722)); let blue = smoothstep(1., 2.2, c.b / max(c.r, 1e-4)); return max(mix(vec3f(l), c, 1. + .45 * blue), vec3f(0.)) * (1. + .35 * blue);
}
fn sky_full(d: vec3f) -> vec3f {
    var c = sky_at(d) + night(d); let m = dot(d, g.sun.xyz);
    if (d.y > 0.) {
        // thin high streaks, combed by a wind of their own
        let q = d.xz / (d.y + .16); let r = vec2f(q.x * .8 + q.y * .6, q.y * .8 - q.x * .6);
        let w = noise(r * vec2f(.05, .11)).xy - .5; let a = noise(r * vec2f(.045, .23) + w * .12 + g.eye.w * .0002).z * .6 + noise(r * vec2f(.11, .71) + w * .2).z * .4;
        let k = smoothstep(.52, .95, a) * smoothstep(.03, .30, d.y) * .5;
        c = mix(c, g.sun_c.rgb * (.13 + .30 * pow(sat(m), 6.)) + g.above.rgb * .24, k);
    }
    return c;
}
fn sun_disc(d: vec3f) -> vec3f { return g.sun_c.rgb * smoothstep(.99992, .99997, dot(d, g.sun.xyz)) * 60.; }

// ---- the ground ----
struct Spline { wx: vec4f, wy: vec4f, dx: vec4f, dy: vec4f }
fn spline(f: vec2f) -> Spline {
    let e = 1. - f; let a = f * f; let b = a * f;
    return Spline(vec4f(e.x * e.x * e.x, 3. * b.x - 6. * a.x + 4., -3. * b.x + 3. * a.x + 3. * f.x + 1., b.x) / 6.,
        vec4f(e.y * e.y * e.y, 3. * b.y - 6. * a.y + 4., -3. * b.y + 3. * a.y + 3. * f.y + 1., b.y) / 6.,
        vec4f(-e.x * e.x, 3. * a.x - 4. * f.x, -3. * a.x + 2. * f.x + 1., a.x) * .5,
        vec4f(-e.y * e.y, 3. * a.y - 4. * f.y, -3. * a.y + 2. * f.y + 1., a.y) * .5);
}
// height and slopes, smooth over sixteen cells; q in cells, repeating
fn cubic_land(x: vec2f, level: i32) -> vec3f {
    let n = vec2i(textureDimensions(land_t, level)); let cell = g.field.x / f32(n.x); let q = (x - g.field.zw) / cell - .5;
    let b = floor(q); let s = spline(q - b); let i = vec2i(b); var r = vec3f(0.);
    for (var j = 0; j < 4; j++) {
        let y = ((i.y + j - 1) % n.y + n.y) % n.y; var t: vec4f;
        for (var k = 0; k < 4; k++) { t[k] = textureLoad(land_t, vec2i(((i.x + k - 1) % n.x + n.x) % n.x, y), level).x; }
        let a = dot(s.wx, t); r += vec3f(a * s.wy[j], dot(s.dx, t) * s.wy[j], a * s.dy[j]);
    }
    return vec3f(r.x, r.yz / cell);
}
fn cubic_drift(x: vec2f) -> vec3f {
    let n = i32(textureDimensions(drift_t).x); let cell = g.drift.z / f32(n); let q = (x - g.drift.xy) / cell - .5;
    let b = floor(q); let s = spline(q - b); let i = vec2i(b); var r = vec3f(0.);
    for (var j = 0; j < 4; j++) {
        var t: vec4f; for (var k = 0; k < 4; k++) { t[k] = textureLoad(drift_t, clamp(i + vec2i(k - 1, j - 1), vec2i(0), vec2i(n - 1)), 0).x; }
        let a = dot(s.wx, t); r += vec3f(a * s.wy[j], dot(s.dx, t) * s.wy[j], a * s.dy[j]);
    }
    return vec3f(r.x, r.yz / cell);
}
fn in_drift(x: vec2f) -> bool { let q = (x - g.drift.xy) / g.drift.z; return g.drift.w > .5 && all(q > vec2f(.004)) && all(q < vec2f(.996)); }
//{ land
fn field_uv(x: vec2f) -> vec2f { return (x - g.field.zw) / g.field.x; }
// far off the same dunes stand higher here and lower there, so that no eye finds the repeat
// (the field itself, the square that people walk on, keeps the heights it has)
fn stature(x: vec2f) -> f32 { let q = abs(x - g.field.zw - g.field.x * .5); let k = smoothstep(.7, 1.6, max(q.x, q.y) / g.field.x); if (k <= 0.) { return 1.; } return mix(1., .72 + .75 * noise(x / 5200.).x, k); }
fn ground(x: vec2f, grain: f32) -> vec3f {
    let level = max(log2(max(grain, 1e-4) / g.field.y), 0.); let l = i32(level); let top = i32(textureNumLevels(land_t)) - 3;
    var r = cubic_land(x, min(l, top)); if (level > 0. && l < top) { r = mix(r, cubic_land(x, l + 1), fract(level)); }
    r *= stature(x); if (in_drift(x) && grain < 1.) { r += cubic_drift(x); }
    return r;
}
fn quick_height(x: vec2f, grain: f32) -> f32 {
    var h = textureSampleLevel(land_t, lin_s, field_uv(x), max(log2(max(grain, 1e-4) / g.field.y), 0.)).x * stature(x);
    if (in_drift(x)) { h += textureSampleLevel(drift_t, edge_s, (x - g.drift.xy) / g.drift.z, 0.).x; }
    return h;
}
const REALM = false;
// 0 where water keeps the sand from rippling and blowing
fn dry(x: vec2f) -> f32 { return 1.; }
// sun that gets past whatever stands on the land and has no place in the shadow map
fn sun_past(p: vec3f) -> f32 { return 1.; }
// light of the night sky, before the high streaks
fn night(d: vec3f) -> vec3f { return vec3f(0.); }
//} land

// ---- ripples ---- height and slopes for a wind turned by `turn` from the main one
fn turned(a: f32) -> mat2x2f { let c = cos(a); let s = sin(a); return mat2x2f(c, s, -s, c); }
fn one_way(x: vec2f, a: f32, size: f32, gx: vec2f, gy: vec2f, walk: f32) -> vec4f {
    let base = mat2x2f(g.wind.x, g.wind.y, -g.wind.y, g.wind.x) * turned(a); // columns: along, across
    let q = x * base; // into the ripples' own axes
    let r = textureSampleGrad(ripple_t, lin_s, (q - vec2f(walk, 0.)) / size, gx * base / size, gy * base / size);
    let s = base * r.yz; return vec4f(r.x, s, r.w);
}
fn ripples(x: vec2f, turn: f32, size: f32, gx: vec2f, gy: vec2f, walk: f32) -> vec4f {
    // bend them a little, so that no patch looks like the next
    let w = (noise(x / (size * 5.3)).xy - .5) * size * .24 + (noise(x / (size * 1.9) + .3).zw - .5) * size * .02; let y = x + w;
    const GAP = .38; let k = turn / GAP; let i = floor(k); let f = smoothstep(.25, .75, k - i); var r = vec4f(0.);
    if (f < 1.) { r += one_way(y, i * GAP, size, gx, gy, walk) * (1. - f); }
    if (f > 0.) { r += one_way(y + 1.7, (i + 1.) * GAP, size, gx, gy, walk) * f; }
    return r;
}

// ---- dust ----
fn storm_uvw(p: vec3f) -> vec3f {
    let q = vec3f(dot(p.xz, g.storm_w.xy), p.y, dot(p.xz, vec2f(-g.storm_w.y, g.storm_w.x))) - g.storm_lo.xyz; let u = q / g.storm_n.xyz;
    let h = .5 * g.storm_w.w / g.storm_n.xyz; return vec3f(clamp(u.x, h.x, 1. - h.x), max(u.y, h.y), u.z);
}
// thickness of dust towards the sun and towards the sky
fn deep(p: vec3f) -> vec2f {
    if (g.storm_lo.w < .5) { return vec2f(0.); } let u = storm_uvw(p); if (u.y > 1.) { return vec2f(0.); }
    return textureSampleLevel(shine_t, lin_s, u, 0.).xy;
}
// sunlight that still arrives, partly after a few turns in the dust: redder and softer the deeper
const DUST = vec3f(.985, .925, .80);
fn sun_through(t: f32) -> vec3f { return vec3f(exp(-t)) + pow(DUST, vec3f(min(t, 10.) * 1.1)) * .34 * (1. - exp(-t)) * exp(-t * .05); }
fn sky_through(t: f32) -> vec3f { return pow(DUST, vec3f(min(t, 10.) * .9)) * exp(-t * .05) * .82 + vec3f(.18) * exp(-t); }
fn hg(m: f32, k: f32) -> f32 { return (1. - k * k) / (4. * PI * pow(1. + k * k - 2. * k * m, 1.5)); }
fn haze_color(d: vec3f) -> vec3f { return sky_at(normalize(vec3f(d.x, max(d.y, 0.) + .035, d.z))); }

// ---- light on things ----
fn sun_open(p: vec3f, n: vec3f, pix: vec2f) -> f32 { // the shadow of tents and people
    let q = g.sun_vp * vec4f(p + n * .025, 1.); let c = q.xy * vec2f(.5, -.5) + .5; if (any(c < vec2f(0.)) || any(c > vec2f(1.)) || q.z > 1. || q.z < 0.) { return 1.; }
    var s = 0.; let a0 = ign(pix) * 6.283; let px = 1.5 / f32(textureDimensions(sun_t).x);
    for (var i = 0; i < 12; i++) { let a = a0 + f32(i) * GOLD; s += textureSampleCompareLevel(sun_t, cmp_s, c + vec2f(cos(a), sin(a)) * sqrt((f32(i) + .5) / 12.) * px * 1.6, q.z - .0004); }
    return s / 12.;
}
fn sky_open(p: vec3f, n: vec3f, pix: vec2f) -> f32 { // how much of the sky the tents leave
    var s = 0.; var w = 0.; let a0 = ign(pix + 17.) * 6.283;
    for (var k = 0; k < 4; k++) {
        let q = g.dome_vp[k] * vec4f(p + n * .06, 1.); let c = q.xy * vec2f(.5, -.5) + .5; if (any(c < vec2f(0.)) || any(c > vec2f(1.))) { return 1.; }
        for (var i = 0; i < 6; i++) { let a = a0 + f32(i + k * 6) * GOLD; s += clamp(textureSampleCompareLevel(dome_t, cmp_s, c + vec2f(cos(a), sin(a)) * sqrt((f32(i) + .5) / 6.) * .012, k, q.z - .002), 0., 1.); w += 1.; }
    }
    return clamp(s / w, 0., 1.); // some cards give a stray NaN here
}
fn dune_shade(p: vec3f, grain: f32) -> f32 { return shade_above(p.xz, max(p.y - quick_height(p.xz, grain), 0.), grain) * sun_past(p); }
// height of the shade, evened over the cells round it: a shadow one cell wide is a band and not a row of beads
fn shade_at(uv: vec2f, l: f32) -> f32 {
    let n = vec2f(textureDimensions(flow_t)); let q = uv * n - .5; let i = floor(q); let f = q - i;
    let w0 = (1. - f) * (1. - f) * (1. - f) / 6.; let w1 = 2. / 3. - f * f + f * f * f * .5; let w3 = f * f * f / 6.; let w2 = 1. - w0 - w1 - w3;
    let a = w0 + w1; let b = w2 + w3; let u = (i - .5 + w1 / a) / n; let v = (i + 1.5 + w3 / b) / n;
    return a.y * (a.x * textureSampleLevel(flow_t, lin_s, u, l).y + b.x * textureSampleLevel(flow_t, lin_s, vec2f(v.x, u.y), l).y) + b.y * (a.x * textureSampleLevel(flow_t, lin_s, vec2f(u.x, v.y), l).y + b.x * textureSampleLevel(flow_t, lin_s, v, l).y);
}
fn shade_above(x: vec2f, up: f32, grain: f32) -> f32 { // sun over the crests, with the soft edge of a sun that has a width
    let l = max(log2(max(grain, 1e-4) / g.field.y), 0.); let h = shade_at(field_uv(x), l) * stature(x);
    return 1. - smoothstep(-.03, .22 + .02 * max(h, 0.), h - up);
}
fn sky_light(n: vec3f) -> vec3f { // what comes from the sky and off the sunlit sand
    let f = sat(n.y * .5 + .5); let warm = vec3f(.58, .36, .19) * (g.sun_c.rgb * max(g.sun.y, 0.) + g.above.rgb) * .8;
    return mix(warm, mix(g.side.rgb * .5, g.above.rgb, sat(n.y)), f);
}

// ---- bare rock ---- beds of hard and soft stone: the hard ones stand out as ledges
fn beds(h: vec3f, x: vec2f, tall: f32) -> vec3f {
    let w = grainy(x, 90., 0.).x * 3. + grainy(x, 13., 0.).y * .14; let q = h.x / tall + w; let i = floor(q); let f = q - i;
    let hard = .30 + .45 * h21(vec2f(i, 3.7)); let k = 26.; let e = 1. / (1. + exp(-(f - hard) * k)); let d = e * (1. - e) * k;
    // a flat tread and a steep riser, both leaning a little
    return vec3f(tall * (i + mix(f, e, .78) - w), h.yz * mix(1., d, .78));
}
struct Stone { h: vec3f, much: f32 }
fn stone(h: vec3f, x: vec2f, sand: f32) -> Stone {
    let steep = max(smoothstep(.22, .55, length(h.yz)), smoothstep(-.4, -2., sand)); let much = steep * (1. - smoothstep(.02, .35, sand)); if (much < .01) { return Stone(h, 0.); }
    let a = beds(h, x, 4.3); let b = beds(vec3f(a.x, h.yz), x + 31., 1.1); let m = vec3f(b.x, h.yz * min(length(a.yz) / max(length(h.yz), 1e-3) * .7 + length(b.yz) / max(length(h.yz), 1e-3) * .4, 5.));
    return Stone(mix(h, m, much), much);
}
