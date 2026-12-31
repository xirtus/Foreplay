struct Pyramid { at: vec4f, size: vec4f } // middle of the base, half its side; height it was planned for, height now, year its rough stones came into the open, white casing that is left 0..1
struct Realm {
    when: vec4f,   // year, height of the flood 0..1, crops, light of the stars
    river: vec4f,  // top of the silt, level of the water, half width of the near arm, seconds
    wide: vec4f,   // corner x, z and side of the wide land, metres; pyramids
    sky: array<vec4f, 3>, // rows: from the world to the sky of the year 2000
    tombs: array<Pyramid, 12>,
}
@group(0) @binding(17) var<uniform> realm: Realm;
@group(0) @binding(18) var wide_t: texture_2d<f32>; // height, metres from the middle of the arm of the Nile
@group(0) @binding(19) var glow_t: texture_2d<f32>; // the Milky Way
const REALM = true;
fn g_year() -> f32 { return realm.when.x; }

// beyond the field its looks go on mirrored
fn field_uv(x: vec2f) -> vec2f { let u = (x - g.field.zw) / g.field.x * .5; return 1. - abs(1. - 2. * fract(u)); }
// 1 on the land that the wind works on, 0 far off
fn stature(x: vec2f) -> f32 { let q = abs((x - g.field.zw) / g.field.x - .5); return 1. - smoothstep(.40, .485, max(q.x, q.y)); }
fn open_since(p: vec3f) -> f32 {
    for (var i = 0; i < 3; i++) { let t = realm.tombs[i]; let q = abs(p.xz - t.at.xz); if (max(q.x, q.y) < t.at.w + 6.) { return t.size.z; } } return -9999.;
}

fn wide(x: vec2f) -> vec4f { // height, slopes, metres from the river's arm
    let n = i32(textureDimensions(wide_t).x); let cell = realm.wide.z / f32(n); let q = (x - realm.wide.xy) / cell - .5; let b = floor(q); let s = spline(q - b); let i = vec2i(b); var r = vec4f(0.);
    for (var j = 0; j < 4; j++) { var t: vec4f; var u: vec4f;
        for (var k = 0; k < 4; k++) { let v = textureLoad(wide_t, clamp(i + vec2i(k - 1, j - 1), vec2i(0), vec2i(n - 1)), 0); t[k] = v.x; u[k] = v.y; }
        let a = dot(s.wx, t); r += vec4f(a * s.wy[j], dot(s.dx, t) * s.wy[j] / cell, a * s.dy[j] / cell, dot(s.wx, u) * s.wy[j]); }
    return r;
}
fn wide_quick(x: vec2f) -> vec2f { return textureSampleLevel(wide_t, edge_s, (x - realm.wide.xy) / realm.wide.z, 0.).xy; }
// low swells of the open desert
fn swell(x: vec2f) -> f32 { return (noise(x / 1900.).x - .5) * 9. + (noise(x / 610. + .3).y - .5) * 3.4; }
// top of the silt: the plain, a little higher beside the water, and the beds of the arm and of the river
fn silt(x: vec2f, arm: f32) -> f32 {
    let w = max(realm.river.z, 1.); let bend = noise(x / 2600.).z * 160.; let a = abs(arm + (noise(x / 700.).w - .5) * 30.) - w; let b = abs(x.x - realm.wide.w - bend * 3. - (x.y * .12)) - 260.;
    let deep_arm = 7.6 * smoothstep(12., -26., a) * smoothstep(4., 30., realm.river.z); let deep_bed = 9. * smoothstep(20., -60., b);
    return realm.river.x + (noise(x / 480.).x - .5) * .9 + .5 * exp(-max(a, 0.) / 60.) * smoothstep(4., 30., realm.river.z) - deep_arm - deep_bed;
}
struct Lie { h: vec3f, silt: f32 } // surface with slopes; how far the silt lies above the rock and sand
fn lie(x: vec2f, grain: f32) -> Lie {
    let f = stature(x); var r = vec3f(0.); var arm = 0.;
    if (f < 1.) { let w = wide(x); arm = w.w; let e = 14.; let s0 = swell(x); let up = smoothstep(-32., -10., w.x); r = vec3f(w.x + s0 * up, w.yz + vec2f(swell(x + vec2f(e, 0.)) - s0, swell(x + vec2f(0., e)) - s0) / e * up) * (1. - f); }
    if (f > 0.) { let level = max(log2(max(grain, 1e-4) / g.field.y), 0.); let l = i32(level); let top = i32(textureNumLevels(land_t)) - 3; var q = cubic_land(x, min(l, top)); if (level > 0. && l < top) { q = mix(q, cubic_land(x, l + 1), fract(level)); } r += q * f; }
    if (r.x > realm.river.x + 8.) { return Lie(r, -9.); }
    if (f >= 1.) { arm = wide(x).w; }
    let m = silt(x, arm); let e = 5.; let k = 1.1; let d = m - r.x; let t = sat(d / (2. * k) + .5); let ms = vec2f(silt(x + vec2f(e, 0.), arm) - m, silt(x + vec2f(0., e), arm) - m) / e;
    return Lie(vec3f(mix(r.x, m, t) + k * t * (1. - t), mix(r.yz, ms, t)), d);
}
fn ground(x: vec2f, grain: f32) -> vec3f { var r = lie(x, grain).h; if (in_drift(x) && grain < 1.) { r += cubic_drift(x); } return r; }
fn quick_height(x: vec2f, grain: f32) -> f32 {
    let f = stature(x); let w = wide_quick(x); var h = w.x; if (f > 0.) { h = mix(h, textureSampleLevel(land_t, lin_s, field_uv(x), max(log2(max(grain, 1e-4) / g.field.y), 0.)).x, f); }
    if (h < realm.river.x + 2.) { h = max(h, max(silt(x, w.y), realm.river.y)); }
    if (in_drift(x)) { h += textureSampleLevel(drift_t, edge_s, (x - g.drift.xy) / g.drift.z, 0.).x; } return h;
}

// where a ray enters and leaves a pyramid as high as it stands now
fn through_pyramid(t: Pyramid, p: vec3f, d: vec3f) -> vec2f {
    let q = p - t.at.xyz; let s = t.at.w / t.size.x; var a = 0.; var b = 1e6;
    // |x| + s y < half, and the same along z; 0 < y < top
    for (var k = 0; k < 5; k++) {
        var n = vec3f(0., 1., 0.); var c = t.size.y; if (k < 4) { let e = select(-1., 1., (k & 1) == 1); n = select(vec3f(0., s, e), vec3f(e, s, 0.), k < 2); c = t.at.w; }
        let nd = dot(n, d); let o = c - dot(n, q); if (abs(nd) < 1e-6) { if (o < 0.) { return vec2f(1., 0.); } continue; } let u = o / nd; if (nd > 0.) { b = min(b, u); } else { a = max(a, u); }
    }
    return vec2f(a, b);
}
fn sun_past(p: vec3f) -> f32 {
    var s = 1.; for (var i = 0; i < 9; i++) {
        let t = realm.tombs[i]; if (t.size.y < .5) { continue; } let o = p - t.at.xyz; if (dot(o, g.sun.xyz) > t.at.w * 1.5) { continue; }
        let r = through_pyramid(t, p, g.sun.xyz); s = min(s, 1. - smoothstep(0., .5 + r.x * .02, r.y - r.x)); if (s <= 0.) { break; }
    }
    return s;
}
fn night(d: vec3f) -> vec3f {
    if (realm.when.w <= 0. || d.y < 0.) { return vec3f(0.); } let q = vec3f(dot(realm.sky[0].xyz, d), dot(realm.sky[1].xyz, d), dot(realm.sky[2].xyz, d));
    let c = textureSampleLevel(glow_t, lin_s, vec2f(atan2(q.y, q.x) / (2. * PI), asin(clamp(q.z, -1., 1.)) / PI + .5), 0.).rgb;
    // faint air glow towards the horizon, then the haze takes the rest
    return (c * exp(-.22 / max(d.y, .03)) + vec3f(.0035, .0045, .0055) * (1. + 1.2 * exp(-d.y * 5.))) * realm.when.w;
}

// no ripples stand on silt, nor under water
fn dry(x: vec2f) -> f32 { return smoothstep(.3, 1.6, quick_height(x, 4.) - max(realm.river.x, realm.river.y)); }
