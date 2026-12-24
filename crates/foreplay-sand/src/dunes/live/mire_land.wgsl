// A spring in a hollow of the dunes, and the surface of the sand round whoever is in it.
struct Soak { at: vec4f, pit: vec4f } // middle x, z, side of the picture, height of the water; dry pit: middle, radius
@group(0) @binding(17) var<uniform> soak: Soak;
@group(0) @binding(18) var place_t: texture_2d<f32>; // height finer than the dunes' grid, quick, over the water, near
@group(0) @binding(19) var skin_t: texture_2d<f32>;  // on the cells of the fine square: trembling, fallen apart, film of water, pale
const REALM = true;
fn field_uv(x: vec2f) -> vec2f { return (x - g.field.zw) / g.field.x; }
fn stature(x: vec2f) -> f32 { let q = abs(x - g.field.zw - g.field.x * .5); let k = smoothstep(.7, 1.6, max(q.x, q.y) / g.field.x); if (k <= 0.) { return 1.; } return mix(1., .72 + .75 * noise(x / 5200.).x, k); }
fn by_soak(x: vec2f) -> bool { let q = abs(x - soak.at.xy); return max(q.x, q.y) < soak.at.z * .47; }
fn place(x: vec2f) -> vec4f { if (!by_soak(x)) { return vec4f(0., 0., 9., 0.); } return textureSampleLevel(place_t, edge_s, (x - soak.at.xy) / soak.at.z + .5, 0.); }
fn skin(x: vec2f) -> vec4f { if (!in_drift(x)) { return vec4f(0.); } return textureSampleLevel(skin_t, edge_s, (x - g.drift.xy) / g.drift.z, 0.); }
fn cubic_of(t: texture_2d<f32>, u: vec2f, cell: f32) -> vec3f {
    let n = i32(textureDimensions(t).x); let q = u * f32(n) - .5; let b = floor(q); let s = spline(q - b); let i = vec2i(b); var r = vec3f(0.);
    for (var j = 0; j < 4; j++) {
        var v: vec4f; for (var k = 0; k < 4; k++) { v[k] = textureLoad(t, clamp(i + vec2i(k - 1, j - 1), vec2i(0), vec2i(n - 1)), 0).x; }
        let a = dot(s.wx, v); r += vec3f(a * s.wy[j], dot(s.dx, v) * s.wy[j], a * s.dy[j]);
    }
    return vec3f(r.x, r.yz / cell);
}
fn ground(x: vec2f, grain: f32) -> vec3f {
    let level = max(log2(max(grain, 1e-4) / g.field.y), 0.); let l = i32(level); let top = i32(textureNumLevels(land_t)) - 3;
    var r = cubic_land(x, min(l, top)); if (level > 0. && l < top) { r = mix(r, cubic_land(x, l + 1), fract(level)); }
    r *= stature(x); if (grain > 3.) { return r; }
    if (by_soak(x)) { r += cubic_of(place_t, (x - soak.at.xy) / soak.at.z + .5, soak.at.z / f32(textureDimensions(place_t).x)) * smoothstep(3., 1., grain); }
    if (in_drift(x) && grain < 1.) { r += cubic_drift(x) + cubic_of(skin_t, (x - g.drift.xy) / g.drift.z, g.drift.z / f32(textureDimensions(skin_t).x)); }
    return r;
}
fn quick_height(x: vec2f, grain: f32) -> f32 {
    var h = textureSampleLevel(land_t, lin_s, field_uv(x), max(log2(max(grain, 1e-4) / g.field.y), 0.)).x * stature(x);
    if (grain < 3. && by_soak(x)) { h += place(x).x; }
    if (in_drift(x)) { h += textureSampleLevel(drift_t, edge_s, (x - g.drift.xy) / g.drift.z, 0.).x; }
    return h;
}
// how damp the sand is: water climbs about half a metre between the grains
fn damp(x: vec2f, over: f32) -> f32 { return smoothstep(.62, .10, over + (noise(x / 5.3).x - .5) * .34 + (noise(x / 1.3).y - .5) * .13); }
fn dry(x: vec2f) -> f32 { if (!by_soak(x)) { return 1.; } let p = place(x); return 1. - smoothstep(.05, .5, damp(x, p.z) * p.w); }
fn sun_past(p: vec3f) -> f32 { return 1.; }
fn night(d: vec3f) -> vec3f { return vec3f(0.); }
