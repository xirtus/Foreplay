// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// An eye that is seen into: src/gpu.rs makes its pictures and explains them.
// Everything here is in the eye's own frame, in radii of its ball: +x to the nose, +y up, +z ahead.
struct EyeShape {
    dome: vec4<f32>,  // radius of the limbus, radius of the cornea, where that has its middle, how far out the limbus lies
    iris: vec4<f32>,  // where its root lies, how far it bows forward, half the width of its picture, width of the limbus
    halo: vec4<f32>,  // colour of the hazy rim, how hazy
    more: vec4<f32>,  // mirrors in the iris, radius of the pupil, relief
};
struct EyeLook {
    n: vec3<f32>,      // of the surface
    clear: f32,        // 1 behind the cornea, 0 on the white
    p: vec3<f32>,      // on the surface
    white: vec3<f32>,
    deep: vec3<f32>,   // the place on the iris
    iris: vec3<f32>,
    fibre: vec3<f32>,  // slope of the iris there
    into: vec3<f32>,   // the way of the view inside
};
fn eye_ease(a: f32, b: f32, x: f32) -> f32 { let t = clamp((x - a) / (b - a), 0.0, 1.0); return t * t * (3.0 - 2.0 * t); }
fn eye_bent(d: vec3<f32>, n: vec3<f32>, eta: f32) -> vec3<f32> {
    let c = -dot(d, n); let k = max(1.0 - eta * eta * (1.0 - c * c), 0.0);
    return normalize(d * eta + n * (eta * c - sqrt(k)));
}
// height of the iris at so far from its middle
fn eye_floor(s: EyeShape, r: f32) -> f32 {
    let u = clamp((r - s.more.y) / max(s.dome.x - s.more.y, 1e-3), 0.0, 1.0);
    return s.iris.x + s.iris.y * pow(1.0 - u, 1.6);
}
// p: a point of the mesh; d: the way of the view; outside: 1 in air, 1.34 in water; px: a pixel's width there
// Where a view `d` through `p` meets the eye, for a mesh that only roughly fills the opening of the lids.
fn eye_met(s: EyeShape, p: vec3<f32>, d: vec3<f32>) -> vec3<f32> {
    let mid = vec3(0.0, 0.0, s.dome.z); let b = dot(p - mid, d);
    let dome = p - d * (b + sqrt(max(b * b - dot(p - mid, p - mid) + s.dome.y * s.dome.y, 0.0)));
    if (dome.z > 0.0 && length(dome.xy) < s.dome.x) { return dome; }
    let a = dot(p, d); let ball = normalize(p - d * (a + sqrt(max(a * a - dot(p, p) + 1.0, 0.0))));
    // the corners of the lids reach out past the ball: there its skin comes along to them
    return normalize(mix(ball, normalize(p), eye_ease(1.0, 1.15, length(p))));
}
fn eye_look(s: EyeShape, pictures: texture_2d_array<f32>, smooth_: sampler, layer: i32, p: vec3<f32>, d: vec3<f32>, outside: f32, px: f32) -> EyeLook {
    var o: EyeLook;
    let mid = vec3(0.0, 0.0, s.dome.z); let r = length(p.xy);
    let ball = normalize(p); let dome = normalize(p - mid);
    let front = select(0.0, 1.0, p.z > 0.0);
    o.n = normalize(mix(dome, ball, max(eye_ease(s.dome.x - 0.5 * s.iris.w, s.dome.x + 0.5 * s.iris.w, r), 1.0 - front)));
    o.p = p;
    let size = f32(textureDimensions(pictures).x);
    let phi = acos(clamp(ball.z, -1.0, 1.0)) / 3.14159265; let way = ball.xy / max(length(ball.xy), 1e-4);
    o.white = textureSampleLevel(pictures, smooth_, vec2(0.5 + 0.5 * phi * way.x, 0.5 - 0.5 * phi * way.y), layer * 2 + 1, max(log2(px * size / 6.3), 0.0)).rgb;
    o.clear = front * (1.0 - eye_ease(s.dome.x - 0.10 * s.iris.w, s.dome.x + 0.35 * s.iris.w, r));
    if (o.clear <= 0.0) { return o; }
    // through the cornea on to the iris, which bows towards us
    let t = eye_bent(d, o.n, outside / 1.336); o.into = t;
    let fall = max(-t.z, 0.08);
    var h = p + t * max(p.z - eye_floor(s, r), 0.0) / fall;
    for (var k = 0; k < 3; k++) { h += t * (h.z - eye_floor(s, length(h.xy))) / fall; }
    o.deep = h;
    let wide = s.iris.z; let uv = vec2(0.5 + 0.5 * h.x / wide, 0.5 - 0.5 * h.y / wide);
    let level = max(log2(px / fall * size / (2.0 * wide)), 0.0);
    let got = textureSampleLevel(pictures, smooth_, uv, layer * 2, level);
    let e = exp2(level) / size;
    let slope = vec2(textureSampleLevel(pictures, smooth_, uv + vec2(e, 0.0), layer * 2, level).a - got.a, got.a - textureSampleLevel(pictures, smooth_, uv + vec2(0.0, e), layer * 2, level).a) * s.more.z / (e * 2.0 * wide);
    o.fibre = normalize(vec3(-slope * 0.6, 1.0));
    // past its root it is dark
    o.iris = got.rgb * (1.0 - eye_ease(0.97, 1.05, length(h.xy) / wide));
    return o;
}
// how much light from l falls on the iris (x) and on the white (yzw), before shadows
fn eye_sun(s: EyeShape, o: EyeLook, l: vec3<f32>, outside: f32) -> vec4<f32> {
    let c = dot(o.n, l); let wrap = vec3(0.45, 0.25, 0.18);
    let white = max((vec3(c) + wrap) / (1.0 + wrap), vec3(0.0));
    if (o.clear <= 0.0) { return vec4(0.0, white); }
    // where the light came in through the dome, and how that bent it
    let mid = vec3(0.0, 0.0, s.dome.z); let m = o.deep - mid; let b = dot(m, l);
    let far = -b + sqrt(max(b * b - dot(m, m) + s.dome.y * s.dome.y, 0.0));
    let q = o.deep + l * far; let nq = normalize(q - mid);
    let open = eye_ease(s.dome.w - 0.012, s.dome.w + 0.022, q.z);
    let into = eye_bent(-l, nq, outside / 1.336);
    return vec4(open * max(dot(o.fibre, -into), 0.0) * step(0.0, dot(nq, l)), white);
}
// what the wet front throws back of a light at l into the way back v; px as above
fn eye_glint(s: EyeShape, n: vec3<f32>, l: vec3<f32>, v: vec3<f32>, f0: f32, px: f32) -> f32 {
    let nl = dot(n, l); let nv = max(dot(n, v), 0.03);
    if (nl <= 0.0) { return 0.0; }
    let h = normalize(l + v); let a = 0.0022 + 0.35 * px / s.dome.y; let a2 = a * a;
    let k = pow(max(dot(n, h), 0.0), 2.0) * (a2 - 1.0) + 1.0;
    return a2 / (3.14159265 * k * k) * (f0 + (1.0 - f0) * pow(1.0 - max(dot(h, v), 0.0), 5.0)) * 0.25 / max(nv, 0.25);
}
// the white and the iris under their light, joined at the hazy rim
fn eye_body(s: EyeShape, o: EyeLook, on_iris: vec3<f32>, on_white: vec3<f32>) -> vec3<f32> {
    let white = o.white * on_white; let r = length(o.p.xy);
    let haze = s.halo.w * eye_ease(s.dome.x - 0.75 * s.iris.w, s.dome.x, r);
    return mix(white, mix(o.iris * on_iris, white * s.halo.rgb * 0.92, haze), o.clear);
}
