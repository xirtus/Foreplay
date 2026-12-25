// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// Solid things: the coast, the board, the surfer.
@group(1) @binding(2) var shade_t: texture_depth_2d;
@group(1) @binding(3) var shade_s: sampler_comparison;
struct In { @location(0) p: vec3<f32>, @location(1) n: vec3<f32>, @location(2) c: vec3<f32>, @location(3) kind: f32 };
struct Out {
    @builtin(position) clip: vec4<f32>,
    @location(0) at: vec3<f32>, @location(1) n: vec3<f32>, @location(2) c: vec3<f32>, @location(3) kind: f32,
    // of a person: the place at rest in centimetres and lids; lips, nose, cheeks, and 1 on the body to 2 on the face
    @location(4) rest: vec4<f32>, @location(5) zones: vec4<f32>,
};
@vertex fn vs(i: In, @location(6) rest: vec4<f32>, @location(7) zones: vec4<f32>) -> Out {
    var o: Out; o.rest = rest; o.zones = zones; o.at = i.p; o.n = i.n; o.c = i.c; o.kind = i.kind; o.clip = f.vp * vec4(i.p, 1.0); return o;
}
@vertex fn coast(i: In) -> Out {
    // the land goes by slower than the ride goes, or a long ride would run out of coast
    let p = i.p + vec3(f.more.y, 0.0, 0.0);
    var o: Out; o.at = p; o.n = i.n; o.c = i.c; o.kind = i.kind; o.clip = f.vp * vec4(p, 1.0); return o;
}
fn turned(q: vec4<f32>, p: vec3<f32>) -> vec3<f32> { let t = 2.0 * cross(q.xyz, p); return p + q.w * t + cross(q.xyz, t); }
@vertex fn hung(i: In, @location(4) b: vec4<u32>, @location(5) w: vec4<f32>, @location(8) lie: vec4<f32>, @builtin(instance_index) who: u32) -> Out {
    var p = vec3(0.0); var n = vec3(0.0); var g = vec3(0.0);
    for (var k = 0u; k < 4u; k++) {
        let q = f.bones[who * 16u + min(b[k], 15u)];
        p += w[k] * (turned(q[0], i.p) + q[1].xyz); n += w[k] * turned(q[0], i.n); g += w[k] * turned(q[0], lie.xyz);
    }
    var c = i.c;
    // of a person's eye only the gaze turns; what the lids leave open stays with the skull
    if (i.kind > 99.9 && fract(i.kind) > 0.4) { let q = f.bones[who * 16u + min(b[1], 15u)]; p = turned(q[0], i.p) + q[1].xyz; c = turned(q[0], i.c); }
    var o: Out; o.at = p; o.n = n; o.c = c; o.kind = i.kind; o.rest = vec4(g, lie.w); o.clip = f.vp * vec4(p, 1.0); return o;
}
@vertex fn dark(i: In) -> @builtin(position) vec4<f32> { return f.shade * vec4(i.p, 1.0); }
@vertex fn hung_dark(i: In, @location(4) b: vec4<u32>, @location(5) w: vec4<f32>, @builtin(instance_index) who: u32) -> @builtin(position) vec4<f32> {
    var p = vec3(0.0);
    for (var k = 0u; k < 4u; k++) { let q = f.bones[who * 16u + min(b[k], 15u)]; p += w[k] * (turned(q[0], i.p) + q[1].xyz); }
    return f.shade * vec4(p, 1.0);
}
@fragment fn fs(i: Out) -> @location(0) vec4<f32> { return seen(i, 1.0); }
// one with locks of hair
@fragment fn locks(i: Out) -> @location(0) vec4<f32> {
    let wide = fwidth(i.rest.w);
    if (i.kind > 69.0 && i.kind < 99.0 && lock_of(i, wide) < 0.0) { discard; }
    return seen(i, wide);
}
fn seen(i: Out, wide: f32) -> vec4<f32> {
    let ax = dpdx(i.at); let ay = dpdy(i.at); let bx = dpdx(i.rest.xyz); let by = dpdy(i.rest.xyz); let fx = dpdx(i.zones.y); let fy = dpdy(i.zones.y);
    let way = normalize(i.at - f.eye.xyz); let far = distance(i.at, f.eye.xyz);
    var n = normalize(i.n);
    if (dot(n, way) > 0.0) { n = -n; }
    var skin: HumanTouch;
    if (i.kind < 0.5) {
        skin = human_touch(i.rest.xyz, vec4(i.zones.xyz, i.rest.w), clamp(i.zones.w - 1.0, 0.0, 1.0), length(ax) * 100.0);
        n = human_bent(n, ax, ay, (dot(skin.fall, bx) + skin.fold * fx) * 0.01, (dot(skin.fall, by) + skin.fold * fy) * 0.01);
    }
    var l = vec3(0.0, 0.0, 1.0);
    if (i.kind < 9.5 || i.kind > 25.9) { l = light_at(i.at); }
    let q = f.shade * vec4(i.at + n * 0.02, 1.0);
    let uv = q.xy * vec2(0.5, -0.5) + 0.5;
    var s = 1.0;
    if (q.z > 0.01 && all(uv > vec2(0.0)) && all(uv < vec2(1.0))) {
        s = 0.0;
        for (var k = 0; k < 9; k++) { s += textureSampleCompareLevel(shade_t, shade_s, uv + (vec2(f32(k % 3), f32(k / 3)) - 1.0) / 1100.0, q.z + 0.0016) / 9.0; }
    }
    let sun = f.sun_c.rgb * through(max(l.y - 0.1, 0.0) * 0.45) * s; // light also comes round through the thin lip and the open mouth
    if (i.kind > 69.0 && i.kind < 99.0) { return vec4(min(max(haze(hair_light(i, way, wide, sun, max(l.z, 0.45)), way, far), vec3(0.0)), vec3(40.0)), 1.0); }
    if (i.kind > 99.9) { return vec4(min(max(haze(eye_light(i, way, length(ax), sun, max(l.z, 0.45)), way, far), vec3(0.0)), vec3(40.0)), 1.0); }
    let nl = dot(n, f.sun.xyz);
    // light from the sky, and green light off the water below
    let dome = mix(sky(vec3(0.0, 1.0, 0.0)), sky(normalize(vec3(n.x, abs(n.y) + 0.25, n.z))), 0.5) * mix(0.35, 1.0, 0.5 + 0.5 * n.y) * max(l.z, 0.45)
        + f.sun_c.rgb * vec3(0.010, 0.030, 0.032) * (0.5 - 0.5 * n.y)
        // the open mouth ahead and the bright sea in front of the wave
        + f.sun_c.rgb * vec3(0.062, 0.058, 0.050) * (0.55 + 0.45 * dot(n, normalize(vec3(0.7, 0.25, 0.65))));
    var c = i.c; var gloss = 0.0; var rough = 0.4;
    var wrap = max(nl, 0.0);
    if (i.kind < 0.5) { // skin, wet
        let soft = clamp((vec3(nl) + vec3(0.42, 0.16, 0.10)) / vec3(1.42, 1.16, 1.10), vec3(0.0), vec3(1.0));
        let edge_c = pow(1.0 - max(-dot(way, n), 0.0), 4.0);
        c = c * (sun * soft * 0.55 + dome * 0.9) + f.sun_c.rgb * s * edge_c * 0.05 * max(dot(way, f.sun.xyz), 0.0);
        c *= skin.shade; gloss = skin.gloss + 0.017; rough = skin.rough - 0.20; // wet
    } else {
        if (i.kind > 9.5) {
            // land far away: broken light of leaves and rock
            let g = fbm3((i.at - vec3(f.more.y, 0.0, 0.0)) * vec3(0.05), 4);
            c *= 0.62 + 0.80 * g;
        }
        c = c * (sun * wrap / PI * 1.75 + dome * 0.9);
        if (i.kind > 0.5 && i.kind < 1.5) { gloss = 0.05; rough = 0.10; }      // eyes, glassed board
        else if (i.kind < 2.5) { gloss = 0.03; rough = 0.35; }                  // hair, wet
        else if (i.kind < 3.5) { gloss = 0.025; rough = 0.30; }                 // wet cloth
    }
    let h = normalize(f.sun.xyz - way);
    let a = rough * rough; let nh = max(dot(n, h), 0.0);
    let d = a / (PI * pow(nh * nh * (a - 1.0) + 1.0, 2.0));
    let fr = gloss + (1.0 - gloss) * pow(1.0 - max(-dot(way, n), 0.0), 5.0) * step(0.001, gloss);
    c += min(sun * d * gloss * 2.2 * max(nl, 0.0), vec3(24.0));
    // skin is no mirror: it shows the sky without its edges
    let r = reflect(way, n); var over = sky(r);
    if (i.kind < 0.5) {
        let u = normalize(cross(r, vec3(0.31, 0.17, 0.93))) * 0.30; let w = cross(r, u);
        over = (over + sky(normalize(r + u)) + sky(normalize(r - u)) + sky(normalize(r + w)) + sky(normalize(r - w)) + sky(normalize(r + (u + w) * 1.3)) + sky(normalize(r - (u + w) * 1.3)) + sky(normalize(r + (u - w) * 1.3)) + sky(normalize(r - (u - w) * 1.3))) / 9.0;
    }
    c += over * fr * (1.0 - rough) * 0.55 * max(l.z, 0.2);
    if (f.sun.w > 0.5) { c *= vec3(0.36, 0.66, 0.72); }
    // under water a thing is dimmed by what lies between; the water itself does the rest
    return vec4(min(max(haze(c, way, far), vec3(0.0)), vec3(40.0)), 1.0);
}
