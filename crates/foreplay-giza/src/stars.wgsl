// SPDX-License-Identifier: MPL-2.0
// Stars: soft points, dimmed and reddened by the air they shine through.
struct S { @builtin(position) pos: vec4f, @location(0) q: vec2f, @location(1) @interpolate(flat) c: vec3f, @location(2) @interpolate(flat) k: vec2f }
@vertex fn vs_star(@builtin(vertex_index) i: u32, @location(0) s: vec4f, @location(1) m: vec4f, @location(2) c: vec4f) -> S {
    var o: S; o.pos = vec4f(0., 0., -1., 1.);
    if (realm.when.w <= 0.) { return o; }
    let p0 = s.xyz + m.xyz * (realm.when.x - 2000.);
    let far2 = max(dot(p0, p0), 1e-6);
    let way = p0 * inverseSqrt(far2);
    let d = realm.sky[0].xyz * way.x + realm.sky[1].xyz * way.y + realm.sky[2].xyz * way.z; if (d.y < .002) { return o; }
    let p = g.vp * vec4f(g.eye.xyz + d * 1000., 1.); if (p.w <= 0.) { return o; }
    let w_light = s.w / far2;
    let air = 1. / (d.y + .025 * exp(-11. * d.y)); let dim = exp(-air * vec3f(.10, .15, .24));
    // bright ones grow wider on film, faint ones only fainter
    let e = array<vec2f, 6>(vec2f(-1., -1.), vec2f(1., -1.), vec2f(1., 1.), vec2f(-1., -1.), vec2f(1., 1.), vec2f(-1., 1.)); let light = pow(w_light, .70) * .55; let r = clamp(1.9 + 5. * pow(w_light, .5), 2., 13.); let twinkle = 1. + .30 * min(air / 8., 1.) * sin(g.eye.w * (5. + 6. * h21(way.xy * 91.)) + 40. * h21(way.yz * 77.));
    let size = g.res.y / 1080.; let q = e[i] * r; o.pos = vec4f(p.xy / p.w + q * max(size, .6) * 2. / g.res.xy, 0., 1.); o.q = q; o.c = mix(vec3f(1.), c.rgb, .85) * dim * light * twinkle * realm.when.w; o.k = vec2f(light, r); return o;
}
@fragment fn fs_star(v: S) -> @location(0) vec4f {
    let d = length(v.q); let core = exp(-d * d / (.55 + .9 * min(v.k.x, 1.5))); let halo = .012 / (1. + d * d * .35); return vec4f(v.c * (core * 26. + halo * 26. * smoothstep(v.k.y, v.k.y * .4, d)), 0.);
}
