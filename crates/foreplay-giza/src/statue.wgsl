// SPDX-License-Identifier: MPL-2.0
// The Sphinx: living rock in its beds, soft ones eaten back and hard ones left standing, with the
// blocks of its repairs round the feet.
const LION = vec3f(328., -40., 432.);
struct V { @builtin(position) pos: vec4f, @location(0) p: vec3f, @location(1) n: vec3f, @location(2) @interpolate(flat) kind: f32 }
fn stands(a: vec4f) -> vec3f { return LION + a.xyz * (32767. / 400.); }
@vertex fn vs_lion(@location(0) a: vec4f, @location(1) n: vec4f) -> V { let p = stands(a); let d = length(p.xz - g.eye.xz); let w = p - vec3f(0., d * d / 12.7e6, 0.); return V(g.vp * vec4f(w, 1.), w, n.xyz, round(a.w * 32767.)); }
@vertex fn vs_sun(@location(0) a: vec4f, @location(1) n: vec4f) -> @builtin(position) vec4f { return g.sun_vp * vec4f(stands(a) - n.xyz * .03, 1.); }
struct Which { k: vec4u }
@group(1) @binding(0) var<uniform> dome: Which;
@vertex fn vs_dome(@location(0) a: vec4f, @location(1) n: vec4f) -> @builtin(position) vec4f { return g.dome_vp[dome.k.x] * vec4f(stands(a) - n.xyz * .03, 1.); }
fn rough(p: vec3f, px: f32) -> f32 {
    let u = vec2f(p.x + p.z * .7, p.y * 2.2 + p.z * .2); return grainy(u, 1.3, px).x * .6 + grainy(u.yx, .37, px).y * .4;
}
@fragment fn fs_lion(v: V) -> @location(0) vec4f {
    let to = g.eye.xyz - v.p; let dist = length(to); let view = to / dist; let px = dist * g.res.w; let n0 = normalize(v.n); let q = v.p - LION; let year = realm.when.x;
    // years in which the rock stood free of sand wear it; new, it was smooth and painted
    let old = smoothstep(-2530., -600., year); let near = smoothstep(.10, .006, px);
    let y = q.y + (noise(q.xz / 40.).x - .5) * 1.2; let bed = noise(vec2f(y * .037, .31)); let thin = noise(vec2f(y * .19, .77)); let soft = smoothstep(.45, .62, bed.x * .6 + thin.y * .4);
    let e = .02 + px; let t1 = normalize(cross(n0, vec3f(.01, 1., .02))); let t2 = cross(t1, n0); let h0 = rough(q, px); let n = normalize(n0 - (t1 * (rough(q + t1 * e, px) - h0) + t2 * (rough(q + t2 * e, px) - h0)) / e * (.012 + .045 * old * (.4 + soft)) * near);
    let a = grainy(vec2f(q.x + q.z, q.y), 2.9, px); var c = mix(vec3f(.60, .475, .315), vec3f(.44, .325, .205), soft * old) * (.80 + .36 * a.x) * (1. - .25 * old * (h0 - .5));
    c *= 1. - .30 * old * smoothstep(.60, .72, thin.z);
    // small blocks of the repairs: they reach a third of the way up
    let course = .32; let row = floor(q.y / course); let along = (abs(n0.z) * q.x + abs(n0.x) * q.z) / .62 + h21(vec2f(row, 3.)) * 7.; let f = vec2f(abs(fract(along) - .5), abs(fract(q.y / course) - .5)); let joint = max(smoothstep(.46, .5, f.x), smoothstep(.42, .5, f.y)) * smoothstep(.06, .012, px);
    let laid = smoothstep(.2, -.2, q.y - 3.6 - 2. * noise(vec2f(q.x / 9., .2)).x) * smoothstep(.75, .5, abs(n0.y)) * old; let own = h21(vec2f(floor(along), row));
    c = mix(c, vec3f(.57, .46, .325) * (.84 + .26 * own) * (1. - .55 * joint), laid * .85);
    // red on the face, blue and yellow on the cloth of the head
    let fresh = smoothstep(-2200., -2500., year); if (fresh > 0. && q.y > 11.) { let face = smoothstep(-.1, .5, n0.x) * smoothstep(3.2, 2.2, abs(q.z)); let band = step(.5, fract(q.y / .42 + abs(q.z) * .5)); c = mix(c, mix(mix(vec3f(.62, .42, .10), vec3f(.05, .13, .30), band), vec3f(.40, .185, .095), face) * (.85 + .3 * a.y), fresh * (.45 + .35 * a.x)); }
    let dusted = smoothstep(.62, .95, n.y + (a.z - .5) * .4) * .7; c = mix(c, g.sand.rgb, dusted);
    let d = deep(v.p); let sh = sun_past(v.p + n0 * .5) * sun_open(v.p, n0, v.pos.xy); let open = mix(.10, 1., sky_open(v.p, n0, v.pos.xy)) * mix(.6, 1., sat(n0.y + .55));
    let o = c * g.sun_c.rgb * sun_through(d.x) * sh * max(dot(n, g.sun.xyz), 0.) + c / PI * sky_light(n) * sky_through(d.y) * open; return vec4f(o, dist);
}
