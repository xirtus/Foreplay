// SPDX-License-Identifier: MPL-2.0
// Date palms and boats.
struct V { @builtin(position) pos: vec4f, @location(0) p: vec3f, @location(1) n: vec3f, @location(2) uv: vec2f, @location(3) @interpolate(flat) kind: f32, @location(4) @interpolate(flat) seed: f32 }
struct Put { p: vec3f, n: vec3f, there: bool }
fn stand(a: vec4f, n: vec3f, at: vec2f, o: vec3f) -> Put {
    let c = cos(o.x); let s = sin(o.x); let t = g.eye.w; var q = a.xyz; var foot: f32; var there = true;
    if (o.z >= 0.) { // a palm
        let h = quick_height(at, 1.); foot = h - .15; there = h > realm.river.y - 1.6 && h < realm.river.x + 2.6;
        let own = .5 + .5 * sin(o.z * 60.); if (a.w < .5) { q = vec3f(a.x, a.y * o.y, a.z); } else { q = vec3f(a.x, a.y - 1. + o.y, a.z); let r = length(a.xz); let sway = sin(t * (1.3 + own) + o.z * 40. + r + a.x) * .02 * (.4 + g.wind.z) * r * r; q += vec3f(g.wind.x, -.3, g.wind.y) * sway; }
        q.x += .8 * (own - .5) * (q.y / o.y) * (q.y / o.y) * 1.5;
    } else { q = a.xyz * o.y; foot = realm.river.y - .12 + .05 * sin(t * .9 + o.z * 50.) + a.x * .010 * sin(t * .7 + o.z * 31.); there = realm.river.z > 30.; }
    return Put(vec3f(at.x + q.x * c - q.z * s, foot + q.y, at.y + q.x * s + q.z * c), vec3f(n.x * c - n.z * s, n.y, n.x * s + n.z * c), there);
}
const NOWHERE = vec4f(0., 0., 2., 1.);
@vertex fn vs_green(@location(0) a: vec4f, @location(1) n: vec3f, @location(2) uv: vec2f, @location(3) at: vec2f, @location(4) o: vec3f) -> V { let r = stand(a, n, at, o); let d = length(r.p.xz - g.eye.xz); let w = r.p - vec3f(0., d * d / 12.7e6, 0.); return V(select(NOWHERE, g.vp * vec4f(w, 1.), r.there), w, r.n, uv, a.w, o.z); }
struct C { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) @interpolate(flat) kind: f32 }
@vertex fn vs_sun(@location(0) a: vec4f, @location(1) n: vec3f, @location(2) uv: vec2f, @location(3) at: vec2f, @location(4) o: vec3f) -> C { let r = stand(a, n, at, o); return C(select(NOWHERE, g.sun_vp * vec4f(r.p, 1.), r.there), uv, a.w); }
struct Which { k: vec4u }
@group(1) @binding(0) var<uniform> dome: Which;
@vertex fn vs_dome(@location(0) a: vec4f, @location(1) n: vec3f, @location(2) uv: vec2f, @location(3) at: vec2f, @location(4) o: vec3f) -> C { let r = stand(a, n, at, o); return C(select(NOWHERE, g.dome_vp[dome.k.x] * vec4f(r.p, 1.), r.there), uv, a.w); }
// leaflets, set at a slant along the rib
fn leaflet(uv: vec2f) -> f32 { let w = abs(uv.y * 2. - 1.); let f = fract(uv.x * 34. - w * 3.2); return select(1., step(f, .74 - .5 * w * w), w > .05); }
@fragment fn fs_cut(v: C) { if (v.kind == 1. && leaflet(v.uv) < .5) { discard; } }
@fragment fn fs_green(v: V, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    let to = g.eye.xyz - v.p; let dist = length(to); let view = to / dist; let px = dist * g.res.w; var n = normalize(v.n); if (dot(n, view) < 0.) { n = -n; } var c: vec3f; var through = 0.; let own = fract(abs(v.seed) * 17.3);
    let kind = i32(v.kind + .5);
    if (kind == 1) {
        // from afar the gaps are smaller than a pixel: then a share of the pixels stays open
        let open = select(leaflet(v.uv), step(ign(v.pos.xy), .60), px > .06); if (open < .5) { discard; }
        c = mix(vec3f(.085, .125, .040), vec3f(.150, .180, .062), own) * (.75 + .5 * v.uv.x); c = mix(c, vec3f(.26, .19, .085), .8 * smoothstep(.62, .95, fract(own * 7. + v.n.y)) * smoothstep(.0, -.5, v.n.y)); through = .55;
        let rib = 1. - smoothstep(.02, .07, abs(v.uv.y - .5)); c = mix(c, vec3f(.24, .22, .10), rib * smoothstep(.05, .01, px));
    } else if (kind == 0) { let y = v.p.y * 5.5 + v.uv.x * 2.; let scale = fract(y); let k = smoothstep(.10, .01, px); c = vec3f(.215, .160, .105) * (.8 + .4 * own) * mix(.8, .55 + .6 * scale, k); n = normalize(n + vec3f(0., (.5 - scale) * .9 * k, 0.)); }
    else if (kind == 2) { let plank = smoothstep(.0, .08, fract(v.uv.y * 9.)); c = vec3f(.265, .160, .080) * (.75 + .35 * own) * mix(1., .6 + .4 * plank, smoothstep(.08, .01, px)); if (abs(v.uv.x - .5) > .44) { c = mix(c, vec3f(.40, .27, .08), .6); } }
    else if (kind == 3) { let seam = smoothstep(.46, .5, abs(fract(v.uv.x * 5.) - .5)); c = mix(vec3f(.66, .60, .49), vec3f(.52, .30, .19), step(.6, own)) * (1. - .25 * seam); through = .5; }
    else { c = vec3f(.24, .155, .085); }
    let d = deep(v.p); let sh = sun_past(v.p) * sun_open(v.p, n, v.pos.xy); let open = mix(.35, 1., sky_open(v.p, n, v.pos.xy)); let sun = g.sun_c.rgb * sun_through(d.x) * mix(sh, 1., select(0., .15, through > 0.));
    let l = dot(n, g.sun.xyz); var o = c * sun * (max(l, 0.) + max(-l, 0.) * through) + c / PI * sky_light(n) * sky_through(d.y) * open;
    if (kind == 1) { let h = normalize(view + g.sun.xyz); o += sun * .035 * pow(sat(abs(dot(n, h))), 14.); }
    return vec4f(o, dist);
}
