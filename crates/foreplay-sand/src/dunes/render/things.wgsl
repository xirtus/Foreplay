// SPDX-License-Identifier: MPL-2.0
// Tents, poles, ropes, loads and people. Cloth moves in the wind between the points that hold it.
struct In { @location(0) p: vec3f, @location(1) n: vec3f, @location(2) uv: vec2f, @location(3) c: vec4f, @location(4) k: vec4f } // c.a: how freely it hangs; k: kind, tint, seed, wet sand on it 0..1
struct V { @builtin(position) pos: vec4f, @location(0) p: vec3f, @location(1) n: vec3f, @location(2) uv: vec2f, @location(3) c: vec4f, @location(4) @interpolate(flat) k: vec4f, @location(5) mud: f32 }

fn flap(p: vec3f, n: vec3f, free: f32) -> array<vec3f, 2> {
    if (free <= 0. || g.ripple.w <= 0.) { return array<vec3f, 2>(p, n); }
    let w = vec3f(g.wind.x, 0., g.wind.y); let t = g.eye.w; let a = dot(p, w); let b = dot(p, vec3f(-w.z, .6, w.x));
    // gusts come through as fronts; the cloth answers with waves that run downwind and shorten as it blows harder
    let gust = .55 + .45 * sin(a * .16 - t * 1.9 + sin(b * .21 + t * .7)); let amp = free * g.ripple.w * gust;
    let f1 = a * 2.3 + b * .9 - t * 8.3; let f2 = a * 4.9 - b * 2.1 - t * 14.7 + 1.3; let f3 = a * 1.1 + b * .5 - t * 3.1;
    let d = (sin(f1) * .050 + sin(f2) * .017 + sin(f3) * .055 + .05) * amp;
    let slope = (cos(f1) * .050 * 2.3 + cos(f2) * .017 * 4.9 + cos(f3) * .055 * 1.1) * amp; let side = (cos(f1) * .050 * .9 - cos(f2) * .017 * 2.1 + cos(f3) * .055 * .5) * amp;
    let up = select(-1., 1., n.y >= -.2); // both faces of the cloth go the same way
    let dir = normalize(vec3f(n.x * .5, abs(n.y) + .15, n.z * .5) * 1. + w * .35); let grad = w * slope + vec3f(-w.z, .6, w.x) * side;
    return array<vec3f, 2>(p + dir * d + w * .05 * amp, normalize(n - (grad - n * dot(grad, n)) * up));
}
@vertex fn vs_things(i: In) -> V { let q = flap(i.p, i.n, i.c.a); return V(g.vp * vec4f(q[0], 1.), q[0], q[1], i.uv, i.c, i.k, i.k.w); }
@vertex fn vs_sun(i: In) -> @builtin(position) vec4f { return g.sun_vp * vec4f(flap(i.p, i.n, i.c.a)[0], 1.); }
struct Which { k: vec4u }
@group(1) @binding(0) var<uniform> dome: Which;
@vertex fn vs_dome(i: In) -> @builtin(position) vec4f { return g.dome_vp[dome.k.x] * vec4f(i.p, 1.); }

fn cloth(uv: vec2f, tint: u32, seed: f32, base: vec3f, px: f32) -> vec3f {
    let near = smoothstep(.004, .0008, px); let w = 1. + .16 * near * (sin(uv.x * 1500.) * sin(uv.y * 1500.)); var c = base; let grit = noise(uv * vec2f(3.1, .4) + seed); let fine = noise(uv * vec2f(41., 2.3)).z;
    if (tint == 3u) { // black goat hair in sewn strips, browned by the sun
        c = mix(vec3f(.016, .0135, .012), vec3f(.062, .046, .035), grit.x * .6 + fine * .4); let strip = abs(fract(uv.x / .31) - .5); c = mix(c, vec3f(.13, .105, .08), smoothstep(.47, .495, strip) * .5);
        c = mix(c, vec3f(.20, .17, .13), smoothstep(.80, .86, noise(vec2f(uv.x * .9, seed)).y) * .5);
    } else if (tint == 4u) { // woven bands: red, black and white teeth
        let y = fract(uv.y / .5 + uv.x * 0.); let x = fract(uv.x / .5); let t = abs(fract(uv.y / .08) - .5) * 2.; c = select(vec3f(.34, .034, .026), vec3f(.022, .018, .016), x > .55);
        c = select(c, vec3f(.60, .54, .44), abs(x - .55) < .06 * t || abs(x - .06) < .03 * t); c = select(c, vec3f(.50, .30, .05), abs(x - .28) < .022); c *= .8 + .4 * fine;
    } else if (tint == 7u) { c = vec3f(.50, .41, .29) * (.75 + .5 * grit.y); }
    else if (tint == 1u) { c = vec3f(.33, .045, .035) * (.8 + .4 * fine); }
    else if (tint == 2u) { c = vec3f(.52, .46, .35) * (.8 + .35 * grit.x); }
    else if (tint == 8u) { c = base * (.82 + .36 * fine); }
    else { let pick = fract(seed * 7.31); c = select(select(vec3f(.32, .05, .035), vec3f(.05, .07, .19), pick > .33), vec3f(.46, .29, .06), pick > .66); let e = fract(uv * vec2f(5., 5.)) - .5; let z = abs(e.x) + abs(e.y); c = mix(c, vec3f(.52, .42, .27), (step(z, .34) - step(z, .22)) * .75); c *= .8 + .4 * fine; }
    return c * w;
}
@fragment fn fs_things(v: V, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    let to = g.eye.xyz - v.p; let dist = length(to); let view = to / dist; let px = dist * g.res.w; var n = normalize(v.n); if (dot(n, view) < 0. && v.k.x < 7.5) { n = normalize(n - view * dot(n, view) * 1.02); }
    let kind = u32(v.k.x + .5); var c = v.c.rgb; var shiny = 0.; var thin = 0.;
    let q = v.p; let f = noise(vec2f(q.x + q.z, q.y * 1.7) * 1.9).xyzw;
    switch kind {
        case 0u: { c = cloth(v.uv, u32(v.k.y + .5), v.k.z, c, px); thin = .35;
            // folds and weight show as soft unevenness
            let e = noise(v.uv * vec2f(1.1, .5) + v.k.z).xy - .5; let e2 = noise(v.uv * vec2f(9., 3.) + v.k.z).zw - .5; n = normalize(n + vec3f(e.x + e2.x * .5, 0., e.y + e2.y * .5) * .22); }
        case 1u: { let tw = sin((v.uv.x + v.uv.y) * 260.) * smoothstep(.003, .0006, px); c = vec3f(.44, .35, .23) * (.85 + .2 * tw); }
        case 2u: { c = mix(vec3f(.20, .125, .070), vec3f(.36, .25, .15), noise(v.uv * vec2f(7., .8)).z) * (.7 + .5 * f.x); }
        case 3u: { c = vec3f(.40, .29, .19) * (.7 + .6 * f.y); }
        case 4u: { c = vec3f(.70, .43, .14); shiny = .9; }
        case 5u: { c = vec3f(.025); }
        case 6u: { c = vec3f(.45, .21, .11) * (.8 + .4 * f.x); }
        case 8u: { // short wool: strands that lie downwards, thicker where the coat is long
            let near = smoothstep(.02, .003, px); let a = noise(v.uv * vec2f(5.1, 1.3)); let b = noise(v.uv * vec2f(17., 4.1) + a.xy * .2); c *= mix(1., .62 + .5 * b.x + .3 * a.z, .25 + .75 * near); n = normalize(n + vec3f(b.y - .5, (a.w - .5) * .6, b.z - .5) * .36 * near); }
        case 9u: { // crust of a dune: packed grains, rough where it broke, darker inside
            let near = smoothstep(.012, .002, px); let a = noise(q.xz * 9.1 + q.y * 5.3); let b = noise(q.xz * 57. + q.y * 41.); c = g.sand.rgb * (.74 + .20 * a.x + .30 * (b.x - .5) * near) * mix(.72, 1., sat(n.y * .8 + .4)); n = normalize(n + (vec3f(b.y, b.z, b.w) - .5) * (.55 * near + .1) + (vec3f(a.y, a.z, a.w) - .5) * .35); }
        case 7u: { // skin that has seen years of sun, and linen: patterns go along with the body
            let bare = smoothstep(.34, .44, c.r) * smoothstep(1.55, 1.75, c.r / max(c.b, .01)); let cloth_here = (1. - bare) * smoothstep(.30, .40, c.r); let near = smoothstep(.0016, .0003, px);
            let a = noise(v.uv * 23.); let b = noise(v.uv * 160. + a.xy); let folds = noise(v.uv * vec2f(9., 21.) + a.zw * .6);
            let tan = c * vec3f(.60, .47, .40) * (.90 + .20 * a.x) * mix(vec3f(1.), vec3f(1.07, .93, .90), a.y) * (.94 + .12 * b.x * near);
            let weave = .90 + .14 * near * (sin(v.uv.x * 6200.) + sin(v.uv.y * 6200.)) * .5; let linen = c * (.62 + .42 * folds.x) * (.92 + .16 * a.z) * weave;
            c = mix(mix(c, linen, cloth_here), tan, bare); shiny = .06 + .10 * bare; thin = .10 * cloth_here;
            n = normalize(n + (folds.yzw - .5) * .42 * cloth_here + (b.yzw - .5) * .10 * near * bare); }
        default: { shiny = .06; }
    }
    // wet sand clings: thick where it was deep, in splashes at its edge, and it shines while it is wet
    if (v.mud > .01) {
        let a = noise(vec2f(q.x * 1.3 + q.z, q.y - q.z * .6) * 4.7); let b = noise(vec2f(q.x + q.z * 1.4, q.y * 1.2) * 31. + a.xy); let much = smoothstep(.38, .62, v.mud + (a.x - .5) * .45 + (b.y - .5) * .55); let near = smoothstep(.01, .0015, px);
        c = mix(c, g.sand.rgb * vec3f(.40, .37, .38) * (.72 + .5 * a.z + .3 * (b.x - .5) * near), much * .94); n = normalize(n + (vec3f(b.x, b.z, b.w) - .5) * .34 * much * near); shiny = mix(shiny, .20 + .25 * a.w, much); thin *= 1. - much;
    }
    // sand settles on whatever faces up or into the wind
    let lay = g.side.w * smoothstep(.35, .95, n.y + .45 * dot(n, vec3f(-g.wind.x, 0., -g.wind.y)) + (f.z - .5) * .7 + (f.w - .5) * .4) * select(1., .25, kind >= 7u || (kind == 0u && v.k.y > 7.5)); c = mix(c, g.sand.rgb * .95, lay * .92);
    let d = deep(v.p); let through = sun_through(d.x); let below = sky_through(d.y); let sh = dune_shade(v.p, .1) * sun_open(v.p, n * select(1., -1., dot(n, g.sun.xyz) < 0. && thin > 0.), v.pos.xy); let open = mix(.05, 1., sky_open(v.p, n, v.pos.xy));
    let nl = dot(n, g.sun.xyz); let sun = g.sun_c.rgb * through * sh; var o = c * sun * max(nl, 0.) + c / PI * sky_light(n) * below * open;
    o += c * vec3f(1.2, .75, .45) * sun * max(-nl, 0.) * thin * .30; // light through the weave
    if (kind == 7u) { let edge = dot(n, g.sun.xyz); let bare = smoothstep(1.7, 2.0, v.c.r / max(v.c.b, .01)) * smoothstep(.34, .44, v.c.r); o += c * vec3f(.55, .13, .05) * sun * exp(-edge * edge * 22.) * .30 * bare; } // light goes round in skin
    let half = normalize(view + g.sun.xyz); if (shiny > 0.) { o += sun * mix(vec3f(.04), c, step(.5, shiny)) * pow(sat(dot(n, half)), 60.) * 5. * shiny + sky_at(reflect(-view, n)) * mix(vec3f(.02 + .5 * v.mud * pow(1. - sat(dot(n, view)), 5.)), c, step(.5, shiny)) * shiny * open * .7 * below; }
    if (kind == 0u || kind == 8u) { o += (sun * .5 + g.above.rgb * below * open * .3) * vec3f(.055, .045, .036) * pow(1. - sat(dot(n, view)), 3.); } // stray hairs catch the light
    return vec4f(o, dist);
}
