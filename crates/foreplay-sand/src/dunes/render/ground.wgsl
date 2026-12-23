// SPDX-License-Identifier: MPL-2.0
// The dunes: rings of ever wider meshes round the eye, all reading the same height.
struct Ring { at: vec4f } // centre, cell, half width in cells
@group(1) @binding(0) var<uniform> ring: Ring;
struct V { @builtin(position) pos: vec4f, @location(0) p: vec3f }

fn ripple_room(turn_still: vec4f, slope: f32) -> f32 { // where ripples can stand: not on slides, few in still air
    return (1. - smoothstep(.42, .58, slope)) * (1. - .8 * smoothstep(.1, 1.2, turn_still.y)) * smoothstep(.02, .12, turn_still.w);
}
// how deep the sand lies: the camp has a layer of its own
fn depth_here(x: vec2f, d: f32) -> f32 {
    if (!in_drift(x)) { return d; } let q = abs((x - g.drift.xy) / g.drift.z - .5);
    return max(d, smoothstep(.49, .36, max(q.x, q.y) + (grainy(x, 40., 0.).x - .5) * .10) * .3);
}
fn lay(x: vec2f, cell: f32, grain: f32, edge: f32) -> f32 {
    var h = ground(x, grain); if (grain > 3.) { return h.x; }
    let st = textureSampleLevel(state_t, lin_s, field_uv(x), 0.);
    if (cell < .06 && edge > 0.) { h.x += ripples(x, textureSampleLevel(flow_t, lin_s, field_uv(x), 0.).x, g.ripple.x, vec2f(cell, 0.), vec2f(0., cell), g.wind.w).x * ripple_room(st, length(h.yz)) * dry(x) * g.ripple.y * edge; }
    return stone(h, x, depth_here(x, st.w)).h.x;
}
//{ cover
//} cover
@vertex fn vs_ground(@location(0) c: vec2f) -> V {
    let cell = ring.at.z; let x = ring.at.xy + c * cell; let half = ring.at.w; var h: f32;
    if (max(abs(c.x), abs(c.y)) > half - .5) {
        // the rim meets a mesh twice as wide: it takes that one's heights, and in between their middle
        var a = vec2f(0.); if (abs(c.x) > half - .5) { a.y = abs(c.y) % 2.; } else { a.x = abs(c.x) % 2.; }
        h = lay(x + a * cell, cell, cell * 2., 0.); if (a.x + a.y > .5) { h = .5 * (h + lay(x - a * cell, cell, cell * 2., 0.)); }
    } else { h = lay(x, cell, cell, smoothstep(1., .75, max(abs(c.x), abs(c.y)) / half * select(.5, 1., cell > .03))); }
    //@ level
    // the ball of the earth
    let d = length(x - g.eye.xz); let p = vec3f(x.x, h - d * d / 12.7e6, x.y); return V(g.vp * vec4f(p, 1.), p);
}

fn pcg(q: vec3u) -> vec3u { var v = q * 1664525u + 1013904223u; v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y; v ^= v >> vec3u(16u); v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y; return v; }
struct Grain { n: vec3f, tone: f32, facet: vec3f, glint: f32 }
// single grains: cells as big as a pixel or a real grain, whichever is larger
fn grains(p: vec3f, n: vec3f, px: f32) -> Grain {
    var o = Grain(n, 0., n, 0.); let lv = max(log2(px * 1.2 / .00035), 0.); let l0 = floor(lv); let fr = lv - l0; var s = vec3f(0.); let u = vec3f(dot(p, vec3f(.36, .48, .8)), dot(p, vec3f(-.8, .6, 0.)), dot(p, vec3f(-.48, -.64, .6)));
    for (var i = 0; i < 2; i++) {
        let l = l0 + f32(i); let w = select(fr, 1. - fr, i == 0); if (l > 11. || w < .02) { continue; }
        let h = pcg(vec3u(vec3i(floor(u / (.00035 * exp2(l)))) + (1 << 20u)) + u32(l) * 7919u); let r = vec3f(h & vec3u(0xffffu)) / 65535.; let e = vec3f(h >> vec3u(16u)) / 65535.; let am = exp2(-.40 * l);
        s += (r - .5) * .70 * exp2(-.62 * l) * w; o.tone += (e.x - .5) * 2. * am * w; if (w >= .5) { o.facet = normalize(n + (e - .5) * 1.7); o.glint = pow(r.x, 9.) * 2.6 * exp2(-.85 * l); }
    }
    o.n = normalize(n - (s - n * dot(s, n))); return o;
}
// rough grains send light back where it came from (Oren and Nayar)
fn rough_light(n: vec3f, v: vec3f, l: vec3f) -> f32 {
    let nl = dot(n, l); let nv = max(dot(n, v), .001); if (nl <= 0.) { return 0.; }
    let s = dot(l, v) - nl * nv; let t = select(1., max(nl, nv), s > 0.); return nl * (.80 + .36 * s / t);
}
// sand blowing low over the ground: long streaks that split, gather and race over the crests
fn streaks(x: vec2f, k: f32) -> f32 {
    let w = g.wind.xy; let q = vec2f(dot(x, w) - g.ripple.z * (1. + .25 * k), dot(x, vec2f(-w.y, w.x))); let b = noise(q * vec2f(.011, .035) + k * .37); let y = q + (b.xy - .5) * vec2f(8., 5.);
    let a = noise(y * vec2f(.028, .30) + k * .21).z * .55 + noise(y * vec2f(.075, .95) + k * .11).w * .45; let gust = smoothstep(.30, .72, b.z * .7 + .3 * noise(q * .0045 + .7).x);
    return smoothstep(.46, .86, a) * (.25 + 1.1 * gust);
}

// hoof and foot prints of many days on a trodden way: slope x, slope z, how trampled
fn prints(x: vec2f, px: f32) -> vec3f {
    var o = vec3f(0.); let far = smoothstep(.12, .03, px); if (far <= 0.) { return o; }
    for (var k = 0; k < 2; k++) {
        let size = select(.62, .43, k == 1); let y = x / size + f32(k) * 17.3; let c = floor(y);
        for (var i = -1; i <= 1; i++) { for (var j = -1; j <= 1; j++) {
            let b = c + vec2f(f32(i), f32(j)); let r = vec2f(h21(b), h21(b + 71.7)); let q = (y - b - r) * size; let a = h21(b + 13.1) * 6.283; let u = vec2f(q.x * cos(a) + q.y * sin(a), q.y * cos(a) - q.x * sin(a)) / vec2f(.135, .10);
            // a bowl with a soft rim pushed up round it
            let d = dot(u, u); if (d < 5.) { let e = exp(-d * 1.2); let deep = smoothstep(.35, 1., h21(b + 5.5)) * smoothstep(.35, .62, noise(b * size / 4.3).x + .1); o += vec3f(q * (2.6 - 2.2 * d * .55) * e * 5. * deep, e * deep); }
        } }
    }
    return o * far;
}

// loose sand that ran down a steep side: across, and height
fn tongue(q: vec2f) -> f32 { return noise(q * vec2f(.55, .07)).x * .6 + noise(q * vec2f(1.7, .16) + .4).y * .4; }
@fragment fn fs_ground(v: V) -> @location(0) vec4f {
    let x = v.p.xz; let gx = dpdx(x); let gy = dpdy(x); let to = g.eye.xyz - v.p; let dist = length(to); let view = to / dist; let px = dist * g.res.w;
    //@ first
    let long = max(length(gx), length(gy)); let h = ground(x, max(px * 1.5, min(long, px * 6.))); let uv = field_uv(x); let lod = max(log2(px * 2. / g.field.y), 0.);
    let st = textureSampleGrad(state_t, lin_s, uv, gx / g.field.x, gy / g.field.x); let fl = textureSampleGrad(flow_t, lin_s, uv, gx / g.field.x, gy / g.field.x);
    var air = st.x; var slid = max(st.z, 0.); let trod = sat(-st.z * 1.3 - .05); var still = st.y; let near_camp = in_drift(x); let foot = clamp(long, px, px * 6.); var depth = st.w;
    if (near_camp) { let d = textureSampleLevel(drift_t, edge_s, (x - g.drift.xy) / g.drift.z, 0.); air = min(air, d.y * 1.2) ; slid = max(slid, d.z * 2.); still = max(still, d.w); depth = depth_here(x, depth); }
    let slope = length(h.yz); let rock = stone(h, x, depth); var s = rock.h.yz; let bare = 1. - smoothstep(.02, .16, depth); let face = smoothstep(.50, .62, slope) * (1. - bare);
    // ripples a hand wide, and long low ones that a man steps over
    let room = ripple_room(vec4f(0., still, 0., depth), slope) * dry(x) * g.ripple.y * (1. - trod); var crest = 0.; var small = vec4f(0.);
    let patchy = .55 + .75 * noise(x / 17.).y;
    if (room > .01) {
        small = ripples(x, fl.x, g.ripple.x, gx, gy, g.wind.w) * room * patchy; s += small.yz; crest = small.w;
        let big = ripples(x + 40., fl.x * .8, g.ripple.x * 15., gx, gy, g.wind.w * .12) * room * smoothstep(.35, .75, noise(x / 120.).x + .25 * air); s += big.yz * .24; crest += big.w * .35;
    }
    var mark = 0.; if (trod > .01) { let m = prints(x, px); let e = .02 + px; let r = grainy(x, 1.7, px).x; s += m.xy * trod + vec2f(grainy(x + vec2f(e, 0.), 1.7, px).x - r, grainy(x + vec2f(0., e), 1.7, px).x - r) / e * .035 * trod; mark = m.z * trod; }
    // slides: tongues of sand down the steep side
    if (face > 0.) {
        // which way is down is told in steps, one fading into the next: where it turns, a pattern laid along it would be wrung into rings
        const STEP = .2617994; let e = .06 + px; let turn = atan2(-h.z, -h.y) / STEP; let first = floor(turn); let into = smoothstep(.2, .8, turn - first); let down = -h.yz / max(slope, 1e-3);
        var t0 = 0.; var t1 = 0.;
        for (var i = 0; i < 2; i++) {
            let w = select(into, 1. - into, i == 0); if (w < .01) { continue; }
            let a = (first + f32(i)) * STEP; let q = vec2f(dot(x, vec2f(-sin(a), cos(a))), v.p.y);
            t0 += w * tongue(q); t1 += w * tongue(q + vec2f(e, 0.));
        }
        s += vec2f(-down.y, down.x) * (t1 - t0) / e * .035 * face * smoothstep(.6, .05, px) * (.4 + 1.6 * smoothstep(.4, .7, grainy(x, 60., px).z) + min(slid * 12., 3.)); crest -= (t0 - .5) * .3 * face;
    }
    // soft unevenness everywhere: nothing is ever flat
    let e = .35 + px; let r0 = noise(x / 9.).x + .4 * noise(x / 3.1).z; s += vec2f(noise((x + vec2f(e, 0.)) / 9.).x + .4 * noise((x + vec2f(e, 0.)) / 3.1).z - r0, noise((x + vec2f(0., e)) / 9.).x + .4 * noise((x + vec2f(0., e)) / 3.1).z - r0) / e * .05 * (1. - .7 * face) * smoothstep(3., .3, px);

    // colour: iron-red old sand, pale fresh sand, coarse dark grains on the crests of the ripples
    let broad = noise(x / 310.).x * .6 + noise(x / 71. + .2).y * .4; var c = g.sand.rgb * mix(vec3f(1.05, .92, .80), vec3f(1.0, 1.06, 1.18), broad) * (.90 + .22 * grainy(x, 6.3, foot).w);
    c *= 1. - .20 * sat(crest) * room; c = mix(c, g.sand.rgb * 1.12, face * .5); c *= 1. - .16 * trod - .14 * sat(mark);
    // the hard floor between the dunes: pale clay with gravel
    if (bare > 0.) { 
        let f = grainy(x, 7., foot); let k = smoothstep(.42, .78, grainy(x, .7, foot).w * .6 + grainy(x, 5.3, foot).y * .4); let clay = mix(vec3f(.52, .325, .175), vec3f(.30, .185, .110), k * .65) * (.72 + .5 * f.x);
        // stone: beds of rust, ochre and dark varnish, streaked where rain ran down
        let y = rock.h.x + grainy(x, 90., 0.).x * 3.; let bed = noise(vec2f(y * .021, .3)); let fine = noise(vec2f(y * .17, .7)); let run = grainy(vec2f(dot(x, normalize(h.yz + 1e-4).yx * vec2f(1., -1.)), y * .12), 9., foot);
        let rust = mix(vec3f(.40, .185, .095), vec3f(.56, .355, .195), smoothstep(.3, .7, bed.x * .65 + fine.y * .35)) * (.62 + .6 * f.z); let bare_rock = mix(rust, vec3f(.13, .078, .058), smoothstep(.52, .80, run.y) * .6);
        c = mix(c, mix(clay, bare_rock, rock.much), bare * .95);
        if (rock.much > 0.) { let e = .06 + px; let r = grainy(x, 5., foot).x * .8 + grainy(x, 1.4, foot).z * .3; let rx = grainy(x + vec2f(e, 0.), 5., foot).x * .8 + grainy(x + vec2f(e, 0.), 1.4, foot).z * .3; let rz = grainy(x + vec2f(0., e), 5., foot).x * .8 + grainy(x + vec2f(0., e), 1.4, foot).z * .3; s += vec2f(rx - r, rz - r) / e * .30 * rock.much; }
    }

    //@ colour
    let n0 = normalize(vec3f(-h.y, 1., -h.z)); let n1 = normalize(vec3f(-s.x, 1., -s.y)); var z = grains(v.p, n1, px); let n = z.n;
    c *= 1. + z.tone * .38;
    let d = deep(v.p); let through = sun_through(d.x); let below = sky_through(d.y);
    var sh = shade_above(x, 0., px) * sun_past(v.p); if (near_camp || REALM) { sh *= sun_open(v.p, n0, v.pos.xy); }
    // footprints and small drifts shade themselves
    if (near_camp && px < .05 && sh > 0.) {
        let l = normalize(g.sun.xz); let h0 = quick_height(x, .01); let up = max(g.sun.w, dot(h.yz, l) + .04); var w = 1.; for (var i = 0; i < 9; i++) { let t = .045 * pow(1.45, f32(i)); w = min(w, 1. - smoothstep(-.004, .012 + t * .02, quick_height(x + l * t, .01) - h0 - up * t)); }
        sh *= mix(w, 1., smoothstep(.02, .05, px));
    }
    // a ripple throws its own small shadow when the sun is low
    if (room > .01 && px < .02 && sh > 0.) {
        let l = normalize(g.sun.xz); var w = 1.; for (var i = 1; i < 5; i++) { let t = f32(i) * .017; let q = ripples(x + l * t, fl.x, g.ripple.x, gx, gy, g.wind.w).x * room * patchy; w = min(w, 1. - smoothstep(-.0004, .0018, q - small.x - g.sun.w * t - dot(h.yz, l) * -t)); }
        sh *= mix(w, 1., smoothstep(.005, .02, px));
    }
    // hollows see less sky: compare with the land a little and a lot smoother
    let hollow = sat((quick_height(x, 14.) - h.x) * .055) * .55 + sat((quick_height(x, 40.) - h.x) * .02) * .35; var ao = 1. - hollow; ao *= 1. - .22 * room * smoothstep(.02, .002, px) * sat(.5 - small.x * 160.);
    if (near_camp || REALM) { ao *= mix(.12, 1., sky_open(v.p, n0, v.pos.xy)); }
    let sun = g.sun_c.rgb * through * sh; var o = c / PI * sun * PI * rough_light(n, view, g.sun.xyz) * .92; o += c / PI * sky_light(n) * below * ao;
    //@ last
    let half = normalize(view + g.sun.xyz); o += sun * z.glint * smoothstep(.965, .998, dot(z.facet, half)) * 2.2 * smoothstep(-.05, .1, dot(n1, g.sun.xyz));

    // the blowing sand, layer over layer towards the eye
    let force = g.wind.z * smoothstep(.12, 1.1, air) * (1. - .7 * smoothstep(.0, .6, still)); 
    if (force > .003) {
        let lean = max(dot(n0, view), .035); let lit = (g.sun_c.rgb * through * mix(sh, 1., .35) * (.10 + .9 * hg(dot(-view, g.sun.xyz), .55)) + sky_light(vec3f(0., 1., 0.)) * below * .30) * g.sand.rgb * 1.7;
        for (var k = 0; k < 4; k++) {
            let up = .03 * pow(2.6, f32(k)); let q = x + view.xz * min(up / lean, dist * .5); let thick = streaks(q, f32(k)) * force * up * 2.2 / up * .10 * exp(-f32(k) * .35) / lean;
            let a = 1. - exp(-min(thick, 3.)); o = mix(o, lit, a * smoothstep(1200., 300., dist));
        }
    }
    return vec4f(o, dist);
}
