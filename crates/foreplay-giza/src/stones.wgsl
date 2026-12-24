// SPDX-License-Identifier: MPL-2.0
// Blocks: laid, weathered and carried off by the year.
struct In { @location(0) at: vec3f, @location(1) half: vec4f, @location(2) turn: vec4f, @location(3) years: vec2f, @location(4) look: vec4u }
struct V { @builtin(position) pos: vec4f, @location(0) p: vec3f, @location(1) n: vec3f, @location(2) q: vec3f, @location(3) @interpolate(flat) look: vec4u, @location(4) @interpolate(flat) half: vec3f, @location(5) @interpolate(flat) years: vec2f, @location(6) @interpolate(flat) worn: f32 }
fn turned_by(q: vec4f, v: vec3f) -> vec3f { let t = 2. * cross(q.xyz, v); return v + q.w * t + cross(q.xyz, t); }
fn year_of(v: f32) -> f32 { return v * 65535. / 8. - 4000.; }
fn pcg3(q: vec3u) -> vec3u { var v = q * 1664525u + 1013904223u; v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y; v ^= v >> vec3u(16u); v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y; return v; }
fn rnd(a: u32, b: u32) -> vec3f { return vec3f(pcg3(vec3u(a, b, 77u)) & vec3u(0xffffu)) / 65535.; }

struct Corner { p: vec3f, n: vec3f }
// one side of the box: k 0..5, c in -1..1
fn side_of(k: u32, c: vec2f) -> Corner {
    let s = select(-1., 1., (k & 1u) == 1u);
    if (k < 2u) { return Corner(vec3f(s, c.x * s, c.y), vec3f(s, 0., 0.)); }
    if (k < 4u) { return Corner(vec3f(c.y, s, c.x * s), vec3f(0., s, 0.)); }
    return Corner(vec3f(c.x * s, c.y, s), vec3f(0., 0., s));
}
fn quad(i: u32) -> vec2f { let k = array<vec2f, 6>(vec2f(-1., -1.), vec2f(1., -1.), vec2f(1., 1.), vec2f(-1., -1.), vec2f(1., 1.), vec2f(-1., 1.)); return k[i]; }
fn gone(i: In) -> bool { return g_year() < year_of(i.years.x) || g_year() >= year_of(i.years.y); }
// the outer face leans back, and at a corner of the building the end does too
fn lean(p: vec3f, half: vec4f, flags: u32) -> vec3f {
    var q = p; let up = p.y + half.y; q.z -= half.w * up * sat((p.z / half.z + 1.) * .5);
    if ((flags & 1u) != 0u) { q.x += half.w * up * sat((1. - p.x / half.x) * .5); } if ((flags & 2u) != 0u) { q.x -= half.w * up * sat((p.x / half.x + 1.) * .5); }
    return q;
}
fn lean_n(n: vec3f, half: vec4f, flags: u32) -> vec3f { if (n.z > .5 || (n.x < -.5 && (flags & 1u) != 0u) || (n.x > .5 && (flags & 2u) != 0u)) { return normalize(n + vec3f(0., half.w, 0.)); } return n; }
// what a casing stone is drawn wider and higher by; never past a corner of the building
fn shut_by(i: In, dist: f32) -> vec3f { return select(vec3f(0.), vec3f(select(1., 0., (i.look.y & 3u) != 0u), 1., 0.) * (.015 + .7 * g.res.w * dist), i.look.x == 1u); }
fn nowhere() -> V { var o: V; o.pos = vec4f(0., 0., -1., 1.); return o; }
fn put(i: In, q: vec3f, n: vec3f, worn: f32) -> V { let p = i.at + turned_by(i.turn, q); let d = length(p.xz - g.eye.xz); let w = p - vec3f(0., d * d / 12.7e6, 0.); return V(g.vp * vec4f(w, 1.), w, turned_by(i.turn, n), q, i.look, i.half.xyz, i.years, worn); }
// how long a rough stone has stood in the open: its casing went, or it never had any
fn age_of(i: In) -> f32 { return sat((g_year() - max(year_of(i.years.x), open_since(i.at))) / 3000.); }

@vertex fn vs_plain(@builtin(vertex_index) v: u32, i: In) -> V {
    if (gone(i)) { return nowhere(); }
    let to = turned_by(vec4f(-i.turn.xyz, i.turn.w), g.eye.xyz - i.at); let k = v / 6u; let pos = select(0u, 1u, to[k] > 0.); let c = side_of(k * 2u + pos, quad(v % 6u));
    // from afar the dark undersides and hidden ends of the casing would win pixels along the joints
    if (i.look.x == 1u && length(to) > 45. && ((k == 1u && pos == 0u) || (k == 0u && (i.look.y & (1u + pos)) == 0u))) { return nowhere(); }
    // smooth casing closes its joints: half a pixel wider and higher, or the dark behind it shows through as specks
    let shut = shut_by(i, length(to));
    return put(i, lean(c.p * (i.half.xyz + shut), i.half, i.look.y), lean_n(c.n, i.half, i.look.y), 0.);
}
// corners worn round, faces eaten into: more with every century in the open
@vertex fn vs_worn(@builtin(vertex_index) v: u32, i: In) -> V {
    if (gone(i)) { return nowhere(); }
    let f = v / 150u; let e = (v % 150u) / 6u; let c0 = quad(v % 6u) * .5 + .5; let uv = (vec2f(f32(e % 5u), f32(e / 5u)) + c0) / 5. * 2. - 1.;
    // rows near the edges, where the rounding is
    let c = side_of(f, sign(uv) * pow(abs(uv), vec2f(.45))); let seed = u32(i.look.z) | (u32(i.look.w) << 8u); let rough = i.look.x == 0u; var wear = select(.012, .03 + .30 * age_of(i), rough); wear *= .6 + .9 * rnd(seed, 5u).x; let m = min(i.half.x, min(i.half.y, i.half.z)); let r = min(wear, m * .85);
    let p = c.p * (i.half.xyz + shut_by(i, length(g.eye.xyz - i.at))); let core = clamp(p, -(i.half.xyz - r), i.half.xyz - r); let d = p - core; var n = normalize(d + c.n * 1e-4); var q = core + n * r;
    if (rough) {
        let a = textureSampleLevel(puff_t, lin_s, (q + f32(seed % 977u) * 1.7) / 5.1, 0.).x - .5; let b = textureSampleLevel(puff_t, lin_s, (q + f32(seed % 977u) * 1.7) / 1.7, 0.).x - .5;
        q += n * (a * .55 + b * .25) * min(wear * 1.6, m * .5);
    }
    return put(i, lean(q, i.half, i.look.y), select(lean_n(c.n, i.half, i.look.y), n, rough || length(d) > r * 1.05), 1.);
}
@vertex fn vs_sun(@builtin(vertex_index) v: u32, i: In) -> @builtin(position) vec4f { if (gone(i)) { return vec4f(0., 0., 2., 1.); } let c = side_of(v / 6u, quad(v % 6u)); return g.sun_vp * vec4f(i.at + turned_by(i.turn, lean(c.p * i.half.xyz * .985, i.half, i.look.y)), 1.); }
struct Which { k: vec4u }
@group(1) @binding(0) var<uniform> dome: Which;
@vertex fn vs_dome(@builtin(vertex_index) v: u32, i: In) -> @builtin(position) vec4f { if (gone(i)) { return vec4f(0., 0., 2., 1.); } let c = side_of(v / 6u, quad(v % 6u)); return g.dome_vp[dome.k.x] * vec4f(i.at + turned_by(i.turn, lean(c.p * i.half.xyz * .985, i.half, i.look.y)), 1.); }

// how far a wall has gone from freshly dressed to weathered
fn wall_old(years: vec2f) -> f32 { return sat((g_year() - year_of(years.x)) / 1800.); }
@fragment fn fs_stone(v: V) -> @location(0) vec4f {
    let to = g.eye.xyz - v.p; let dist = length(to); let view = to / dist; let px = dist * g.res.w; let n0 = normalize(v.n); var n = n0; let kind = v.look.x; var seed = u32(v.look.z) | (u32(v.look.w) << 8u); var q = v.q; var half = v.half; var joint = 0.; var y0 = v.years;
    if ((v.look.y & 4u) != 0u) {
        // one long stone stands for a row of blocks: each keeps its own colour and its own years
        let wide = select(select(1.25, 1.5, kind == 1u), 2.1, kind == 4u); let u0 = (v.q.x + v.half.x) / wide + rnd(seed, 1u).x * 9.; let u = u0 + .3 * sin(u0 * 2.39 + f32(seed)); let k = floor(u); let f = u - k; seed = seed * 31u + u32(k);
        let r = rnd(seed, 3u); if (kind == 1u && year_of(y0.y) < 3000. && g_year() > year_of(y0.y) + (r.x - .5) * 60.) { discard; }
        if (g_year() < year_of(y0.x) + r.y * .12) { discard; }
        let bite = select(0., wall_old(y0) * .22 * max(textureSampleLevel(puff_t, lin_s, v.p / .7, 0.).x - .42, 0.) * 2., kind == 4u); joint = max(smoothstep(.06, .0, min(f, 1. - f) * wide - px * .3 - bite), 0.) * smoothstep(.9, .15, px);
        if (kind == 0u) { n = normalize(n + (r - .5) * .22); } if (kind == 4u) { n = normalize(n + (r - .5) * .26 * wall_old(y0)); }
    }
    let r = rnd(seed, 9u); let s = v.p / 1.; let a = textureSampleLevel(puff_t, lin_s, s / 3.7, max(log2(px * 17.), 0.)).x; let b = textureSampleLevel(puff_t, lin_s, s / .61 + r, max(log2(px * 105.), 0.)).x; let c1 = grainy(vec2f(s.x + s.z * .7, s.y * 1.3 + s.z * .3), .43, px); let old = sat((g_year() - max(year_of(y0.x), select(-9999., open_since(v.p), kind == 0u))) / 2500.);
    // shape of the surface: pits and beds, stronger with age
    let near = smoothstep(.06, .004, px); if (kind != 1u && kind != 3u) { let e = .03 + px; let lies = abs(n0.y) > .7; let u0 = select(vec2f(q.x + q.z, q.y * 2.4), q.xz * vec2f(1., 1.3), lies); let h0 = grainy(u0, .9, px); let hx = grainy(u0 + vec2f(e, 0.), .9, px); let hy = grainy(u0 + vec2f(0., e * select(2.4, 1.3, lies)), .9, px); let t1 = normalize(cross(n0, vec3f(.01, 1., .02))); let t2 = cross(t1, n0); let k = (.02 + .032 * old) / e; n = normalize(n - (t1 * (hx.x - h0.x + .5 * (hx.z - h0.z)) + t2 * (hy.x - h0.x + .5 * (hy.z - h0.z))) * k * near); }
    var c: vec3f; var shine = 0.;
    switch kind {
        case 1u: { // white and polished; it turns to cream and ochre under the sun
            c = mix(vec3f(.80, .76, .68), vec3f(.60, .47, .32), sat(old * 1.1 + (a - .5) * .5 * old)) * (.95 + .08 * r.x) * (1. - .10 * (b - .5)); shine = .30 * (1. - old * .9); n = normalize(n + (r - .5) * .012 + (vec3f(c1.x, c1.y, c1.z) - .5) * .05 * near); }
        case 2u: { let sp = grainy(vec2f(s.x + s.z, s.y + s.z * .3) * 3.1, .23, px); c = mix(vec3f(.30, .135, .095), vec3f(.07, .055, .05), smoothstep(.55, .75, sp.x) * .8) + vec3f(.25, .2, .17) * smoothstep(.70, .85, sp.z) * .6; c *= mix(1., .62, old * a); shine = .35 * (1. - old * .7); }
        case 3u: { let u = v.p.xz / 1.45; let cell = floor(u + vec2f(.5 * (floor(u.y) % 2.), 0.)); let f = abs(fract(u + vec2f(.5 * (floor(u.y) % 2.), 0.)) - .5); let k = rnd(u32(cell.x + 500.), u32(cell.y + 500.)); c = vec3f(.52, .42, .29) * (.75 + .4 * k.x + .2 * (b - .5)) * (1. - .55 * smoothstep(.45, .5, max(f.x, f.y)) * smoothstep(.8, .1, px)); n = normalize(n + (k - .5) * .1); }
        case 4u: { c = mix(vec3f(.62, .53, .40), vec3f(.45, .345, .235), sat(old * .9 + (a - .5) * .6)) * (.84 + .28 * r.x) * (1. - .22 * (b - .5)); }
        default: { c = mix(vec3f(.56, .45, .31), vec3f(.41, .305, .195), sat(old * .8 + (a - .45) * .9)) * (.74 + .44 * r.x) * (1. - .34 * (b - .5)) * (1. + .25 * (c1.w - .5) * near); c = mix(c, vec3f(.17, .13, .10), smoothstep(.62, .9, r.z) * .35 * old); }
    }
    c *= 1. - select(.75, .16, kind == 1u) * joint;
    // edges gather shade: neighbours stand close
    let ed = (half - abs(q)); var e1 = min(min(select(ed.x, 9., abs(n0.x) > 2.), ed.y), 9.); let bitten = select(0., wall_old(y0), kind == 4u); e1 -= bitten * .16 * max(b - .42, 0.) * 2.; if (((v.look.y & 4u) == 0u || kind == 4u) && kind != 3u) { c *= 1. - select(.45, mix(.13, .4, old), kind == 1u) * smoothstep(select(.05, .02, kind == 1u) + px, 0., e1) * smoothstep(.5, .05, px); }
    // sand on whatever faces up
    let drift = smoothstep(.55, .95, n.y + (a - .5) * .5 - .1) * g.side.w * select(.8, .05, kind == 1u && old < .3); c = mix(c, g.sand.rgb, drift);
    let d = deep(v.p); let through = sun_through(d.x); let below = sky_through(d.y); let sh = sun_past(v.p + n0 * .8) * sun_open(v.p, n0, v.pos.xy); let open = mix(.12, 1., sky_open(v.p, n0, v.pos.xy)) * mix(.55, 1., sat(n0.y + .5 + f32(kind == 1u)));
    let sun = g.sun_c.rgb * through * sh; var o = c * sun * max(dot(n, g.sun.xyz), 0.) + c / PI * sky_light(n) * below * open;
    if (shine > 0.) { let h = normalize(view + g.sun.xyz); let f = .04 + .5 * pow(1. - sat(dot(n, view)), 5.); o += (sun * pow(sat(dot(n, h)), 90.) * 6. * f * 3. + sky_at(reflect(-view, n)) * f * open * below) * shine; }
    return vec4f(o, dist);
}
