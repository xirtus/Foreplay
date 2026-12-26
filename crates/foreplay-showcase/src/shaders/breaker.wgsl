// The curl of the surf beach (breaker.rs): Swell's solved wave laid over the surf set. After
// foreplay-swell's look/water.wgsl; `x` runs along the beach, `y` up and `z` to the beach.
// Its sums for place and height are the same as breaker.rs.

@group(1) @binding(4) var place_t: texture_2d<f32>;    // x, y, where the water lay when calm, white
@group(1) @binding(5) var light_t: texture_3d<f32>;    // metres to the skin, metres of water to the sun, sky
@group(1) @binding(6) var pattern_t: texture_2d<f32>;  // ripples, lace, billows, blotches
@group(1) @binding(7) var slope_t: texture_2d<f32>;
@group(1) @binding(8) var edge_s: sampler;

const RUNGS: f32 = 224.0;
const CRESTS: u32 = 3u;
// what a metre of this water takes from light, and what it throws about
const TAKES = vec3f(0.52, 0.118, 0.092);
const THROWS = vec3f(0.0030, 0.0200, 0.0245);

struct Section { age: f32, ky: f32, kz: f32, here: f32 }

// how far out crest `n` is
fn crest_at(n: f32, t: f32) -> f32 {
    let want = n * 6.2831853 - ocean.set1.x * t;
    var a = 0u;
    var b = u32(ocean.set3.y) - 1u;
    for (var k = 0; k < 9; k++) {
        let m = (a + b) / 2u;
        if (ocean.set_phase[m / 4u][m % 4u] <= want) { a = m; } else { b = m; }
    }
    let pa = ocean.set_phase[a / 4u][a % 4u];
    let pb = ocean.set_phase[b / 4u][b % 4u];
    return (f32(a) + (want - pa) / max(pb - pa, 1e-6)) * ocean.set3.x;
}
fn first_crest(t: f32) -> f32 { return ceil(ocean.set1.x * t / 6.2831853); }
fn section(l: f32, n: f32, out: f32, t: f32) -> Section {
    let he = ocean.set2.z;
    let f = clamp((l + he) / (2.0 * he), 0.0, 1.0) * 95.0;
    let i = min(u32(f), 94u);
    let j = i + 1u;
    let high = mix(ocean.brk_size[i / 4u][i % 4u], ocean.brk_size[j / 4u][j % 4u], f - f32(i)) * (1.0 + 0.16 * (vnoise(vec2f(l * 0.06, n * 3.1)) - 0.5));
    let ky = max(high, 0.05) * ocean.brk1.z;
    let beat = sqrt(ky / ocean.brk1.w / 9.81);
    let line = max(ocean.set2.x - abs(l - ocean.set1.w) * ocean.set2.y, 8.0) + 9.0 * (vnoise(vec2f(l * 0.035, n * 1.7)) - 0.5);
    let lumps = 0.20 * sin(l * 0.31 + 1.3 - t * 0.4) + 0.13 * sin(l * 0.73 + 0.7 * t) + 0.08 * sin(l * 1.63 + 2.1 - 0.9 * t);
    let age = (line - out) / (ocean.brk1.x * beat) + lumps;
    let here = smoothstep(ocean.brk0.x + 0.2, ocean.brk0.x + 2.4, age) * (1.0 - smoothstep(ocean.brk0.y - 1.0, ocean.brk0.y - 0.1, age)) * smoothstep(0.45, 0.85, high);
    return Section(age, ky, ky * ocean.brk0.w, here);
}
fn edges(x: f32) -> f32 { return smoothstep(-5.2, -2.6, x) * (1.0 - smoothstep(2.2, 4.0, x)); }
// the sheets are only drawn near enough to be seen (`Renderer::curl_near`)
fn curl_drawn() -> bool { return ocean.brk1.y > 0.5 && distance(g.cam_pos.xyz, vec3f(ocean.set0.x, 0.0, ocean.set0.y)) < 900.0; }

// how far the sea is let down under the sheets (m)
fn curl_sink(xz: vec2f, cell: f32) -> f32 {
    if (!curl_drawn()) { return 0.0; }
    let sl = set_local(xz);
    if (abs(sl.y) > ocean.set2.z || sl.x < -5.0 || sl.x > ocean.set2.x + 60.0) { return 0.0; }
    let t = g.cam_pos.w;
    var sink = 0.0;
    for (var j = 0u; j < CRESTS; j++) {
        let n = first_crest(t) + f32(j);
        let out = crest_at(n, t);
        let c = section(sl.y, n, out, t);
        let x = (out - sl.x) / c.kz;
        let wide = 0.5 + cell * 0.5 / c.kz;
        sink = max(sink, smoothstep(0.05, 0.2, c.here) * smoothstep(-5.9, -5.9 + wide, x) * (1.0 - smoothstep(4.2 - wide, 4.2, x)));
    }
    return sink * 3.0;
}

struct BIn { @location(0) at: vec3f }
struct BOut {
    @builtin(position) pos: vec4f,
    @location(0) world: vec3f,
    @location(1) raw_xz: vec2f,
    @location(2) normal: vec3f,
    @location(3) up: vec3f,
    @location(4) calm: vec4f,   // along, where this water lay when calm (m), white, age
    @location(5) more: vec4f,   // rung 0..1, billows, how much of a sheet, depth
    @location(6) @interpolate(flat) crest: vec2f, // number, metres out
    @location(7) scale: vec4f,  // ky, kz, age for a metre along, how far the sheet hangs under the table's
}
fn table_uv(age: f32, v: f32) -> vec2f {
    let n = vec2f(textureDimensions(place_t));
    let a = clamp((age - ocean.brk0.x) / (ocean.brk0.y - ocean.brk0.x), 0.0, 1.0);
    return (vec2f(a, v) * (n - 1.0) + 0.5) / n;
}
struct Skin { p: vec3f, label: f32, white: f32, puff: f32, c: Section }
fn skin(l: f32, v: f32, n: f32, out: f32, t: f32) -> Skin {
    var s: Skin;
    s.c = section(l, n, out, t);
    let age = s.c.age;
    let r = textureSampleLevel(place_t, edge_s, table_uv(age, v), 0.0);
    // the table holds this without the walk of the crest line; see Swell's bake.rs
    s.label = (r.z + ocean.brk0.z * clamp(age, ocean.brk0.x, ocean.brk0.y)) * s.c.kz;
    let rung = v * (RUNGS - 1.0);
    s.white = r.w * mix(1.0, 0.52, smoothstep(168.0, 182.0, rung));
    var p = vec3f(l, r.y * s.c.ky, r.x * s.c.kz);
    // the thrown edge is torn into fingers: some of it is ahead, some behind
    let lip = exp(-sq((rung - 96.0) / 7.0)) * smoothstep(-0.05, 0.55, age) * (1.0 - smoothstep(1.4, 2.0, age));
    let torn = textureSampleLevel(pattern_t, s_ocean, vec2f(l * 0.13, t * 0.05 + n * 0.37), 1.0).b * 0.75
        + textureSampleLevel(pattern_t, s_ocean, vec2f(l * 0.47, 0.61 - t * 0.09), 0.0).b * 0.5 - 0.62;
    p += normalize(vec3f(0.0, -0.45, 1.0)) * lip * torn * 0.24 * s.c.ky;
    // broken water is a heap of rolling heads
    let roll = vec2f(l * 0.16 + n * 0.31, rung * 0.0135 - t * 0.42);
    let puff = textureSampleLevel(pattern_t, s_ocean, roll, 1.0).b;
    let big = textureSampleLevel(pattern_t, s_ocean, roll * 0.37 + 0.3, 1.0).b;
    s.puff = (puff * 0.34 + big * 0.95) * s.white;
    s.p = p;
    return s;
}

@vertex
fn vs_breaker(i: BIn, @builtin(instance_index) k: u32) -> BOut {
    var o: BOut;
    let t = g.cam_pos.w;
    let l = i.at.x;
    let n = first_crest(t) + f32(k);
    let out = crest_at(n, t);
    let dir = ocean.set0.zw;
    let side = vec2f(-dir.y, dir.x);
    let s = skin(l, i.at.y, n, out, t);
    let range = distance(g.cam_pos.xz, ocean.set0.xy + dir * out + side * l);
    // past the table's edge the sheet lies on the sea a little further, wider than the sea's own cells
    let past = i.at.z * max(2.0, range * 0.035);
    let x = s.p.z / s.c.kz;
    let on = s.c.here * edges(x) * select(0.0, 1.0, i.at.z == 0.0);
    var q = s.p;
    let dv = 1.1 / (RUNGS - 1.0);
    let a = skin(l + 0.15, i.at.y, n, out, t);
    let b = skin(l - 0.15, i.at.y, n, out, t);
    let up = normalize(skin(l, max(i.at.y - dv, 0.0), n, out, t).p - skin(l, min(i.at.y + dv, 1.0), n, out, t).p + vec3f(0.0, 0.0, -1e-6));
    var nrm = normalize(cross(a.p - b.p, up));
    q += nrm * (s.puff - 0.28 * s.white) * 0.42 * s.c.ky;
    let raw = ocean.set0.xy + dir * (out - q.z - past) + side * q.x;
    var p = vec3f(raw.x, -3.0, raw.y);
    let depth = sea_still_depth(raw);
    if (s.c.here > 0.0) {
        let sea = sea_point(raw, 0.5, range);
        p = mix(sea, vec3f(raw.x, q.y, raw.y), on);
    }
    o.world = p;
    o.raw_xz = raw;
    o.pos = g.view_proj * vec4f(p, 1.0);
    let turn = mat3x3f(vec3f(side.x, 0.0, side.y), vec3f(0.0, 1.0, 0.0), vec3f(-dir.x, 0.0, -dir.y));
    o.normal = turn * nrm;
    o.up = turn * up;
    o.calm = vec4f(l, s.label + past, s.white, s.c.age);
    o.more = vec4f(i.at.y, s.puff, on, depth);
    o.crest = vec2f(n, out);
    o.scale = vec4f(s.c.ky, s.c.kz, (a.c.age - b.c.age) / 0.3, q.y - p.y);
    return o;
}

// where the light is asked for: a pixel's own section, and how the age runs along the crest there
struct Here { l: f32, age: f32, ky: f32, kz: f32, slope: f32, out: f32, lift: f32 }
fn light_at(h: Here, p: vec3f) -> vec3f {
    let n = vec3f(textureDimensions(light_t));
    let sl = set_local(p.xz);
    let a = clamp((h.age + h.slope * (sl.y - h.l) - ocean.brk0.x) / (ocean.brk0.y - ocean.brk0.x), 0.0, 1.0);
    let y = (p.y + h.lift) / h.ky + 0.42;
    let z = ((h.out - sl.x) / h.kz + 2.8) / 5.4;
    let q = (clamp(vec3f(z, y, a), vec3f(0.0), vec3f(1.0)) * (n - 1.0) + 0.5) / n;
    var r = textureSampleLevel(light_t, edge_s, q, 0.0).xyz;
    r.x += (max(y - 1.0, 0.0) + min(y, 0.0)) * h.ky;
    return r;
}
// sunlight that has come through `metres` of water
fn through(metres: f32) -> vec3f { return exp(-TAKES * metres); }
fn sky_over() -> vec3f { return sky_reflect(vec3f(0.0, 1.0, 0.0)); }
fn wave_phase(c: f32) -> f32 {
    // light in water goes mostly straight on
    let k = 0.72;
    return (1.0 - k * k) / pow(1.0 + k * k - 2.0 * k * c, 1.5) * 0.22 + 0.30;
}
struct Body { c: vec3f, left: vec3f, far: f32, outside: bool }
// what is seen looking into the water from `p` along `d`
fn wave_body(h: Here, p: vec3f, d: vec3f, reach: f32, steps: i32, dither: f32, sun_c: vec3f) -> Body {
    var o = Body(vec3f(0.0), vec3f(1.0), 0.0, false);
    let sun = sun_dir();
    let ph = wave_phase(dot(d, normalize(vec3f(sun.x, sun.y + 0.55, sun.z))));
    let above = sky_over() * 0.8 + sky_reflect(normalize(vec3f(sun.x, 0.6, sun.z))) * 0.4;
    var t = 0.05 + 0.08 * dither;
    for (var i = 0; i < steps; i++) {
        let q = p + d * t;
        let l = light_at(h, q);
        // the table is coarse right under the skin
        if (l.x > 0.03 + 0.20 * max(1.0 - 2.0 * t, 0.0)) { o.outside = true; break; }
        if (t > reach) { break; }
        let ds = min(clamp(-l.x * 0.75, 0.07, 0.8) * (1.0 + 0.10 * f32(i)), reach - t + 0.01);
        // the skin above works as lenses: the light comes down in shafts
        let along = q - sun * (q.y + 2.0) / max(sun.y, 0.2);
        let shaft = textureSampleLevel(pattern_t, s_ocean, along.xz * vec2f(0.17, 0.14) + vec2f(g.cam_pos.w * 0.012, g.cam_pos.w * 0.02), 1.5).r;
        let lit = sun_c * through(l.y) * ph * (0.35 + 2.6 * pow(shaft, 2.2)) + above * exp(-TAKES * l.z * 0.8) * 0.46;
        o.c += o.left * lit * THROWS * ds * 1.6;
        o.left *= exp(-(TAKES + THROWS) * ds);
        t += ds;
    }
    o.far = t;
    return o;
}
// what the skin mirrors: the sky, or the wave itself
fn mirrored(h: Here, p: vec3f, d: vec3f, dither: f32, sun_c: vec3f) -> vec3f {
    var t = 0.15 + 0.12 * dither;
    for (var i = 0; i < 14; i++) {
        let l = light_at(h, p + d * t);
        if (l.x < 0.02) {
            let above = sky_over();
            let glow = sun_c * through(l.y + 0.5) * wave_phase(dot(d, sun_dir())) + above * exp(-TAKES * l.z) * 0.5;
            return glow * THROWS * 16.0 + above * vec3f(0.05, 0.10, 0.11);
        }
        t += max(l.x * 0.8, 0.08);
        if (t > 14.0) { break; }
    }
    return min(sky_reflect(normalize(vec3f(d.x, max(d.y, 0.015), d.z))), vec3f(12.0));
}

@fragment
fn fs_breaker(i: BOut) -> @location(0) vec4f {
    let gx = dpdx(i.raw_xz);
    let gy = dpdy(i.raw_xz);
    let m = i.calm.xy;
    let dx = dpdx(m);
    let dy = dpdy(m);
    let rung = i.more.x * (RUNGS - 1.0);
    let own = vec2f(m.x, i.more.x * 40.0);
    let ox = dpdx(own);
    let oy = dpdy(own);
    let face = cross(dpdy(i.world), dpdx(i.world));
    let t = g.cam_pos.w;
    let to_eye = g.cam_pos.xyz - i.world;
    let far = length(to_eye);
    let way = -to_eye / far;
    let on = i.more.z;
    // where the sheet meets the sea it looks like the sea
    var sea = vec4f(0.0);
    let below = g.cam_pos.y < 0.0;
    if (on < 0.999 || below) {
        var w: WOut;
        w.pos = i.pos; w.world = i.world; w.kind = 100u; w.depth = i.more.w; w.raw_xz = i.raw_xz; w.amp = 0.0;
        w.swell_n = vec3f(0.0, 1.0, 0.0);
        sea = shade_sea(w, gx, gy, below);
        if (on < 0.002 || below) { return sea; }
    }
    let h = Here(m.x, i.calm.w, i.scale.x, i.scale.y, i.scale.z, i.crest.y, i.scale.w);
    let dither = fract(52.9829189 * fract(dot(i.pos.xy, vec2f(0.06711056, 0.00583715))));
    let sun_c = sun_radiance() * BRK_SUN;
    let sun = sun_dir();
    let n0 = normalize(i.normal);
    let up = normalize(i.up);
    let across = normalize(cross(up, n0));
    let white = i.calm.z;
    let age = i.calm.w;
    // ---- small shape of the skin. Patterns lie on the water where it lay when the sea was calm,
    // so the wave stretches them itself
    let r1 = textureSampleGrad(slope_t, s_ocean, m * 0.19 + vec2f(t * 0.020, t * 0.031), dx * 0.19, dy * 0.19).rg;
    let r2 = textureSampleGrad(slope_t, s_ocean, m.yx * vec2f(0.61, -0.61) + vec2f(-t * 0.05, t * 0.043), dx.yx * 0.61, dy.yx * 0.61).rg;
    // wind combs the face once more in its own frame, along the crest
    let r3 = textureSampleGrad(slope_t, s_ocean, own * vec2f(0.33, 0.16) + vec2f(t * 0.09, -t * 0.12), ox * vec2f(0.33, 0.16), oy * vec2f(0.33, 0.16)).rg;
    let gr = (r1 * 0.085 + vec2f(-r2.y, r2.x) * 0.055 + r3 * vec2f(0.055, 0.03)) / (1.0 + far * 0.006);
    var n = normalize(n0 - across * gr.x + up * gr.y);
    if (dot(n, way) > -0.02) { n = normalize(n - way * (dot(n, way) + 0.02)); }
    // ---- foam: where, how thick
    let blot = textureSampleGrad(pattern_t, s_ocean, m * vec2f(0.020, 0.032) + vec2f(i.crest.x * 0.37, t * 0.002), dx * 0.026, dy * 0.026).a;
    let blot2 = textureSampleGrad(pattern_t, s_ocean, m * vec2f(0.080, 0.072) + 0.37, dx * 0.076, dy * 0.076).a;
    let lace1 = textureSampleGrad(pattern_t, s_ocean, m * vec2f(0.29, 0.32) + vec2f(t * 0.004, 0.0), dx * 0.3, dy * 0.3).g;
    let lace2 = textureSampleGrad(pattern_t, s_ocean, m * vec2f(0.84, 0.92) + vec2f(0.31, t * 0.007), dx * 0.88, dy * 0.88).g;
    // broad strands are themselves made of small bubbles
    let lace = max(lace1 * (0.72 + 0.42 * lace2), lace2 * 0.72) * (0.75 + 0.5 * blot2);
    // old foam from the wave before lies in patches in front, and is drawn up the face
    let old = smoothstep(0.50, 0.76, blot * 0.72 + blot2 * 0.36) * smoothstep(CREST_RUNG, 150.0, rung) * 0.50;
    let fresh = white * (0.72 + 0.6 * i.more.y);
    // the thrown edge has been torn by the air since it left the crest
    let edge_w = smoothstep(74.0, 97.0, rung) * (1.0 - smoothstep(97.0, 107.0, rung)) * smoothstep(-0.25, 0.7, age) * (0.62 + 0.75 * (blot2 - 0.3));
    let cover = clamp(max(old, max(fresh, edge_w)), 0.0, 1.0);
    var foam = smoothstep(0.98 - cover, 1.26 - cover * 0.95, lace + 0.28 * cover);
    foam = max(foam, smoothstep(0.45, 0.95, white + 0.35 * i.more.y));
    let thick = clamp(max(white * 1.2, edge_w * 0.8), 0.0, 1.0);
    // broken water: heads and hollows
    let q = vec2f(m.x * 0.16 + i.crest.x * 0.31, rung * 0.0135 - t * 0.42);
    let ga = vec2f(ox.x * 0.16, ox.y * 0.0752);
    let gb = vec2f(oy.x * 0.16, oy.y * 0.0752);
    let e = max(0.004, 0.7 * max(length(ga), length(gb)));
    let h0 = heads(q, ga, gb);
    let hx = heads(q + vec2f(e, 0.0), ga, gb);
    let hy = heads(q + vec2f(0.0, e), ga, gb);
    let big = normalize(face);
    let geo = select(big, -big, dot(big, way) > 0.0);
    var nf = normalize(mix(n, geo, thick * 0.8) - (across * (hx - h0) - up * (hy - h0)) * (0.075 / e) * thick);
    nf = normalize(nf + vec3f(0.0, 0.12, 0.0));
    let lit = light_at(h, i.world + n0 * 0.25);
    let sun_in = sun_c * through(max(lit.y - 0.15, 0.0)) * shadow_at(i.world, vec3f(0.0, 1.0, 0.0));
    let dome = sky_reflect(normalize(n0 + vec3f(0.0, 0.8, 0.0))) * 0.6 + sky_over() * 0.4;
    // ---- clear water
    let c = max(-dot(way, n), 0.0);
    // far off a pixel holds many ripples, and they show the eye their steeper sides
    let fr = mix(0.02 + 0.98 * pow(1.0 - c, 5.0), 0.02 + 0.5 * pow(1.0 - c, 3.0), smoothstep(30.0, 500.0, far));
    let bent = refract(way, n, 1.0 / 1.333);
    // things in the water and behind it
    let shift = g.view_proj * vec4f(i.world + bent * 0.5, 1.0);
    var uv = clamp((shift.xy / shift.w) * vec2f(0.5, -0.5) + 0.5, vec2f(0.001), vec2f(0.999));
    var zb = textureSampleLevel(t_scene_depth, s_clamp, uv, 0);
    if (zb > i.pos.z) { uv = i.pos.xy * g.screen.zw; zb = textureSampleLevel(t_scene_depth, s_clamp, uv, 0); }
    let behind = select(1e5, distance(world_from_screen(uv, zb), i.world), zb > 1e-7);
    let b = wave_body(h, i.world, bent, min(behind, 16.0), select(9, 22, far < 90.0), dither, sun_c);
    var beyond = vec3f(0.0);
    // more water than was looked through
    let deep = THROWS / (TAKES + THROWS) * 1.6 * (sun_c * wave_phase(dot(bent, sun)) * 0.55 + sky_over() * 0.35);
    if (b.outside) {
        // right through the wall: what stands behind it, or the sky. Out of the water light bends
        // away, and met too flat the far skin lets none through at all
        let q = i.world + bent * b.far;
        let e = 0.22;
        let o = light_at(h, q).x;
        var skin_n = vec3f(light_at(h, q + vec3f(e, 0.0, 0.0)).x, light_at(h, q + vec3f(0.0, e, 0.0)).x, light_at(h, q + vec3f(0.0, 0.0, e)).x) - o;
        skin_n = normalize(skin_n + bent * 1e-3);
        let ci = clamp(dot(bent, skin_n), 0.0, 1.0);
        let k = 1.0 - 1.777 * (1.0 - ci * ci);
        let co = sqrt(max(k, 0.0));
        let out_way = normalize(bent * 1.333 + skin_n * (co - 1.333 * ci));
        // ripples on both skins blur where that begins
        let passes = (1.0 - pow(1.0 - co, 5.0)) * smoothstep(-0.25, 0.35, k);
        let there = world_from_screen(uv, max(zb, 1e-7));
        if (zb > 1e-7 && there.y > 0.0) { beyond = textureSampleLevel(t_scene, s_clamp, uv, 0.0).rgb; }
        else {
            // the sea behind the wave: a mirror of the sky where it is met flat, deep water where steep
            let sky = sky_reflect(normalize(vec3f(out_way.x, abs(out_way.y) + 0.03, out_way.z)));
            let glance = 0.02 + 0.98 * pow(1.0 - max(-out_way.y, 0.0), 5.0);
            beyond = mix(THROWS * 9.0 * (sun_c * 0.5 + sky_over() * 0.35), sky, glance);
        }
        beyond = mix(deep, beyond, passes);
    } else if (behind < 16.0) {
        beyond = textureSampleLevel(t_scene, s_clamp, uv, 0.0).rgb * BED_EXIT;
    } else {
        beyond = deep;
    }
    var col = (b.c + min(beyond, vec3f(3.0)) * b.left) * (1.0 - fr);
    col += mirrored(h, i.world + n0 * 0.05, reflect(way, n), dither, sun_c) * fr;
    // the sun on the skin
    let rough = mix(0.0016, 0.03, smoothstep(10.0, 600.0, far));
    let hv = normalize(sun - way);
    let nh = max(dot(n, hv), 0.0);
    let dd = rough / (3.14159 * sq(nh * nh * (rough - 1.0) + 1.0));
    col += min(sun_in * dd * (0.02 + 0.98 * pow(1.0 - max(dot(sun, hv), 0.0), 5.0)) * 0.30 * max(dot(n, sun), 0.0), vec3f(30.0));
    // ---- foam on it: bright bubbles that let light through from behind
    let wrap = max((dot(nf, sun) + 0.35) / 1.35, 0.0);
    let glow = through(0.6) * sq(max(dot(way, sun), 0.0)) * 0.35 * (1.0 - 0.5 * thick);
    let hollow = mix(1.0, 0.45 + 0.75 * i.more.y, thick);
    var fc = (sun_in * (wrap * 0.574 + glow) + dome * max(lit.z, 0.18) * 0.85) * hollow;
    // a thin film lets the lit wall behind it through
    fc += b.c * 0.75 * (1.0 - thick);
    // bubbles under the skin tint the water round the foam
    let milk = smoothstep(0.15, 0.9, cover) * 0.30 * (1.0 - foam);
    col = mix(col, fc * vec3f(0.42, 0.80, 0.78), milk);
    col = mix(col, fc, foam * mix(0.86, 1.0, thick));
    col = apply_fog(min(max(col, vec3f(0.0)), vec3f(40.0)), i.world);
    // the water's edge on sand
    let wet = smoothstep(0.0, 0.10, i.world.y - terrain_h(i.world.xz));
    col = mix(textureSampleLevel(t_scene, s_clamp, i.pos.xy * g.screen.zw, 0.0).rgb, col, wet);
    return vec4f(mix(sea.rgb, col, on), 1.0);
}
const CREST_RUNG: f32 = 40.0;
const BRK_SUN: f32 = 0.42;
fn heads(q: vec2f, dx: vec2f, dy: vec2f) -> f32 {
    return textureSampleGrad(pattern_t, s_ocean, q * 2.0, dx * 2.0, dy * 2.0).b + 0.7 * textureSampleGrad(pattern_t, s_ocean, q * 5.3 + 0.2, dx * 5.3, dy * 5.3).b;
}

// ---- spray. No drop is remembered: each is where its throw puts it at this moment.
struct DOut {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
    @location(1) c: vec4f,
    @location(2) kind: vec2f, // 0 drop to 1 mist, seed
}
fn luck(a: u32, b: u32) -> f32 {
    var h = a * 0x9E3779B1u ^ b * 0x85EBCA77u;
    h = (h ^ (h >> 15u)) * 0x2C1B3C6Du;
    h = (h ^ (h >> 12u)) * 0x297A2D39u;
    return f32((h ^ (h >> 15u)) >> 8u) / 16777216.0;
}
@vertex
fn vs_spray(@builtin(vertex_index) k: u32, @builtin(instance_index) id: u32) -> DOut {
    var o: DOut;
    o.pos = vec4f(0.0, 0.0, -1.0, 1.0);
    let t = g.cam_pos.w;
    let r = vec3f(luck(id, 1u), luck(id, 2u), luck(id, 3u));
    let mist = step(0.55, luck(id, 5u));
    let life = mix(0.7, 1.2, r.y) * mix(1.0, 1.4, mist);
    let clock = t / life + r.x;
    let turn = u32(floor(clock)) * 97u + id;
    let old = fract(clock) * life;
    let born = t - old;
    let q = vec3f(luck(turn, 11u), luck(turn, 12u), luck(turn, 13u));
    // three crests in turn, both ways along the beach
    let first = first_crest(born);
    let kk = f32(id % CRESTS);
    let n = first + (kk - first) - 3.0 * floor((kk - first) / 3.0);
    let way = select(-1.0, 1.0, (id / CRESTS) % 2u == 0u);
    let out = crest_at(n, born);
    // torn off the crest, or thrown up where the lip lands
    let crest = (id / 6u) % 8u < 5u;
    let want = select(mix(1.05, 3.6, q.x * q.x), mix(-0.9, 1.3, pow(q.x, 0.8)), crest);
    let v = select(mix(84.0, 98.0, q.y), mix(58.0, 97.0, sqrt(q.y)), crest) / (RUNGS - 1.0);
    // the place along the beach that has that age: once by the straight line, once by its own lumps
    let near = section(ocean.set1.w + way * 30.0, n, out, born);
    let beat = ocean.brk1.x * sqrt(near.ky / ocean.brk1.w / 9.81);
    var off = (ocean.set2.x - out - want * beat) / ocean.set2.y;
    for (var j = 0; j < 2; j++) {
        off += (section(ocean.set1.w + way * off, n, out, born).age - want) * beat / ocean.set2.y;
    }
    if (off < 0.0) { return o; }
    let l = ocean.set1.w + way * off;
    let s = skin(l, v, n, out, born);
    let later = born + 0.05;
    let out2 = crest_at(n, later);
    let age = section(l, n, out, born).age;
    var strength = s.c.here * select(1.0 - smoothstep(2.4, 3.8, age), smoothstep(-0.9, 0.2, age), crest);
    // gusts: the crest smokes here and not there
    let gust = textureSampleLevel(pattern_t, s_ocean, vec2f(l * 0.061, born * 0.05), 1.0).b * 0.6 + textureSampleLevel(pattern_t, s_ocean, vec2f(l * 0.19, 0.4 + born * 0.09), 0.0).b * 0.4;
    strength *= mix(1.0, smoothstep(0.42, 0.72, gust), mist);
    let wild = vec3f(q.z - 0.5, luck(turn, 14u), luck(turn, 15u) - 0.5);
    let pace = (out - out2) / 0.05;
    var vel: vec3f;
    if (crest) { vel = vec3f(0.0, 0.5 * smoothstep(0.6, -0.2, age), pace * 1.15) + wild * vec3f(1.2, 2.2, 1.2) * mix(1.0, 0.5, mist); }
    else { vel = vec3f(wild.x * 3.0, 1.2 + 4.6 * wild.y * wild.y, pace * 0.5 + 2.6 * wild.z); }
    // air takes hold of mist at once and of drops slowly
    let wind = vec3f(0.8, 0.4, -1.5);
    let drag = mix(0.7, 3.2, mist);
    let k1 = (1.0 - exp(-drag * old)) / drag;
    let fall = mix(9.81, 1.2, mist);
    let p0 = vec3f(l, s.p.y, s.p.z);
    let p = p0 + wind * old + (vel - wind) * k1 - vec3f(0.0, fall * 0.5 * old * old * mix(0.8, 0.6, mist), 0.0);
    let now = wind + (vel - wind) * exp(-drag * old) - vec3f(0.0, fall * old, 0.0);
    let dir = ocean.set0.zw;
    let side = vec2f(-dir.y, dir.x);
    let xz = ocean.set0.xy + dir * (out - p.z) + side * p.x;
    let at = vec3f(xz.x, p.y, xz.y);
    let speed = vec3f(side.x * now.x - dir.x * now.z, now.y, side.y * now.x - dir.y * now.z);
    let u = old / life;
    let far = distance(at, g.cam_pos.xyz);
    let eye = normalize(at - g.cam_pos.xyz);
    let size = mix(0.003 + 0.011 * r.z * r.z * r.z, 0.12 + 0.55 * u + 0.2 * r.z, mist);
    // fast drops are drawn out along their way
    let up = normalize(cross(cross(eye, speed + vec3f(0.0, 1e-3, 0.0)), eye));
    let across = normalize(cross(eye, up));
    let long = mix(1.0 + min(length(speed) * 0.006 / size, 2.2), 1.0, mist);
    let real = max(size, far * g.screen.w * 0.8);
    var c = array(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0), vec2f(-1.0, 1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0));
    if (strength < 0.02 || far < 0.35 || at.y < -0.2) { return o; }
    o.pos = g.view_proj * vec4f(at + (across * c[k].x + up * c[k].y * long) * real, 1.0);
    o.uv = c[k];
    let m = max(dot(eye, sun_dir()), 0.0);
    // lit from behind it burns
    let light = sun_radiance() * BRK_SUN * (0.16 + 0.55 * pow(m, 6.0) + 0.7 * pow(m, 40.0)) + sky_over() * 0.75;
    let fade = smoothstep(0.0, 0.06, u) * (1.0 - smoothstep(0.35, 1.0, u));
    let small = (size * size) / (real * real);
    let a = mix(0.85, 0.05, mist) * fade * strength * mix(small, 1.0, mist) * smoothstep(0.5, mix(2.5, 5.0, mist), far);
    o.c = vec4f(min(light, vec3f(30.0)), a);
    o.kind = vec2f(mist, r.x);
    return o;
}
@fragment
fn fs_spray(i: DOut) -> @location(0) vec4f {
    let d = length(i.uv);
    let puff = textureSampleLevel(pattern_t, s_ocean, i.uv * 0.09 + i.kind.y * 7.0, 1.0).b;
    let soft = pow(max(1.0 - d * d, 0.0), 1.6) * smoothstep(0.15, 0.75, puff * 0.9 + 0.35 * (1.0 - d));
    let a = clamp(i.c.a * mix(1.0 - smoothstep(0.5, 1.0, d), soft, i.kind.x), 0.0, 1.0);
    return vec4f(i.c.rgb * a, a);
}
