// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// The water: skin, body, foam.
@group(1) @binding(0) var scene_t: texture_2d<f32>;
@group(1) @binding(1) var depth_t: texture_depth_2d;
@group(1) @binding(2) var shade_t: texture_depth_2d;
@group(1) @binding(3) var shade_s: sampler_comparison;

struct Out {
    @builtin(position) clip: vec4<f32>,
    @location(0) at: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) up: vec3<f32>,
    @location(3) mat: vec4<f32>,   // where this water lay on the calm sea (m), white, age
    @location(4) more: vec4<f32>,  // rung 0..1, height of the billows, lip, open sea
};
struct Skin { p: vec3<f32>, label: f32, white: f32, age: f32, lip: f32, open: f32, puff: f32 };

const RUNGS = 224.0;
fn far_swell(p: vec2<f32>) -> f32 {
    // the rest of the set, out to sea; and the small mixed sea on top everywhere
    let t = f.eye.w;
    let out = ease(-30.0, -75.0, p.y);
    let line = sin((p.y + 0.0011 * p.x * p.x / (1.0 + abs(p.x) / 300.0)) * 0.0720 + 0.6 * sin(p.x * 0.006 + 1.0));
    return out * (1.5 * pow(0.5 + 0.5 * line, 2.6) - 0.35)
        + 0.10 * sin(p.x * 0.33 + p.y * 0.21 - t * 1.9) + 0.07 * sin(p.x * -0.27 + p.y * 0.52 + t * 2.3) + 0.045 * sin(p.x * 0.9 + p.y * 0.6 - t * 3.1);
}
fn skin(x: f32, v: f32, off: f32) -> Skin {
    let age = age_at(x);
    let uv = table_uv(age, v);
    let r = textureSampleLevel(place_t, edge, uv, 0.0);
    let w = textureSampleLevel(flow_t, edge, uv, 0.0).xy;
    let ky = f.wave.x * f.wave.y * swell_at(x);
    let kz = f.wave.x * f.wave.z;
    var s: Skin;
    s.age = age;
    // the table holds this without the walk of the crest line; see bake.rs
    s.label = (r.z + f.sheet.w * clamp(age, f.sheet.x, f.sheet.y)) * kz + bend_at(x);
    s.white = r.w * mix(1.0, 0.52, ease(168.0, 182.0, v * (RUNGS - 1.0))) * (1.0 - 0.7 * ease(24.0, 110.0, -(x - f.wave.w * f.eye.w)));
    var p = vec3(x, r.y * ky, r.x * kz + bend_at(x) + off);
    // the thrown edge is torn into fingers: some of it is ahead, some behind
    let rung = v * (RUNGS - 1.0);
    let lip = exp(-pow((rung - 96.0) / 7.0, 2.0)) * ease(-0.05, 0.55, age) * (1.0 - ease(1.4, 2.0, age));
    let torn = textureSampleLevel(pattern_t, linear, vec2(x * 0.083, f.eye.w * 0.05 + 0.2), 1.0).b * 0.75
        + textureSampleLevel(pattern_t, linear, vec2(x * 0.31, 0.61 - f.eye.w * 0.09), 0.0).b * 0.5 - 0.62;
    p += normalize(vec3(0.0, w.y * f.wave.y, w.x * f.wave.z) + vec3(0.0, 0.0, 1e-4)) * lip * torn * 0.55;
    s.lip = lip;
    s.open = clamp(abs(off) / 12.0, 0.0, 1.0);
    // broken water is a heap of rolling heads
    let roll = vec2(x * 0.105 + 0.02 * f.eye.w, rung * 0.0135 - f.eye.w * 0.42);
    let puff = textureSampleLevel(pattern_t, linear, roll, 1.0).b;
    let big = textureSampleLevel(pattern_t, linear, roll * 0.37 + 0.3, 1.0).b;
    s.puff = (puff * 0.34 + big * 0.95) * s.white;
    p.y += far_swell(p.xz) * (0.25 + 0.75 * max(s.open, ease(60.0, 200.0, abs(x - f.wave.w * f.eye.w)))) ;
    s.p = p;
    return s;
}
@vertex fn vs(@builtin(vertex_index) i: u32, @location(0) g: vec4<f32>) -> Out {
    // g: metres from the curl, rung 0..1, metres past the table's edge
    let x = g.x + f.wave.w * f.eye.w;
    let s = skin(x, g.y, g.z);
    let e = max(0.10, 0.02 * abs(g.x));
    let a = skin(x + e, g.y, g.z); let b = skin(x - e, g.y, g.z);
    let dv = 1.1 / (RUNGS - 1.0);
    let flat = step(0.01, abs(g.z)) * max(1.0, abs(g.z) * 0.05);
    let c = skin(x, clamp(g.y - dv, 0.0, 1.0), g.z - flat); let d = skin(x, clamp(g.y + dv, 0.0, 1.0), g.z + flat);
    let up = normalize(c.p - d.p + vec3(0.0, 0.0, -1e-6));
    var n = normalize(cross(a.p - b.p, up));
    var o: Out;
    var p = s.p + n * (s.puff - 0.28 * s.white) * 1.05;
    o.at = p;
    o.normal = n;
    o.up = up;
    o.clip = f.vp * vec4(p, 1.0);
    o.mat = vec4(x, s.label + g.z, s.white, s.age);
    o.more = vec4(g.y, s.puff, s.lip, s.open);
    return o;
}

fn ripple(uv: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>) -> vec2<f32> { return textureSampleGrad(slope_t, linear, uv, dx, dy).rg; }
fn phase(c: f32) -> f32 {
    // light in water goes mostly straight on
    let g = 0.72;
    return (1.0 - g * g) / pow(1.0 + g * g - 2.0 * g * c, 1.5) * 0.22 + 0.30;
}
struct Body { c: vec3<f32>, left: vec3<f32>, far: f32, outside: f32 };
// what is seen looking into the water from `p` along `d`
fn body(p: vec3<f32>, d: vec3<f32>, reach: f32, steps: i32, dither: f32) -> Body {
    var o: Body;
    o.left = vec3(1.0);
    let ph = phase(dot(d, normalize(vec3(f.sun.x, f.sun.y + 0.55, f.sun.z))));
    let above = sky(vec3(0.0, 1.0, 0.0)) * 0.8 + sky(normalize(vec3(f.sun.x, 0.6, f.sun.z))) * 0.4;
    var t = 0.06 + 0.1 * dither;
    for (var i = 0; i < steps; i++) {
        let q = p + d * t;
        let l = light_at(q);
        // the table is coarse right under the skin
        if (l.x > 0.03 + 0.30 * max(1.0 - t, 0.0)) { o.outside = 1.0; break; }
        if (t > reach) { break; }
        let ds = min(clamp(-l.x * 0.75, 0.10, 0.9) * (1.0 + 0.10 * f32(i)), reach - t + 0.01);
        // the skin above works as lenses: the light comes down in shafts
        let along = q - f.sun.xyz * (q.y + 2.0) / max(f.sun.y, 0.2);
        let shaft = textureSampleLevel(pattern_t, linear, along.xz * vec2(0.105, 0.085) + vec2(f.eye.w * 0.012, f.eye.w * 0.02), 1.5).r;
        let lens = 0.35 + 2.6 * pow(shaft, 2.2);
        let lit = f.sun_c.rgb * through(l.y) * ph * lens + above * exp(-TAKES * l.z * 0.8) * 0.46;
        let deep = exp(-(TAKES + THROWS) * ds);
        o.c += o.left * lit * THROWS * ds * 1.6;
        o.left *= deep;
        t += ds;
    }
    o.far = t;
    return o;
}
fn fresnel(c: f32) -> f32 { return 0.02 + 0.98 * pow(1.0 - clamp(c, 0.0, 1.0), 5.0); }
// what the skin mirrors: the sky, or the wave itself
fn mirrored(p: vec3<f32>, d: vec3<f32>, dither: f32) -> vec3<f32> {
    var t = 0.25 + 0.2 * dither;
    for (var i = 0; i < 18; i++) {
        let q = p + d * t;
        let l = light_at(q);
        if (l.x < 0.02) {
            let above = sky(vec3(0.0, 1.0, 0.0));
            // the lit body behind that skin, without looking into it step by step
            let glow = f.sun_c.rgb * through(l.y + 0.8) * phase(dot(d, f.sun.xyz)) + above * exp(-TAKES * l.z) * 0.5;
            return glow * THROWS * 9.0 + above * 0.05;
        }
        t += max(l.x * 0.8, 0.12);
        if (t > 40.0) { break; }
    }
    let e = normalize(vec3(d.x, max(d.y, 0.015), d.z));
    return min(sky(e), vec3(12.0));
}
fn shaded(p: vec3<f32>) -> f32 {
    let q = f.shade * vec4(p, 1.0);
    let uv = q.xy * vec2(0.5, -0.5) + 0.5;
    if (q.z < 0.01 || any(uv < vec2(0.0)) || any(uv > vec2(1.0))) { return 1.0; }
    var s = 0.0;
    for (var i = 0; i < 4; i++) { s += textureSampleCompareLevel(shade_t, shade_s, uv + (vec2(f32(i & 1), f32(i >> 1)) - 0.5) / 700.0, q.z + 0.002); }
    return s * 0.25;
}

// foam the board has left on the water; it lies on the water, so the wave carries and stretches it
fn wake(m: vec2<f32>, torn: f32) -> vec2<f32> {
    if (m.x < f.span.x || m.x > f.span.y) { return vec2(0.0); }
    var best = vec2(0.0);
    for (var k = 0; k < 63; k++) {
        let a = f.wake[k]; let b = f.wake[k + 1];
        if (min(a.z, b.z) <= 0.0) { continue; }
        let ab = b.xy - a.xy; let u = clamp(dot(m - a.xy, ab) / max(dot(ab, ab), 1e-6), 0.0, 1.0);
        let since = mix(a.w, b.w, u);
        let w = 0.16 + 0.40 * sqrt(since);
        let d = distance(m, a.xy + ab * u) / w + torn;
        if (d > 1.0) { continue; }
        // two white edges and a churned middle
        let lie = (1.0 - ease(0.45, 1.0, d)) * mix(0.72, 1.0, ease(0.25, 0.75, d));
        let q = lie * mix(a.z, b.z, u) * exp(-since * 0.62);
        if (q > best.x) { best = vec2(q, exp(-since * 2.2)); }
    }
    return best;
}

@fragment fn fs(i: Out, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    let way = normalize(i.at - f.eye.xyz);
    let far = distance(i.at, f.eye.xyz);
    let t = f.eye.w;
    let dither = fract(52.9829189 * fract(dot(i.clip.xy, vec2(0.06711056, 0.00583715))));
    var n0 = normalize(i.normal);
    let across = normalize(cross(i.up, n0));
    // patterns lie on the water where it lay when the sea was calm, so the wave stretches them itself
    let m = i.mat.xy;
    let dx = dpdx(m); let dy = dpdy(m);
    let white = i.mat.z; let age = i.mat.w;
    // ---- small shape of the skin
    let r1 = ripple(m * 0.125 + vec2(t * 0.020, t * 0.031), dx * 0.125, dy * 0.125);
    let r2 = ripple(m.yx * vec2(0.41, -0.41) + vec2(-t * 0.05, t * 0.043), dx.yx * 0.41, dy.yx * 0.41);
    // wind combs the face once more in its own frame, along the crest
    let own = vec2(i.at.x, i.more.x * 40.0);
    let r3 = ripple(own * vec2(0.22, 0.16) + vec2(t * 0.09, -t * 0.12), dpdx(own) * vec2(0.22, 0.16), dpdy(own) * vec2(0.22, 0.16));
    let calm = 1.0 / (1.0 + far * 0.006);
    let g = (r1 * 0.085 + vec2(-r2.y, r2.x) * 0.055 + r3 * vec2(0.055, 0.03)) * calm;
    var n = normalize(n0 - across * g.x + i.up * g.y);
    if (dot(n, way) > -0.02) { n = normalize(n - way * (dot(n, way) + 0.02)); }
    // ---- foam: where, how thick
    let blot = textureSample(pattern_t, linear, m * vec2(0.013, 0.021) + vec2(0.0, t * 0.002)).a;
    let blot2 = textureSample(pattern_t, linear, m * vec2(0.052, 0.047) + 0.37).a;
    let lace1 = textureSample(pattern_t, linear, m * vec2(0.19, 0.21) + vec2(t * 0.004, 0.0)).g;
    let lace2 = textureSample(pattern_t, linear, m * vec2(0.55, 0.60) + vec2(0.31, t * 0.007)).g;
    // broad strands are themselves made of small bubbles
    let lace = max(lace1 * (0.72 + 0.42 * lace2), lace2 * 0.72) * (0.75 + 0.5 * blot2);
    // old foam from the wave before lies in patches in front, and is drawn up the face
    let inside = ease(-22.0, 2.0, i.at.z - bend_at(i.at.x)) * (1.0 - ease(60.0, 260.0, i.at.z));
    var old = ease(0.50, 0.76, blot * 0.72 + blot2 * 0.36) * inside * 0.50;
    old = max(old, ease(0.62, 0.74, blot) * 0.22 * (1.0 - ease(150.0, 700.0, far)));
    let fresh = white * (0.72 + 0.6 * i.more.y);
    let rung = i.more.x * 223.0;
    // the thrown edge has been torn by the air since it left the crest
    let edge_w = ease(74.0, 97.0, rung) * (1.0 - ease(97.0, 107.0, rung)) * ease(-0.25, 0.7, age) * (0.62 + 0.75 * (blot2 - 0.3));
    let left_by_board = wake(m, 0.85 * (0.62 - lace2) + 0.9 * (0.5 - blot2));
    let cover = clamp(max(max(old, left_by_board.x), max(fresh, edge_w)), 0.0, 1.0);
    var foam = ease(0.98 - cover, 1.26 - cover * 0.95, lace + 0.28 * cover);
    foam = max(foam, ease(0.45, 0.95, white + 0.35 * i.more.y));
    foam = max(foam, left_by_board.y * left_by_board.x * ease(0.30, 0.85, lace2 + 0.6 * blot2));
    let thick = clamp(max(white * 1.2, edge_w * 0.8), 0.0, 1.0);
    // broken water: heads and hollows
    var nf = n0;
    {
        let q = vec2(i.at.x * 0.105 + 0.02 * t, rung * 0.0135 - t * 0.42);
        let e = 0.004;
        let h = textureSample(pattern_t, linear, q * 2.0).b + 0.7 * textureSample(pattern_t, linear, q * 5.3 + 0.2).b;
        let hx = textureSample(pattern_t, linear, q * 2.0 + vec2(e, 0.0)).b + 0.7 * textureSample(pattern_t, linear, q * 5.3 + 0.2 + vec2(e, 0.0)).b;
        let hy = textureSample(pattern_t, linear, q * 2.0 + vec2(0.0, e)).b + 0.7 * textureSample(pattern_t, linear, q * 5.3 + 0.2 + vec2(0.0, e)).b;
        let big = normalize(cross(dpdy(i.at), dpdx(i.at)));
        let geo = select(-big, big, dot(big, way) < 0.0);
        nf = normalize(mix(n, geo, thick * 0.8) - (across * (hx - h) - i.up * (hy - h)) * 26.0 * thick);
        nf = normalize(nf + vec3(0.0, 0.12, 0.0));
    }
    let shade = shaded(i.at);
    let out = light_at(i.at + n0 * 0.35);
    let sun = f.sun_c.rgb * through(max(out.y - 0.15, 0.0)) * shade;
    let dome = sky(normalize(n0 + vec3(0.0, 0.8, 0.0))) * 0.6 + sky(vec3(0.0, 1.0, 0.0)) * 0.4;
    if (f.sun.w > 0.5) {
        // from below: the sky squeezed into a round window overhead, and past its edge the deep, mirrored
        let nb = normalize(n0 * select(-1.0, 1.0, dot(n0, way) < 0.0) + across * g.x * 0.8 - i.up * g.y * 0.8);
        let out_way = refract(way, nb, 1.333);
        var c = deep_glow(reflect(way, nb) * vec3(1.0, 0.6, 1.0)) * 0.9;
        if (dot(out_way, out_way) > 0.0) {
            let k = pow(1.0 - max(dot(out_way, -nb), 0.0), 5.0);
            c = mix(min(sky(normalize(vec3(out_way.x, max(out_way.y, 0.03), out_way.z))), vec3(9.0)) * vec3(0.55, 0.92, 0.95), c, k);
        }
        // foam and broken water overhead let some light through
        let lit = f.sun_c.rgb * vec3(0.055, 0.135, 0.150) * (0.6 + 0.8 * lace2) * mix(1.0, 0.55, thick);
        c = mix(c, lit, foam * 0.85);
        return vec4(clamp(haze(c, way, far), vec3(0.0), vec3(40.0)), 1.0);
    }
    // ---- clear water
    let c = max(-dot(way, n), 0.0);
    // far off a pixel holds many ripples, and they show the eye their steeper sides
    let fr = mix(fresnel(c), 0.02 + 0.5 * pow(1.0 - c, 3.0), ease(30.0, 500.0, far));
    let bent = refract(way, n, 1.0 / 1.333);
    // things in the water and behind it
    let px = vec2<i32>(i.clip.xy);
    let shift = (f.vp * vec4(i.at + bent * 0.7, 1.0));
    let uv = clamp((shift.xy / shift.w) * vec2(0.5, -0.5) + 0.5, vec2(0.001), vec2(0.999));
    var spx = vec2<i32>(uv * f.size.xy);
    var zb = textureLoad(depth_t, spx, 0);
    if (zb > i.clip.z) { spx = px; zb = textureLoad(depth_t, px, 0); }
    let ndc = vec4((vec2<f32>(spx) + 0.5) / f.size.xy * vec2(2.0, -2.0) + vec2(-1.0, 1.0), zb, 1.0);
    let w4 = f.back * ndc; let behind = select(1e5, distance(w4.xyz / w4.w, i.at), zb > 1e-7);
    var steps = 26; if (far > 90.0) { steps = 9; }
    // out on the open sea there is nothing to look through: light from all of the deep
    let sea = max(ease(0.0, 0.5, i.more.w), ease(140.0, 200.0, far));
    var b: Body;
    if (sea < 1.0) { b = body(i.at, bent, min(behind, 22.0), steps, dither); } else { b.far = 50.0; }
    let deep = THROWS / (TAKES + THROWS) * 1.6 * (f.sun_c.rgb * phase(dot(bent, f.sun.xyz)) * 0.55 + sky(vec3(0.0, 1.0, 0.0)) * 0.35);
    b.c = mix(b.c, deep, sea); b.left *= 1.0 - sea;
    var beyond = vec3(0.0);
    if (sea >= 1.0) {} else if (b.outside > 0.5) {
        // right through the wall: what stands behind it, or the sky
        beyond = select(sky(normalize(vec3(bent.x, abs(bent.y) + 0.03, bent.z))), textureLoad(scene_t, spx, 0).rgb, zb > 1e-7);
    } else if (behind < 22.0) {
        beyond = textureLoad(scene_t, spx, 0).rgb;
    }
    var col = (b.c + min(beyond, vec3(3.0)) * b.left) * (1.0 - fr);
    let mir = reflect(way, n);
    if (sea < 0.5) { col += mirrored(i.at + n0 * 0.05, mir, dither) * fr; }
    else { col += min(sky(normalize(vec3(mir.x, max(mir.y, 0.03), mir.z))), vec3(12.0)) * fr; }
    // the sun on the skin
    let rough = mix(0.0016, 0.03, ease(10.0, 600.0, far));
    let hv = normalize(f.sun.xyz - way);
    let nh = max(dot(n, hv), 0.0);
    let dd = rough / (PI * pow(nh * nh * (rough - 1.0) + 1.0, 2.0));
    col += min(f.sun_c.rgb * through(out.y) * shade * dd * fresnel(max(dot(f.sun.xyz, hv), 0.0)) * 0.30 * max(dot(n, f.sun.xyz), 0.0), vec3(30.0));
    // ---- foam on it: bright bubbles that let light through from behind
    let nl = dot(nf, f.sun.xyz);
    let wrap = max((nl + 0.35) / 1.35, 0.0);
    let glow = through(0.6) * pow(max(dot(way, f.sun.xyz), 0.0), 2.0) * 0.35 * (1.0 - 0.5 * thick);
    let hollow = mix(1.0, 0.45 + 0.75 * i.more.y, thick);
    var fc = (sun * (wrap * 0.82 / PI * 2.2 + glow) + dome * max(out.z, 0.18) * 0.85) * hollow;
    // a thin film lets the lit wall behind it through
    fc += b.c * 0.75 * (1.0 - thick);
    // bubbles under the skin tint the water round the foam
    let milk = ease(0.15, 0.9, cover) * 0.30 * (1.0 - foam);
    col = mix(col, fc * vec3(0.42, 0.80, 0.78), milk);
    col = mix(col, fc, foam * mix(0.86, 1.0, thick));
    col = haze(col, way, far);
    col = min(max(col, vec3(0.0)), vec3(40.0));
    return vec4(col, 1.0);
}
