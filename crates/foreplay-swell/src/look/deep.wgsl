// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// The reef: floor, rocks, animals and the diver in water that has a colour, a
// moving skin that throws light on everything, and dust to catch the shafts.
struct Deep {
    sun: vec4<f32>,      // towards the sun as it stands in the water; 1 over water
    light: vec4<f32>,    // sunlight just under the surface; seconds
    dome: vec4<f32>,     // skylight there; how far down the eye is
    lamp: vec4<f32>,     // where the diver's lamp is; how bright
    beam: vec4<f32>,     // which way it shines; cosine of its edge
    floor: vec4<f32>,    // corner of the floor's grid (x, z), size of a cell, cells across
    holes: array<vec4<f32>, 16>, // dug: x, z, wide, deep
    push: array<vec4<f32>, 16>,  // swimmers: where, how wide
    shove: array<vec4<f32>, 16>, // and the water they drag along (m/s)
    cuts: vec4<f32>,     // how far away the clouds of blood are, farthest first; how many
    film: array<vec4<f32>, 32>, // patches of oil on the surface
    film_at: vec4<f32>,  // round what they all lie (x, z), how far they reach; whether there are any
};
@group(1) @binding(0) var scene_t: texture_2d<f32>;
@group(1) @binding(1) var depth_t: texture_depth_2d;
@group(1) @binding(2) var shade_t: texture_depth_2d;
@group(1) @binding(3) var shade_s: sampler_comparison;
@group(2) @binding(0) var<uniform> d: Deep;
@group(2) @binding(1) var floor_t: texture_2d<f32>;         // height, reef
@group(2) @binding(2) var caustic_t: texture_2d_array<f32>; // light on a floor under small waves, 1 on average
@group(2) @binding(4) var eyes_t: texture_2d_array<f32>;    // iris and white of every eye
@group(2) @binding(3) var<storage, read> bones: array<array<vec4<f32>, 2>>;

// what a metre takes from light on its way down, and on its way to the eye
const DOWN = vec3<f32>(0.072, 0.036, 0.027);
const WARM_BEAM = vec3<f32>(0.120, 0.056, 0.044);
const WARM_SPREAD = vec3<f32>(0.0030, 0.0092, 0.0150);

// the cold cove, as `Site::cold` has it; its water is full of small life, green and thicker
fn cold(p: vec2<f32>) -> f32 { return 1.0 - ease(0.72, 1.0, length((p - vec2(103.0, 38.0)) / vec2(31.0, 32.0)) + 0.05 * sin(p.x * 0.31) + 0.05 * sin(p.y * 0.27)); }
fn take() -> vec3<f32> { return mix(WARM_BEAM, vec3(0.105, 0.052, 0.074), cold(f.eye.xz)); }
fn hand_on() -> vec3<f32> { return mix(WARM_SPREAD, vec3(0.0042, 0.0112, 0.0082), cold(f.eye.xz)); }

// ---------------------------------------------------------------- the water
const SWELLS = array<array<f32, 5>, 5>(
    array<f32, 5>(0.10, 0.995, 0.0785, 0.46, 0.0), array<f32, 5>(-0.28, 0.960, 0.126, 0.20, 1.9), array<f32, 5>(0.45, 0.893, 0.33, 0.070, 4.0),
    array<f32, 5>(-0.62, 0.785, 0.71, 0.034, 0.7), array<f32, 5>(0.80, 0.600, 1.45, 0.016, 2.6));
fn beat(k: f32) -> f32 { return sqrt(9.81 * k * tanh(k * 11.0)); }
// height of the surface and its slopes
fn sea(p: vec2<f32>) -> vec3<f32> {
    var o = vec3(0.0);
    for (var i = 0; i < 5; i++) {
        let w = SWELLS[i]; let a = dot(p, vec2(w[0], w[1])) * w[2] - beat(w[2]) * d.light.w + w[4];
        o += vec3(w[3] * cos(a), -w[3] * w[2] * sin(a) * vec2(w[0], w[1]));
    }
    return o;
}
// speed of the water: swells that run over, and those who swim by
fn surge(p: vec3<f32>, floor_y: f32) -> vec3<f32> {
    let deep = max(-floor_y, 1.5);
    var v = vec3(0.10, 0.0, 0.0);
    for (var i = 0; i < 5; i++) {
        let w = SWELLS[i]; let a = dot(p.xz, vec2(w[0], w[1])) * w[2] - beat(w[2]) * d.light.w + w[4];
        let y = clamp(p.y + deep, 0.0, deep) * w[2]; let s = w[3] * beat(w[2]) / sinh(deep * w[2]);
        v += vec3(w[0], 0.0, w[1]) * s * cosh(y) * cos(a) + vec3(0.0, s * sinh(y) * sin(a), 0.0);
    }
    for (var i = 0; i < 16; i++) {
        let r = p - d.push[i].xyz; let q = dot(r, r) / max(d.push[i].w * d.push[i].w, 1e-4);
        if (d.push[i].w > 0.0 && q < 9.0) { v += (d.shove[i].xyz + r * inverseSqrt(max(dot(r, r), 1e-4)) * length(d.shove[i].xyz) * 0.6) * exp(-q); }
    }
    return v;
}
// ---------------------------------------------------------------- light
fn web(uv: vec2<f32>, lod: f32) -> f32 {
    let t = fract(d.light.w / 4.0) * 24.0; let k = i32(floor(t));
    return mix(textureSampleLevel(caustic_t, linear, uv, k % 24, lod).r, textureSampleLevel(caustic_t, linear, uv, (k + 1) % 24, lod).r, fract(t));
}
// how the moving skin above gathers and spreads the sunlight that comes to `p`
fn net(p: vec3<f32>, blur: f32) -> f32 {
    let deep = max(-p.y, 0.0);
    let q = p.xz + d.sun.xz / max(d.sun.y, 0.2) * deep;
    // sharp in the first metres, softer and fainter below
    let lod = max(log2(0.35 + deep * 0.16), 0.0) + blur;
    let a = web(q / 3.3, lod); let b = web(vec2(q.y * 0.83 - q.x * 0.56, -q.x * 0.83 - q.y * 0.56) / 5.3 + 0.37, max(lod - 0.6, 0.0));
    let sharp = ease(0.05, 1.2, deep) * mix(1.0, 0.42, ease(6.0, 30.0, deep));
    return max(mix(1.0, a * 0.62 + b * 0.38 + (a - 1.0) * (b - 1.0) * 0.45, sharp), 0.0);
}
fn shaded(p: vec3<f32>, wide: f32) -> f32 {
    let q = f.shade * vec4(p, 1.0); let uv = q.xy * vec2(0.5, -0.5) + 0.5;
    if (q.z < 0.01 || q.z > 1.0 || any(uv < vec2(0.002)) || any(uv > vec2(0.998))) { return 1.0; }
    var s = 0.0;
    for (var k = 0; k < 9; k++) {
        let a = f32(k) * 2.399; let r = sqrt((f32(k) + 0.4) / 9.0) * wide / 2048.0;
        s += textureSampleCompareLevel(shade_t, shade_s, uv + vec2(cos(a), sin(a)) * r, q.z + 0.0011);
    }
    return s / 9.0;
}
fn sunlit(y: f32) -> vec3<f32> { return d.light.rgb * exp(DOWN * min(y, 0.0) / max(d.sun.y, 0.3)); }
fn sky_down(y: f32) -> vec3<f32> { return d.dome.rgb * exp(DOWN * min(y, 0.0) * 1.15); }
// the diver's lamp at `p`: no red is lost on so short a way
fn lamp(p: vec3<f32>) -> vec4<f32> {
    let r = d.lamp.xyz - p; let far = max(length(r), 0.05); let to = r / far;
    let c = dot(-to, d.beam.xyz);
    let on = d.lamp.w * ease(d.beam.w, mix(d.beam.w, 1.0, 0.45), c) * (0.55 + 0.9 * ease(0.955, 0.995, c)) / (0.35 + far * far);
    return vec4(to, on * exp(-0.085 * far));
}
struct Skin { colour: vec3<f32>, n: vec3<f32>, rough: f32, gloss: f32, open: f32, thin: f32, glow: vec3<f32>, lie: vec3<f32>, across: f32, nap: f32,
    fur: f32, // 0 none, 1 dry hair to 2 wet
    slime: f32, // how thick: light goes a little way round in it and comes out milky at the edge
};
// a coat of hair: Matsynth's light in fibres, which lie along `s.lie`; `s.fur` is 1 dry to 2 wet
fn fur_lit(s: Skin, sun: vec3<f32>, white: vec3<f32>, to: vec3<f32>, dome: vec3<f32>, above: vec3<f32>, way: vec3<f32>) -> vec3<f32> {
    let wet = s.fur - 1.0; let v = -way; let n = s.n;
    let c = Pile(0.02, 0.001, 0.0, 0.0, mix(0.30, 0.15, wet), 5.0, mix(0.045, 0.075, wet));
    let dye = clamp(s.colour * mix(1.15, 0.70, wet), vec3(0.0), vec3(0.95)); let hair = normalize(s.lie + n * 0.22);
    var o = sun * (pile_glance(c, dye, hair, n, v, d.sun.xyz) * 2.1 + dye * 0.10 * clamp(0.5 + dot(n, d.sun.xyz), 0.0, 1.0));
    o += white * pile_glance(c, dye, hair, n, v, to) * 3.0;
    // the sky shines along the hairs, most where one looks past them
    let past = sqrt(max(1.0 - dot(hair, v) * dot(hair, v), 0.0)) * pow(1.0 - max(dot(n, v), 0.0), 2.0);
    return min(o, vec3(20.0)) + dome * dye * 0.62 + above * s.open * past * mix(0.05, 0.14, wet) * (0.4 + 0.6 * max(n.y, 0.0));
}
fn lit(s: Skin, p: vec3<f32>, way: vec3<f32>) -> vec3<f32> {
    let n = s.n;
    let shade = shaded(p + n * 0.03, 2.2 + min(-p.y, 20.0) * 0.12);
    let sun = sunlit(p.y) * shade * net(p, max(log2(distance(p, f.eye.xyz) * f.size.z * 1.6 * 512.0 / 3.3), 0.0));
    let nl = dot(n, d.sun.xyz);
    let soft = 0.38 * s.slime; let front = max((nl + soft) / (1.0 + soft), 0.0) * mix(1.0, max((nl + soft) / (1.0 + soft), 0.0), soft); let back = max(-nl, 0.0);
    // the whole sea glows: most from above, a little from the sides, and light off the sand below
    let above = sky_down(p.y); let around = d.light.rgb * exp(DOWN * min(p.y, 0.0) * 1.3) * vec3(0.05, 0.10, 0.12);
    let hold = (0.5 + 0.5 * n.y);
    let dome = (above * (0.16 + 0.84 * hold * hold) + around + sunlit(p.y) * vec3(0.10, 0.095, 0.075) * (1.0 - hold)) * s.open;
    var c = s.colour * (sun * (front + s.thin * back) / PI * 2.1 + dome * 0.62);
    let l = lamp(p);
    let white = vec3(1.0, 0.93, 0.82) * l.w;
    if (s.fur > 0.5) { return fur_lit(s, sun, white, l.xyz, dome, above, way); }
    c += s.colour * white * (max(dot(n, l.xyz), 0.0) + s.thin * max(-dot(n, l.xyz), 0.0)) / PI * 3.0;
    // shine
    let a = s.rough * s.rough;
    let v = -way;
    for (var k = 0; k < 2; k++) {
        let to = select(l.xyz, d.sun.xyz, k == 0); let e = select(white, sun, k == 0);
        if (s.across > 0.0) {
            // a skin with a lie: its shine is drawn out across it, and it is darker against it
            let t = pelt_light(PeltTouch(n, 1.0, s.lie, s.nap, vec2(s.rough, s.across), s.gloss, 0.0), to, v);
            c += min(e * t.y, vec3(20.0)); continue;
        }
        let h = normalize(to + v); let nh = max(dot(n, h), 0.0);
        let dd = a / (PI * pow(nh * nh * (a - 1.0) + 1.0, 2.0));
        c += min(e * dd * s.gloss * max(dot(n, to), 0.0), vec3(20.0));
    }
    let fr = s.gloss + (1.0 - s.gloss) * pow(1.0 - max(dot(v, n), 0.0), 5.0) * (1.0 - s.rough) * step(0.001, s.gloss);
    c += above * fr * (0.35 + 0.65 * max(reflect(way, n).y, 0.0)) * s.open;
    if (s.slime > 0.0) {
        // a wet film over it, and the pale veil it makes where one looks along it
        let edge = pow(1.0 - max(dot(v, n), 0.0), 2.5);
        c += s.slime * edge * (0.10 * (dome + sun * front * 0.5) + 0.5 * s.colour * dome) * (vec3(0.8, 1.0, 0.95) + s.colour);
    }
    return c + s.glow;
}
// the glow of `far` metres of water towards `way`, and what is left of what stands behind it
struct Veil { c: vec3<f32>, left: vec3<f32> };
fn aim(c: f32) -> f32 { let g = 0.62; return 0.42 + 0.58 * (1.0 - g * g) / pow(1.0 + g * g - 2.0 * g * c, 1.5) * 0.36; }
fn veil(eye: vec3<f32>, way: vec3<f32>, far: f32) -> Veil {
    var o: Veil;
    o.left = exp(-take() * far);
    // light fades with depth, so looking up the water is brighter than looking down
    let k = max(take() - DOWN * 1.15 * way.y, vec3(0.012));
    let reach = (1.0 - exp(-k * far)) / k;
    let sun = d.light.rgb * aim(dot(way, d.sun.xyz)) * 0.62; let dome = d.dome.rgb * 1.05;
    o.c = hand_on() * (sun + dome) * exp(DOWN * min(eye.y, 0.0) * 1.15) * reach;
    return o;
}

// ---------------------------------------------------------------- the floor
fn cell_at(i: vec2<i32>) -> vec2<f32> { let n = i32(d.floor.w) - 1; return textureLoad(floor_t, clamp(i, vec2(0), vec2(n)), 0).xy; }
fn spline(t: f32) -> vec4<f32> { let t2 = t * t; let t3 = t2 * t; return vec4(1.0 - 3.0 * t + 3.0 * t2 - t3, 4.0 - 6.0 * t2 + 3.0 * t3, 1.0 + 3.0 * t + 3.0 * t2 - 3.0 * t3, t3) / 6.0; }
fn slope4(t: f32) -> vec4<f32> { let t2 = t * t; return vec4(-1.0 + 2.0 * t - t2, -4.0 * t + 3.0 * t2, 1.0 + 2.0 * t - 3.0 * t2, t2) * 0.5; }
fn dug(p: vec2<f32>) -> f32 {
    var o = 0.0;
    for (var k = 0; k < 16; k++) {
        let h = d.holes[k]; if (h.z <= 0.0) { continue; }
        let r = distance(p, h.xy) / h.z; if (r > 1.6) { continue; }
        o += h.w * (-(1.0 - ease(0.0, 1.0, r)) + 0.28 * ease(0.7, 1.05, r) * (1.0 - ease(1.05, 1.6, r)));
    }
    return o;
}
// height, reef, and how the height climbs along x and z
fn ground(p: vec2<f32>) -> vec4<f32> {
    let q = (p - d.floor.xy) / d.floor.z; let i = floor(q); let u = q - i;
    let a = spline(u.x); let b = spline(u.y); let da = slope4(u.x); let db = slope4(u.y);
    var o = vec4(0.0);
    for (var y = 0; y < 4; y++) { for (var x = 0; x < 4; x++) {
        let h = cell_at(vec2<i32>(i) + vec2(x - 1, y - 1));
        o += vec4(h * a[x] * b[y], h.x * da[x] * b[y] / d.floor.z, h.x * a[x] * db[y] / d.floor.z);
    } }
    let h = dug(p); o.x += h; o.z += (dug(p + vec2(0.03, 0.0)) - h) / 0.03; o.w += (dug(p + vec2(0.0, 0.03)) - h) / 0.03;
    return o;
}
// sand ripples lie across the swell, fork, and die out by the reef and in the deep; `px` is what a pixel covers
fn ripples(p: vec2<f32>, reef: f32, y: f32, px: f32) -> f32 {
    let bend = vec2(noise3(vec3(p * 0.45, 3.0)), noise3(vec3(p * 0.45, 9.0))) - 0.5;
    let q = p + bend * 0.85;
    let a = q.y * 17.0 + q.x * 2.2 + 2.6 * noise3(vec3(p * 0.21, 1.0));
    let b = q.y * 41.0 - q.x * 9.0 + 5.0 * noise3(vec3(p * 0.8, 2.0));
    let ridge = pow(0.5 + 0.5 * sin(a + 0.55 * sin(a + 0.8)), 1.35);
    let live = (0.35 + 0.65 * noise3(vec3(p * 0.09, 5.0))) * (1.0 - ease(0.02, 0.30, reef)) * mix(1.0, 0.35, ease(-15.0, -30.0, y));
    return (0.040 * (ridge - 0.5) * (1.0 - ease(0.10, 0.30, px)) + 0.006 * sin(b) * (1.0 - ease(0.03, 0.09, px))) * live;
}
// lumps of old coral, holes and knobs, in three sizes
fn lumps(p: vec3<f32>, px: f32) -> f32 {
    let w = p + 0.35 * vec3(noise3(p * 1.1), noise3(p * 1.1 + 7.0), noise3(p * 1.1 + 13.0));
    var h = 0.52 * (noise3(w * 0.62) - 0.5);
    let k = noise3(w * 1.9 + 4.0); h += 0.30 * (abs(k - 0.5) * 2.0 - 0.45);
    if (px < 0.25) { let m = noise3(w * 5.3 + 2.0); h += 0.105 * (1.0 - 2.0 * abs(m - 0.5) - 0.6) * (1.0 - ease(0.10, 0.25, px)); }
    if (px < 0.08) { h += 0.060 * (noise3(w * 14.0) - 0.5) * (1.0 - ease(0.03, 0.08, px)); }
    if (px < 0.03) { h += 0.024 * (noise3(w * 37.0) - 0.5) * (1.0 - ease(0.01, 0.03, px)); }
    return h;
}
struct Out {
    @builtin(position) clip: vec4<f32>,
    @location(0) at: vec3<f32>, @location(1) n: vec3<f32>, @location(2) c: vec3<f32>, @location(3) kind: f32,
    @location(4) own: vec3<f32>, @location(5) tint: vec3<f32>,
    // of an animal: how it looks out at rest, and which way its skin lies, at rest and now
    @location(6) rest: vec3<f32>, @location(7) lie: vec3<f32>, @location(8) lies: vec3<f32>, @location(9) across: f32,
};
struct Laid { p: vec3<f32>, n: vec3<f32>, reef: f32 };
fn laid(xz: vec2<f32>, cell: f32) -> Laid {
    let h = ground(xz);
    var o: Laid; o.reef = h.y;
    o.n = normalize(vec3(-h.z, 1.0, -h.w));
    o.p = vec3(xz.x, h.x + ripples(xz, h.y, h.x, cell), xz.y);
    // the reef is no smooth hill: it is pushed out along its own skin
    let rocky = ease(0.10, 0.55, h.y);
    if (rocky > 0.0) { o.p += o.n * (lumps(o.p, cell * 0.7) + 0.06) * rocky; }
    return o;
}
@vertex fn floor_vs(@location(0) g: vec2<f32>, @builtin(instance_index) level: u32) -> Out {
    let cell = 0.075 * exp2(f32(level));
    let mid = floor(f.eye.xz / (2.0 * cell)) * 2.0;
    // near the rim every other corner slides onto the coarser grid outside
    let rim = max(abs(g.x + mid.x - f.eye.x / cell), abs(g.y + mid.y - f.eye.z / cell)) / 80.0;
    let q = mix(g, floor(g * 0.5) * 2.0, ease(0.72, 0.94, rim));
    let s = laid((q + mid) * cell, cell * (1.0 + ease(0.72, 0.94, rim)));
    var o: Out; o.at = s.p; o.n = s.n; o.c = vec3(s.reef); o.kind = 30.0; o.own = s.p; o.tint = vec3(1.0); o.clip = f.vp * vec4(s.p, 1.0); return o;
}
@vertex fn floor_dark(@location(0) g: vec2<f32>, @builtin(instance_index) level: u32) -> @builtin(position) vec4<f32> {
    let cell = 0.075 * exp2(f32(level));
    let s = laid((g + floor(f.eye.xz / (2.0 * cell)) * 2.0) * cell, cell);
    return f.shade * vec4(s.p - s.n * 0.03, 1.0);
}

// ---------------------------------------------------------------- the skin of the reef
fn spots(p: vec3<f32>, seed: f32) -> vec4<f32> {
    // scattered round patches: how near to the middle of one, and its own luck
    let i = floor(p); var best = vec4(9.0, 0.0, 0.0, 0.0);
    for (var z = -1; z <= 1; z++) { for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
        let c = i + vec3(f32(x), f32(y), f32(z)); let h = vec3(hash3(c + seed), hash3(c + seed + 31.0), hash3(c + seed + 57.0));
        let r = distance(p, c + 0.15 + 0.7 * h) / (0.45 + 0.55 * h.z);
        if (r < best.x) { best = vec4(r, h); }
    } } }
    return best;
}
// RockForge's reef rock (foreplay-reef): turf, crusts of pink algae, sponges in the shade, small corals.
// `a` is own, light, open as its corners have them. Bright soft life of our own sits on top.
// RockForge's look is long: whoever needs it asks once, so that it is in each program one time only.
fn reef_asked(p: vec3<f32>, n: vec3<f32>, a: vec3<f32>, kind: u32, px: f32) -> ReefSkin {
    return reef_look(ReefAt(p, n, vec3(0.0, 1.0, 0.0), a.x, a.y, a.z, kind, 7u, px, 1.0, vec3(0.62, 0.54, 0.41)));
}
fn reef_skin(r: ReefSkin, p: vec3<f32>, n: vec3<f32>, a: vec3<f32>, kind: u32, px: f32) -> Skin {
    var s: Skin; s.thin = 0.0; s.glow = vec3(0.0); s.gloss = 0.018; s.open = a.z * (0.35 + 0.65 * a.y);
    s.n = r.normal; s.rough = r.rough;
    var c = r.albedo * 1.35;
    let grey = dot(c, vec3(0.30, 0.55, 0.15));
    c = max(mix(vec3(grey), c, 1.55), vec3(0.004));
    if (kind == 2u) { s.colour = r.albedo * 1.7; return s; }
    // living crusts in wide patches: coralline pink and violet, sulphur sponge, blue-green film
    let w = p + 0.5 * vec3(noise3(p * 1.7), noise3(p * 1.7 + 9.0), noise3(p * 1.7 + 17.0));
    let u = noise3(w * 0.55 + 3.0); let q2 = noise3(w * 0.71 + 21.0); let edge = 0.10 * (noise3(p * 6.0) - 0.5);
    let grain = mix(1.0, (0.55 + 0.9 * noise3(p * 34.0)) * (0.7 + 0.6 * noise3(p * 11.0)), 1.0 - ease(0.02, 0.10, px));
    let bright = clamp(grey * 2.6 + 0.10, 0.10, 0.75) * grain;
    c = mix(c, vec3(0.78, 0.22, 0.46) * bright, 0.80 * ease(0.56, 0.61, u + edge));
    c = mix(c, vec3(0.42, 0.20, 0.72) * bright, 0.70 * ease(0.65, 0.69, q2 + edge));
    c = mix(c, vec3(0.95, 0.52, 0.06) * bright, 0.85 * ease(0.60, 0.63, 1.0 - u + edge) * ease(0.45, 0.55, q2));
    c = mix(c, vec3(0.08, 0.52, 0.46) * bright, 0.65 * ease(0.62, 0.68, 1.0 - q2 + edge));
    if (px < 0.30 && kind == 0u) {
        let small = noise3(p * 23.0); let mid = noise3(p * 5.0);
        // round colonies where there is light: lime, turquoise, violet, sun yellow, pink
        let k = spots(p * 1.9, 1.0);
        let on = (1.0 - ease(0.36, 0.40, k.x + 0.22 * (mid - 0.5) + 0.05 * (small - 0.5))) * step(0.42, k.y) * ease(0.25, 0.6, a.y) * ease(0.1, 0.5, n.y);
        var q = vec3(0.42, 0.60, 0.05);
        if (k.z > 0.80) { q = vec3(0.03, 0.55, 0.42); } else if (k.z > 0.60) { q = vec3(0.36, 0.13, 0.62); } else if (k.z > 0.40) { q = vec3(0.80, 0.50, 0.04); } else if (k.z > 0.22) { q = vec3(0.85, 0.13, 0.36); }
        let cup = spots(p * 60.0, 5.0); let near = 1.0 - ease(0.004, 0.012, px);
        q *= mix(0.85, 0.45 + 0.85 * ease(0.15, 0.7, cup.x), near) * (0.75 + 0.5 * mid) * (0.7 + 0.5 * ease(0.0, 0.36, k.x));
        c = mix(c, q, on * 0.92);
    }
    s.colour = c; return s;
}
// corals keep the pattern RockForge grew into them and take the bright colour of their colony
fn coral_skin(r: ReefSkin, a: vec3<f32>, kind: u32, tint: vec3<f32>) -> Skin {
    var s: Skin; s.glow = vec3(0.0); s.gloss = 0.025; s.open = a.z * (0.45 + 0.55 * a.y);
    s.thin = select(0.14, 0.60, kind == 13u || kind == 17u);
    let grey = dot(r.albedo, vec3(0.30, 0.55, 0.15));
    s.n = r.normal; s.rough = r.rough;
    s.colour = max(mix(vec3(grey), r.albedo, 0.35) * tint * 2.7, vec3(0.004));
    // living tissue glows a little of its own where the blue light is strong
    s.glow = s.colour * tint * d.dome.rgb * exp(-DOWN * d.dome.w) * 0.05 * a.y;
    return s;
}
fn sand_skin(p: vec3<f32>, n: vec3<f32>, px: f32) -> Skin {
    var s: Skin; s.n = n; s.open = 1.0; s.thin = 0.0; s.glow = vec3(0.0); s.gloss = 0.0; s.rough = 0.8;
    let big = noise3(vec3(p.xz * 0.16, 2.0)); let mid = noise3(vec3(p.xz * 1.7, 4.0));
    var c = mix(vec3(0.66, 0.575, 0.435), vec3(0.76, 0.70, 0.58), big);
    // a thin film of brown algae in the troughs, grey rubble towards the reef
    c = mix(c, vec3(0.40, 0.33, 0.20), 0.45 * ease(0.52, 0.78, mid * 0.5 + big * 0.5));
    if (px < 0.03) {
        let k = 1.0 - ease(0.004, 0.03, px);
        let g = noise3(p * 170.0); let h = noise3(p * 63.0 + 5.0);
        c *= mix(1.0, 0.72 + 0.56 * g, k * 0.75);
        // bits of shell and of red skeletons, a few millimetres each and seldom two alike
        let crumb = 1.0 - ease(0.0015, 0.006, px); let few = ease(0.35, 0.75, mid);
        c = mix(c, vec3(0.86, 0.82, 0.74), 0.55 * crumb * few * ease(0.80, 0.90, noise3(p * vec3(310.0, 260.0, 190.0) + 5.0)));
        c = mix(c, vec3(0.55, 0.30, 0.26), 0.45 * crumb * few * ease(0.82, 0.92, noise3(p * vec3(230.0, 280.0, 340.0) + 40.0)));
        c *= 1.0 + 0.10 * k * (h - 0.5);
    }
    s.colour = c; return s;
}
@fragment fn floor_fs(i: Out) -> @location(0) vec4<f32> {
    let way = normalize(i.at - f.eye.xyz); let far = distance(i.at, f.eye.xyz);
    let px = far * f.size.z / max(abs(dot(way, normalize(i.n))), 0.22);
    let reef = i.c.x + 0.30 * (noise3(i.at * 1.4) - 0.5) + 0.12 * (noise3(i.at * 5.0) - 0.5);
    let rocky = ease(0.24, 0.34, reef);
    var n = normalize(i.n);
    var s: Skin;
    // the small shape: slopes of the same sums, felt over a pixel
    let e = max(px, 0.004);
    let t = normalize(cross(n, vec3(0.0, 0.0, 1.0))); let b = cross(t, n);
    var open = 1.0;
    if (rocky > 0.0 && far < 60.0) {
        let h = lumps(i.at, px);
        let g = vec2(lumps(i.at + t * e, px) - h, lumps(i.at + b * e, px) - h) / e;
        n = normalize(n - (t * g.x + b * g.y) * 1.15 * rocky);
        open = mix(1.0, clamp(0.72 + h * 1.5, 0.18, 1.0), rocky);
    }
    if (rocky < 1.0) {
        let h = ripples(i.at.xz, i.c.x, i.at.y, px); let g = vec2(ripples(i.at.xz + vec2(e, 0.0), i.c.x, i.at.y, px) - h, ripples(i.at.xz + vec2(0.0, e), i.c.x, i.at.y, px) - h) / e;
        let m = normalize(normalize(i.n) - vec3(g.x, 0.0, g.y));
        s = sand_skin(i.at, m, px); s.open = clamp(0.9 + h * 7.0, 0.4, 1.0) * mix(1.0, 0.6, ease(0.05, 0.24, reef));
    }
    if (rocky > 0.0) {
        let a = vec3(0.5, clamp(0.35 + 0.65 * n.y, 0.0, 1.0), open);
        let k = select(0u, 2u, cold(i.at.xz) + 0.4 * (noise3(i.at * 0.7) - 0.5) > 0.5);
        let r = reef_skin(reef_asked(i.at, n, a, k, px), i.at, n, a, k, px);
        if (rocky >= 1.0) { s = r; } else { s.colour = mix(s.colour, r.colour, rocky); s.n = normalize(mix(s.n, r.n, rocky)); s.open = mix(s.open, r.open, rocky); s.gloss = 0.01; }
    }
    return vec4(min(max(lit(s, i.at, way), vec3(0.0)), vec3(40.0)), 1.0);
}

// ---------------------------------------------------------------- things that stand, swim and are carried
struct In { @location(0) p: vec3<f32>, @location(1) n: vec3<f32>, @location(2) c: vec3<f32>, @location(3) kind: f32 };
fn turned(q: vec4<f32>, p: vec3<f32>) -> vec3<f32> { let t = 2.0 * cross(q.xyz, p); return p + q.w * t + cross(q.xyz, t); }
fn put(p: vec3<f32>, n: vec3<f32>, c: vec3<f32>, kind: f32, own: vec3<f32>, tint: vec3<f32>) -> Out {
    var o: Out; o.at = p; o.n = n; o.c = c; o.kind = kind; o.own = own; o.tint = tint; o.clip = f.vp * vec4(p, 1.0); return o;
}
// `rest`: the place on the body at rest in centimetres, lids; `zones`: lips, nose, cheeks, and 1 on the body to 2 on the face, 0 off it
@vertex fn own_vs(i: In, @location(6) rest: vec4<f32>, @location(7) zones: vec4<f32>) -> Out {
    var o = put(i.p, i.n, i.c, i.kind, select(i.p, rest.xyz * 0.01, zones.w > 0.5), vec3(1.0));
    o.rest = zones.xyz; o.lie = vec3(rest.w, zones.w - 1.0, 0.0);
    if (abs(i.kind - 10.0) < 0.5) { o.clip = vec4(0.0, 0.0, -1.0, 1.0); } // the glass of the mask comes later
    return o;
}
@vertex fn glass_vs(i: In) -> Out {
    var o = put(i.p, i.n, i.c, i.kind, i.p, vec3(1.0));
    if (abs(i.kind - 10.0) > 0.5) { o.clip = vec4(0.0, 0.0, -1.0, 1.0); }
    return o;
}
@vertex fn own_dark(i: In) -> @builtin(position) vec4<f32> { return f.shade * vec4(i.p, 1.0); }
// sea fans (53) and plumes (57) give way to the water: `far` is the way from the root to the edge
fn swung(p: vec3<f32>, far: f32, kind: f32, at: vec3<f32>) -> vec3<f32> {
    if (abs(kind - 53.0) > 0.5 && abs(kind - 57.0) > 0.5) { return p; }
    let v = surge(at + p, min(at.y, -1.0)); let b = v * select(0.16, 0.26, kind > 55.0) * far * far;
    let q = p + b; return normalize(q + vec3(0.0, 1e-4, 0.0)) * length(p);
}
@vertex fn piece_vs(i: In, @location(6) at: vec4<f32>, @location(7) q: vec4<f32>, @location(8) tint: vec4<f32>) -> Out {
    return put(at.xyz + swung(turned(q, i.p * at.w), i.c.x, i.kind, at.xyz), turned(q, i.n), i.c, i.kind, i.p * at.w + at.xyz * 0.37, tint.rgb);
}
@vertex fn piece_dark(i: In, @location(6) at: vec4<f32>, @location(7) q: vec4<f32>, @location(8) tint: vec4<f32>) -> @builtin(position) vec4<f32> {
    return f.shade * vec4(at.xyz + swung(turned(q, i.p * at.w), i.c.x, i.kind, at.xyz), 1.0);
}
struct Hung { p: vec3<f32>, n: vec3<f32>, g: vec3<f32> };
fn hang(p0: vec3<f32>, n0: vec3<f32>, g0: vec3<f32>, b: vec4<u32>, w: vec4<f32>, first: u32, size: f32) -> Hung {
    var o: Hung;
    for (var k = 0u; k < 4u; k++) {
        if (w[k] <= 0.0) { continue; }
        let q = bones[first + b[k]];
        o.p += w[k] * (turned(q[0], p0 * size) + q[1].xyz); o.n += w[k] * turned(q[0], n0); o.g += w[k] * turned(q[0], g0);
    }
    return o;
}
@vertex fn beast_vs(i: In, @location(4) b: vec4<u32>, @location(5) w: vec4<f32>, @location(6) who: vec4<f32>, @location(7) tint: vec4<f32>, @location(8) lie: vec4<f32>) -> Out {
    let h = hang(i.p, i.n, lie.xyz, b, w, u32(who.x), who.y);
    var p = h.p; var c = i.c;
    // of a person's eye only the gaze turns; what the lids leave open stays with the skull
    if (i.kind > 99.9 && fract(i.kind) > 0.4) { let q = bones[u32(who.x) + b[1]]; p = turned(q[0], i.p * who.y) + q[1].xyz; c = turned(q[0], i.c); }
    var o = put(p, h.n * who.y, c, i.kind, i.p * who.y, tint.rgb);
    o.rest = i.n; o.lie = lie.xyz; o.lies = h.g; o.across = lie.w; return o;
}
@vertex fn beast_dark(i: In, @location(4) b: vec4<u32>, @location(5) w: vec4<f32>, @location(6) who: vec4<f32>, @location(7) tint: vec4<f32>) -> @builtin(position) vec4<f32> {
    return f.shade * vec4(hang(i.p, i.n, vec3(0.0), b, w, u32(who.x), who.y).p, 1.0);
}
fn suit(p: vec3<f32>) -> vec3<f32> {
    let ink = vec3(0.012, 0.014, 0.022); let x = abs(p.x);
    let arm = ease(0.19, 0.23, x) * step(0.95, p.y);
    // a sweep of colour down the flanks and the arms, a thin lime line beside it
    var e = x - (0.112 + 0.030 * cos((p.y - 0.9) * 6.0)); e = abs(e) - 0.024 * ease(0.15, 0.5, p.y);
    if (arm > 0.5) { e = abs(p.z + 0.02 + 0.03 * sin((x - 0.2) * 7.0)) - 0.020; }
    var c = ink * (1.0 + 0.9 * ease(0.95, 1.3, p.y));
    // seams
    c *= 1.0 - 0.6 * (1.0 - ease(0.0012, 0.003, abs(abs(p.y - 1.0) - 0.17)));
    if (e < 0.0065 && p.y > 0.17) { c = vec3(0.50, 1.0, 0.03); }
    if (e < 0.0 && p.y > 0.17) { c = select(vec3(1.0, 0.035, 0.26), vec3(0.02, 0.62, 1.0), p.y > 0.98); }
    return c;
}
// how wet a coat is: under the sea and a hand above it
fn soaked(p: vec3<f32>) -> f32 { return 1.0 - ease(0.03, 0.16, p.y - sea(p.xz).x + 0.05 * (noise3(p * 14.0) - 0.5)); }
fn lock_skin(i: Out, n: vec3<f32>, way: vec3<f32>, wide: f32) -> Skin {
    var s: Skin; let k = floor(i.kind - 70.0 + 0.02); let along = clamp((i.kind - 70.0 - k) / 0.9, 0.0, 1.0); let wet = soaked(i.at);
    let h = fur_lock(i.across, along, k * 0.137 + 0.05, wet, wide);
    if (h.open < 0.0) { discard; }
    var lie = i.lies - n * dot(i.lies, n); if (dot(lie, lie) < 1e-6) { lie = cross(n, vec3(0.31, 0.17, 0.93)); }
    s.lie = normalize(lie); s.n = normalize(n + cross(n, s.lie) * h.side * 0.75);
    if (dot(s.n, way) > -0.05) { s.n = normalize(s.n - way * (dot(s.n, way) + 0.05)); }
    // light finds its way down to the roots only here and there
    s.open = mix(0.60, 1.0, ease(0.0, 0.5, along)); s.colour = i.c * i.tint * h.shade * mix(0.74, 1.06, ease(0.0, 0.7, along)); s.fur = 1.0 + wet; return s;
}
fn hide_skin(i: Out, n: vec3<f32>, way: vec3<f32>, px: f32) -> Skin {
    var s: Skin; s.open = 1.0; s.thin = 0.05;
    // worked out on the animal at rest, then carried to how it is bent now
    let rest = normalize(i.rest); let g = i.lie - rest * dot(i.lie, rest); let long = length(g);
    let wide = px / max(abs(dot(n, way)), 0.25);
    let t = pelt_touch(u32((i.kind - 3.0) * 20.0 + 0.5), i.own, rest, i.lie, wide);
    var lie = i.lies - n * dot(i.lies, n);
    if (long < 0.05 || dot(lie, lie) < 1e-6) { lie = cross(n, vec3(0.31, 0.17, 0.93)); }
    lie = normalize(lie); let b = cross(n, lie); let own = cross(rest, t.lie);
    // a bird's foot: where a toe turns away, its web keeps the light off it
    if (abs(i.kind - 3.2) < 0.02) { s.open = ease(0.05, 0.60, -dot(n, way)); }
    s.n = normalize(n * dot(t.n, rest) + lie * dot(t.n, t.lie) + b * dot(t.n, own));
    if (dot(s.n, way) > -0.05) { s.n = normalize(s.n - way * (dot(s.n, way) + 0.05)); }
    if (abs(i.kind - 3.45) < 0.02) { s.fur = 1.0 + soaked(i.at); s.open = 0.75; }
    if (i.kind > 3.475 && i.kind < 3.575) { s.slime = 1.0; s.thin = 0.12; }
    s.lie = lie; s.nap = t.nap; s.rough = t.rough.x; s.across = t.rough.y; s.gloss = t.gloss;
    s.colour = mix(i.c * i.tint * t.shade, vec3(0.60, 0.60, 0.57), t.scar) * max(1.0 + t.nap * dot(way, lie), 0.3);
    return s;
}
fn person_skin(i: Out, n: vec3<f32>, way: vec3<f32>, px: f32, ax: vec3<f32>, ay: vec3<f32>, bx: vec3<f32>, by: vec3<f32>, fx: f32, fy: f32) -> Skin {
    var s: Skin; s.open = 1.0; s.thin = 0.12;
    let t = human_touch(i.own * 100.0, vec4(i.rest, i.lie.x), clamp(i.lie.y, 0.0, 1.0), px * 100.0 / max(abs(dot(n, way)), 0.3));
    s.n = human_bent(n, ax, ay, dot(t.fall, bx) + 0.01 * t.fold * fx, dot(t.fall, by) + 0.01 * t.fold * fy);
    s.colour = i.c * vec3(1.32, 0.80, 0.66) * t.shade; s.gloss = t.gloss; s.rough = t.rough; return s;
}
// an eye: `c` is the place in its own frame, `n` its up, a radius long, `lies` its gaze (dive/life.rs, set_eye)
fn eye_light(i: Out, way: vec3<f32>, px: f32) -> vec3<f32> {
    let some = fract(i.kind + 0.05); // a quarter: the nose is on its other side; a half: `c` is only near the surface, in the world's frame
    let k = i32(i.kind - 99.95); let s = EYES[k];
    let ahead = normalize(i.lies); let side = normalize(cross(i.n, ahead)); let high = cross(ahead, side);
    let own = mat3x3(side * select(1.0, -1.0, some > 0.7 || some > 0.2 && some < 0.45), high, ahead); // from its frame to the world
    var p = i.c; if (some > 0.45) { p = eye_met(s, i.c * own, way * own); }
    let w = px / max(length(i.n), 1e-5); // a pixel in radii of the ball, which `n` is as long as
    let out = select(1.34, 1.0, i.at.y > sea(i.at.xz).x); let f0 = select(0.0018, 0.0248, out < 1.1);
    let o = eye_look(s, eyes_t, linear, k, p, way * own, out, w);
    let n = own * o.n; let v = -way;
    // the lids and the brow keep some of the sky away
    let open = 1.0 - 0.55 * eye_ease(0.10, 0.75, p.y) - 0.45 * eye_ease(0.35, 0.95, length(p.xy));
    let sun = sunlit(i.at.y) * shaded(i.at + n * 0.012, 2.0) * mix(1.0, net(i.at, 3.0), select(0.0, 1.0, out > 1.1));
    let above = sky_down(i.at.y); let around = d.light.rgb * exp(DOWN * min(i.at.y, 0.0) * 1.3) * vec3(0.05, 0.10, 0.12);
    let dome = (above * (0.35 + 0.45 * max(n.y, -0.5)) + around) * open * 0.62;
    let a = eye_sun(s, o, d.sun.xyz * own, out);
    let l = lamp(i.at); let white = vec3(1.0, 0.93, 0.82) * l.w; let b = eye_sun(s, o, l.xyz * own, out);
    var c = eye_body(s, o, (sun * a.x * 0.67 + white * b.x * 0.95) + dome * 0.9, sun * a.yzw * 0.67 + white * b.yzw * 0.95 + dome);
    // what the wet front throws back: the sun, the lamp, the sky over it and the water below
    c += min(sun * eye_glint(s, o.n, d.sun.xyz * own, v * own, f0, w) + white * eye_glint(s, o.n, l.xyz * own, v * own, f0, w), vec3(18.0));
    let r = reflect(way, n); let fr = f0 + (1.0 - f0) * pow(1.0 - max(dot(v, n), 0.0), 5.0) * select(0.12, 0.8, out < 1.1);
    c += mix(around * 1.5, above * (0.8 + 0.8 * r.y), eye_ease(-0.08, 0.20, r.y)) * fr * open;
    return c;
}
// Nothing here may `discard`: a card that sorts hidden pixels out by itself could not do so then.
@fragment fn fs(i: Out) -> @location(0) vec4<f32> {
    let ax = dpdx(i.at); let ay = dpdy(i.at); let bx = dpdx(i.own); let by = dpdy(i.own); let fx = dpdx(i.rest.y); let fy = dpdy(i.rest.y);
    let way = normalize(i.at - f.eye.xyz); let far = distance(i.at, f.eye.xyz);
    let px = far * f.size.z;
    var n = normalize(i.n); if (dot(n, way) > 0.0) { n = -n; }
    var s: Skin; s.colour = i.c; s.n = n; s.open = 1.0; s.thin = 0.0; s.glow = vec3(0.0); s.gloss = 0.03; s.rough = 0.45;
    // what grows on rock, coral, oak and iron
    var r: ReefSkin; var on: Skin;
    let grown = i.kind > 10.5 && i.kind < 23.5 || i.kind > 40.0 && i.kind < 69.0;
    if (grown) {
        var p = i.own; var a = i.c; var kind = 0u; var w = px;
        if (i.kind > 40.0) { kind = u32(i.kind - 39.5); w *= 1.4; }
        else if (i.kind < 20.5) { kind = u32(i.kind - 10.5); w *= 1.4; }
        else { a = vec3(0.5, 0.6 + 0.4 * n.y, 1.0); p *= select(1.7, 1.3, i.kind < 21.5); }
        r = reef_asked(p, n, a, kind, w);
        if (i.kind < 40.0) { on = reef_skin(r, p, n, a, kind, w); }
    }
    if (i.kind < 0.5) {                                                                // a person's skin
        s = person_skin(i, n, way, px, ax, ay, bx, by, fx, fy);
    }
    else if (i.kind < 1.5) { s.gloss = 0.05; s.rough = 0.12; }                         // glassy
    else if (i.kind < 2.5) { s.gloss = 0.02; s.rough = 0.5; s.thin = 0.25; }           // hair
    else if (i.kind < 4.5) { s.gloss = 0.0; }
    else if (i.kind < 5.5) { s.gloss = 0.55; s.rough = 0.26; }                         // metal
    else if (i.kind < 6.5) {                                                           // foamed rubber, with a fine weave
        s.gloss = 0.018; s.rough = 0.62; s.colour *= 0.86 + 0.28 * noise3(i.own * 420.0) * (1.0 - ease(0.001, 0.004, px)) + 0.0;
    }
    else if (i.kind < 7.5) { s.glow = i.c; s.colour = vec3(0.02); }                    // shines by itself
    else if (i.kind < 8.5) {                                                           // gold: the sea never dulls it
        s.colour = i.c * 0.35; s.gloss = 0.8; s.rough = 0.24; s.glow = i.c * sky_down(i.at.y) * 0.30 * (0.5 + 0.5 * n.y);
    }
    else if (i.kind < 9.5) {                                                           // clear fin blade
        s.thin = 0.75; s.gloss = 0.05; s.rough = 0.18;
    }
    else if (i.kind < 20.5) {                                                          // rocks and corals of the reef
        s = on; s.colour *= i.tint;
    }
    else if (i.kind < 21.5) {                                                          // old oak, eaten by worms, crusted
        let g = noise3(i.own * vec3(3.0, 60.0, 60.0)) * 0.5 + 0.5 * noise3(i.own * vec3(1.0, 17.0, 17.0));
        s.colour = mix(vec3(0.085, 0.055, 0.032), vec3(0.22, 0.16, 0.095), g) * (0.6 + 0.6 * i.c.x);
        s.colour = mix(s.colour, on.colour, ease(0.46, 0.60, noise3(i.own * 1.1 + 6.0) + 0.22 * n.y + 0.10 * (noise3(i.own * 8.0) - 0.5)));
        s.gloss = 0.01; s.rough = 0.75;
    }
    else if (i.kind > 40.0) {                                                          // RockForge's corals
        s = coral_skin(r, i.c, u32(i.kind - 39.5), i.tint);
    }
    else if (i.kind > 23.5) {                                                          // the diver: skin, or the suit where it reaches
        let bare = (i.kind - 24.5) * 0.1; // metres past its edge at neck and wrists
        if (bare > 0.0) {
            s = person_skin(i, n, way, px, ax, ay, bx, by, fx, fy);
            s.colour *= 0.45 + 0.55 * ease(0.0, 0.006, bare); s.open *= 0.5 + 0.5 * ease(0.0, 0.010, bare); // the edge lies on it
        } else {
            s.colour = suit(i.own); s.gloss = 0.018; s.rough = 0.55;
            // a rolled hem: a lime line between two of ink
            let hem = ease(-0.0125, -0.0115, bare);
            s.colour = mix(s.colour, mix(vec3(0.012, 0.014, 0.022), vec3(0.50, 1.0, 0.03), ease(-0.0095, -0.0088, bare) * (1.0 - ease(-0.0062, -0.0055, bare))), hem);
            s.colour *= 0.88 + 0.24 * noise3(i.own * 900.0) * (1.0 - ease(0.0006, 0.003, px));
        }
    }
    else {                                                                             // iron and bronze under a crust
        let rust = noise3(i.own * 11.0);
        s.colour = mix(mix(vec3(0.20, 0.075, 0.03), vec3(0.42, 0.17, 0.05), rust) * i.c * 2.0, on.colour, ease(0.44, 0.62, noise3(i.own * 1.6 + 2.0) + 0.15 * n.y));
        s.gloss = 0.02; s.rough = 0.8;
    }
    return vec4(min(max(lit(s, i.at, way), vec3(0.0)), vec3(40.0)), 1.0);
}

// animals, and the diver's hair and eyes
fn alive(i: Out) -> vec3<f32> {
    let way = normalize(i.at - f.eye.xyz); let px = distance(i.at, f.eye.xyz) * f.size.z;
    if (i.kind > 99.9) { return eye_light(i, way, px); }
    var n = normalize(i.n); if (dot(n, way) > 0.0) { n = -n; }
    var s: Skin; s.colour = i.c; s.n = n; s.open = 1.0; s.glow = vec3(0.0); s.gloss = 0.02; s.rough = 0.5; s.thin = 0.25; // hair
    if (i.kind > 2.5) { s = hide_skin(i, n, way, px); }
    return lit(s, i.at, way);
}
@fragment fn beast_fs(i: Out) -> @location(0) vec4<f32> { return vec4(min(max(alive(i), vec3(0.0)), vec3(40.0)), 1.0); }
// one with locks of fur
@fragment fn furry_fs(i: Out) -> @location(0) vec4<f32> {
    let wide = fwidth(i.across); var c: vec3<f32>;
    if (i.kind > 69.0 && i.kind < 99.0) {
        let way = normalize(i.at - f.eye.xyz); var n = normalize(i.n); if (dot(n, way) > 0.0) { n = -n; }
        c = lit(lock_skin(i, n, way, wide), i.at, way);
    } else { c = alive(i); }
    return vec4(min(max(c, vec3(0.0)), vec3(40.0)), 1.0);
}

// plants of the sea (foreplay-seaflora): they bend with the surge and with whoever swims by
struct Leaf {
    @builtin(position) clip: vec4<f32>,
    @location(0) at: vec3<f32>, @location(1) n: vec3<f32>, @location(2) c: vec4<f32>, @location(3) look: vec4<f32>, @location(4) @interpolate(flat) light: f32,
};
fn yawed(v: vec3<f32>, a: f32) -> vec3<f32> { let c = cos(a); let s = sin(a); return vec3(c * v.x + s * v.z, v.y, c * v.z - s * v.x); }
fn leant(v: vec3<f32>, up: vec3<f32>, way: f32) -> vec3<f32> {
    let axis = vec3(up.z, 0.0, -up.x); let s = length(axis);
    if (s < 1e-3) { return v; }
    return sea_turn(v, axis / s, way * atan2(s, up.y));
}
fn rooted(p: vec3<f32>, n: vec3<f32>, look: vec4<f32>, sway: vec4<f32>, hold: vec4<f32>, own: vec4<f32>, more: vec4<f32>, up: vec3<f32>) -> SeaMoved {
    // every tuft feels its own gusts
    let gust = 0.7 + 0.6 * noise3(vec3(own.xz * 0.7 - d.light.w * 0.25, 1.0));
    let deep = min(own.y, -1.0);
    // tall ones feel the water where each part of them is
    let v = surge(own.xyz + vec3(0.0, max(0.15, p.y * more.x * 0.8), 0.0), deep) * gust;
    var w: SeaWater;
    w.velocity = yawed(leant(v, up, -1.0), -own.w); w.acceleration = vec3(0.0); w.lift = 0.0; w.time = d.light.w + more.y * 9.0;
    let m = sea_sway(p, n, look, sway, hold, w);
    var at = own.xyz + leant(yawed(m.position * more.x, own.w), up, 1.0);
    // what floats rides the swell where it lies, not where its plant stands
    let top = sea(at.xz).x; at.y += top * look.w;
    var to = leant(yawed(m.normal, own.w), up, 1.0);
    // in the air nothing holds a blade up: it falls flat on the water
    let out = max(at.y - top - 0.02, 0.0);
    if (out > 0.0) {
        at.y = top + 0.02 + 0.07 * (1.0 - exp(-out * 3.0));
        to = normalize(mix(to, vec3(0.0, select(-1.0, 1.0, to.y >= 0.0), 0.0), 0.8 * ease(0.0, 0.10, out)));
    }
    return SeaMoved(at, to);
}
@vertex fn plant_vs(@location(0) p: vec3<f32>, @location(1) n: vec3<f32>, @location(2) c: vec4<f32>, @location(3) look: vec4<f32>, @location(4) sway: vec4<f32>, @location(5) hold: vec4<f32>, @location(6) own: vec4<f32>, @location(7) more: vec4<f32>, @location(8) up: vec4<f32>) -> Leaf {
    let m = rooted(p, n, look, sway, hold, own, more, up.xyz);
    return Leaf(f.vp * vec4(m.position, 1.0), m.position, m.normal, c, look, more.z);
}
@vertex fn plant_dark(@location(0) p: vec3<f32>, @location(1) n: vec3<f32>, @location(2) c: vec4<f32>, @location(3) look: vec4<f32>, @location(4) sway: vec4<f32>, @location(5) hold: vec4<f32>, @location(6) own: vec4<f32>, @location(7) more: vec4<f32>, @location(8) up: vec4<f32>) -> @builtin(position) vec4<f32> {
    return f.shade * vec4(rooted(p, n, look, sway, hold, own, more, up.xyz).position, 1.0);
}
// leaves between the camera and the diver, who is the first of `push`: 1 where they hide them
fn in_the_way(at: vec3<f32>) -> f32 {
    let to = d.push[0].xyz - f.eye.xyz; let far = length(to);
    if (far < 1.0) { return 0.0; }
    let t = dot(at - f.eye.xyz, to) / far;
    let wide = mix(0.30, 0.95, clamp(t / far, 0.0, 1.0));
    return (1.0 - ease(0.55, 1.0, distance(at, f.eye.xyz + to / far * t) / wide)) * (1.0 - ease(far - 0.7, far - 0.3, t)) * step(0.0, t);
}
@fragment fn plant_fs(i: Leaf) -> @location(0) vec4<f32> {
    // thinned out grain by grain, so that those behind still show in the right order
    if (in_the_way(i.at) * 0.93 > fract(52.9829189 * fract(dot(floor(i.clip.xy), vec2(0.06711056, 0.00583715))))) { discard; }
    let way = normalize(i.at - f.eye.xyz);
    var n = normalize(i.n); if (dot(n, way) > 0.0) { n = -n; }
    let k = sea_skin(i.look, i.c, n, i.at);
    let shade = shaded(i.at + n * 0.02, 2.2); let y = min(i.at.y, 0.0);
    let sun = sunlit(y) * net(i.at, max(log2(distance(i.at, f.eye.xyz) * f.size.z * 250.0), 0.0));
    let around = d.light.rgb * exp(DOWN * y * 1.3) * vec3(0.05, 0.10, 0.12);
    var c = sea_light(k, -way, d.sun.xyz, sun * 0.95, shade, sky_down(y) * 0.72 + around, around + sunlit(y) * vec3(0.10, 0.095, 0.075)) * i.light;
    let l = lamp(i.at);
    c += k.color * vec3(1.0, 0.93, 0.82) * l.w * (max(dot(k.normal, l.xyz), 0.0) + 0.5 * k.thin);
    return vec4(min(max(c, vec3(0.0)), vec3(40.0)), 1.0);
}
// the glass of the diver's mask: clear, with the sky and the sun on it
@fragment fn glass_fs(i: Out) -> @location(0) vec4<f32> {
    let way = normalize(i.at - f.eye.xyz); var n = normalize(i.n); if (dot(n, way) > 0.0) { n = -n; }
    let m = reflect(way, n); let fr = 0.06 + 0.94 * pow(1.0 - max(-dot(way, n), 0.0), 4.0);
    let up = ease(-0.2, 0.9, m.y);
    let c = sky_down(i.at.y) * (0.10 + 1.1 * up) * fr + sunlit(i.at.y) * pow(max(dot(m, d.sun.xyz), 0.0), 220.0) * 2.0 * shaded(i.at, 1.0) + vec3(1.0) * pow(max(dot(m, lamp(i.at).xyz), 0.0), 60.0) * lamp(i.at).w * 0.4;
    return vec4(c, 0.10 + 0.5 * fr);
}

// jellies: clear bodies that take light in and hand it on. What the kind has over 10 is how much a place holds back
@fragment fn jelly_fs(i: Out) -> @location(0) vec4<f32> {
    let way = normalize(i.at - f.eye.xyz); let far = distance(i.at, f.eye.xyz);
    var n = normalize(i.n); if (dot(n, way) > 0.0) { n = -n; }
    let stop = clamp((i.kind - 10.0) / 0.45, 0.0, 1.0);
    let c = max(-dot(way, n), 0.03);
    // along the rim one looks through more of it
    let a = clamp(1.0 - pow(1.0 - clamp(stop, 0.0, 0.97), 0.55 + 0.45 / c), 0.0, 1.0);
    let sun = sunlit(i.at.y) * net(i.at, 0.5) * mix(0.3, 1.0, shaded(i.at, 2.0)); let sky = sky_down(i.at.y);
    let through = pow(max(dot(way, d.sun.xyz), 0.0), 3.0);
    let l = lamp(i.at);
    let glow = sun * (0.24 + 0.55 * through) + sky * 0.55 + vec3(1.0, 0.93, 0.82) * l.w * 0.8;
    let fr = 0.02 + 0.30 * pow(1.0 - c, 4.0); let m = reflect(way, n);
    let shine = sky * fr * (0.2 + 0.8 * max(m.y, 0.0)) + sun * pow(max(dot(m, d.sun.xyz), 0.0), 60.0) * 0.10;
    let v = veil(f.eye.xyz, way, far);
    let o = i.c * i.tint * glow * a + shine;
    return vec4(min(o * v.left + v.c * a, vec3(40.0)), a);
}

// ---------------------------------------------------------------- the surface
struct Top { @builtin(position) clip: vec4<f32>, @location(0) at: vec3<f32> };
@vertex fn top_vs(@location(0) g: vec2<f32>, @builtin(instance_index) level: u32) -> Top {
    let cell = 0.22 * exp2(f32(level));
    let mid = floor(f.eye.xz / (2.0 * cell)) * 2.0;
    let rim = max(abs(g.x + mid.x - f.eye.x / cell), abs(g.y + mid.y - f.eye.z / cell)) / 80.0;
    let q = (mix(g, floor(g * 0.5) * 2.0, ease(0.72, 0.94, rim)) + mid) * cell;
    var o: Top; o.at = vec3(q.x, sea(q).x, q.y); o.clip = f.vp * vec4(o.at, 1.0); return o;
}
fn chop(p: vec2<f32>, far: f32, oil: f32) -> vec3<f32> {
    let t = d.light.w; let s = sea(p).yz;
    let a = textureSample(slope_t, linear, p * 0.125 + vec2(t * 0.020, t * 0.031)).rg;
    let b = textureSample(slope_t, linear, p.yx * vec2(0.41, -0.41) + vec2(-t * 0.05, t * 0.043)).rg;
    let g = s * 1.2 + (a * 0.075 + vec2(-b.y, b.x) * 0.045) * (1.0 - 0.9 * oil) / (1.0 + far * 0.010); // oil takes the small ripples off the sea
    return normalize(vec3(-g.x, 1.0, -g.y));
}
// oil on the surface: what it mirrors, and how much of it is there; it lies in streaks and tongues, not in circles
fn film(p: vec2<f32>, facing: f32) -> vec4<f32> {
    if (d.film_at.w < 0.5 || distance(p, d.film_at.xy) > d.film_at.z + 0.6) { return vec4(0.0); }
    var all = d.film; let t = d.light.w * 0.03;
    let a = vec2(noise3(vec3(p * 1.3, t)), noise3(vec3(p * 1.3 + 37.0, t))) - 0.5;
    let b = vec2(noise3(vec3(p * 5.1 + a * 3.0, t * 2.0)), noise3(vec3(p * 5.1 + 71.0 + a * 3.0, t * 2.0))) - 0.5;
    let c = vec2(noise3(vec3(p * 19.0 + b * 4.0, t * 4.0)), noise3(vec3(p * 19.0 + 13.0 + b * 4.0, t * 4.0))) - 0.5;
    let wide = min(d.film_at.z, 1.2);
    // drawn out thin here, gathered there
    let thin = exp2(clamp((a.x + a.y) * 5.0 + (b.x - b.y) * 4.0 + c.x * 1.5, -4.0, 1.5) - 1.0);
    for (var k = 0; k < 32; k++) { all[k].w *= thin; }
    let s = ombre_sheen(&all, p + (a * 0.9 + b * 0.30 + c * 0.05) * wide, facing);
    // its colours a little stronger than they are, for a screen shows less between dark and light than an eye sees
    let grey = dot(s.rgb, vec3(0.3333)); return vec4(max(grey * 1.3 + (s.rgb - grey) * 5.0, vec3(0.0)), s.a);
}
// from below: all of the sky squeezed into a round window, and round it the reef and the deep, mirrored
@fragment fn top_under(i: Top) -> @location(0) vec4<f32> {
    let way = normalize(i.at - f.eye.xyz); let far = distance(i.at, f.eye.xyz);
    let n = -chop(i.at.xz, far, film(i.at.xz, clamp(way.y, 0.02, 1.0)).a);
    let back = reflect(way, n);
    let v = veil(i.at, normalize(vec3(back.x, min(back.y, -0.04), back.z)), 60.0);
    var c = v.c;
    let out = refract(way, n, 1.333);
    if (dot(out, out) > 0.0) {
        let k = 0.02 + 0.98 * pow(1.0 - max(dot(out, -n), 0.0), 5.0);
        let air = min(sky(normalize(vec3(out.x, max(out.y, 0.03), out.z))), vec3(14.0));
        // the sun itself, broken into sparks by the chop
        let s = max(dot(out, f.sun.xyz), 0.0);
        c = mix(air * vec3(0.72, 0.96, 1.0) * 1.25 + d.light.rgb * (pow(s, 900.0) * 9.0 + pow(s, 60.0) * 0.32), c, k);
    }
    return vec4(min(max(c, vec3(0.0)), vec3(40.0)), 1.0);
}
@fragment fn top_over(i: Top) -> @location(0) vec4<f32> {
    let way = normalize(i.at - f.eye.xyz); let far = distance(i.at, f.eye.xyz);
    let oil = film(i.at.xz, clamp(-way.y, 0.02, 1.0));
    let n = chop(i.at.xz, far, oil.a);
    let c = max(-dot(way, n), 0.02);
    let bare = mix(0.02 + 0.98 * pow(1.0 - c, 5.0), 0.02 + 0.5 * pow(1.0 - c, 3.0), ease(30.0, 300.0, far));
    let fr = mix(vec3(bare), oil.rgb, oil.a);
    let bent = refract(way, n, 1.0 / 1.333);
    let q = f.vp * vec4(i.at + bent * 0.8, 1.0);
    // where that is off the picture it bends less and less, down to nothing at the edge, and draws nothing out more than twice as long
    let here = i.clip.xy / f.size.xy; let off = q.xy / q.w * vec2(0.5, -0.5) + 0.5 - here;
    let room = max(0.5 * select(here, 1.0 - here, off > vec2(0.0)), vec2(1e-4));
    let uv = clamp(here + sign(off) * room * (1.0 - exp(-abs(off) / room)), vec2(0.0), vec2(0.9999));
    var spx = vec2<i32>(uv * f.size.xy); var z = textureLoad(depth_t, spx, 0);
    if (z > i.clip.z) { spx = vec2<i32>(i.clip.xy); z = textureLoad(depth_t, spx, 0); }
    let w = f.back * vec4((vec2<f32>(spx) + 0.5) / f.size.xy * vec2(2.0, -2.0) + vec2(-1.0, 1.0), max(z, 1e-6), 1.0);
    let deep = select(60.0, distance(w.xyz / w.w, i.at), z > 1e-6);
    let v = veil(i.at, bent, deep);
    var o = (v.c + textureLoad(scene_t, spx, 0).rgb * v.left) * (1.0 - fr);
    let m = reflect(way, n);
    var back = min(sky(normalize(vec3(m.x, max(m.y, 0.03), m.z))), vec3(12.0));
    if (far < 40.0) {
        // what floats on it is mirrored too, as far as the picture shows it
        var t = 0.03 + 0.004 * far; let up = normalize(vec3(m.x, max(m.y, 0.02), m.z));
        for (var k = 0; k < 18; k++) {
            let p = i.at + up * t; let g = f.vp * vec4(p, 1.0); let u = g.xy / g.w * vec2(0.5, -0.5) + 0.5;
            if (g.w <= 0.0 || any(u < vec2(0.0)) || any(u >= vec2(1.0))) { break; }
            let pix = vec2<i32>(u * f.size.xy); let there = textureLoad(depth_t, pix, 0);
            if (there > g.z / g.w) {
                let e = f.back * vec4(u * vec2(2.0, -2.0) + vec2(-1.0, 1.0), there, 1.0); let at = e.xyz / e.w;
                if (at.y > i.at.y - 0.02 && distance(at, p) < 0.10 + 0.5 * t) { back = mix(back, textureLoad(scene_t, pix, 0).rgb, ease(40.0, 25.0, far)); break; }
            }
            t *= 1.32;
        }
    }
    o += back * fr;
    let h = normalize(f.sun.xyz - way); let nh = max(dot(n, h), 0.0); let a = 0.0022;
    o += min(f.sun_c.rgb * a / (PI * pow(nh * nh * (a - 1.0) + 1.0, 2.0)) * 0.02, vec3(30.0));
    return vec4(min(max(haze(o, way, far), vec3(0.0)), vec3(40.0)), 1.0);
}

// ---------------------------------------------------------------- the water between
struct Full { @builtin(position) clip: vec4<f32>, @location(0) uv: vec2<f32>, @location(1) @interpolate(flat) part: u32 };
@vertex fn full(@builtin(vertex_index) i: u32, @builtin(instance_index) part: u32) -> Full {
    let p = vec2(f32((i << 1u) & 2u), f32(i & 2u));
    var o: Full; o.clip = vec4(p * vec2(2.0, -2.0) + vec2(-1.0, 1.0), 0.0, 1.0); o.uv = p; o.part = part; return o;
}
fn metres_at(px: vec2<i32>, uv: vec2<f32>) -> vec4<f32> {
    let z = textureLoad(depth_t, clamp(px, vec2(0), vec2<i32>(f.size.xy) - 1), 0);
    let w = f.back * vec4(uv * vec2(2.0, -2.0) + vec2(-1.0, 1.0), max(z, 1e-6), 1.0);
    let ray = w.xyz / w.w - f.eye.xyz;
    return vec4(normalize(ray), select(90.0, min(length(ray), 90.0), z > 1e-6));
}
// at half size: how uneven the light along the way is (it comes down in curtains, and rocks cut it off), and the lamp's beam
@fragment fn shafts(i: Full) -> @location(0) vec4<f32> {
    let r = metres_at(vec2<i32>(i.clip.xy) * 2, i.uv); let way = r.xyz; let far = r.w;
    let n = 28; let reach = min(far, 34.0);
    let dither = fract(52.9829189 * fract(dot(i.clip.xy, vec2(0.06711056, 0.00583715))));
    var got = 0.0; var could = 0.0; var beam = vec3(0.0);
    for (var k = 0; k < n; k++) {
        let u = (f32(k) + dither) / f32(n); let t = reach * u * u; let dt = reach * 2.0 * u / f32(n);
        let p = f.eye.xyz + way * t;
        let weight = exp(-0.075 * t + 0.05 * way.y * t) * dt;
        could += weight;
        if (p.y < 0.4) {
            let c = net(p, 2.6 + t * 0.10);
            let q = f.shade * vec4(p, 1.0); let uv = q.xy * vec2(0.5, -0.5) + 0.5;
            var s = 1.0;
            if (q.z > 0.01 && q.z < 1.0 && all(uv > vec2(0.0)) && all(uv < vec2(1.0))) { s = textureSampleCompareLevel(shade_t, shade_s, uv, q.z + 0.001); }
            got += weight * mix(1.0, c * c * 0.75 + c * 0.25, 0.80) * mix(0.16, 1.0, s);
        }
        if (d.lamp.w > 0.0) { beam += lamp(p).w * exp(-take() * t) * dt; }
    }
    return vec4(min(beam, vec3(20.0)), min(got / max(could, 1e-4), 6.0));
}
@group(3) @binding(0) var shafts_t: texture_2d<f32>;
@fragment fn between(i: Full) -> @location(0) vec4<f32> {
    let px = vec2<i32>(i.clip.xy);
    let r = metres_at(px, i.uv);
    // the way through the water is cut where a cloud of blood lies: this is one part of it, the farthest first
    let many = u32(d.cuts.w);
    var from_ = 0.0; if (i.part < many) { from_ = min(d.cuts[i.part], r.w); }
    var to = r.w; if (i.part > 0u) { to = min(d.cuts[i.part - 1u], r.w); }
    let v = veil(f.eye.xyz + r.xyz * from_, r.xyz, to - from_);
    // smoothed, but not across edges
    var got = vec4(0.0); var all_w = 0.0; let top = vec2<i32>(textureDimensions(shafts_t)) - 1;
    // one way through all of them: what lies along it is as far as its depth is small
    let w1 = f.back * vec4(i.uv * vec2(2.0, -2.0) + vec2(-1.0, 1.0), 0.01, 1.0); let near = length(w1.xyz / w1.w - f.eye.xyz) * 0.01; let rim = vec2<i32>(f.size.xy) - 1;
    for (var y = -2; y <= 2; y++) { for (var x = -2; x <= 2; x++) {
        let h = clamp(px / 2 + vec2(x, y), vec2(0), top);
        let z = min(near / max(textureLoad(depth_t, clamp(h * 2, vec2(0), rim), 0), 1e-6), 90.0);
        let w = exp(-abs(z - r.w) * 6.0 / (0.4 + r.w)) / (1.0 + 0.35 * f32(x * x + y * y)) + 1e-4;
        got += textureLoad(shafts_t, h, 0) * w; all_w += w;
    } }
    got /= all_w;
    let toward = ease(-0.35, 0.95, dot(r.xyz, d.sun.xyz));
    var c = v.c * mix(1.0, got.a, 0.40 + 0.35 * toward) + got.rgb * vec3(0.030, 0.034, 0.032) * step(f32(many), f32(i.part));
    c += textureLoad(scene_t, px, 0).rgb * v.left;
    return vec4(min(max(c, vec3(0.0)), vec3(40.0)), 1.0);
}

// ---------------------------------------------------------------- dust, bubbles, sand
struct Mote { @builtin(position) clip: vec4<f32>, @location(0) q: vec2<f32>, @location(1) c: vec4<f32>, @location(2) kind: f32, @location(3) at: vec3<f32> };
fn corner(i: u32) -> vec2<f32> { return array<vec2<f32>, 6>(vec2(-1., -1.), vec2(1., -1.), vec2(-1., 1.), vec2(-1., 1.), vec2(1., -1.), vec2(1., 1.))[i]; }
fn sheet_at(p: vec3<f32>, q: vec2<f32>, r: f32) -> vec4<f32> {
    let way = normalize(p - f.eye.xyz); let x = normalize(cross(way, vec3(0.0, 1.0, 0.001))); let y = cross(x, way);
    return f.vp * vec4(p + (x * q.x + y * q.y) * r, 1.0);
}
@vertex fn dust_vs(@builtin(vertex_index) v: u32, @builtin(instance_index) k: u32) -> Mote {
    let box_ = 13.0; let t = d.light.w;
    let h = vec3(hash1(k * 3u), hash1(k * 3u + 1u), hash1(k * 3u + 2u));
    let drift = vec3(0.10 * t, -0.012 * t * (0.4 + h.x), 0.02 * t) + 0.06 * vec3(sin(t * 0.5 + h.x * 40.0), sin(t * 0.4 + h.y * 40.0), cos(t * 0.45 + h.z * 40.0)) + vec3(0.0, 0.0, 0.42 * sin(t * -0.82 + 0.3));
    let p = f.eye.xyz + (fract(h + (drift - f.eye.xyz) / box_) - 0.5) * box_;
    let far = distance(p, f.eye.xyz);
    let own = 0.0011 + 0.0030 * pow(hash1(k + 9000u), 5.0);
    // out of focus close to the eye
    let r = max(own, far * f.size.z * 0.75) + 0.010 * max(0.55 - far, 0.0);
    var o: Mote; o.q = corner(v); o.at = p; o.kind = 0.0;
    let faint = min(own * own / (r * r), 1.0) * ease(6.4, 3.2, far) * ease(0.10, 0.35, far) * step(p.y, 0.0);
    let l = lamp(p);
    let c = (sunlit(p.y) * net(p, 0.5) * 0.34 * aim(dot(normalize(p - f.eye.xyz), d.sun.xyz)) + sky_down(p.y) * 0.25 + vec3(1.0, 0.95, 0.88) * l.w * 0.6) * exp(-take() * far);
    o.c = vec4(c * faint, faint * 0.3);
    o.clip = sheet_at(p, o.q, r); return o;
}
@vertex fn mote_vs(@builtin(vertex_index) v: u32, @location(0) at: vec4<f32>, @location(1) more: vec4<f32>) -> Mote {
    // more: kind, strength, luck, stretch
    var o: Mote; o.q = corner(v); o.at = at.xyz; o.kind = more.x + 1.0; o.c = vec4(more.yzw, distance(at.xyz, f.eye.xyz));
    o.clip = sheet_at(at.xyz, o.q * vec2(1.0, 1.0 - 0.35 * more.w), at.w);
    if (more.x > 3.5) { let to = normalize(at.xyz - f.eye.xyz); let x = normalize(cross(to, vec3(0.0, 1.0, 0.001))); o.at = at.xyz + (x * o.q.x + cross(x, to) * o.q.y) * at.w; }
    // foam lies on the sea
    if (more.x == 3.0) { o.at = at.xyz + vec3(o.q.x, 0.0, o.q.y) * at.w; o.clip = f.vp * vec4(o.at, 1.0); }
    return o;
}
@fragment fn mote_fs(i: Mote) -> @location(0) vec4<f32> {
    let r2 = dot(i.q, i.q); if (r2 > 1.0) { discard; }
    if (i.kind < 0.5) { return i.c * ease(1.0, 0.2, r2); }
    let far = i.c.w; let way = normalize(i.at - f.eye.xyz); let left = exp(-take() * far);
    let x = normalize(cross(way, vec3(0.0, 1.0, 0.001))); let y = cross(x, way);
    if (i.kind < 1.5) {
        // a bubble: a clear ball that mirrors at its rim, bright on top, dark below
        let n = normalize(x * i.q.x + y * i.q.y - way * sqrt(1.0 - r2));
        let rim = pow(sqrt(r2), 5.0); let m = reflect(way, n);
        let up = ease(-0.1, 0.9, m.y);
        let s = pow(max(dot(m, d.sun.xyz), 0.0), 40.0);
        let c = sky_down(i.at.y) * (0.10 + 1.25 * up) * (0.22 + 0.78 * rim) + sunlit(i.at.y) * (s * 1.6 + 0.16 * rim * up) + vec3(1.0) * lamp(i.at).w * (0.25 * rim + 0.6 * s);
        let a = (0.14 + 0.62 * rim) * i.c.x;
        return vec4(c * left * i.c.x, a * left.g);
    }
    if (i.kind > 4.5) {
        // fine bubbles, white where they are many
        let torn = noise3(vec3(i.q * 2.6 + i.c.y * 50.0, i.c.y * 11.0 + d.light.w * 0.5)) * 0.5 + noise3(vec3(i.q * 9.0 + i.c.y * 90.0, d.light.w)) * 0.5;
        let a = i.c.x * ease(1.0, 0.05, r2 + 0.9 * (0.55 - torn)) * (0.25 + 1.3 * torn * torn) * ease(0.15, 0.6, far) * ease(-0.02, -0.55, i.at.y - sea(i.at.xz).x);
        let l = sunlit(i.at.y) * (0.55 + 0.25 * net(i.at, 1.0)) + sky_down(i.at.y) * 0.8;
        let v = veil(f.eye.xyz, way, far);
        return vec4((l * vec3(0.72, 0.90, 0.95) * v.left + v.c) * a, a);
    }
    if (i.kind > 2.5) {
        // white water in the air, and foam on the sea
        let torn = noise3(vec3(i.q * 2.3 + i.c.y * 50.0, i.c.y * 11.0)) * 0.55 + noise3(vec3(i.q * 7.0 + i.c.y * 90.0, 3.0)) * 0.45;
        let foam = step(3.5, i.kind);
        let body = mix(ease(1.0, 0.1, r2 + 0.7 * (0.5 - torn)), ease(0.46, 0.88, torn + 0.35 * (0.6 - r2)) * ease(1.0, 0.6, r2), foam);
        let glow = pow(max(dot(way, d.sun.xyz), 0.0), 6.0) * (1.0 - foam);
        let c = vec3(0.93, 0.97, 1.0) * (sunlit(0.0) * (0.34 + 0.8 * glow) + sky_down(0.0) * 0.75);
        let a = i.c.x * body;
        return vec4(c * a, a);
    }
    // clouds of sand
    let puff = noise3(vec3(i.q * 1.7 + i.c.y * 40.0, i.c.y * 9.0 + d.light.w * 0.12)) * 0.6 + noise3(vec3(i.q * 4.6 + i.c.y * 70.0, d.light.w * 0.2)) * 0.4;
    let a = i.c.x * ease(1.0, 0.0, r2 + 0.9 * (0.5 - puff)) * ease(0.15, 0.6, far);
    let base = vec3(0.62, 0.54, 0.41);
    let l = sunlit(i.at.y) * net(i.at, 1.0) * 0.42 + sky_down(i.at.y) * 0.6 + vec3(1.0, 0.93, 0.82) * lamp(i.at).w;
    let v = veil(f.eye.xyz, way, far);
    return vec4((base * l * v.left + v.c) * a, a);
}
