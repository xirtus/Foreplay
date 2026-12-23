// SPDX-License-Identifier: MPL-2.0
// Giants on a wet quay, live: one sun with soft shadows, sky light, a mirrored picture for water
// and puddles, haze, a film curve. Needs nothing beyond WebGPU's default limits.

// which hide a triangle has is the same all over it, so slopes may be read inside the switch
diagnostic(off, derivative_uniformity);

struct Globals {
    vp: mat4x4f, inv: mat4x4f, sun_vp: mat4x4f,
    eye: vec4f,      // and the time
    sun: vec4f,      // and 1 in the mirrored picture
    glow: vec4f,     // gills 0 to 1, pixels across, pixels up, sun map size
};
@group(0) @binding(0) var<uniform> g: Globals;
@group(0) @binding(1) var<storage, read> moves: array<mat3x4f>;
@group(0) @binding(2) var sun_map: texture_depth_2d;
@group(0) @binding(3) var cmp: sampler_comparison;
@group(0) @binding(4) var mirror: texture_2d<f32>;
@group(0) @binding(5) var smooth_s: sampler;

const SUN_COL: vec3f = vec3f(6.4, 4.7, 3.1);
const EDGE: f32 = -62.0;

fn h3(p: vec3i) -> f32 {
    var h = (bitcast<u32>(p.x) * 0x8da6b343u) ^ (bitcast<u32>(p.y) * 0xd8163841u) ^ (bitcast<u32>(p.z) * 0xcb1ab31fu);
    h ^= h >> 13u; h *= 0x5bd1e995u; h ^= h >> 15u;
    return f32(h & 0xffffffu) / 16777215.0;
}
fn vnoise(p: vec3f) -> f32 {
    let c = vec3i(floor(p)); let t = fract(p); let f = t * t * (3.0 - 2.0 * t);
    let a = mix(mix(h3(c), h3(c + vec3i(1, 0, 0)), f.x), mix(h3(c + vec3i(0, 1, 0)), h3(c + vec3i(1, 1, 0)), f.x), f.y);
    let b = mix(mix(h3(c + vec3i(0, 0, 1)), h3(c + vec3i(1, 0, 1)), f.x), mix(h3(c + vec3i(0, 1, 1)), h3(c + vec3i(1, 1, 1)), f.x), f.y);
    return mix(a, b, f.z);
}
fn fbm3(p: vec3f) -> f32 {
    return 0.5 * vnoise(p) + 0.25 * vnoise(p * 2.03 + 11.0) + 0.15 * vnoise(p * 4.1 + 5.0) + 0.1 * vnoise(p * 8.3 + 2.0);
}
// a low sun under broken cloud, after rain
fn sky(d: vec3f) -> vec3f {
    let y = max(d.y, 0.0);
    var c = mix(vec3f(0.92, 0.74, 0.60), vec3f(0.24, 0.36, 0.58), smoothstep(-0.05, 0.42, y));
    let s = max(dot(d, g.sun.xyz), 0.0);
    c += vec3f(1.0, 0.62, 0.32) * (0.45 * pow(s, 5.0) + 1.6 * pow(s, 90.0));
    let q = d / max(d.y + 0.14, 0.07);
    let n = fbm3(vec3f(q.x * 0.9 + 3.0 + g.eye.w * 0.004, q.z * 1.7, 4.0)) + 0.2 * (fbm3(vec3f(q.x * 4.0, q.z * 6.0, 9.0)) - 0.5);
    let cloud = smoothstep(0.38, 0.66, n) * smoothstep(0.0, 0.16, y);
    let lit = mix(vec3f(0.42, 0.43, 0.48), vec3f(1.35, 1.10, 0.90), smoothstep(0.62, 0.40, n));
    return mix(c, lit, cloud * 0.80);
}
// sky without detail, for light from all round
fn dome(n: vec3f) -> vec3f {
    let up = n.y * 0.5 + 0.5;
    let warm = max(dot(n, normalize(vec3f(g.sun.x, 0.15, g.sun.z))), 0.0);
    return mix(vec3f(0.21, 0.185, 0.16), vec3f(0.50, 0.56, 0.68), smoothstep(0.15, 0.95, up)) + vec3f(0.30, 0.18, 0.09) * warm;
}

struct Look { albedo: vec3f, rough: f32, f0: f32, metal: f32, occ: f32, n: vec3f, glow: vec3f, mirror: f32 };

fn bump(p: vec3f, n: vec3f, freq: f32, amount: f32) -> vec3f {
    let e = 0.35;
    let q = p * freq;
    let c = vnoise(q);
    let g = vec3f(vnoise(q + vec3f(e, 0.0, 0.0)) - c, vnoise(q + vec3f(0.0, e, 0.0)) - c, vnoise(q + vec3f(0.0, 0.0, e)) - c) / e;
    return normalize(n - (g - n * dot(g, n)) * amount);
}

// cells: nearest middle, and the seam with the next cell
fn plates(p: vec3f) -> vec3f {
    let c = vec3i(floor(p));
    var d1 = 9.0; var d2 = 9.0; var id = 0.0;
    for (var k = 0; k < 27; k = k + 1) {
        let g = c + vec3i(k % 3, (k / 3) % 3, k / 9) - 1;
        let q = vec3f(g) + vec3f(h3(g), h3(g + vec3i(17, 5, 3)), h3(g + vec3i(2, 41, 9)));
        let d = distance(p, q);
        if (d < d1) { d2 = d1; d1 = d; id = h3(g + 7); } else { d2 = min(d2, d); }
    }
    return vec3f(d1, d2 - d1, id);
}

// height of the hide in metres: pebbles, creases, pores
fn hide(p: vec3f, dist: f32) -> f32 {
    let w = vec3f(vnoise(p * 0.6), vnoise(p * 0.6 + 21.0), vnoise(p * 0.6 + 47.0));
    let a = plates(p * 1.9 + w);
    var h = 0.055 * smoothstep(0.0, 0.30, a.y);
    let r = vnoise((p + w * 1.1) * vec3f(1.6, 3.4, 1.6));
    h -= 0.060 * max(1.0 - abs(r - 0.5) * 11.0, 0.0);
    let fine = smoothstep(260.0, 90.0, dist);
    if (fine > 0.0) { let b = plates(p * 6.5 + w * 2.0); h += 0.016 * smoothstep(0.0, 0.35, b.y) * fine; }
    return h;
}


struct Skin { @builtin(position) clip: vec4f, @location(0) w: vec3f, @location(1) n: vec3f, @location(2) q: vec3f, @location(3) open: f32, @location(4) @interpolate(flat) hide: u32 };

@vertex
fn vs_skin(@location(0) p: vec4f, @location(1) n: vec4f, @location(2) j: vec4u, @location(3) w: vec4f) -> Skin {
    // rows of the moves, blended
    let m = moves[j.x] * w.x + moves[j.y] * w.y + moves[j.z] * w.z + moves[j.w] * w.w;
    var o: Skin;
    let q = vec4f(p.xyz, 1.0);
    o.w = q * m;
    o.n = vec4f(n.xyz, 0.0) * m;
    o.q = p.xyz; o.open = p.w; o.hide = u32(n.w * 127.0 + 0.5);
    o.clip = g.vp * vec4f(o.w, 1.0);
    return o;
}

fn sun_at(p: vec3f, n: vec3f, px: vec2f) -> f32 {
    let q = g.sun_vp * vec4f(p + n * 0.35 + g.sun.xyz * 0.25, 1.0);
    if (max(abs(q.x), abs(q.y)) >= 0.995 || q.z >= 1.0) { return 1.0; }
    let uv = q.xy * vec2f(0.5, -0.5) + 0.5;
    let turn = 6.2831853 * fract(52.9829189 * fract(dot(px, vec2f(0.06711056, 0.00583715))));
    var lit = 0.0;
    for (var i = 0; i < 10; i = i + 1) {
        let r = sqrt((f32(i) + 0.5) / 10.0) * 2.6 / g.glow.w;
        let a = f32(i) * 2.3999632 + turn;
        lit += textureSampleCompareLevel(sun_map, cmp, uv + r * vec2f(cos(a), sin(a)), q.z);
    }
    return lit / 10.0;
}

fn haze(c: vec3f, w: vec3f) -> vec3f {
    let d = w - g.eye.xyz; let dist = length(d);
    let thick = 0.00085 * exp(-max(min(w.y, g.eye.y), 0.0) * 0.006);
    let v = normalize(vec3f(d.x, max(d.y, 0.02 * dist), d.z));
    let s = max(dot(v, g.sun.xyz), 0.0);
    let air = mix(vec3f(0.62, 0.56, 0.54), vec3f(1.5, 1.0, 0.62), 0.75 * pow(s, 4.0));
    return mix(air, c, exp(-dist * thick));
}

fn shade(k: Look, w: vec3f, n0: vec3f, open: f32, px: vec2f, thin: f32) -> vec3f {
    let v = normalize(g.eye.xyz - w); let l = g.sun.xyz;
    // bumps that would face away from the eye are not seen: lean them back towards it
    let n = normalize(k.n + v * max(0.22 - dot(k.n, v), 0.0));
    let ndl = max(dot(n, l), 0.0) * smoothstep(-0.04, 0.08, dot(n0, l));
    let sun = sun_at(w, n0, px) * dust_sun(w) * veil_sun(w);
    let lit_by_fire = veil_fire(w, n);
    let ndv = max(dot(n, v), 1e-3); let h = normalize(l + v); let ndh = max(dot(n, h), 0.0);
    let f0 = mix(vec3f(k.f0), k.albedo, k.metal);
    // detail smaller than a pixel widens the shine instead of sparkling
    let dn = dpdx(n); let en = dpdy(n);
    let wide = min(0.35, 0.5 * (dot(dn, dn) + dot(en, en)));
    let a2 = pow(k.rough, 4.0) + wide;
    let den = ndh * ndh * (a2 - 1.0) + 1.0;
    let D = a2 / (3.14159 * den * den + 1e-6);
    let a = sqrt(a2);
    let V = 0.25 / (mix(ndv, 1.0, a) * mix(max(ndl, 0.02), 1.0, a) + 0.05);
    let Fs = f0 + (1.0 - f0) * pow(1.0 - max(dot(h, v), 0.0), 5.0);
    let F = f0 + (max(vec3f(1.0 - k.rough), f0) - f0) * pow(1.0 - ndv, 5.0);
    let amb = dome(n) * open * k.occ * dust_sky(w) * veil_sky(w) + lit_by_fire;
    let r = reflect(-v, n);
    let glint = mix(sky(vec3f(r.x, abs(r.y), r.z)), dome(r), smoothstep(0.05, 0.55, k.rough + wide)) * mix(open, 1.0, 0.25);
    var c = k.albedo * (1.0 - k.metal) * (SUN_COL * ndl * sun + amb);
    c += SUN_COL * min(D * V, 40.0) * Fs * ndl * sun + glint * F * k.occ + k.glow;
    if (thin > 0.0) { c += k.albedo * vec3f(1.6, 0.9, 0.75) * SUN_COL * max(dot(-n0, l), 0.0) * thin * sun_at(w + l * 2.5, l, px); }
    return haze(c, w);
}

@fragment
fn fs_skin(s: Skin, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    if (g.sun.w > 0.5 && s.w.y < 0.0) { discard; }
    let w = s.w; let q = s.q; let n0 = normalize(s.n);
    let dist = distance(w, g.eye.xyz);
    var o = Look(vec3f(0.4), 0.8, 0.04, 0.0, 1.0, n0, vec3f(0.0), 0.0);
    var thin = 0.0;
    switch s.hide {
        case 0u: {
            // the frame of the surface in body and world space, from screen steps
            let e = 0.09 + dist * 0.0004;
            let h = hide(q, dist);
            let px = dpdx(q); let py = dpdy(q); let wx = dpdx(w); let wy = dpdy(w);
            let hx = hide(q + normalize(px) * e, dist) - h; let hy = hide(q + normalize(py) * e, dist) - h;
            let a = normalize(wx); let b = normalize(wy);
            let c1 = cross(b, n0); let c2 = cross(n0, a); let det = dot(a, c1);
            let g = (c1 * hx + c2 * hy) / (e * select(-1.0, 1.0, det > 0.0) * max(abs(det), 0.2));
            o.n = normalize(n0 - g * 0.8);
            // blue black above, bruised violet flanks, pale raw belly, as fish are coloured
            let up = clamp(n0.y * 0.5 + 0.5 + 0.25 * (fbm3(q * 0.16) - 0.5), 0.0, 1.0);
            var c = mix(vec3f(0.30, 0.255, 0.24), vec3f(0.075, 0.088, 0.110), smoothstep(0.22, 0.55, up));
            c = mix(c, vec3f(0.030, 0.040, 0.052), smoothstep(0.55, 0.95, up));
            c = mix(c, vec3f(0.115, 0.062, 0.088), smoothstep(0.50, 0.72, fbm3(q * 0.11 + 9.0)) * 0.55);
            // blotches and pale scars
            c *= 0.78 + 0.45 * fbm3(q * 0.42 + 3.0);
            let sp = plates(q * 0.33 + 5.0);
            c = mix(c, vec3f(0.23, 0.26, 0.25), smoothstep(0.30, 0.12, sp.x) * step(0.45, sp.z) * 0.55);
            let scar = abs(vnoise(q * vec3f(0.10, 0.31, 0.22) + 40.0) - 0.5);
            c = mix(c, vec3f(0.36, 0.29, 0.27), smoothstep(0.012, 0.0, scar) * 0.6 * step(0.55, vnoise(q * 0.05 + 3.0)));
            // dark in the creases, barnacle crust in patches
            c *= 0.45 + 0.55 * smoothstep(-0.05, 0.06, h);
            let bar = plates(q * 1.25 + 9.0);
            let crust = smoothstep(0.66, 0.74, fbm3(q * 0.10 + 60.0)) * smoothstep(0.42, 0.30, bar.x);
            c = mix(c, vec3f(0.42, 0.40, 0.35) * (0.4 + 1.2 * smoothstep(0.08, 0.28, bar.x)), crust);
            o.albedo = c;
            // wet: water stands in the creases and runs down
            let wet = smoothstep(0.35, 0.65, fbm3(q * 0.23 + 12.0) + 0.2 * (0.5 - n0.y));
            o.rough = mix(0.52, 0.20, wet) + 0.4 * crust; o.f0 = 0.035;
        }
        case 1u: {
            let g = fbm3(q * vec3f(2.0, 0.6, 2.0));
            o.albedo = mix(vec3f(0.30, 0.25, 0.17), vec3f(0.62, 0.57, 0.44), g); o.rough = 0.28; o.f0 = 0.05;
            o.n = bump(q, n0, 5.0, 0.05);
        }
        case 2u: {
            // a dark ball with a slit that shines back like a deep-sea fish's
            let c = vec3f(90.2, 46.65, 5.75 * sign(q.z));
            let d = normalize(q - c); let f = normalize(vec3f(0.42, 0.05, 0.90 * sign(q.z)));
            let r = acos(clamp(dot(d, f), -1.0, 1.0));
            let side = normalize(cross(f, vec3f(0.0, 1.0, 0.0)));
            let slit = length(vec2f(dot(d, side) * 3.0, d.y));
            let ray = vnoise(vec3f(atan2(d.y, dot(d, side)) * 9.0, r * 3.0, 1.0));
            var i = mix(vec3f(0.55, 0.42, 0.08), vec3f(0.10, 0.28, 0.22), smoothstep(0.15, 0.62, r)) * (0.4 + 0.9 * ray);
            i = mix(i, vec3f(0.02), smoothstep(0.60, 0.68, r));
            o.albedo = mix(vec3f(0.004), i, smoothstep(0.38, 0.44, slit)); o.rough = 0.03; o.f0 = 0.05;
        }
        case 3u: {
            o.albedo = mix(vec3f(0.20, 0.035, 0.045), vec3f(0.33, 0.10, 0.10), fbm3(q * 0.9)); o.rough = 0.16; o.f0 = 0.04;
            o.n = bump(q, n0, 1.6, 0.30);
        }
        case 4u: {
            let t = vnoise(q * vec3f(2.0, 7.0, 2.0));
            o.albedo = vec3f(0.10, 0.30, 0.30); o.rough = 0.2;
            o.glow = vec3f(0.05, 0.75, 0.62) * (0.3 + 1.4 * t) * (0.25 + 7.0 * g.glow.x);
        }
        default: {
            // fin: rays show as darker cords, blood vessels fork through it
            let vein = abs(vnoise(q * vec3f(0.9, 0.35, 0.9)) - 0.5);
            var c = mix(vec3f(0.060, 0.085, 0.105), vec3f(0.20, 0.075, 0.095), fbm3(q * 0.22));
            c = mix(c, vec3f(0.12, 0.015, 0.02), smoothstep(0.035, 0.0, vein) * 0.7);
            o.albedo = c; o.rough = 0.25; o.f0 = 0.04;
            thin = 0.7;
            o.glow = vec3f(0.02, 0.32, 0.27) * g.glow.x * exp(-0.35 * max(74.0 - q.x, 0.0)) * step(40.0, q.x);
        }
    }
    return vec4f(shade(o, w, n0, 0.25 + 0.75 * s.open, s.clip.xy, thin), 1.0);
}

struct Box { @builtin(position) clip: vec4f, @location(0) w: vec3f, @location(1) n: vec3f, @location(2) q: vec3f, @location(3) @interpolate(flat) seed: u32, @location(4) nq: vec3f, @location(5) @interpolate(flat) burnt: f32 };

fn turned(q: vec4f, v: vec3f) -> vec3f { let t = 2.0 * cross(q.xyz, v); return v + q.w * t + cross(q.xyz, t); }

@vertex
fn vs_box(@location(0) p: vec4f, @location(1) n: vec4f, @location(2) at: vec4f, @location(3) turn: vec4f) -> Box {
    var o: Box;
    o.w = turned(turn, p.xyz) + at.xyz; o.n = turned(turn, n.xyz); o.q = p.xyz; o.nq = n.xyz; o.seed = u32(at.w); o.burnt = fract(at.w);
    o.clip = g.vp * vec4f(o.w, 1.0);
    return o;
}

@fragment
fn fs_box(s: Box) -> @location(0) vec4f {
    if (g.sun.w > 0.5 && s.w.y < 0.0) { discard; }
    let k = i32(s.seed); let r = h3(vec3i(k, 3, 9)); let r2 = h3(vec3i(k, 7, 1));
    // the colours yards are full of: oxide red, blues, green, grey, orange, white
    var c = vec3f(0.30, 0.045, 0.028);
    if (r > 0.24) { c = vec3f(0.022, 0.075, 0.20); }
    if (r > 0.42) { c = vec3f(0.030, 0.155, 0.125); }
    if (r > 0.54) { c = vec3f(0.33, 0.335, 0.32); }
    if (r > 0.68) { c = vec3f(0.50, 0.165, 0.030); }
    if (r > 0.80) { c = vec3f(0.052, 0.20, 0.34); }
    if (r > 0.94) { c = vec3f(0.55, 0.54, 0.50); }
    let n0 = normalize(s.n); let dist = distance(s.w, g.eye.xyz);
    let q = s.q + vec3f(r * 90.0, r2 * 70.0, 0.0);
    c *= 0.80 + 0.34 * fbm3(q * 0.7);
    // sun-bleached roofs, rain streaks, rust out of the seams and dents
    c = mix(c, vec3f(dot(c, vec3f(0.33))) * 1.25 + 0.05, 0.35 * smoothstep(0.5, 1.0, s.nq.y) + 0.12 * r2);
    let streak = vnoise(q * vec3f(5.0, 0.35, 5.0));
    c *= 1.0 - 0.30 * smoothstep(0.55, 0.85, streak) * (1.0 - abs(s.nq.y));
    let low = smoothstep(-0.55, -1.28, s.q.y);
    let rust = smoothstep(0.68 - 0.12 * r2 * r2, 0.80, fbm3(q * vec3f(2.9, 2.1, 2.9)) + 0.16 * low + 0.12 * smoothstep(0.6, 0.9, streak));
    c = mix(c, mix(vec3f(0.16, 0.060, 0.026), vec3f(0.27, 0.12, 0.05), vnoise(q * 11.0)), rust * 0.9);
    // burnt: blisters, then bare scaled steel, grey ash where it was hottest, embers at the edges
    let blaze = fbm3(q * vec3f(0.55, 0.8, 0.55) + 40.0) * 0.75 + 0.25 * vnoise(q * 5.0);
    let gone = smoothstep(blaze - 0.10, blaze + 0.06, s.burnt * 1.05);
    let rim = gone * (1.0 - smoothstep(blaze + 0.02, blaze + 0.16, s.burnt * 1.05)) * step(0.01, s.burnt);
    let bare = mix(vec3f(0.030, 0.026, 0.024), mix(vec3f(0.19, 0.17, 0.155), vec3f(0.16, 0.075, 0.04), vnoise(q * 1.7)), smoothstep(0.35, 0.75, fbm3(q * 1.1 + 9.0)) * s.burnt);
    c = mix(c, bare, gone);
    var o = Look(c, mix(mix(0.42, 0.9, rust), 0.88, gone), 0.045, 0.0, 1.0, n0, vec3f(0.0), 0.0);
    o.glow = vec3f(3.2, 0.75, 0.10) * rim * smoothstep(0.55, 0.9, vnoise(q * 7.0 + vec3f(0.0, -g.eye.w * 0.6, 0.0)));
    o.n = bump(s.q, n0, 1.4, 0.045);
    let open = 0.45 + 0.35 * smoothstep(0.0, 6.0, s.w.y) + 0.20 * smoothstep(0.2, 1.0, n0.y);
    return vec4f(shade(o, s.w, n0, open, s.clip.xy, 0.0), 1.0);
}

// the quay and the sea, one big sheet
struct Land { @builtin(position) clip: vec4f, @location(0) w: vec3f };
@vertex
fn vs_land(@builtin(vertex_index) i: u32) -> Land {
    // 0: quay, 1: quay wall, 2: sea
    let part = i / 6u; let k = array<vec2f, 6>(vec2f(0.0, 0.0), vec2f(0.0, 1.0), vec2f(1.0, 1.0), vec2f(0.0, 0.0), vec2f(1.0, 1.0), vec2f(1.0, 0.0))[i % 6u];
    let x = mix(-3000.0, 3000.0, k.x);
    var o: Land;
    if (part == 0u) { o.w = vec3f(x, 0.0, mix(EDGE, 3000.0, k.y)); }
    else if (part == 1u) { o.w = vec3f(x, mix(-4.2, 0.0, k.y), EDGE); }
    else { o.w = vec3f(x, -3.2, mix(-3000.0, EDGE, k.y)); }
    o.clip = g.vp * vec4f(o.w, 1.0);
    return o;
}

fn waves(p: vec2f, t: f32, dist: f32) -> vec3f {
    var s = vec2f(0.0);
    // a harbour's short chop: trains from all over the half of the compass the wind blows to,
    // that swell and die in patches
    for (var i = 0; i < 12; i = i + 1) {
        let f = 0.16 * pow(1.42, f32(i)); let a = 0.6 + 2.6 * fract(f32(i) * 0.6180339);
        let d = vec2f(cos(a), sin(a));
        let patchy = 0.25 + 1.3 * vnoise(vec3f(p * f * 0.11 - d * t * 0.12, f32(i) * 7.3));
        let fade = smoothstep(2.0, 0.5, f * dist * 0.004);
        s += d * cos(dot(p, d) * f + 2.5 * patchy - t * sqrt(9.8 * f) + f32(i) * 1.7) * 0.040 * fade * patchy;
    }
    s += (vec2f(vnoise(vec3f(p * 1.3, t * 0.8)), vnoise(vec3f(p * 1.3 + 40.0, t * 0.8))) - 0.5) * 0.10 * smoothstep(200.0, 20.0, dist);
    return normalize(vec3f(-s.x, 1.0, -s.y));
}

@fragment
fn fs_land(s: Land) -> @location(0) vec4f {
    let w = s.w; let d = distance(w, g.eye.xyz); let v = (g.eye.xyz - w) / d;
    let screen = s.clip.xy / g.glow.yz;
    if (w.y < -3.0 && w.z < EDGE - 0.01) {
        let n = waves(w.xz, g.eye.w, d);
        let F = 0.02 + 0.98 * pow(1.0 - max(dot(n, v), 0.0), 5.0);
        let up = reflect(-v, n);
        var m = textureSampleLevel(mirror, smooth_s, clamp(screen + n.xz * vec2f(0.35, 0.30), vec2f(0.002), vec2f(0.998)), 0.0);
        var r = mix(sky(vec3f(up.x, abs(up.y), up.z)), m.rgb, m.a);
        let h = normalize(v + g.sun.xyz);
        r += SUN_COL * pow(max(dot(n, h), 0.0), 700.0) * 14.0;
        return vec4f(haze(mix(vec3f(0.018, 0.040, 0.042), r, F), w), 1.0);
    }
    let up = vec3f(0.0, 1.0, 0.0);
    var n0 = up;
    if (w.y < -0.001) { n0 = vec3f(0.0, 0.0, -1.0); }
    // concrete cast in bays, patched, tyre-dark lanes, joints filled with tar
    var c = vec3f(0.235, 0.225, 0.205) * (0.72 + 0.5 * fbm3(w * 0.23));
    let bay = vec2f(w.x / 7.5, (w.z + 2.0) / 6.0); let id = vec3i(i32(floor(bay.x)), i32(floor(bay.y)), 4);
    c *= 0.86 + 0.26 * h3(id);
    let near = smoothstep(130.0, 15.0, d);
    c *= 1.0 + near * 0.5 * (vnoise(w * 13.0) - 0.5) + near * 0.35 * (vnoise(w * 41.0) - 0.5);
    let e = abs(fract(bay) - 0.5); let grid = fwidth(bay);
    let joint = max(smoothstep(0.5 - 0.006 - grid.x, 0.5 - 0.004, e.x), smoothstep(0.5 - 0.007 - grid.y, 0.5 - 0.005, e.y));
    c = mix(c, vec3f(0.035), joint * 0.8 * smoothstep(400.0, 60.0, d));
    let lane = smoothstep(0.30, 0.0, abs(fract((w.z + 0.6) / 9.4) - 0.5) - 0.1) * vnoise(vec3f(w.x * 0.05, 1.0, w.z * 1.4));
    c *= 1.0 - 0.45 * lane;
    // cracks, oil
    let crack = abs(fbm3(w * 0.31 + 20.0 + 0.12 * vnoise(w * 2.7)) - 0.47);
    let some = smoothstep(0.60, 0.72, vnoise(w * 0.17 + 31.0));
    c = mix(c, vec3f(0.05), smoothstep(0.0026, 0.0006, crack) * near * some * 0.8);
    c = mix(c, vec3f(0.05), smoothstep(0.62, 0.80, fbm3(w * vec3f(0.35, 1.0, 0.9) + 70.0)) * 0.55);
    // yellow lines of the slots, worn, and the hazard stripe at the edge
    let lz = abs(fract((w.z + 48.0 + 4.7) / 9.4) - 0.5) * 9.4;
    let line = smoothstep(0.17, 0.12, abs(lz - 1.75)) * step(60.0, w.x) * step(w.x, 300.0) * step(-55.0, w.z) * step(w.z, 58.0);
    let wear = smoothstep(0.30, 0.55, fbm3(w * 1.7 + 8.0));
    c = mix(c, vec3f(0.52, 0.34, 0.045), line * wear * 0.85);
    let kerb = step(w.z, EDGE + 0.9) * step(-0.001, w.y);
    c = mix(c, mix(vec3f(0.035), vec3f(0.55, 0.36, 0.04), step(0.5, fract((w.x + w.z) * 0.45))), kerb * (0.4 + 0.6 * wear));
    var o = Look(c, 0.86, 0.04, 0.0, 1.0, n0, vec3f(0.0), 0.0);
    if (n0.y > 0.5) { o.n = bump(w, n0, 2.6, 0.10 * near); }
    // rain stands where the slabs have sunk
    let deep = fbm3(vec3f(w.x * 0.045, 3.0, w.z * 0.060)) + 0.10 * (h3(id) - 0.5) + 0.05 * (fbm3(w * 0.7) - 0.5);
    let wet = smoothstep(0.43, 0.52, deep) * step(0.5, n0.y); let pool = smoothstep(0.515, 0.535, deep) * step(0.5, n0.y);
    o.albedo *= mix(1.0, 0.42, wet); o.rough = mix(0.86, 0.34, wet); 
    let base = shade(o, w, n0, 0.95, s.clip.xy, 0.0);
    if (wet > 0.0) {
        let shake = (vec2f(vnoise(vec3f(w.xz * 3.0, g.eye.w * 1.5)), vnoise(vec3f(w.xz * 3.0 + 30.0, g.eye.w * 1.5))) - 0.5);
        let rough = mix(0.030, 0.0016, pool);
        var m = vec4f(0.0);
        for (var i = 0; i < 5; i = i + 1) {
            let a = f32(i) * 2.39996 + 6.28 * h3(vec3i(vec2i(s.clip.xy), 1));
            let r = sqrt(f32(i) / 5.0) * rough;
            m += textureSampleLevel(mirror, smooth_s, clamp(screen + shake * 0.004 + r * vec2f(cos(a), 2.2 * sin(a)), vec2f(0.002), vec2f(0.998)), 0.0) / 5.0;
        }
        let dir = reflect(-v, up);
        let r = mix(sky(dir), m.rgb, m.a);
        let F = 0.02 + 0.98 * pow(1.0 - max(v.y, 0.0), 5.0);
        return vec4f(mix(base, haze(r, w), clamp(F * mix(0.40, 1.0, pool) * wet, 0.0, 1.0)), 1.0);
    }
    return vec4f(base, 1.0);
}

struct Full { @builtin(position) clip: vec4f, @location(0) uv: vec2f };
@vertex
fn vs_full(@builtin(vertex_index) i: u32) -> Full {
    let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    return Full(vec4f(p * 2.0 - 1.0, 0.0, 1.0), vec2f(p.x, 1.0 - p.y));
}
@fragment
fn fs_sky(s: Full) -> @location(0) vec4f {
    let h = g.inv * vec4f(s.uv.x * 2.0 - 1.0, 1.0 - s.uv.y * 2.0, 1.0, 1.0);
    return vec4f(sky(normalize(h.xyz / h.w - g.eye.xyz)), 1.0);
}

@group(1) @binding(0) var scene: texture_2d<f32>;
@group(1) @binding(1) var soft: sampler;
@fragment
fn fs_bright(s: Full) -> @location(0) vec4f {
    let t = 1.0 / vec2f(textureDimensions(scene));
    var c = vec3f(0.0);
    for (var y = -1; y <= 1; y = y + 1) { for (var x = -1; x <= 1; x = x + 1) {
        let p = textureSampleLevel(scene, soft, s.uv + vec2f(f32(x), f32(y)) * t * 1.6, 0.0).rgb;
        c += min(p, vec3f(12.0)) / 9.0;
    } }
    return vec4f(c * smoothstep(1.0, 3.0, max(c.r, max(c.g, c.b))), 1.0);
}
fn blur(uv: vec2f, way: vec2f) -> vec4f {
    let t = way / vec2f(textureDimensions(scene));
    var c = vec3f(0.0); var all = 0.0;
    for (var i = -9; i <= 9; i = i + 1) { let k = exp(-f32(i * i) / 32.0); c += k * textureSampleLevel(scene, soft, uv + t * f32(i) * 1.8, 0.0).rgb; all += k; }
    return vec4f(c / all, 1.0);
}
@fragment fn fs_blur_x(s: Full) -> @location(0) vec4f { return blur(s.uv, vec2f(1.0, 0.0)); }
@fragment fn fs_blur_y(s: Full) -> @location(0) vec4f { return blur(s.uv, vec2f(0.0, 1.0)); }

@group(1) @binding(2) var bloom: texture_2d<f32>;
@group(1) @binding(3) var<uniform> screen_gamma: vec4f;
@fragment
fn fs_film(s: Full) -> @location(0) vec4f {
    var c = textureSampleLevel(scene, soft, s.uv, 0.0).rgb + textureSampleLevel(bloom, soft, s.uv, 0.0).rgb * 0.22;
    let r = s.uv - 0.5;
    c *= 0.62 * (1.0 - 0.45 * dot(r, r));
    c = clamp((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14), vec3f(0.0), vec3f(1.0));
    c += (h3(vec3i(vec2i(s.clip.xy), i32(g.eye.w * 60.0))) - 0.5) / 160.0;
    if (screen_gamma.x > 0.5) { c = pow(max(c, vec3f(0.0)), vec3f(1.0 / 2.2)); }
    return vec4f(c, 1.0);
}

@group(1) @binding(0) var deep: texture_depth_multisampled_2d;
@fragment
fn fs_deep(s: Full) -> @builtin(frag_depth) f32 {
    // the nearest of the samples, so that no halo of gas shows round edges
    let c = vec2i(s.clip.xy);
    return max(max(textureLoad(deep, c, 0), textureLoad(deep, c, 1)), max(textureLoad(deep, c, 2), textureLoad(deep, c, 3)));
}
