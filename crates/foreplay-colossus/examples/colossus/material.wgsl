// SPDX-License-Identifier: MPL-2.0
// Hide, horn, eyes and wet mouths of giants, and their light (from the skyline example): sun with soft shadows, sky light with real
// shadows from SKY_VIEWS directions, light off the ground, and reflections.

struct Env {
    sun_vp: mat4x4f,
    sky_vp: array<mat4x4f, SKY_VIEWS>,
    sky_dir: array<vec4f, SKY_VIEWS>,
    streaks: array<vec4f, 64>,
    misc: vec4f,            // streak count, sun penumbra (uv), sun offset (m), 1 = plain grey
};
@group(3) @binding(0) var<uniform> env: Env;
@group(3) @binding(1) var sun_map: texture_depth_2d;
@group(3) @binding(2) var sky_maps: texture_depth_2d_array;
@group(3) @binding(3) var cmp: sampler_comparison;

struct GBufferOut { @location(0) color: vec4f, @location(1) nrm: vec4f };

fn h1(x: u32) -> f32 {
    var h = x * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    return f32((h >> 22u) ^ h) / 4294967295.0;
}
struct Look { albedo: vec3f, rough: f32, f0: f32, metal: f32, occ: f32, n: vec3f, glow: vec3f, mirror: f32 };

fn bump(p: vec3f, n: vec3f, freq: f32, amount: f32) -> vec3f {
    let e = 0.35;
    let q = p * freq;
    let c = vnoise(q);
    let g = vec3f(vnoise(q + vec3f(e, 0.0, 0.0)) - c, vnoise(q + vec3f(0.0, e, 0.0)) - c, vnoise(q + vec3f(0.0, 0.0, e)) - c) / e;
    return normalize(n - (g - n * dot(g, n)) * amount);
}

fn outside(d: vec3f) -> vec3f {
    return mix(sky(d), vec3f(0.11, 0.105, 0.10), smoothstep(0.01, -0.02, d.y));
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

fn look(s: ScatterSurface, n0: vec3f, v: vec3f, dist: f32) -> Look {
    let w = s.world_pos;
    // where this point lies on the body at rest: the hide is fixed to the body, not the world
    let q = vec3f(s.uv, s.aux);
    var o = Look(vec3f(0.4), 0.8, 0.04, 0.0, 1.0, n0, vec3f(0.0), 0.0);
    switch s.material {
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
            o.glow = vec3f(0.05, 0.75, 0.62) * (0.3 + 1.4 * t) * (0.25 + s.a);
        }
        case 5u: {
            // fin: rays show as darker cords, blood vessels fork through it
            let vein = abs(vnoise(q * vec3f(0.9, 0.35, 0.9)) - 0.5);
            var c = mix(vec3f(0.060, 0.085, 0.105), vec3f(0.20, 0.075, 0.095), fbm3(q * 0.22));
            c = mix(c, vec3f(0.12, 0.015, 0.02), smoothstep(0.035, 0.0, vein) * 0.7);
            o.albedo = c; o.rough = 0.25; o.f0 = 0.04;
        }
        case 9u: {
            var c = mix(vec3f(0.20, 0.19, 0.175), vec3f(0.27, 0.255, 0.23), fbm3(w * 0.12));
            c *= 0.8 + 0.4 * vnoise(w * 1.7);
            o.albedo = c; o.rough = 0.9; o.n = bump(w, n0, 0.7, 0.10);
        }
        default: { o.albedo = vec3f(0.3); }
    }
    return o;
}

fn sun_at(p: vec3f, n: vec3f, turn: f32) -> f32 {
    let q = env.sun_vp * vec4f(p + n * env.misc.z + normalize(SUN) * env.misc.z, 1.0);
    let uv = q.xy * vec2f(0.5, -0.5) + 0.5;
    if (max(abs(q.x), abs(q.y)) >= 1.0 || q.z >= 1.0) { return 1.0; }
    var lit = 0.0;
    for (var i = 0; i < 14; i = i + 1) {
        let r = sqrt((f32(i) + 0.5) / 14.0) * env.misc.y;
        let a = f32(i) * 2.3999632 + turn;
        lit += textureSampleCompareLevel(sun_map, cmp, uv + r * vec2f(cos(a), sin(a)), q.z);
    }
    return lit / 14.0;
}

fn scatter_gbuffer(s: ScatterSurface, n0: vec3f) -> GBufferOut {
    let cam = frame.cam_pos_proj_scale.xyz;
    let dist = distance(cam, s.world_pos);
    let v = (cam - s.world_pos) / dist;
    let k = look(s, n0, v, dist);
    let n = k.n;
    let p = s.world_pos;
    let turn = 6.2831853 * h3(vec3i(floor(p * 1931.0)));
    let l = normalize(SUN);
    let ndl = max(dot(n, l), 0.0) * smoothstep(-0.02, 0.06, dot(n0, l));
    var sun = 0.0;
    if (ndl > 0.0) { sun = sun_at(p, n0, turn); }
    // sky light, each direction with its own shadow map
    // the maps get coarser with the size of the view
    let gap = max(0.050, 0.010 + 0.0000078 / env.misc.y);
    var amb = vec3f(0.0); var open = 0.0; var total = 0.0;
    let soft = max(1.3 / SKY_SIZE, 0.16 / (0.01456 / env.misc.y));
    for (var i = 0u; i < SKY_VIEWS_U; i = i + 1u) {
        let d = env.sky_dir[i].xyz;
        let c = dot(n, d);
        let c0 = dot(n0, d);
        total += max(c0, 0.0);
        if (c <= 0.0 || c0 <= 0.0) { continue; }
        let q = env.sky_vp[i] * vec4f(p + n0 * gap + d * gap * 0.5, 1.0);
        var vis = 1.0;
        if (max(abs(q.x), abs(q.y)) < 0.995) {
            // three taps over a patch, turned per pixel, melt the edges of the 24 shadows together
            let uv = q.xy * vec2f(0.5, -0.5) + 0.5;
            vis = 0.0;
            for (var t = 0; t < 3; t = t + 1) {
                let a = turn + f32(t) * 2.0943951 + f32(i) * 1.7;
                vis += textureSampleCompareLevel(sky_maps, cmp, uv + soft * (0.35 + 0.32 * f32(t)) * vec2f(cos(a), sin(a)), i, q.z) / 3.0;
            }
        }
        amb += sky(d) * (c * vis); open += c0 * vis;
    }
    amb *= 2.0 / f32(SKY_VIEWS_U) * 0.86;
    open = open / max(total, 1e-3);
    // light off the sunny ground, dimmer the deeper a place is
    let down = clamp(0.5 - 0.5 * n.y, 0.0, 1.0);
    let off_ground = vec3f(0.26, 0.25, 0.23);
    amb += off_ground * down * mix(0.40, 1.0, open);
    amb *= k.occ;

    let ndv = max(dot(n, v), 1e-3);
    let hv = normalize(l + v);
    let ndh = max(dot(n, hv), 0.0);
    let f0 = mix(vec3f(k.f0), k.albedo, k.metal);
    let a = k.rough * k.rough;
    let den = ndh * ndh * (a * a - 1.0) + 1.0;
    let D = a * a / (3.14159 * den * den + 1e-6);
    let V = 0.25 / (mix(ndv, 1.0, a) * mix(max(ndl, 0.02), 1.0, a) + 0.05);
    let Fs = f0 + (1.0 - f0) * pow(1.0 - max(dot(hv, v), 0.0), 5.0);
    let spec = min(D * V, 60.0) * Fs * ndl;
    let gloss = 1.0 - k.rough;
    let F = f0 + (max(vec3f(gloss), f0) - f0) * pow(1.0 - ndv, 5.0);
    let r = reflect(-v, n);
    var mirror = outside(r);
    let blur = smoothstep(0.12, 0.6, k.rough);
    let env_spec = mix(mirror, amb * 0.9 + 0.03, blur) * F * mix(open, 1.0, 0.35 * (1.0 - blur));
    var c = k.albedo * (1.0 - k.metal) * (SUN_COL * ndl * sun + amb);
    c += SUN_COL * spec * sun + env_spec;
    c += k.glow;
    // sun through the fin
    if (s.material == 5u) { c += k.albedo * vec3f(1.6, 0.9, 0.75) * SUN_COL * max(dot(-n0, l), 0.0) * 0.7 * sun_at(p, l, turn); }
    var o: GBufferOut;
    o.color = vec4f(c, 1.0);
    // mirror weight for wet ground, resolved on screen afterwards
    o.nrm = vec4f(n, k.mirror * F.x * mix(open, 1.0, 0.35));
    return o;
}
