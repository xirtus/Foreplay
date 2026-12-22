// SPDX-License-Identifier: MPL-2.0
// What each thing in the demo forest is made of. VIEW is set by the demo program:
// 0 = picture, 1 = detail level as colour, 2 = one colour per object.

fn h1(x: u32) -> f32 {
    var h = x * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    return f32((h >> 22u) ^ h) / 4294967295.0;
}
fn h3(p: vec3i) -> f32 {
    var h = bitcast<u32>(p.x) * 0x8da6b343u ^ bitcast<u32>(p.y) * 0xd8163841u ^ bitcast<u32>(p.z) * 0xcb1ab31fu;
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

fn lod_colour(l: u32) -> vec3f {
    if (l == 0u) { return vec3f(0.95, 0.22, 0.10); }
    if (l == 1u) { return vec3f(0.98, 0.62, 0.06); }
    if (l == 2u) { return vec3f(0.25, 0.75, 0.18); }
    if (l == 3u) { return vec3f(0.06, 0.45, 0.85); }
    return vec3f(0.40, 0.16, 0.75);
}

fn moss_colour(tone: f32, tip: f32, r: f32) -> vec3f {
    let deep = mix(vec3f(0.012, 0.030, 0.006), vec3f(0.022, 0.040, 0.006), tone);
    let bright = mix(vec3f(0.085, 0.170, 0.016), vec3f(0.215, 0.250, 0.022), tone);
    return mix(deep, bright, tip * tip) * (0.75 + 0.5 * r);
}

// Trodden plants and leaves: mud and water pressed into them.
fn scatter_material(s: ScatterSurface) -> vec4f {
    let c = forest_material(s);
    let soft = s.material == 1u || s.material == 2u || (s.material >= 5u && s.material <= 8u);
    if (!soft || VIEW != 0u) { return c; }
    let trod = smoothstep(0.25, 0.75, scatter_ground(s.world_pos.xz).wear);
    return vec4f(mix(c.rgb, c.rgb * vec3f(0.50, 0.42, 0.42) + vec3f(0.005, 0.003, 0.001), trod), mix(c.a, 0.75 * c.a, trod));
}

fn forest_material(s: ScatterSurface) -> vec4f {
    if (VIEW == 1u) { return vec4f(lod_colour(s.lod) * (0.75 + 0.25 * h1(s.seed)), 0.9); }
    if (VIEW == 2u) {
        let r = h1(s.seed);
        return vec4f(0.45 + 0.42 * cos(6.2832 * (r + vec3f(0.0, 0.33, 0.67))), 0.9);
    }
    let r = h1(s.seed);
    let w = s.world_pos;
    let area = vnoise(w * 1.7 + 3.0);
    switch s.material {
        case 0u: {                                             // forest floor
            let grain = fbm3(w * 55.0);
            var c = mix(vec3f(0.020, 0.012, 0.007), vec3f(0.095, 0.058, 0.032), grain);
            c = mix(c, vec3f(0.13, 0.085, 0.045), smoothstep(0.62, 0.75, vnoise(w * vec3f(160.0, 20.0, 60.0))) * 0.6);
            let far = smoothstep(1.5, 4.5, distance(w, frame.cam_pos_proj_scale.xyz));
            // dug or heaped: black humus first, then brown topsoil, pale subsoil at the bottom
            let g = scatter_ground(w.xz);
            let deep = -g.height + (vnoise(w * 38.0) - 0.5) * 0.030;
            var soil = mix(vec3f(0.022, 0.014, 0.009), vec3f(0.088, 0.050, 0.026), smoothstep(0.025, 0.060, deep));
            soil = mix(soil, vec3f(0.200, 0.128, 0.068), smoothstep(0.095, 0.135, deep));
            soil = mix(soil, mix(vec3f(0.050, 0.029, 0.016), vec3f(0.165, 0.100, 0.052), vnoise(w * 48.0)), smoothstep(1.0, 8.0, g.loose));
            soil *= 0.45 + 1.1 * grain;
            c = mix(c, soil, max(smoothstep(0.3, 0.9, g.wear), smoothstep(1.0, 8.0, g.loose)));
            let moss = clamp(s.aux + g.growth, 0.0, 1.0) * (1.0 - 0.8 * smoothstep(0.4, 1.0, g.wear));
            c = mix(c, moss_colour(area, mix(0.42, 0.75, far) * (0.6 + 0.8 * vnoise(w * 90.0)), 0.5), moss * 0.95);
            return vec4f(c, mix(0.45, 0.8, far) * mix(1.0, 0.45, smoothstep(0.01, 0.14, -g.height)));
        }
        case 1u: { return vec4f(moss_colour(clamp(area * 1.3 - 0.1 + (r - 0.5) * 0.35, 0.0, 1.0), s.aux, r), 0.12 + 0.88 * s.aux * s.aux); }
        case 2u: {                                             // fallen leaves, russet to straw
            var c = mix(vec3f(0.30, 0.095, 0.022), vec3f(0.44, 0.235, 0.060), smoothstep(0.2, 0.8, r));
            c = mix(c, vec3f(0.55, 0.36, 0.05), smoothstep(0.86, 0.94, s.a));
            c = mix(c, vec3f(0.095, 0.050, 0.026), smoothstep(0.55, 0.0, s.a) * 0.85);
            let across = abs(s.uv.x - 0.5) * 2.0;
            let mid = smoothstep(0.07, 0.02, across);
            let ribs = smoothstep(0.30, 0.0, abs(fract(s.uv.y * 9.0 - across * 1.6) - 0.5)) * 0.25;
            let spots = smoothstep(0.62, 0.78, vnoise(s.local_pos * 260.0 + r * 50.0));
            c = c * (1.0 - ribs) * (1.0 - 0.55 * spots) + mid * vec3f(0.10, 0.06, 0.02);
            return vec4f(c * (0.8 + 0.4 * vnoise(s.local_pos * 90.0)), 0.75);
        }
        case 3u: {                                             // RockForge granite, long in the damp wood
            let cam = frame.cam_pos_proj_scale;
            let k = rock_look(RockAt(w, s.normal, vec3f(0.0, 1.0, 0.0), s.local_pos.y * s.scale, s.uv.x, s.uv.y, s.aux, 0u,
                s.seed & 1023u, distance(w, cam.xyz) / cam.w, 0.55, 0.40, vec3f(0.050, 0.032, 0.018)));
            scatter_normal = k.normal;
            return vec4f(k.albedo * mix(0.45, 0.85, s.aux), 0.95 * s.aux * s.aux);
        }
        case 4u: {                                             // pebbles
            let c = mix(vec3f(0.19, 0.175, 0.155), vec3f(0.27, 0.20, 0.145), r) * (0.55 + 0.7 * h1(s.seed + 7u));
            return vec4f(c * (0.7 + 0.6 * vnoise(s.local_pos * 700.0)), 0.6);
        }
        case 5u: {                                             // ferns
            let rib = 1.0 - 0.35 * smoothstep(0.18, 0.0, abs(s.uv.x - 0.5));
            let c = mix(vec3f(0.045, 0.115, 0.014), vec3f(0.130, 0.215, 0.026), s.aux) * mix(0.8, 1.25, r);
            return vec4f(mix(c, vec3f(0.33, 0.22, 0.045), smoothstep(0.90, 1.0, s.a) * 0.8) * rib, 0.35 + 0.65 * s.aux);
        }
        case 6u: {                                             // wood sorrel
            let rib = 1.0 + 0.45 * smoothstep(0.07, 0.0, abs(s.uv.x - 0.5));
            return vec4f(mix(vec3f(0.075, 0.185, 0.022), vec3f(0.150, 0.270, 0.036), r) * rib, 0.3 + 0.7 * s.aux);
        }
        case 7u: { return vec4f(mix(vec3f(0.045, 0.085, 0.012), vec3f(0.180, 0.260, 0.045), s.aux) * (0.75 + 0.5 * r), 0.25 + 0.75 * s.aux); }
        case 8u: {                                             // mushrooms
            if (s.aux < 0.95) { return vec4f(mix(vec3f(0.30, 0.17, 0.07), vec3f(0.62, 0.47, 0.27), s.aux), 0.6); }
            let t = clamp(s.aux - 1.05, 0.0, 1.0);
            return vec4f(mix(vec3f(0.86, 0.42, 0.09), vec3f(0.72, 0.14, 0.018), smoothstep(0.05, 0.8, t)), 0.95);
        }
        case 9u: { return vec4f(vec3f(0.115, 0.075, 0.048) * (0.6 + 0.8 * vnoise(s.local_pos * vec3f(600.0, 600.0, 90.0))), s.aux); }
        case 10u: {                                            // bark, moss climbing from the roots
            let p = s.local_pos;
            let streak = fbm3(p * vec3f(26.0, 5.0, 26.0));
            var c = mix(vec3f(0.040, 0.029, 0.021), vec3f(0.150, 0.115, 0.085), streak) * (0.5 + 0.7 * s.aux);
            let climb = smoothstep(1.3, 0.0, p.y + (vnoise(p * vec3f(6.0, 2.5, 6.0)) - 0.5) * 1.6);
            c = mix(c, moss_colour(area, 0.45 + 0.5 * vnoise(p * 70.0), r), climb * 0.9);
            return vec4f(c, 0.75 * s.aux);
        }
        default: { return vec4f(mix(vec3f(0.050, 0.120, 0.016), vec3f(0.170, 0.235, 0.028), s.a), 0.9); }
    }
}
