// SPDX-License-Identifier: MPL-2.0
// Sun, sky, shade, haze and water over what the other passes drew. Pasted after scene.
@group(0) @binding(0) var<uniform> sc: Scene;
@group(0) @binding(1) var g_albedo: texture_2d<f32>;
@group(0) @binding(2) var g_normal: texture_2d<f32>;
@group(0) @binding(3) var g_depth: texture_depth_2d;
@group(0) @binding(4) var sun_maps: texture_depth_2d_array;
@group(0) @binding(5) var cmp: sampler_comparison;

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}
fn sky_plain(d: vec3f) -> vec3f {
    let c = mix(sc.horizon.rgb, sc.sky.rgb, smoothstep(-0.05, 0.42, max(d.y, 0.0)));
    let s = max(dot(d, sc.sun_dir.xyz), 0.0);
    return c + sc.sun.rgb * vec3f(0.12, 0.11, 0.09) * (0.35 * pow(s, 4.0) + 0.9 * pow(s, 40.0));
}
fn sky_colour(d: vec3f) -> vec3f {
    let q = d.xz / max(d.y + 0.16, 0.08);
    let p = vec2f(q.x * 1.1 + 3.0, q.y * 1.7);
    let w = vec2f(noise2(p * 1.3), noise2(p * 1.3 + 7.0)) * 0.8;
    let n = 0.5 * noise2(p + w) + 0.25 * noise2(p * 2.03 + w + 11.0) + 0.13 * noise2(p * 4.1 + 5.0) + 0.07 * noise2(p * 8.3 + 2.0) + 0.05 * noise2(p * 17.0);
    let cloud = smoothstep(0.50, 0.78, n) * smoothstep(0.02, 0.2, d.y);
    let lit = sc.sun.rgb * 0.16 + sc.horizon.rgb * 0.5;
    let sun = sc.sun.rgb * 4.0 * smoothstep(0.99985, 0.99993, dot(d, sc.sun_dir.xyz));
    return mix(sky_plain(d), lit * (1.05 - 0.35 * smoothstep(0.66, 0.95, n)), cloud * 0.75) + sun * (1.0 - cloud);
}
fn ign(p: vec2f) -> f32 { return fract(52.9829189 * fract(dot(p, vec2f(0.06711056, 0.00583715)))); }
fn map_light(k: i32, p: vec3f, r: f32, count: i32, turn: f32) -> vec2f {
    let q = sc.sun_vp[k] * vec4f(p, 1.0);
    let edge = max(abs(q.x), abs(q.y));
    if (edge >= 0.98) { return vec2f(1.0, 0.0); }
    let uv = q.xy * vec2f(0.5, -0.5) + 0.5;
    var lit = 0.0;
    for (var i = 0; i < count; i++) {
        let a = f32(i) * 2.3999632 + turn * 6.2831853;
        lit += textureSampleCompareLevel(sun_maps, cmp, uv + r * sqrt((f32(i) + 0.5) / f32(count)) * vec2f(cos(a), sin(a)), k, min(q.z, 0.99999));
    }
    return vec2f(lit / f32(count), smoothstep(0.98, 0.85, edge));
}
fn sun_light(p: vec3f, n: vec3f, turn: f32) -> f32 {
    let near = map_light(0, p + n * 3.0 * sc.size.z / 2048.0, 0.045 / sc.size.z, 10, turn);
    if (near.y >= 1.0) {
        return near.x;
    }
    let far = map_light(1, p + n * 3.0 * sc.size.w / 2048.0, 0.12 / sc.size.w, 8, turn);
    return mix(mix(1.0, far.x, far.y), near.x, near.y);
}
fn world_at(px: vec2f, d: f32) -> vec3f {
    let w = sc.inv_view_proj * vec4f(px / sc.size.xy * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), d, 1.0);
    return w.xyz / w.w;
}
fn near_occlusion(px: vec2f, p: vec3f, n: vec3f, dist: f32, turn: f32) -> f32 {
    let reach = clamp(dist * 0.045, 0.12, 2.5);
    let r = clamp(reach / dist / sc.eye.w, 3.0, 80.0);
    var occ = 0.0;
    for (var i = 0; i < 12; i++) {
        let t = (f32(i) + 0.6) / 12.0;
        let a = f32(i) * 2.3999632 + turn * 6.2831853;
        let at = px + r * t * vec2f(cos(a), sin(a));
        if (any(at < vec2f(0.0)) || any(at >= sc.size.xy)) { continue; }
        let v = world_at(at, textureLoad(g_depth, vec2i(at), 0)) - p;
        let l = length(v);
        occ += max(dot(n, v) / max(l, 1e-4) - 0.08, 0.0) * smoothstep(reach * 1.6, reach * 0.4, l);
    }
    return clamp(1.0 - occ * 0.20, 0.12, 1.0);
}
// Bright nets of light on the bottom.
fn caustic(p: vec2f) -> f32 {
    let t = sc.sun_dir.w * 0.35;
    var q = p * 1.1; var c = 0.0;
    for (var i = 0; i < 3; i++) {
        let w = vec2f(noise2(q + t), noise2(q.yx + 5.0 - t));
        let v = noise2(q * 1.4 + w * 2.2 + t);
        c += pow(1.0 - abs(2.0 * v - 1.0), 7.0);
        q = q * 1.7 + 3.1;
    }
    return 0.55 + 0.95 * c;
}
fn waves(p: vec2f, px: f32) -> vec3f {
    let t = sc.sun_dir.w;
    var g = vec2f(0.0);
    for (var i = 0; i < 9; i++) {
        let f = 0.55 * pow(1.55, f32(i));
        let a = f32(i) * 1.9 + 0.6;
        let d = vec2f(cos(a), sin(a));
        let warp = 2.4 * noise2(p * f * 0.31 + f32(i) * 7.0);
        g += d * cos(dot(p, d) * f + warp + t * sqrt(9.8 * f)) * 0.050 * smoothstep(1.2, 4.0, 6.28 / f / px);
    }
    return normalize(vec3f(-g.x, 1.0, -g.y));
}
fn shade(px: vec2f, p: vec3f, n: vec3f, albedo: vec4f, glow: f32, wet: f32) -> vec3f {
    let v = normalize(sc.eye.xyz - p);
    let turn = ign(px);
    let dist = distance(sc.eye.xyz, p);
    let l = sc.sun_dir.xyz;
    let ndl = dot(n, l);
    let front = select(max(ndl, 0.0), mix(max(ndl, 0.0), 0.5 + 0.5 * ndl, 0.35), glow > 0.05);
    var sun = sun_light(p, n * select(1.0, 0.4, glow > 0.05), turn);
    let over = map_light(2, p + n * 0.25, 2.2 / sc.size.z, 12, turn);
    let open_ = mix(1.0, 0.30 + 0.70 * over.x, over.y);
    let near_ = near_occlusion(px, p, n, dist, turn);
    let ao = near_ * open_;
    var deep = vec3f(1.0);
    if (wet > 0.0) {
        deep = exp(-wet * vec3f(0.30, 0.055, 0.045));
        sun *= mix(1.0, caustic(p.xz + l.xz * wet), min(wet, 1.0) * exp(-wet * 0.06));
    }
    let up = 0.5 + 0.5 * n.y;
    let sky = mix(sc.horizon.rgb * 0.55, sc.sky.rgb * 0.75 + sc.horizon.rgb * 0.30, up);
    let bounce = (sc.sky.rgb * 0.5 + sc.sun.rgb * max(l.y, 0.0) * 0.55) * vec3f(0.15, 0.135, 0.10) * (1.0 - up);
    let f0 = 0.04;
    let hv = normalize(l + v);
    let ndh = max(dot(n, hv), 0.0); let ndv = max(dot(n, v), 1e-3);
    let a2 = pow(max(albedo.a, 0.06), 4.0);
    let d = ndh * ndh * (a2 - 1.0) + 1.0;
    let nl = max(ndl, 0.0);
    let g = 0.5 / (nl * sqrt(ndv * ndv * (1.0 - a2) + a2) + ndv * sqrt(nl * nl * (1.0 - a2) + a2) + 1e-4);
    let spec = (f0 + (1.0 - f0) * pow(1.0 - max(dot(v, hv), 0.0), 5.0)) * g * a2 / (3.14159 * d * d + 1e-6);
    var c = (albedo.rgb * front + spec * 3.14159 * nl) * sc.sun.rgb * sun;
    // light through a leaf from behind
    let through = pow(max(dot(-v, l), 0.0), 3.0) * 0.8 + 0.35 * max(-ndl, 0.0);
    c += albedo.rgb * vec3f(1.25, 1.25, 0.55) * glow * through * sc.sun.rgb * sun;
    // and light that has gone from leaf to leaf, which fills a crown with green
    let crown = (0.20 + 0.45 * over.x * over.y) * (0.45 + 0.55 * near_) * max(l.y, 0.0) * (1.0 - 0.8 * sun * front);
    c += albedo.rgb * vec3f(1.15, 1.25, 0.60) * glow * crown * sc.sun.rgb * select(1.0, 0.6, wet > 0.0);
    c += albedo.rgb * (sky + bounce) * mix(ao, sqrt(ao), min(glow * 1.5, 0.7));
    let gloss = 1.0 - smoothstep(0.06, 0.6, albedo.a);
    let fr = f0 + (max(1.0 - albedo.a, f0) - f0) * pow(1.0 - ndv, 5.0);
    let rv = reflect(-v, n);
    c += fr * gloss * ao * mix(vec3f(0.07, 0.085, 0.05), sky_plain(rv), smoothstep(-0.05, 0.12, rv.y));
    return c * deep;
}
fn lit(at: vec2i, px: vec2f) -> vec4f {
    let d = textureLoad(g_depth, at, 0);
    let p = world_at(px, d);
    let a = textureLoad(g_albedo, at, 0);
    let n = textureLoad(g_normal, at, 0);
    let land = n.w < 0.0;
    let mark = select(floor(n.w * 0.5), 0.0, land);
    let glow = select(n.w - 2.0 * mark, 0.0, land);
    var c = shade(px, p, normalize(n.xyz), a, glow, max(sc.horizon.w - p.y, 0.0));
    let ink = select(0.0, clamp(-n.w - 1.0, 0.0, 1.0), land);
    c = mix(c, a.rgb * 0.9, ink * 0.8);
    // what the pointer is on, and what is chosen
    if (mark > 0.5) {
        let rim = pow(1.0 - abs(dot(normalize(n.xyz), normalize(sc.eye.xyz - p))), 2.0);
        c += select(vec3f(0.55, 0.45, 0.30), vec3f(1.0, 0.10, 0.45), mark > 1.5) * (0.10 + 0.9 * rim) * 0.8;
    }
    return vec4f(c, d);
}
fn sea_haze(c: vec3f, dist: f32, depth: f32) -> vec3f {
    let body = vec3f(0.012, 0.115, 0.145) * exp(-max(depth, 0.0) * 0.05) * (0.4 + 0.12 * luma(sc.sun.rgb)) * 2.0;
    return mix(body, c, exp(-dist * vec3f(0.17, 0.060, 0.052)));
}
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let at = vec2i(pos.xy);
    let view = normalize(world_at(pos.xy, 0.9999) - sc.eye.xyz);
    let d = textureLoad(g_depth, at, 0);
    let water = sc.horizon.w;
    let dive = sc.eye.y < water;
    let hit = world_at(pos.xy, d);
    var dist = select(distance(hit, sc.eye.xyz), 9000.0, d >= 1.0);
    let to = (water - sc.eye.y) / select(view.y, 1e-5, abs(view.y) < 1e-5);
    var c: vec3f;
    if (dive) {
        if (d < 1.0 && dist < to || to < 0.0) {
            c = select(vec3f(0.0), lit(at, pos.xy).rgb, d < 1.0);
            c = sea_haze(c, min(dist, 400.0), water - sc.eye.y);
        } else {
            // up through the surface: a bright round window
            let q = sc.eye.xyz + view * to;
            let n = waves(q.xz, to * sc.eye.w);
            let out_ = refract(view, -n, 1.33);
            let up = select(vec3f(0.02, 0.13, 0.16), sky_plain(normalize(out_)) * 0.9, dot(out_, out_) > 0.0);
            c = sea_haze(up, to, 0.0);
        }
        return vec4f(c, d);
    }
    if (to > 0.0 && to < dist) {
        let q = sc.eye.xyz + view * to;
        let px = to * sc.eye.w;
        let n = waves(q.xz, px);
        let r = reflect(view, n);
        let f = 0.02 + 0.98 * pow(1.0 - max(dot(n, -view), 0.0), 5.0);
        // look a little aside, as bent light does, unless something stands there
        var bed: vec3f;
        var long = min(dist - to, 60.0);
        var under = max(water - hit.y, 0.0);
        var refracted = false;
        let side = pos.xy + n.xz * min(under, 1.0) * 0.16 / px * 0.35;
        if (all(side > vec2f(0.0)) && all(side < sc.size.xy)) {
            let side_i = vec2i(side);
            let od = textureLoad(g_depth, side_i, 0);
            if (od < 1.0) {
                let o = world_at(side, od);
                if (o.y < water - 0.02) {
                    bed = lit(side_i, side).rgb;
                    long = distance(o, q);
                    under = water - o.y;
                    refracted = true;
                }
            }
        }
        if (!refracted) {
            if (d >= 1.0) { bed = sky_colour(view); } else { bed = lit(at, pos.xy).rgb; }
        }
        let body = vec3f(0.008, 0.070, 0.082) * (0.35 + 0.16 * luma(sc.sun.rgb));
        bed = mix(body, bed, exp(-long * vec3f(0.36, 0.105, 0.095)));
        c = mix(bed, sky_plain(vec3f(r.x, max(r.y, 0.02), r.z)), f);
        let hv = normalize(sc.sun_dir.xyz - view);
        c += sc.sun.rgb * 5.0 * pow(max(dot(n, hv), 0.0), 900.0);
        // foam where it runs up the sand
        let lace = noise2(q.xz * 3.1 + sc.sun_dir.w * 0.2) * 0.6 + noise2(q.xz * 9.0) * 0.4;
        let wash = 0.16 + 0.10 * sin(sc.sun_dir.w * 0.7 + 5.0 * noise2(q.xz * 0.12));
        let foam = smoothstep(wash, 0.0, under + (lace - 0.5) * 0.18) * smoothstep(0.30, 0.55, lace);
        c = mix(c, vec3f(0.75) * (sc.sun.rgb * 0.45 * max(sc.sun_dir.y, 0.0) + sc.sky.rgb * 0.6), foam * 0.85);
        dist = to;
    } else if (d >= 1.0) {
        c = sky_colour(view);
    } else {
        c = lit(at, pos.xy).rgb;
    }
    if (dist < 8000.0) {
        let h = 1.0 - exp(-dist * sc.sky.w);
        c = mix(c, sky_plain(normalize(vec3f(view.x, max(view.y, 0.02), view.z))), h);
    }
    return vec4f(max(c, vec3f(0.0)), d);
}
