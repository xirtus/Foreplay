// SPDX-License-Identifier: MPL-2.0
// Puts the layers together (fs_join), lights the air (fs_air), spreads glare (fs_glare) and
// finishes with contact shade and a film curve (fs_final).

struct Post { inv: mat4x4f, vp: mat4x4f, eye: vec4f, size: vec4f, sun_vp: mat4x4f, lo: vec4f, hi: vec4f };
@group(0) @binding(0) var<uniform> post: Post;
@group(0) @binding(1) var solid: texture_2d<f32>;
@group(0) @binding(2) var normals: texture_2d<f32>;
@group(0) @binding(3) var depths: texture_depth_2d;
@group(0) @binding(4) var mirror: texture_2d<f32>;
@group(0) @binding(5) var mirror_depth: texture_depth_2d;
@group(0) @binding(6) var clear_add: texture_2d<f32>;
@group(0) @binding(7) var clear_nrm: texture_2d<f32>;
@group(0) @binding(8) var clear_depth: texture_depth_2d;
@group(0) @binding(9) var sun_map: texture_depth_2d;
@group(0) @binding(10) var pane_map: texture_depth_2d;
@group(0) @binding(11) var joined: texture_2d<f32>;
@group(0) @binding(12) var air: texture_2d<f32>;
@group(0) @binding(13) var glare: texture_2d<f32>;
@group(0) @binding(20) var smooth_: sampler;

@vertex
fn vs_full(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}
fn grain(p: vec2f) -> f32 { return fract(52.9829189 * fract(dot(p, vec2f(0.06711056, 0.00583715)))); }
fn world_at(uv: vec2f, d: f32) -> vec3f {
    let h = post.inv * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);
    return h.xyz / h.w;
}
fn full_size() -> vec2f { return post.size.xy * post.size.z; }
fn px(uv: vec2f) -> vec2i { let n = vec2i(full_size()); return clamp(vec2i(uv * vec2f(n)), vec2i(0), n - 1); }

@fragment
fn fs_join(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let q = vec2i(pos.xy);
    let uv = pos.xy / full_size();
    let d0 = textureLoad(depths, q, 0);
    let dg = textureLoad(clear_depth, q, 0);
    let far = world_at(uv, 0.9999) - post.eye.xyz;
    let ray = normalize(far);
    var c = textureLoad(solid, q, 0).rgb;
    if (d0 >= 1.0) { c = sky(ray); }
    var touch = select(0.0, 1.0, d0 < 1.0);
    if (dg < d0) {
        let add = textureLoad(clear_add, q, 0);
        let nw = textureLoad(clear_nrm, q, 0);
        let p = world_at(uv, dg);
        let dist = distance(p, post.eye.xyz);
        if (add.a < 1.5) {
            c = c * nw.w * vec3f(0.95, 0.985, 0.96) + add.rgb;
        } else {
            touch = 0.0;
            let n = nw.xyz;
            let bend = n.xz * post.eye.w / post.size.y / max(dist, 1.0);
            let F = 0.02 + 0.98 * pow(1.0 - max(dot(-ray, normalize(mix(vec3f(0.0, 1.0, 0.0), n, 0.6))), 0.0), 5.0);
            // the mirror picture is flipped left to right
            var m_uv = vec2f(1.0 - uv.x, uv.y) + vec2f(-bend.x, bend.y) * vec2f(1.6, 3.2) * select(2.4, 5.0, add.a > 2.5);
            m_uv = clamp(m_uv, vec2f(0.001), vec2f(0.999));
            let up = reflect(ray, n);
            var seen = sky(normalize(vec3f(up.x, abs(up.y) + 0.002, up.z)));
            if (textureLoad(mirror_depth, px(m_uv), 0) < 1.0) { seen = textureLoad(mirror, px(m_uv), 0).rgb; }
            else if (all(p > post.lo.xyz) && all(p < post.hi.xyz)) {
                // sky seen over the pools comes through the roof glass
                seen = seen * 0.80 + vec3f(0.12, 0.12, 0.11);
            }
            if (add.a < 2.5) {
                let b_uv = clamp(uv + bend * vec2f(1.0, 1.0) * 1.5, vec2f(0.001), vec2f(0.999));
                var q1 = px(b_uv);
                if (textureLoad(depths, q1, 0) <= textureLoad(clear_depth, q1, 0)) { q1 = q; }
                let bed = world_at(uv, textureLoad(depths, q1, 0));
                let path = min(distance(bed, p), 9.0) * 1.0;
                let keep = exp(-vec3f(0.34, 0.085, 0.080) * path);
                c = textureLoad(solid, q1, 0).rgb * keep + vec3f(0.030, 0.130, 0.140) * (1.0 - keep);
                c = mix(c, seen, F) + add.rgb;
            } else {
                c = add.rgb + seen * F * (1.0 - nw.w);
            }
        }
    }
    return vec4f(min(max(c, vec3f(0.0)), vec3f(60.0)), touch);
}

// sunlight hanging in the air, marched at half size
@fragment
fn fs_air(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let uv = pos.xy * 2.0 / post.size.xy;
    let q = px(uv);
    var d = textureLoad(depths, q, 0);
    let dg = textureLoad(clear_depth, q, 0);
    let g = textureLoad(clear_depth, q, 0);
    if (g < d) { d = g; }
    let eye = post.eye.xyz;
    let end = world_at(uv, min(d, 0.99999));
    let ray = normalize(end - eye);
    let inv = 1.0 / ray;
    let a = (post.lo.xyz - eye) * inv; let b = (vec3f(post.hi.xy, post.hi.z) + vec3f(0.0, 16.0, 0.0) - eye) * inv;
    let near = max(max(min(a.x, b.x), max(min(a.y, b.y), min(a.z, b.z))), 0.0);
    let far = min(min(max(a.x, b.x), min(max(a.y, b.y), max(a.z, b.z))), distance(end, eye));
    if (far <= near) { return vec4f(0.0, 0.0, 0.0, 1.0); }
    let steps = 56;
    let dt = (far - near) / f32(steps);
    let s = max(dot(ray, normalize(SUN)), 0.0);
    let phase = 0.32 + 1.5 * pow(s, 5.0);
    var sum = 0.0;
    let j = grain(pos.xy);
    for (var i = 0; i < steps; i = i + 1) {
        let t = near + dt * (f32(i) + j);
        let p = eye + ray * t;
        let h = post.sun_vp * vec4f(p, 1.0);
        let c = vec2i((h.xy * vec2f(0.5, -0.5) + 0.5) * vec2f(textureDimensions(sun_map)));
        // lit, and lit through glass
        if (textureLoad(sun_map, c, 0) > h.z && textureLoad(pane_map, c, 0) < h.z) { sum += exp(-post.lo.w * (t - near)); }
    }
    let lit = SUN_COL * 0.95 * phase * sum * dt * post.lo.w;
    let gone = exp(-post.lo.w * 0.9 * (far - near));
    return vec4f(lit + vec3f(0.50, 0.52, 0.52) * (1.0 - gone) * 0.5, gone);
}

@fragment
fn fs_glare(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    var c = vec3f(0.0); var w = 0.0;
    let k = 8.0 * post.size.z;
    for (var y = -9; y <= 9; y = y + 1) {
        for (var x = -9; x <= 9; x = x + 1) {
            let o = vec2f(f32(x), f32(y));
            let g = exp(-dot(o, o) / 22.0) + 0.10 * exp(-dot(o, o) / 90.0);
            let q = clamp(vec2i((pos.xy + o * 0.9) * k), vec2i(0), vec2i(full_size()) - 1);
            c += min(textureLoad(joined, q, 0).rgb, vec3f(5.0)) * g; w += g;
        }
    }
    return vec4f(c / w, 1.0);
}

fn film(x: vec3f) -> vec3f {
    let a = max(x, vec3f(0.0));
    return clamp((a * (2.51 * a + 0.03)) / (a * (2.43 * a + 0.59) + 0.14), vec3f(0.0), vec3f(1.0));
}
@fragment
fn fs_final(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let uv = pos.xy / post.size.xy;
    let ss = i32(post.size.z);
    let base = vec2i(pos.xy) * ss;
    var c = vec3f(0.0); var nr = vec3f(0.0); var touch = 0.0;
    for (var y = 0; y < ss; y = y + 1) {
        for (var x = 0; x < ss; x = x + 1) {
            let q = base + vec2i(x, y);
            let s = textureLoad(joined, q, 0);
            c += s.rgb / (1.0 + max(s.r, max(s.g, s.b)));
            nr += textureLoad(normals, q, 0).xyz;
            touch += s.a;
        }
    }
    let k = f32(ss * ss);
    c /= k; touch /= k;
    c = c / max(1.0 - max(c.r, max(c.g, c.b)), 1e-3);
    let d = textureLoad(depths, px(uv), 0);
    let dist = distance(world_at(uv, min(d, 0.99999)), post.eye.xyz);
    if (d < 1.0 && touch > 0.0) {
        let p = world_at(uv, d);
        let n = normalize(nr + vec3f(0.0, 1e-5, 0.0));
        let turn = 6.2831853 * grain(pos.xy);
        var shade = 0.0;
        for (var o = 0; o < 2; o = o + 1) {
            let rad = select(0.06, 0.45, o == 1);
            let r_uv = clamp(rad / dist * post.eye.w / post.size.y, 1.5 / post.size.y, 0.08);
            var sum = 0.0;
            for (var i = 0; i < 12; i = i + 1) {
                let r = sqrt((f32(i) + 0.5) / 12.0);
                let a = turn + f32(i) * 2.3999632;
                let q_uv = uv + r * r_uv * vec2f(cos(a) * post.size.y / post.size.x, sin(a));
                let q = world_at(q_uv, textureLoad(depths, px(q_uv), 0)) - p;
                let l = length(q);
                sum += max(dot(q, n) - 0.0015 - 0.0008 * dist, 0.0) / (l * l + 1e-5) * l * smoothstep(rad * 2.2, rad * 0.6, l);
            }
            shade += sum / 12.0;
        }
        c *= mix(1.0, clamp(1.0 - 0.95 * shade, 0.25, 1.0), touch);
    }
    // the open air between far things and the eye
    let ray = normalize(world_at(uv, 0.999) - post.eye.xyz);
    if (d < 1.0) { c = mix(c, vec3f(0.70, 0.77, 0.84), (1.0 - exp(-max(dist - 60.0, 0.0) * 0.0009)) * 0.8); }
    // blurred, but only among points about as far away
    let reach = min(dist, distance(world_at(uv, min(textureLoad(clear_depth, px(uv), 0), 0.99999)), post.eye.xyz));
    var a = vec4f(0.0); var aw = 0.0;
    for (var y = -2; y <= 2; y = y + 1) {
        for (var x = -2; x <= 2; x = x + 1) { 
            let u = uv + vec2f(f32(x), f32(y)) * 2.0 / post.size.xy;
            let there = distance(world_at(u, min(min(textureLoad(depths, px(u), 0), textureLoad(clear_depth, px(u), 0)), 0.99999)), post.eye.xyz);
            let g = exp(-abs(there - reach) / (0.04 * reach + 0.1)) + 1e-4;
            a += textureSampleLevel(air, smooth_, u, 0.0) * g; aw += g;
        }
    }
    a /= aw;
    c = c * a.a + a.rgb;
    c = mix(c, textureSampleLevel(glare, smooth_, uv, 0.0).rgb, 0.085);
    let e = uv - 0.5;
    c *= (1.0 - 0.42 * dot(e, e)) * post.size.w;
    c = film(c);
    c = mix(c, c * c * (3.0 - 2.0 * c), 0.40);
    c = mix(vec3f(dot(c, vec3f(0.2126, 0.7152, 0.0722))), c, 1.02);
    return vec4f(pow(clamp(c, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2)) + (grain(pos.xy + 40.0) - 0.5) / 255.0, 1.0);
}
