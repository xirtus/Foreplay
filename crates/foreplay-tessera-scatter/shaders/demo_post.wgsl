// SPDX-License-Identifier: MPL-2.0
// Picture finishing for the demo: light shafts through the sun's shadow map, contact shade,
// haze, depth of field, bloom and a film curve. None of this is needed to use Tessera.

struct Post {
    inv_view_proj: mat4x4f,
    shadow_vp: mat4x4f,
    eye: vec4f,          // w = focus distance (m)
    sun: vec4f,          // direction to the sun, w = lens blur (pixels at infinity for a 1 m focus)
    size: vec4f,         // output width, height, supersampling, 1 = plain colours
};
@group(0) @binding(0) var<uniform> post: Post;
@group(0) @binding(1) var smp: sampler;
@group(0) @binding(2) var smp_cmp: sampler_comparison;
@group(0) @binding(3) var scene: texture_2d<f32>;
@group(0) @binding(4) var scene_depth: texture_depth_2d;
@group(0) @binding(5) var shadow_map: texture_depth_2d;
@group(0) @binding(6) var shafts: texture_2d<f32>;
@group(0) @binding(7) var picture: texture_2d<f32>;
@group(0) @binding(8) var bloom: texture_2d<f32>;

struct Full { @builtin(position) pos: vec4f, @location(0) uv: vec2f };

@vertex
fn vs_full(@builtin(vertex_index) i: u32) -> Full {
    let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    return Full(vec4f(p * 2.0 - 1.0, 0.0, 1.0), vec2f(p.x, 1.0 - p.y));
}

fn grain(p: vec2f) -> f32 { return fract(52.9829189 * fract(dot(p, vec2f(0.06711056, 0.00583715)))); }

fn depth_at(uv: vec2f) -> f32 {
    let n = vec2i(textureDimensions(scene_depth));
    return textureLoad(scene_depth, clamp(vec2i(uv * vec2f(n)), vec2i(0), n - 1), 0);
}
fn world_at(uv: vec2f, d: f32) -> vec3f {
    let h = post.inv_view_proj * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);
    return h.xyz / h.w;
}

fn haze_colour(dir: vec3f) -> vec3f {
    let s = max(dot(dir, normalize(post.sun.xyz)), 0.0);
    let base = mix(vec3f(0.12, 0.17, 0.09), vec3f(0.30, 0.38, 0.22), smoothstep(-0.05, 0.45, dir.y));
    return base + vec3f(1.05, 0.82, 0.40) * (0.45 * pow(s, 3.0) + 1.0 * pow(s, 16.0));
}

@fragment
fn fs_shafts(i: Full) -> @location(0) vec4f {
    let d = depth_at(i.uv);
    let far = world_at(i.uv, min(d, 0.99999));
    let ray = far - post.eye.xyz;
    let len = min(length(ray), 9.0);
    let dir = normalize(ray);
    var lit = 0.0;
    let j = grain(i.pos.xy);
    for (var k = 0; k < 48; k = k + 1) {
        let t = (f32(k) + j) / 48.0 * len;
        let p = post.eye.xyz + dir * t;
        let q = post.shadow_vp * vec4f(p, 1.0);
        let uv = q.xy * vec2f(0.5, -0.5) + 0.5;
        var s = 0.55;
        if (all(abs(q.xy) < vec2f(1.0)) && q.z < 1.0) { s = textureSampleCompareLevel(shadow_map, smp_cmp, uv, q.z) * 1.15 - 0.15; }
        lit += s * exp(-0.35 * max(p.y, 0.0));
    }
    return vec4f(lit / 48.0 * len, 0.0, 0.0, 1.0);
}

@fragment
fn fs_resolve(i: Full) -> @location(0) vec4f {
    let ss = i32(post.size.z);
    let base = vec2i(i.pos.xy) * ss;
    var c = vec3f(0.0);
    for (var y = 0; y < ss; y = y + 1) {
        for (var x = 0; x < ss; x = x + 1) {
            let s = max(textureLoad(scene, base + vec2i(x, y), 0).rgb, vec3f(0.0));
            c += s / (1.0 + max(s.r, max(s.g, s.b)));      // tame fireflies while averaging
        }
    }
    c /= f32(ss * ss);
    c = c / max(1.0 - max(c.r, max(c.g, c.b)), 1e-3);
    let d = depth_at(i.uv);
    let p = world_at(i.uv, min(d, 0.99999));
    let ray = p - post.eye.xyz;
    let dist = length(ray);
    let dir = ray / dist;
    if (d >= 1.0) { c = haze_colour(dir) * 1.15; }
    else {
        // contact shade: how much of a small ball around the point is filled
        let px = 1.0 / post.size.xy;
        let r_world = 0.05 + 0.012 * dist;
        let r_uv = clamp(r_world / dist * 1.4, 4.0 * px.y, 0.10);
        let turn = 6.2831853 * grain(i.pos.xy + 17.0);
        var shade = 0.0;
        for (var k = 0; k < 14; k = k + 1) {
            let r = (f32(k) + 0.5) / 14.0;
            let a = turn + f32(k) * 2.3999632;
            let uv = i.uv + r * r_uv * vec2f(cos(a) * post.size.y / post.size.x, sin(a));
            let q = world_at(uv, depth_at(uv));
            let gap = dist - distance(q, post.eye.xyz);
            shade += smoothstep(0.05, 0.6, gap / (r_world * (0.3 + r))) * smoothstep(3.5, 1.2, gap / r_world);
        }
        c *= mix(1.0, 0.30, shade / 14.0);
    }
    if (post.size.w == 0.0) {
        var g = 0.0; var w = 0.0;
        let step = 2.0 / vec2f(textureDimensions(shafts));
        for (var y = -2; y <= 2; y = y + 1) {
            for (var x = -2; x <= 2; x = x + 1) {
                let k = exp(-f32(x * x + y * y) * 0.25);
                g += k * textureSampleLevel(shafts, smp, i.uv + vec2f(f32(x), f32(y)) * step * 0.75, 0.0).r;
                w += k;
            }
        }
        g /= w;
        let fog = 1.0 - exp(-max(dist - 1.2, 0.0) * 0.075);
        if (d < 1.0) { c = mix(c, haze_colour(dir), fog); }
        let s = max(dot(dir, normalize(post.sun.xyz)), 0.0);
        c += vec3f(1.0, 0.80, 0.44) * g * (0.020 + 0.13 * pow(s, 3.0));
    } else if (d >= 1.0) { c = vec3f(0.55, 0.58, 0.62); }
    // signed lens blur radius in pixels travels in alpha
    let focus = post.eye.w;
    let blur = post.sun.w * (1.0 / focus - 1.0 / max(dist, 0.02)) * post.size.y / 1080.0;
    return vec4f(c, clamp(blur, -26.0, 20.0));
}

@fragment
fn fs_bloom(i: Full) -> @location(0) vec4f {
    var c = vec3f(0.0); var w = 0.0;
    let px = 1.0 / post.size.xy;
    for (var y = -7; y <= 7; y = y + 1) {
        for (var x = -7; x <= 7; x = x + 1) {
            let k = exp(-f32(x * x + y * y) / 26.0);
            let s = textureSampleLevel(picture, smp, i.uv + vec2f(f32(x), f32(y)) * px * 5.0, 0.0).rgb;
            c += k * min(s, vec3f(6.0)) * smoothstep(0.5, 1.8, max(s.r, max(s.g, s.b)));
            w += k;
        }
    }
    return vec4f(c / w, 1.0);
}

fn film(x: vec3f) -> vec3f {
    let a = max(x * 0.92, vec3f(0.0));
    return clamp((a * (2.51 * a + 0.03)) / (a * (2.43 * a + 0.59) + 0.14), vec3f(0.0), vec3f(1.0));
}

@fragment
fn fs_final(i: Full) -> @location(0) vec4f {
    let px = 1.0 / post.size.xy;
    let mid = textureSampleLevel(picture, smp, i.uv, 0.0);
    if (post.size.w != 0.0) { return vec4f(pow(film(mid.rgb * 1.25), vec3f(1.0 / 2.2)), 1.0); }
    var c = mid.rgb; var w = 1.0;
    let turn = 6.2831853 * grain(i.pos.xy + 5.0);
    for (var k = 0; k < 72; k = k + 1) {
        let r = sqrt((f32(k) + 0.5) / 72.0) * 26.0 * post.size.y / 1080.0;
        let a = f32(k) * 2.3999632 + turn * 0.15;
        let s = textureSampleLevel(picture, smp, i.uv + r * vec2f(cos(a), sin(a)) * px, 0.0);
        // a sample reaches this pixel if its own disc is wide enough; sharp things stay sharp
        let reach = select(min(abs(s.a), abs(mid.a) * 1.5), abs(s.a), s.a < 0.0);
        let k2 = smoothstep(r - 1.0, r + 1.0, reach) * (1.0 + 0.6 * min(max(s.r, s.g), 3.0));
        c += s.rgb * k2; w += k2;
    }
    c = c / w + textureSampleLevel(bloom, smp, i.uv, 0.0).rgb * 0.22;
    let e = i.uv - 0.5;
    c *= 1.0 - 0.55 * dot(e, e);
    c = film(c * vec3f(1.03, 1.0, 0.95));
    c = mix(vec3f(dot(c, vec3f(0.2126, 0.7152, 0.0722))), c, 1.08);
    return vec4f(pow(clamp(c, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2)), 1.0);
}
