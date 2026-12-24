// SPDX-License-Identifier: MPL-2.0
// Finishing: small-scale contact shade, wet ground reflecting the picture, film curve.

struct Post { inv: mat4x4f, vp: mat4x4f, eye: vec4f, size: vec4f, sun: vec4f, sun_col: vec4f, air: vec4f };
@group(0) @binding(0) var<uniform> post: Post;
@group(0) @binding(1) var scene: texture_2d<f32>;
@group(0) @binding(2) var normals: texture_2d<f32>;
@group(0) @binding(3) var depths: texture_depth_2d;
@group(0) @binding(4) var air: texture_2d<f32>;

@vertex
fn vs_full(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}
fn grain(p: vec2f) -> f32 { return fract(52.9829189 * fract(dot(p, vec2f(0.06711056, 0.00583715)))); }
fn px_of(uv: vec2f) -> vec2i {
    let n = vec2i(textureDimensions(depths));
    return clamp(vec2i(uv * vec2f(n)), vec2i(0), n - 1);
}
fn world_at(uv: vec2f, d: f32) -> vec3f {
    let h = post.inv * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);
    return h.xyz / h.w;
}
fn film(x: vec3f) -> vec3f {
    let a = max(x, vec3f(0.0));
    return clamp((a * (2.51 * a + 0.03)) / (a * (2.43 * a + 0.59) + 0.14), vec3f(0.0), vec3f(1.0));
}
// dust in front of a place `there` metres away: light and what still shows through. Its picture
// is smaller, so neighbours that lie at another depth are left out.
fn haze(uv: vec2f, there: f32) -> vec4f {
    let n = vec2i(textureDimensions(air));
    if (n.x < 2) { return vec4f(0.0, 0.0, 0.0, 1.0); }
    let q = uv * vec2f(n) - 0.5;
    let c = vec2i(floor(q)); let f = q - floor(q);
    var sum = vec4f(0.0); var all = 0.0;
    for (var y = -1; y < 3; y = y + 1) {
        for (var x = -1; x < 3; x = x + 1) {
            let i = clamp(c + vec2i(x, y), vec2i(0), n - 1);
            let at = (vec2f(i) + 0.5) / vec2f(n);
            let deep = min(distance(world_at(at, textureLoad(depths, px_of(at), 0)), post.eye.xyz), 90.0);
            let e = (vec2f(f32(x), f32(y)) - f) / 1.6;
            let w = max(1.0 - dot(e, e) * 0.55, 0.0) * exp(-abs(deep - min(there, 90.0)) * 1.2) + 1e-5;
            sum += textureLoad(air, i, 0) * w; all += w;
        }
    }
    return sum / all;
}
// light scattered into the view by the air: warm round the sun, blue away from it by day
fn air_colour(d: vec3f) -> vec3f {
    if (DAY < 0.5) { return vec3f(0.95, 0.80, 0.66); }
    let s = max(dot(d, normalize(SUN)), 0.0);
    return mix(vec3f(0.56, 0.68, 0.86), vec3f(1.10, 0.92, 0.72), 0.75 * pow(s, 5.0));
}
@fragment
fn fs_final(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    SUN = post.sun.xyz; SUN_COL = post.sun_col.xyz; DRIFT = post.sun.w; DAY = post.air.y;
    let uv = pos.xy / post.size.xy;
    let ss = i32(post.size.z);
    let base = vec2i(pos.xy) * ss;
    var c = vec3f(0.0); var nr = vec4f(0.0); var hit_sky = 0.0;
    for (var y = 0; y < ss; y = y + 1) {
        for (var x = 0; x < ss; x = x + 1) {
            let q = base + vec2i(x, y);
            let d = textureLoad(depths, q, 0);
            var s = textureLoad(scene, q, 0).rgb;
            if (d >= 1.0) {
                let sub = (vec2f(q) + 0.5) / (post.size.xy * post.size.z);
                s = sky(normalize(world_at(sub, 0.999) - post.eye.xyz)); hit_sky += 1.0;
            }
            s = max(s, vec3f(0.0));
            c += s / (1.0 + max(s.r, max(s.g, s.b)));
            nr += textureLoad(normals, q, 0);
        }
    }
    let k = f32(ss * ss);
    c /= k; nr /= k; hit_sky /= k;
    c = c / max(1.0 - max(c.r, max(c.g, c.b)), 1e-3);
    let d = textureLoad(depths, px_of(uv), 0);
    if (d < 1.0) {
        let p = world_at(uv, d);
        let ray = p - post.eye.xyz;
        let dist = length(ray);
        let n = normalize(nr.xyz + vec3f(0.0, 1e-5, 0.0));
        let turn = 6.2831853 * grain(pos.xy);
        var shade = 0.0;
        for (var o = 0; o < 2; o = o + 1) {
            let rad = select(0.035, 0.16, o == 1);
            let r_uv = clamp(rad / dist * post.eye.w / post.size.y, 1.5 / post.size.y, 0.08);
            var sum = 0.0;
            for (var i = 0; i < 12; i = i + 1) {
                let r = sqrt((f32(i) + 0.5) / 12.0);
                let a = turn + f32(i) * 2.3999632;
                let q_uv = uv + r * r_uv * vec2f(cos(a) * post.size.y / post.size.x, sin(a));
                let q = world_at(q_uv, textureLoad(depths, px_of(q_uv), 0)) - p;
                let l = length(q);
                sum += max(dot(q, n) - 0.0015 - 0.0006 * dist, 0.0) / (l * l + 1e-5) * l * smoothstep(rad * 2.2, rad * 0.6, l);
            }
            shade += sum / 12.0;
        }
        c *= mix(1.0, clamp(1.0 - 1.05 * shade, 0.22, 1.0), 1.0 - hit_sky);
        // wet ground: march the mirrored ray through the depth picture
        if (nr.w > 0.002) {
            let dir = reflect(ray / dist, n);
            var t = 0.05 + 0.004 * dist + 0.05 * grain(pos.xy + 3.0); var last = 0.0;
            for (var i = 0; i < 90; i = i + 1) {
                let q = p + dir * t;
                let h = post.vp * vec4f(q, 1.0);
                let quv = h.xy / h.w * vec2f(0.5, -0.5) + 0.5;
                if (h.w <= 0.0 || any(quv < vec2f(0.0)) || any(quv > vec2f(1.0))) { break; }
                let dq = textureLoad(depths, px_of(quv), 0);
                let there = distance(world_at(quv, dq), post.eye.xyz);
                let gap = distance(q, post.eye.xyz) - there;
                if (dq < 1.0 && gap > 0.0 && gap < 0.25 + 0.16 * t) {
                    let fade = smoothstep(0.0, 0.05, min(min(quv.x, 1.0 - quv.x), min(quv.y, 1.0 - quv.y)));
                    let seen = min(textureLoad(scene, px_of(quv), 0).rgb, vec3f(4.0));
                    let was = surroundings(normalize(vec3f(dir.x, abs(dir.y) + 0.001, dir.z)));
                    c = max(c + (seen - was) * nr.w * fade, c * 0.2);
                    break;
                }
                last = t;
                t = t * 1.075 + 0.02;
            }
        }
        c = mix(c, air_colour(ray / dist), 1.0 - exp(-max(dist - 6.0, 0.0) * post.air.x));
    }
    var dusty = haze(uv, distance(world_at(uv, d), post.eye.xyz));
    // smoke comes with what it hides, dust with what it leaves
    if (post.air.z > 0.5) { dusty.a = 1.0 - dusty.a; }
    c = c * dusty.a + dusty.rgb;
    let e = uv - 0.5;
    c *= (1.0 - 0.45 * dot(e, e)) * post.size.w;
    c = film(c);
    c = mix(c, c * c * (3.0 - 2.0 * c), 0.45);
    c = mix(vec3f(dot(c, vec3f(0.2126, 0.7152, 0.0722))), c, 0.93);
    return vec4f(pow(clamp(c, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2)) + (grain(pos.xy + 40.0) - 0.5) / 255.0, 1.0);
}
