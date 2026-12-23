// SPDX-License-Identifier: MPL-2.0
// Flames and smoke, walked through ray by ray, and the light they throw on what stands around.

struct Shot {
    inv_view_proj: mat4x4f,
    eye: vec4f,             // Y up; w = time
    lo: vec4f,              // building axes; w = cell size
    size: vec4f,            // metres; w = lamps
    sun: vec4f,             // Y up
    sun_colour: vec4f,
    sky: vec4f,
};
@group(0) @binding(0) var<uniform> s: Shot;
@group(0) @binding(1) var depth: texture_depth_2d;
@group(0) @binding(2) var albedo: texture_2d<f32>;
@group(0) @binding(3) var normal: texture_2d<f32>;
@group(0) @binding(4) var lin: sampler;
@group(0) @binding(5) var gas: texture_3d<f32>;
@group(0) @binding(6) var vel: texture_3d<f32>;
@group(0) @binding(7) var glow: texture_3d<f32>;
@group(0) @binding(8) var sunny: texture_3d<f32>;

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}
fn hash(c: vec3i) -> f32 {
    var h = bitcast<u32>(c.x) * 0x8da6b343u ^ bitcast<u32>(c.y) * 0xd8163841u ^ bitcast<u32>(c.z) * 0xcb1ab31fu;
    h ^= h >> 13u; h *= 0x5bd1e995u; h ^= h >> 15u;
    return f32(h & 0xffffffu) / 16777215.0;
}
fn noise(q: vec3f) -> f32 {
    let c = vec3i(floor(q)); let t = fract(q); let f = t * t * (3.0 - 2.0 * t);
    let a = mix(mix(hash(c), hash(c + vec3i(1, 0, 0)), f.x), mix(hash(c + vec3i(0, 1, 0)), hash(c + vec3i(1, 1, 0)), f.x), f.y);
    let b = mix(mix(hash(c + vec3i(0, 0, 1)), hash(c + vec3i(1, 0, 1)), f.x), mix(hash(c + vec3i(0, 1, 1)), hash(c + vec3i(1, 1, 1)), f.x), f.y);
    return mix(a, b, f.z);
}
/// Detail finer than the grid that travels with the gas: two layers take turns.
fn carried(q: vec3f, v: vec3f, scale: vec3f) -> f32 {
    let beat = s.eye.w / 0.7;
    let a = fract(beat); let b = fract(beat + 0.5);
    let qa = (q - v * (a - 0.5) * 0.7) * scale + floor(beat) * 7.3;
    let qb = (q - v * (b - 0.5) * 0.7) * scale + floor(beat + 0.5) * 11.9 + 40.0;
    let na = noise(qa) * 0.6 + noise(qa * 2.3 + 3.1) * 0.27 + noise(qa * 5.1 + 8.7) * 0.13;
    let nb = noise(qb) * 0.6 + noise(qb * 2.3 + 3.1) * 0.27 + noise(qb * 5.1 + 8.7) * 0.13;
    let w = abs(2.0 * a - 1.0);
    // mixing flattens both, so stretch it back
    let m = mix(na, nb, w);
    return clamp((m - 0.5) * 1.25 / sqrt(w * w + (1.0 - w) * (1.0 - w)) + 0.5, 0.0, 1.0);
}
fn ign(q: vec2f) -> f32 { return fract(52.9829189 * fract(dot(q, vec2f(0.06711056, 0.00583715)))); }
fn world_at(px: vec2f, d: f32, size: vec2f) -> vec3f {
    let w = s.inv_view_proj * vec4f(px / size * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), d, 1.0);
    return w.xyz / w.w;
}
fn zup(q: vec3f) -> vec3f { return vec3f(q.x, -q.z, q.y); }
const FIRE = vec3f(1.0, 0.40, 0.085);

@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let size = vec2f(textureDimensions(depth));
    let d = textureLoad(depth, vec2i(pos.xy), 0);
    let hit = world_at(pos.xy, min(d, 0.99999), size);
    let eye = zup(s.eye.xyz);
    let to = zup(hit) - eye;
    let far = length(to);
    let ray = to / far;
    let hi = s.lo.xyz + s.size.xyz;
    let t0 = (s.lo.xyz - eye) / ray; let t1 = (hi - eye) / ray;
    let near3 = min(t0, t1); let far3 = max(t0, t1);
    let start = max(max(near3.x, max(near3.y, near3.z)), 0.0);
    let end = min(min(far3.x, min(far3.y, far3.z)), far);

    // fire light on the surface behind
    var c = vec3f(0.0);
    if (d < 1.0) {
        let a = textureLoad(albedo, vec2i(pos.xy), 0).rgb;
        let nm = textureLoad(normal, vec2i(pos.xy), 0);
        let n = zup(normalize(nm.xyz));
        let q = zup(hit) + n * 0.45;
        let u = (q - s.lo.xyz) / s.size.xyz;
        let e = textureSampleLevel(glow, lin, clamp(u, vec3f(0.0), vec3f(1.0)), 0.0);
        // beyond the grid it fades with distance
        let out = length((u - clamp(u, vec3f(0.0), vec3f(1.0))) * s.size.xyz);
        let lit = max(dot(n, e.xyz), 0.0) + 0.16 * e.w;
        c = min(a, vec3f(1.0)) * FIRE * lit * 3.6 / (1.0 + 0.06 * out * out);
    }
    var through = 1.0;
    var sum = vec3f(0.0);
    if (end > start) {
        let phase = 0.35 + 0.75 * pow(max(dot(ray, zup(s.sun.xyz)), 0.0), 3.0);
        var t = start + 0.11 * ign(pos.xy);
        for (var i = 0; i < 640 && t < end && through > 0.012; i++) {
            let q = eye + ray * t;
            let u = (q - s.lo.xyz) / s.size.xyz;
            let raw = textureSampleLevel(gas, lin, u, 0.0);
            if (raw.x < 0.10 && raw.y < 0.012) { t += 0.20; continue; }
            let step = 0.042 + 0.12 * (1.0 - smoothstep(0.1, 0.4, raw.x)) + 0.002 * t;
            let v = textureSampleLevel(vel, lin, u, 0.0).xyz;
            let edge = min(u, 1.0 - u) * s.size.xyz;
            let fade = smoothstep(0.0, 1.2, min(edge.x, edge.y)) * smoothstep(0.0, 4.5, (1.0 - u.z) * s.size.z);
            // soot: puffs with hard, curled edges
            var sigma = 0.0;
            var body = vec3f(0.0);
            if (raw.y > 0.012) {
                let n = carried(q, v, vec3f(1.5, 1.5, 1.25));
                let soot = max(raw.y * (0.35 + 1.5 * n) - 0.16 * (1.0 - n) * (1.0 - raw.y * 0.5), 0.0) * fade;
                sigma = min(soot * 11.0, 14.0);
                let e = textureSampleLevel(glow, lin, u, 0.0);
                let sun = textureSampleLevel(sunny, lin, u, 0.0).x;
                let shade = 0.030 + 0.085 * (1.0 - smoothstep(0.1, 1.1, soot));
                body = shade * (s.sun_colour.rgb * sun * phase * 0.55 + s.sky.rgb * (0.35 + 0.45 * sun) + FIRE * vec3f(1.0, 0.8, 0.6) * min(e.w, 6.0) * 1.1);
            }
            var fire = vec3f(0.0);
            var thick = 0.0;
            if (raw.x > 0.10) {
                // tongues are long along the flow
                let up = clamp(length(v) * 0.22, 0.0, 1.0);
                let n = carried(q, v, vec3f(4.6, 4.6, mix(3.4, 1.35, up)));
                let hot = raw.x * (0.42 + 1.22 * n) - 0.14 * (1.0 - n);
                let f = smoothstep(0.23, 0.52, hot) * fade;
                let ramp = clamp((hot - 0.23) / 0.72, 0.0, 1.0);
                let colour = mix(vec3f(0.95, 0.10, 0.008), mix(vec3f(1.0, 0.36, 0.045), vec3f(1.0, 0.63, 0.19), smoothstep(0.35, 0.95, ramp)), smoothstep(0.0, 0.42, ramp));
                fire = colour * f * (3.2 + 17.0 * ramp * ramp);
                thick = 2.6 * f;
            }
            let all_ = sigma + thick;
            if (all_ > 1e-4) {
                let keep = exp(-all_ * step);
                sum += through * (1.0 - keep) * (body * sigma + fire * thick) / all_;
                through *= keep;
            }
            t += step;
        }
    }
    return vec4f(sum + c * through, 1.0 - through);
}
