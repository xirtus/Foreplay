// SPDX-License-Identifier: MPL-2.0
// Shade in corners, beams in the dust, glare round the lamps, and the eye that gets used to the dark.

@group(1) @binding(0) var lit: texture_2d<f32>;
@group(1) @binding(1) var nrm: texture_2d<f32>;
@group(1) @binding(2) var deep: texture_depth_2d;
@group(1) @binding(3) var air: texture_2d<f32>;
@group(1) @binding(4) var glare: texture_2d<f32>;

@vertex fn vs_full(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}
fn place(px: vec2f, full: vec2f, z: f32) -> vec3f {
    let q = room.back * vec4f(px / full * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), z, 1.0);
    return q.xyz / q.w;
}

@fragment fn fs_air(@builtin(position) at: vec4f) -> @location(0) vec4f {
    let full = floor(room.size.xy * 0.5);
    let z = textureLoad(deep, vec2i(at.xy * 2.0 * room.size.z), 0);
    let end = place(at.xy, full, z);
    let ray = end - room.cam.xyz;
    let far = length(ray);
    var sum = vec3f(0.0);
    let steps = 28;
    let jit = h3(vec3i(vec2i(at.xy), 7));
    for (var i = 0; i < steps; i = i + 1) {
        let p = room.cam.xyz + ray * (f32(i) + jit) / f32(steps);
        let thick = 0.55 + 0.9 * fbm3(p * vec3f(1.1, 1.7, 1.1));
        for (var k = 0; k < i32(room.cam.w); k = k + 1) {
            let L = room.lamps[k];
            let d = L.at.xyz - p;
            sum += L.colour.xyz * seen(k, p, 1, 0.0) * thick / (dot(d, d) + 0.06);
        }
    }
    return vec4f(sum * room.misc.x * far / f32(steps), far);
}

@fragment fn fs_glare(@builtin(position) at: vec4f) -> @location(0) vec4f {
    var c = vec3f(0.0);
    let s = 8.0 * room.size.z;
    for (var y = 0; y < 8; y = y + 1) { for (var x = 0; x < 8; x = x + 1) {
        c += min(textureLoad(lit, vec2i((floor(at.xy) + (vec2f(f32(x), f32(y)) + 0.5) / 8.0) * s), 0).rgb, vec3f(30.0));
    } }
    return vec4f(c / 64.0, 1.0);
}

fn aces(x: vec3f) -> vec3f { return clamp(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14), vec3f(0.0), vec3f(1.0)); }

@fragment fn fs_final(@builtin(position) at: vec4f) -> @location(0) vec4f {
    let n = i32(room.size.z);
    let full = room.size.xy * room.size.z;
    let base = vec2i(at.xy) * n;
    // shade in corners
    let mid = vec2f(base) + f32(n) * 0.5;
    let p = place(mid, full, textureLoad(deep, vec2i(mid), 0));
    let nn = normalize(textureLoad(nrm, vec2i(mid), 0).xyz + 1e-4);
    let turn = 6.2831853 * h3(vec3i(vec2i(at.xy), 3));
    var shut = 0.0;
    for (var i = 0; i < 24; i = i + 1) {
        let u = (f32(i) + 0.5) / 24.0;
        let a = f32(i) * 2.3999632 + turn;
        let r = 0.42 * u * u + 0.012;
        let ball = vec3f(cos(a) * sqrt(1.0 - u * u), u, sin(a) * sqrt(1.0 - u * u));
        let t = normalize(select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(nn.y) > 0.7) - nn * dot(nn, select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(nn.y) > 0.7)));
        let q = p + nn * 0.006 + (t * ball.x + nn * ball.y + cross(nn, t) * ball.z) * r;
        let v = room.vp * vec4f(q, 1.0);
        let s = v.xy / v.w * vec2f(0.5, -0.5) + 0.5;
        if (any(s < vec2f(0.0)) || any(s > vec2f(1.0))) { continue; }
        let hit = place(s * full, full, textureLoad(deep, vec2i(s * full), 0));
        let nearer = distance(room.cam.xyz, q) - distance(room.cam.xyz, hit);
        shut += select(0.0, smoothstep(0.9, 0.2, nearer), nearer > 0.004);
    }
    let open = pow(1.0 - shut / 24.0, 1.6);
    var c = vec3f(0.0);
    for (var y = 0; y < n; y = y + 1) { for (var x = 0; x < n; x = x + 1) {
        let v = textureLoad(lit, base + vec2i(x, y), 0);
        // bright points must not make stairs
        let k = v.rgb * mix(mix(0.35, 1.0, open), 1.0, v.a);
        c += k / (1.0 + max(k.r, max(k.g, k.b)) * room.size.w);
    } }
    c /= f32(n * n);
    c = c / max(1.0 - max(c.r, max(c.g, c.b)) * room.size.w, 0.02);
    let uv = at.xy / room.size.xy;
    // the air is drawn at half size: take it from places as far away as this one
    let own = distance(p, room.cam.xyz);
    var beam = vec3f(0.0); var bw = 1e-5;
    for (var y = -1; y <= 1; y = y + 1) { for (var x = -1; x <= 1; x = x + 1) {
        let q = clamp(vec2i(at.xy * 0.5) + vec2i(x, y), vec2i(0), vec2i(room.size.xy * 0.5) - 1);
        let a = textureLoad(air, q, 0);
        let d = vec2f(q) + 0.5 - at.xy * 0.5;
        let w = exp(-dot(d, d) * 1.2) * (0.0005 + exp(-abs(a.a - own) * 9.0 / own));
        beam += a.rgb * w; bw += w;
    } }
    c += beam / bw;
    var g = vec3f(0.0); var gw = 0.0;
    for (var i = 0; i < 40; i = i + 1) {
        let r = pow((f32(i) + 0.5) / 40.0, 1.6) * 0.16;
        let a = f32(i) * 2.3999632;
        let w = 1.0 / (0.02 + r);
        g += textureSampleLevel(glare, smooth_, uv + r * vec2f(cos(a) * room.size.y / room.size.x, sin(a)), 0.0).rgb * w; gw += w;
    }
    c = mix(c, g / gw, 0.07) * room.size.w;
    let e = uv - 0.5;
    c *= 1.0 - 0.55 * dot(e, e);
    return vec4f(aces(c), 1.0);
}
