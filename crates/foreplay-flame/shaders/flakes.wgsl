// SPDX-License-Identifier: MPL-2.0
// Burnt flakes in the wind of the fire: carried by the gas, tumbling, glowing until they are ash.

struct Shot {
    view_proj: mat4x4f,
    eye: vec4f,             // w = size of a pixel a metre away
    origin: vec4f,          // lowest corner of the gas; w = cell
    n: vec4f,               // cells; w = seconds since the start
    wind: vec4f,            // x, z in m/s; y = height where it is reached; w = time step
    sky: vec4f,             // light from above; w = brightness of what glows
    sun: vec4f,             // towards the light; w = m² of light a gram of soot stops
    sun_colour: vec4f,      // w = contrast of what glows
    ground: vec4f,          // w = m² a kilogram of dust stops
};
struct Flake {
    at: vec4f,              // w = age, s
    vel: vec4f,             // w = life, s (0 = none)
    look: vec4f,            // half its length in metres, seed 0..1, 1000 K, share gone to ash
    more: vec4f,            // how fast it sinks, m/s
};
@group(0) @binding(0) var<uniform> s: Shot;
@group(0) @binding(1) var lin: sampler;
@group(0) @binding(2) var gas: texture_3d<f32>;
@group(0) @binding(3) var vel: texture_3d<f32>;

const T0 = 0.293;
fn dice(seed: f32, k: f32) -> f32 { return fract(sin(seed * 917.3 + k * 78.233) * 43758.5453); }
fn wind_at(y: f32) -> vec3f { return vec3f(s.wind.x, 0.0, s.wind.z) * clamp(pow(max(y, 0.0) / max(s.wind.y, 0.1), 0.2), 0.0, 1.4); }
fn inside(u: vec3f) -> bool { return all(u > vec3f(0.0)) && all(u < vec3f(1.0)); }
fn flow(q: vec3f) -> vec3f {
    let size = s.n.xyz * s.origin.w;
    let u = (q - s.origin.xyz) / size;
    if (!inside(u)) { return wind_at(q.y); }
    // the speeds sit on the lower faces of the cells
    let h = 0.5 / s.n.xyz;
    return wind_at(q.y) + vec3f(
        textureSampleLevel(vel, lin, u + vec3f(h.x, 0.0, 0.0), 0.0).x,
        textureSampleLevel(vel, lin, u + vec3f(0.0, h.y, 0.0), 0.0).y,
        textureSampleLevel(vel, lin, u + vec3f(0.0, 0.0, h.z), 0.0).z);
}

@group(0) @binding(4) var<storage, read_write> flakes: array<Flake>;
@compute @workgroup_size(64)
fn drift(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= arrayLength(&flakes)) { return; }
    var f = flakes[id.x];
    let dt = s.wind.w;
    if (f.at.w >= f.vel.w) { return; }
    let seed = f.look.y;
    f.at.w += dt;
    // a flat, light thing sinks at one or two metres a second and slides sideways as it turns
    let sinks = max(f.more.x, 0.1);
    let beat = mix(1.6, 4.5, dice(seed, 2.0)); let a = f.at.w * beat + seed * 40.0;
    let slide = vec3f(cos(a + seed * 9.0), 0.35 * sin(2.0 * a), sin(a * 0.83 + seed * 23.0)) * min(sinks, 2.5) * 0.9;
    let want = flow(f.at.xyz) + slide - vec3f(0.0, sinks, 0.0);
    f.vel = vec4f(mix(want, f.vel.xyz, exp(-dt * 9.81 / sinks)), f.vel.w);
    f.at = vec4f(f.at.xyz + f.vel.xyz * dt, f.at.w);
    // on the ground it lies still
    if (f.at.y < 0.02) { f.at.y = 0.02; f.vel = vec4f(0.0, 0.0, 0.0, f.vel.w); }
    // its edge goes on burning in the wind; when that is done only ash is left
    let u = (f.at.xyz - s.origin.xyz) / (s.n.xyz * s.origin.w);
    var around = T0;
    if (inside(u)) { around += textureSampleLevel(gas, lin, u, 0.0).x; }
    let cools = mix(0.16, 0.75, dice(seed, 3.0));
    f.look.z = max(around, mix(T0, f.look.z, exp(-dt * cools)));
    f.look.w = min(f.look.w + dt * 0.5 * smoothstep(0.7, 1.2, f.look.z), dice(seed, 4.0));
    flakes[id.x] = f;
}

@group(0) @binding(5) var<storage, read> seen: array<Flake>;
struct Corner {
    @builtin(position) pos: vec4f,
    @location(0) q: vec2f,
    @location(1) @interpolate(flat) light: vec3f,
    @location(2) @interpolate(flat) more: vec4f,    // share of the pixel it fills, 1000 K, ash, seed
};
/// Smoke between the eye and `q`.
fn through(q: vec3f) -> f32 {
    let size = s.n.xyz * s.origin.w;
    let d = q - s.eye.xyz;
    let inv = 1.0 / select(d, vec3f(1e-6), abs(d) < vec3f(1e-6));
    let a = (s.origin.xyz - s.eye.xyz) * inv; let b = (s.origin.xyz + size - s.eye.xyz) * inv;
    let lo = min(a, b); let hi = max(a, b);
    let from_ = max(max(lo.x, max(lo.y, lo.z)), 0.0); let to = min(min(hi.x, min(hi.y, hi.z)), 1.0);
    if (to <= from_) { return 1.0; }
    var sum = 0.0;
    for (var i = 0; i < 14; i++) {
        let m = textureSampleLevel(gas, lin, (s.eye.xyz + d * mix(from_, to, (f32(i) + 0.5) / 14.0) - s.origin.xyz) / size, 0.0);
        sum += (m.y * s.sun.w + m.w * s.ground.w + min(m.z, 1.0) * smoothstep(0.5, 1.0, m.x) * 0.6) * 1.2 * T0 / (m.x + T0);
    }
    return exp(-sum * (to - from_) * length(d) / 14.0);
}
@vertex fn vs(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> Corner {
    let f = seen[i];
    var o: Corner;
    o.pos = vec4f(0.0, 0.0, -1.0, 1.0);
    let ahead = (s.view_proj * vec4f(f.at.xyz, 1.0)).w;
    if (f.at.w >= f.vel.w || ahead < 0.3) { return o; }
    let seed = f.look.y;
    let c = vec2f(f32((0x32u >> v) & 1u), f32((0x2cu >> v) & 1u)) * 2.0 - 1.0;
    // turns about an axis that itself turns
    let a = f.at.w * mix(1.5, 7.0, dice(seed, 5.0)) + seed * 71.0; let b = f.at.w * mix(0.6, 2.4, dice(seed, 6.0)) + seed * 33.0;
    let long = vec3f(cos(b), 0.35 * sin(b * 0.7), sin(b));
    let side = normalize(cross(long, vec3f(sin(a) * 0.3, cos(a), sin(a))));
    let l = normalize(long);
    let n = cross(l, side);
    let far = distance(f.at.xyz, s.eye.xyz);
    let look = (f.at.xyz - s.eye.xyz) / far;
    let px = far * s.eye.w;
    // never thinner than a pixel: it fills less of it instead
    let wide = f.look.x * mix(0.45, 0.95, dice(seed, 7.0));
    let shown = max(vec2f(f.look.x, wide), vec2f(px * 0.75));
    let facing = max(abs(dot(n, look)), 0.12);
    var q = f.at.xyz;
    // edge on it is a line; draw it at least a pixel thick
    let right = normalize(cross(look, vec3f(0.0, 1.0, 0.0))); let up = cross(right, look);
    if (f.look.x > px * 1.5) { q += l * c.x * shown.x + side * c.y * shown.y; }
    else { q += right * c.x * shown.x + up * c.y * shown.y; }
    let small = f.look.x <= px * 1.5;
    var fills = f.look.x * wide / (shown.x * shown.y) * select(1.0, facing, small);
    // open shutter: the picture of a fast flake is a streak
    let way = f.vel.xyz - look * dot(f.vel.xyz, look); let run = way * 0.016;
    if (dot(q - f.at.xyz, way) < 0.0) { q -= run; }
    fills *= 2.0 * shown.x / (2.0 * shown.x + length(run));
    let age = smoothstep(0.0, 0.25, f.at.w) * (1.0 - smoothstep(f.vel.w * 0.8, f.vel.w, f.at.w));
    o.pos = s.view_proj * vec4f(q, 1.0);
    o.q = c;
    let day = max(abs(dot(n, s.sun.xyz)), 0.1);
    o.light = s.sky.rgb * (0.55 + 0.35 * abs(n.y)) + s.ground.rgb * 0.3 + s.sun_colour.rgb * day * 0.6;
    o.more = vec4f(fills * age * through(f.at.xyz), f.look.z, f.look.w, seed);
    return o;
}
fn glowing(t: f32) -> vec3f {
    if (t < 0.65) { return vec3f(0.0); }
    let x = 1.0 / t - 1.0 / 1.5;
    return exp(-23.2 * s.sun_colour.w * x) * vec3f(1.0, 0.19 * exp(-3.2 * x), 0.012 * exp(-8.1 * x));
}
@fragment fn fs(c: Corner) -> @location(0) vec4f {
    // torn outline
    let a = atan2(c.q.y, c.q.x); let e = c.more.w * 60.0;
    let rim = 0.72 + 0.13 * sin(a * 3.0 + e) + 0.09 * sin(a * 5.0 - e * 1.7) + 0.06 * sin(a * 9.0 + e * 2.3);
    let r = length(c.q) / rim;
    let soft = max(fwidth(r), 0.02);
    let there = 1.0 - smoothstep(1.0 - soft, 1.0 + soft, r);
    let alpha = clamp(there * c.more.x, 0.0, 1.0);
    if (alpha < 0.003) { discard; }
    let spots = 0.5 + 0.5 * sin(c.q.x * 7.0 + e) * sin(c.q.y * 6.0 - e * 1.3);
    let ash = clamp(c.more.z * (0.75 + 0.4 * smoothstep(0.2, 1.0, r)) * (0.6 + 0.8 * spots), 0.0, 1.0);
    let white = mix(vec3f(0.022, 0.020, 0.019), vec3f(0.42, 0.40, 0.38), ash);
    // it burns from the edge inwards
    let ember = glowing(c.more.y * mix(0.80, 1.0, smoothstep(0.15, 0.95, r + 0.3 * spots))) * s.sky.w;
    return vec4f((white * c.light + ember) * alpha, alpha);
}
