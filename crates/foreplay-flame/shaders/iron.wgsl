// SPDX-License-Identifier: MPL-2.0
// A lattice carried by a coarse frame: every corner of the mesh sits in one cell of the frame, a
// box between two levels with a joint at each corner, and moves as those eight joints move.

struct Stage {
    view_proj: mat4x4f,
    inv_view_proj: mat4x4f,
    eye: vec4f,
    sun: vec4f,
    sun_colour: vec4f,
    sky: vec4f,             // w = brightness of glowing iron
    sun_size: vec4f,
    storm: vec4f,
};
struct Shape { low: vec4f, size: vec4f };
@group(0) @binding(0) var<uniform> s: Stage;
@group(0) @binding(1) var<uniform> shape: Shape;
@group(0) @binding(2) var<storage, read> joints: array<vec4f>;  // w = 1000 K
@group(0) @binding(3) var<storage, read> levels: array<vec4f>;  // height, half width, 1 = holds, share molten

fn hash(c: vec3f) -> f32 {
    var h = (bitcast<u32>(i32(c.x)) * 0x8da6b343u) ^ (bitcast<u32>(i32(c.y)) * 0xd8163841u) ^ (bitcast<u32>(i32(c.z)) * 0xcb1ab31fu);
    h ^= h >> 13u; h *= 0x5bd1e995u; h ^= h >> 15u; h *= 0x5bd1e995u; h ^= h >> 13u;
    return f32(h & 0xffffffu) / 16777215.0;
}
fn noise(q: vec3f) -> f32 {
    let c = floor(q); let t = fract(q); let f = t * t * (3.0 - 2.0 * t);
    let x = vec3f(1.0, 0.0, 0.0); let y = vec3f(0.0, 1.0, 0.0); let z = vec3f(0.0, 0.0, 1.0);
    let a = mix(mix(hash(c), hash(c + x), f.x), mix(hash(c + y), hash(c + x + y), f.x), f.y);
    let b = mix(mix(hash(c + z), hash(c + x + z), f.x), mix(hash(c + y + z), hash(c + x + y + z), f.x), f.y);
    return mix(a, b, f.z);
}

struct Corner {
    @builtin(position) pos: vec4f,
    @location(0) at: vec3f,
    @location(1) was: vec3f,
    @location(2) hot: vec2f,        // 1000 K, share molten
    @location(3) @interpolate(flat) piece: u32,
};
/// How far a level has carried what hangs at (x, z), and how hot it is there.
fn carried(level: u32, u: vec2f) -> vec4f {
    let l = levels[level];
    let w = vec4f((1.0 - u.x) * (1.0 - u.y), u.x * (1.0 - u.y), u.x * u.y, (1.0 - u.x) * u.y);
    var sum = vec4f(0.0);
    for (var k = 0u; k < 4u; k++) {
        let was = vec3f(select(-l.y, l.y, k == 1u || k == 2u), l.x, select(-l.y, l.y, k >= 2u));
        sum += w[k] * (joints[level * 4u + k] - vec4f(was, 0.0));
    }
    return sum;
}
@vertex fn vs(@location(0) v: vec4<u32>) -> Corner {
    let q = shape.low.xyz + shape.size.xyz * vec3f(v.xyz) / 65535.0;
    var i = 0u;
    while (i < 62u && levels[i + 2u].x < 1e30 && levels[i + 1u].x < q.y) { i++; }
    let a = levels[i]; let b = levels[i + 1u];
    var t = clamp((q.y - a.x) / (b.x - a.x), 0.0, 1.0);
    // where a cell has come apart each half stays with its own side
    if (a.z < 0.5) { t = step(0.35 + 0.3 * noise(q * 0.25), t); }
    let half = mix(a.y, b.y, clamp((q.y - a.x) / (b.x - a.x), 0.0, 1.0));
    let u = clamp(q.xz / (2.0 * half) + 0.5, vec2f(-0.4), vec2f(1.4));
    let c = mix(carried(i, u), carried(i + 1u, u), t);
    // a hot lattice sags between its joints
    let soft = smoothstep(0.95, 1.75, c.w);
    let sag = vec3f(noise(q * 0.21) - 0.5, -0.9 * noise(q * 0.27 + 9.0), noise(q * 0.21 + 31.0) - 0.5) * 2.2 * soft;
    var o: Corner;
    o.at = q + c.xyz + sag;
    o.at.y = max(o.at.y, 0.15);
    o.was = q;
    o.hot = vec2f(c.w, a.w);
    o.piece = v.w;
    o.pos = s.view_proj * vec4f(o.at, 1.0);
    return o;
}

@fragment fn fs(c: Corner) -> @location(0) vec4f {
    let ax = dpdx(c.at); let ay = dpdy(c.at);
    // what was drawn out many times its length has torn
    let long = length(ax) + length(ay); let was = length(dpdx(c.was)) + length(dpdy(c.was));
    if (long > 3.5 * was + 1e-4) { discard; }
    if (noise(c.was * 0.55) < c.hot.y * 1.15) { discard; }
    let eye = normalize(s.eye.xyz - c.at);
    var n = normalize(cross(ax, ay));
    n = select(-n, n, dot(n, eye) > 0.0);
    // the brown it is painted, lighter towards the top, and what a fire leaves of it
    var white = mix(vec3f(0.155, 0.108, 0.072), vec3f(0.205, 0.150, 0.105), clamp(c.was.y / 300.0, 0.0, 1.0));
    white *= 0.82 + 0.36 * hash(vec3f(f32(c.piece), 3.0, 7.0));
    white = mix(white, vec3f(0.045, 0.042, 0.042), smoothstep(0.55, 0.9, c.hot.x));
    let around = mix(vec3f(0.55, 0.50, 0.42), vec3f(1.0), n.y * 0.5 + 0.5) * s.sky.rgb;
    // light comes from the sides, where the sky is open
    let side = 0.6 + 0.6 * (1.0 - abs(n.y));
    var light = around * side * veil_sky(c.at) + veil_fire(c.at, n);
    light += s.sun_colour.rgb * max(dot(n, s.sun.xyz), 0.0) * veil_sun(c.at);
    let k = c.hot.x + 0.10 * (noise(c.was * 0.8) - 0.5) * step(0.8, c.hot.x);
    var shine = vec3f(0.0);
    if (k > 0.62) {
        // as Veil's flames, on the same film
        let x = 1.0 / k - 1.0 / 1.5;
        shine = exp(-8.5 * x) * vec3f(1.0, 0.19 * exp(-2.0 * x), 0.012 * exp(-5.0 * x)) * vec3f(1.0, 1.35, 1.6) * s.sky.w * 3.2;
    }
    let far = 1.0 - exp(-length(s.eye.xyz - c.at) / 5200.0);
    return vec4f(mix(white * light, s.sky.rgb * 0.8, far) + shine, 1.0);
}

struct Stands {
    @builtin(position) pos: vec4f,
    @location(0) at: vec3f,
    @location(1) own: vec3f,
    @location(2) @interpolate(flat) mark: u32,
    @location(3) @interpolate(flat) seed: f32,
};
@vertex fn stands(@location(0) v: vec4<u32>, @location(1) place: vec4f) -> Stands {
    var q = shape.low.xyz + shape.size.xyz * vec3f(v.xyz) / 65535.0;
    var o: Stands;
    o.own = q;
    o.mark = v.w;
    o.seed = place.w;
    if (v.w % 8u >= 5u) { q *= 0.88 + 0.24 * hash(vec3f(place.w, 1.0, 5.0)); }
    let c = cos(place.z); let d = sin(place.z);
    o.at = vec3f(c * q.x + d * q.z + place.x, q.y, c * q.z - d * q.x + place.y);
    o.pos = s.view_proj * vec4f(o.at, 1.0);
    return o;
}
@fragment fn town(c: Stands) -> @location(0) vec4f {
    let eye = normalize(s.eye.xyz - c.at);
    var n = normalize(cross(dpdx(c.at), dpdy(c.at)));
    n = select(-n, n, dot(n, eye) > 0.0);
    let kind = c.mark % 8u; let one = f32(c.mark / 8u);
    var white = vec3f(0.40, 0.35, 0.275) * (0.72 + 0.4 * noise(c.own * vec3f(0.35, 0.12, 0.35) + c.seed * 7.0));
    var shine = vec3f(0.0);
    // light comes in from the open rim of the sky; the lower, the less
    var open_ = 0.45 + 0.55 * clamp(c.own.y / 12.0, 0.0, 1.0);
    switch kind {
        case 1u: { white = vec3f(0.13, 0.145, 0.165); }
        case 2u: {
            white = vec3f(0.03, 0.035, 0.045);
            if (hash(vec3f(one, c.seed, 2.0)) < 0.20) { shine = vec3f(1.0, 0.55, 0.22) * (0.10 + 0.22 * hash(vec3f(one, c.seed, 9.0))); }
        }
        case 3u: { white = vec3f(0.03); }
        case 4u: { white = vec3f(0.20, 0.19, 0.17); }
        case 5u: { white = vec3f(0.12, 0.10, 0.075); }
        case 6u: {
            white = mix(vec3f(0.030, 0.045, 0.013), vec3f(0.075, 0.088, 0.024), hash(vec3f(one, c.seed, 4.0)));
            // leaves together shade like the crown they make
            let out = (c.own - vec3f(0.0, 8.0, 0.0)) / 4.4;
            n = normalize(n * 0.5 + normalize(out + 1e-4) * vec3f(1.0, 1.0, 1.0));
            open_ = clamp(length(out) - 0.25, 0.15, 1.0) * (0.55 + 0.45 * clamp(out.y + 0.4, 0.0, 1.0));
        }
        default: {}
    }
    let around = mix(vec3f(0.55, 0.50, 0.42), vec3f(1.0), n.y * 0.5 + 0.5) * s.sky.rgb * open_;
    let light = around + veil_fire(c.at, n) * mix(1.0, open_, 0.6);
    let far = 1.0 - exp(-length(s.eye.xyz - c.at) / 2600.0);
    return vec4f(mix(white * light + shine, vec3f(1.0, 0.86, 0.72) * s.sky.rgb.b * 1.1, far), 1.0);
}

@vertex fn whole(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}
@group(0) @binding(4) var even: texture_2d<f32>;
@group(0) @binding(5) var deep_: texture_depth_multisampled_2d;
@fragment fn over(@builtin(position) pos: vec4f) -> @location(0) vec4f { return textureLoad(even, vec2i(pos.xy), 0); }
struct Deep { @location(0) colour: vec4f, @builtin(frag_depth) depth: f32 };
@fragment fn deep(@builtin(position) pos: vec4f) -> Deep {
    var near = 0.0; var many = 0;
    for (var i = 0; i < 4; i++) { let d = textureLoad(deep_, vec2i(pos.xy), i); near = max(near, d); many += i32(d > 0.0); }
    if (many < 3) { discard; }
    return Deep(vec4f(0.0), near);
}
