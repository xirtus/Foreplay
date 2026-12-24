// SPDX-License-Identifier: MPL-2.0
// Pasted after sway.wgsl, skin.wgsl and rock_look.wgsl.
struct Frame {
    view: mat4x4<f32>,
    sun_view: mat4x4<f32>,
    back: mat4x4<f32>,
    eye: vec4<f32>,       // w: seconds
    sun: vec4<f32>,       // towards the sun, under water; w: depth of the bed under the surface
    stream: vec4<f32>,    // steady current; w: strength of the surge
    fog: vec4<f32>,       // absorption per metre, w: murk
    tint: vec4<f32>,      // colour of the open water; w: exposure
};
@group(0) @binding(0) var<uniform> F: Frame;
@group(1) @binding(0) var shade_map: texture_depth_2d;
@group(1) @binding(1) var shade_look: sampler_comparison;

struct Out {
    @builtin(position) clip: vec4<f32>,
    @location(0) at: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) look: vec4<f32>,
    @location(4) @interpolate(flat) own: vec4<f32>,
};

// A swell of 7 s passing over: what the water does at one place on the bed.
fn water_at(p: vec3<f32>) -> SeaWater {
    let w = 0.9;
    let a = dot(p.xz, vec2<f32>(0.33, 0.10)) - F.eye.w * w;
    let way = normalize(vec3<f32>(0.33, 0.0, 0.10));
    let gust = 0.7 + 0.6 * sea_noise(p.xz * 0.7 - F.stream.xz * F.eye.w * 0.7);
    var o: SeaWater;
    o.velocity = F.stream.xyz * gust + way * (F.stream.w * sin(a) * gust);
    o.acceleration = -way * (F.stream.w * w * cos(a) * gust);
    o.lift = 0.12 * sin(a);
    o.time = F.eye.w;
    return o;
}

fn turned(v: vec3<f32>, yaw: f32) -> vec3<f32> {
    let c = cos(yaw); let s = sin(yaw);
    return vec3<f32>(c * v.x + s * v.z, v.y, c * v.z - s * v.x);
}

// Leans `v` over with the ground: turns straight up into `up`, or back.
fn tilted(v: vec3<f32>, up: vec3<f32>, way: f32) -> vec3<f32> {
    let axis = vec3<f32>(up.z, 0.0, -up.x);
    let s = length(axis);
    if s < 1e-4 { return v; }
    return sea_turn(v, axis / s, way * atan2(s, up.y));
}

fn placed(p: vec3<f32>, n: vec3<f32>, look: vec4<f32>, sway: vec4<f32>, hold: vec4<f32>, own: vec4<f32>, more: vec4<f32>, up: vec4<f32>) -> SeaMoved {
    var w = water_at(own.xyz);
    w.velocity = turned(tilted(w.velocity, up.xyz, -1.0), -own.w);
    w.acceleration = turned(tilted(w.acceleration, up.xyz, -1.0), -own.w);
    w.time += more.y * 9.0;
    let m = sea_sway(p, n, look, sway, hold, w);
    return SeaMoved(own.xyz + tilted(turned(m.position * more.x, own.w), up.xyz, 1.0), tilted(turned(m.normal, own.w), up.xyz, 1.0));
}

@vertex fn plant(@location(0) p: vec3<f32>, @location(1) n: vec3<f32>, @location(2) color: vec4<f32>, @location(3) look: vec4<f32>, @location(4) sway: vec4<f32>, @location(5) hold: vec4<f32>, @location(6) own: vec4<f32>, @location(7) more: vec4<f32>, @location(8) up: vec4<f32>) -> Out {
    let m = placed(p, n, look, sway, hold, own, more, up);
    return Out(F.view * vec4<f32>(m.position, 1.0), m.position, m.normal, vec4<f32>(color.rgb * more.z, color.a), look, own);
}
@vertex fn plant_shade(@location(0) p: vec3<f32>, @location(1) n: vec3<f32>, @location(2) color: vec4<f32>, @location(3) look: vec4<f32>, @location(4) sway: vec4<f32>, @location(5) hold: vec4<f32>, @location(6) own: vec4<f32>, @location(7) more: vec4<f32>, @location(8) up: vec4<f32>) -> @builtin(position) vec4<f32> {
    return F.sun_view * vec4<f32>(placed(p, n, look, sway, hold, own, more, up).position, 1.0);
}

// Sand and rock: `color` holds rock's own numbers (bed, fresh, open, kind + 1), or kind 0 for sand.
@vertex fn ground(@location(0) p: vec3<f32>, @location(1) n: vec3<f32>, @location(2) color: vec4<f32>, @location(3) own: vec4<f32>) -> Out {
    return Out(F.view * vec4<f32>(p, 1.0), p, n, color, vec4<f32>(own.xyz, 0.0), own);
}
@vertex fn ground_shade(@location(0) p: vec3<f32>, @location(1) n: vec3<f32>, @location(2) color: vec4<f32>, @location(3) own: vec4<f32>) -> @builtin(position) vec4<f32> {
    return F.sun_view * vec4<f32>(p, 1.0);
}

fn shade(p: vec3<f32>, n: vec3<f32>) -> f32 {
    let q = F.sun_view * vec4<f32>(p + n * 0.004, 1.0);
    let uv = q.xy * vec2<f32>(0.5, -0.5) + 0.5;
    if any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) { return 1.0; }
    var s = 0.0;
    let turn = sea_hash(p.xz * 971.0) * 6.283;
    for (var i = 0; i < 12; i++) {
        let r = sqrt((f32(i) + 0.5) / 12.0) * 3.2 / 3072.0;
        let a = f32(i) * 2.4 + turn;
        s += textureSampleCompareLevel(shade_map, shade_look, uv + vec2<f32>(cos(a), sin(a)) * r, q.z - 0.0006);
    }
    return s / 12.0;
}

// Light gathered in moving threads by the waves above.
fn caustic(p: vec3<f32>) -> f32 {
    let t = F.eye.w;
    let q = (p.xz - F.sun.xz / F.sun.y * p.y) * 1.7;
    var v = 0.0;
    var o = q;
    for (var i = 0; i < 3; i++) {
        let k = f32(i);
        o += vec2<f32>(sea_noise(q * 1.3 + vec2<f32>(t * 0.25, k * 7.0)), sea_noise(q * 1.3 + vec2<f32>(k * 5.0 + 3.0, -t * 0.21))) * 1.1;
        let w = abs(sea_noise(o * (1.0 + 0.45 * k)) - 0.5) * 2.0;
        v += pow(1.0 - w, 7.0);
    }
    let deep = F.sun.w - p.y;
    return mix(1.0, 0.45 + 1.15 * v, exp(-deep * 0.09));
}

fn murk(dir: vec3<f32>) -> vec3<f32> {
    let up = dir.y * 0.5 + 0.5;
    let sun = max(dot(dir, F.sun.xyz), 0.0);
    // brighter towards the sun and the surface, near black straight down
    var c = F.tint.rgb * (0.16 + 1.15 * pow(up, 2.2)) + F.tint.rgb * 0.9 * pow(sun, 7.0);
    // shafts
    let side = normalize(cross(F.sun.xyz, vec3<f32>(0.0, 0.0, 1.0)));
    let other = cross(side, F.sun.xyz);
    let a = vec2<f32>(dot(dir, side), dot(dir, other)) / max(0.25, 1.0 + dot(dir, F.sun.xyz));
    let rays = sea_noise(a * 16.0 + F.eye.w * 0.07) * 0.6 + sea_noise(a * 41.0 - F.eye.w * 0.1) * 0.4;
    c *= 1.0 + (rays - 0.5) * 0.9 * smoothstep(-0.1, 0.7, dir.y) * smoothstep(-0.2, 0.9, sun);
    return c;
}

fn through(c: vec3<f32>, at: vec3<f32>) -> vec3<f32> {
    let to = at - F.eye.xyz;
    let far = length(to);
    let keep = exp(-F.fog.rgb * far);
    let clear = exp(-F.fog.w * far);
    return c * keep * clear + murk(to / far) * (1.0 - clear);
}

fn film(c: vec3<f32>) -> vec4<f32> {
    let x = c * F.tint.w;
    return vec4<f32>(clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}

// Light from all the water around: paler than the water looks.
const DAY = vec3<f32>(0.20, 0.36, 0.38);

fn sunlight(p: vec3<f32>) -> vec3<f32> {
    let deep = max(F.sun.w - p.y, 0.0) / F.sun.y;
    return vec3<f32>(3.1, 2.7, 2.3) * exp(-F.fog.rgb * deep * 0.8);
}

@fragment fn plant_look(i: Out, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    let eye = normalize(F.eye.xyz - i.at);
    var g = normalize(i.normal);
    if dot(g, eye) < 0.0 { g = -g; }
    let s = sea_skin(i.look, i.color, g, i.at);
    let sun = sunlight(i.at) * caustic(i.at);
    let lit = shade(i.at, vec3<f32>(0.0));
    let side = dot(s.normal, F.sun.xyz);
    let day = DAY * (1.0 + 0.8 * s.normal.y) + vec3<f32>(0.09, 0.10, 0.08) * max(-s.normal.y, 0.0);
    let day_behind = DAY * (1.0 - 0.8 * s.normal.y);
    // light that crosses the blade takes on its own strong colour
    let glow = pow(max(s.color, vec3<f32>(1e-4)), vec3<f32>(0.66)) * 0.56;
    var c = s.color * (sun * lit * max(side, 0.0) + day);
    c += glow * s.thin * (sun * mix(0.25, 1.0, lit) * max(-side, 0.0) + sun * 0.12 * lit + day_behind * 0.75);
    let h = normalize(eye + F.sun.xyz);
    let edge = pow(1.0 - max(dot(s.normal, eye), 0.0), 5.0);
    // water on leather mirrors little: both bend light nearly alike
    c += sun * lit * pow(max(dot(s.normal, h), 0.0), 18.0 + 70.0 * s.gloss) * 0.085 * s.gloss * step(0.0, side);
    c += murk(reflect(-eye, s.normal)) * (0.012 + 0.22 * edge) * s.gloss;
    return film(through(c, i.at));
}

@fragment fn ground_look(i: Out) -> @location(0) vec4<f32> {
    let eye = normalize(F.eye.xyz - i.at);
    let px = max(length(dpdx(i.at)), length(dpdy(i.at)));
    var n = normalize(i.normal);
    var base = vec3<f32>(0.0);
    if i.color.w > 0.5 {
        var a: RockAt;
        a.p = i.look.xyz; a.n = n; a.up = vec3<f32>(0.0, 1.0, 0.0); a.height = i.at.y;
        a.bed = i.color.x; a.fresh = i.color.y; a.open = i.color.z;
        a.kind = u32(i.color.w - 0.5); a.seed = 3u; a.px = px; a.lichen = 0.0; a.moss = 0.0;
        a.soil = vec3<f32>(0.42, 0.36, 0.26);
        let r = rock_look(a);
        n = r.normal;
        // pink crust algae and brown film on every rock in the sea
        let pink = smoothstep(0.02, 0.22, rock_fbm(i.look.xyz * 9.0, 4));
        let film_ = smoothstep(-0.25, 0.3, rock_fbm(i.look.xyz * 5.0 + 9.0, 4) + n.y * 0.25);
        base = mix(r.albedo * 0.8, vec3<f32>(0.115, 0.095, 0.045), film_ * 0.8);
        base = mix(base, vec3<f32>(0.30, 0.13, 0.15) * (0.7 + 0.6 * rock_f(rock_h(vec3i(floor(i.look.xyz * 400.0))))), pink * 0.75);
        base *= 0.3 + 0.7 * i.color.z;
    } else {
        // coral sand: pale grains, some dark, some bits of shell and halimeda
        let q = i.at.xz;
        let fine = clamp(1.0 - px * 700.0, 0.0, 1.0);
        let g1 = sea_noise(q * 900.0); let g2 = sea_noise(q * 310.0 + 5.0);
        base = vec3<f32>(0.47, 0.41, 0.31) * (0.86 + 0.28 * mix(0.5, g1, fine));
        base *= 1.0 - 0.45 * smoothstep(0.80, 0.9, g2);
        base = mix(base, vec3<f32>(0.62, 0.59, 0.52), smoothstep(0.83, 0.88, sea_noise(q * 140.0)) * 0.8);
        base *= 0.86 + 0.28 * sea_noise(q * 1.7) - i.color.x * 0.42;
        let e = 0.0007;
        let hx = sea_noise((q + vec2<f32>(e, 0.0)) * 700.0) - sea_noise(q * 700.0);
        let hz = sea_noise((q + vec2<f32>(0.0, e)) * 700.0) - sea_noise(q * 700.0);
        n = normalize(n - vec3<f32>(hx, 0.0, hz) * 0.55 * fine);
    }
    let sun = sunlight(i.at) * caustic(i.at);
    let lit = shade(i.at, n);
    let open = select(1.0, 0.55 + 0.45 * lit, i.color.w < 0.5);
    let c = base * (sun * lit * max(dot(n, F.sun.xyz), 0.0) + DAY * (0.9 + 0.7 * n.y) * open);
    return film(through(c, i.at));
}

struct Back { @builtin(position) clip: vec4<f32>, @location(0) dir: vec3<f32> };
@vertex fn back(@builtin(vertex_index) k: u32) -> Back {
    let p = vec2<f32>(f32((k << 1u) & 2u), f32(k & 2u)) * 2.0 - 1.0;
    let q = F.back * vec4<f32>(p, 1.0, 1.0);
    return Back(vec4<f32>(p, 1.0, 1.0), q.xyz / q.w - F.eye.xyz);
}
@fragment fn back_look(i: Back) -> @location(0) vec4<f32> {
    let d = normalize(i.dir);
    var c = murk(d);
    // the surface from below: a bright round window, a mirror of the deep around it
    let up = F.sun.w - F.eye.y;
    if d.y > 0.02 && up > 0.0 {
        let far = up / d.y;
        let q = F.eye.xz + d.xz * far;
        let t = F.eye.w;
        let e = 0.05;
        let f = vec2<f32>(0.55, 0.8);
        let h0 = sea_noise(q * f + t * 0.4) + 0.4 * sea_noise(q * 2.7 - t * 0.6) + 0.14 * sea_noise(q * 7.0 + t);
        let qx = q + vec2<f32>(e, 0.0); let qz = q + vec2<f32>(0.0, e);
        let hx = sea_noise(qx * f + t * 0.4) + 0.4 * sea_noise(qx * 2.7 - t * 0.6) + 0.14 * sea_noise(qx * 7.0 + t);
        let hz = sea_noise(qz * f + t * 0.4) + 0.4 * sea_noise(qz * 2.7 - t * 0.6) + 0.14 * sea_noise(qz * 7.0 + t);
        let n = normalize(vec3<f32>((h0 - hx) / e * 0.24, -1.0, (h0 - hz) / e * 0.24));
        let cosi = max(-dot(n, d), 0.0);
        let out = smoothstep(0.62, 0.72, cosi);
        let sky = vec3<f32>(1.1, 1.5, 1.8) * (0.8 + 2.4 * pow(max(dot(refract(d, n, 1.33), normalize(F.sun.xyz * vec3<f32>(1.33, 1.0, 1.33))), 0.0), 60.0));
        let seen = mix(murk(reflect(d, n)) * 0.9, sky, out);
        let clear = exp(-F.fog.w * far);
        c = seen * exp(-F.fog.rgb * far) * clear + c * (1.0 - clear);
    }
    return film(c);
}
