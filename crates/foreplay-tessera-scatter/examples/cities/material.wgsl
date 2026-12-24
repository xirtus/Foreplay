// SPDX-License-Identifier: MPL-2.0
// What the city buildings and their streets are made of (grown from the classical example's shader), and their light: sun with soft shadows, sky light with real
// shadows from SKY_VIEWS directions, light off the ground, and reflections.

struct Env {
    sun_vp: mat4x4f,
    sky_vp: array<mat4x4f, SKY_VIEWS>,
    sky_dir: array<vec4f, SKY_VIEWS>,
    streaks: array<vec4f, 64>,
    misc: vec4f,            // streak count, sun penumbra (uv), sun offset (m), 1 = plain grey
};
@group(3) @binding(0) var<uniform> env: Env;
@group(3) @binding(1) var sun_map: texture_depth_2d;
@group(3) @binding(2) var sky_maps: texture_depth_2d_array;
@group(3) @binding(3) var cmp: sampler_comparison;

struct GBufferOut { @location(0) color: vec4f, @location(1) nrm: vec4f };

fn h1(x: u32) -> f32 {
    var h = x * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    return f32((h >> 22u) ^ h) / 4294967295.0;
}
struct Look { albedo: vec3f, rough: f32, f0: f32, metal: f32, occ: f32, n: vec3f, glow: vec3f, mirror: f32 };

fn bump(p: vec3f, n: vec3f, freq: f32, amount: f32) -> vec3f {
    let e = 0.35;
    let q = p * freq;
    let c = vnoise(q);
    let g = vec3f(vnoise(q + vec3f(e, 0.0, 0.0)) - c, vnoise(q + vec3f(0.0, e, 0.0)) - c, vnoise(q + vec3f(0.0, 0.0, e)) - c) / e;
    return normalize(n - (g - n * dot(g, n)) * amount);
}

// what a pane or water sees: sky, a line of trees, lawn
fn outside(d: vec3f) -> vec3f {
    let c = sky(d);
    let along = atan2(d.x, d.z) * 9.0;
    let top = 0.13 + 0.09 * fbm3(vec3f(along, 0.0, 1.0)) + 0.03 * vnoise(vec3f(along * 6.0, 2.0, 1.0));
    let leaf = vec3f(0.055, 0.075, 0.030) * (0.6 + 0.8 * vnoise(vec3f(along * 9.0, d.y * 60.0, 3.0)));
    var o = mix(c, leaf, smoothstep(top + 0.012, top - 0.012, d.y));
    return mix(o, vec3f(0.12, 0.15, 0.055), smoothstep(0.02, -0.02, d.y));
}

fn room(s: ScatterSurface, v: vec3f, n: vec3f) -> vec3f {
    // looks through the pane: curtains gathered to the sides, a half drawn blind, a dim room
    let side = normalize(vec3f(n.z, 0.0, -n.x));
    let d = vec3f(dot(-v, side), -v.y, dot(-v, n));
    let p = vec3f(s.uv, 0.0);
    let r0 = h1(s.seed); let r1 = h1(s.seed + 5u);
    let dz = max(-d.z, 0.10);
    let c = p + d * (0.16 / dz);
    let open = 0.36 + 0.06 * r0 + 0.10 * smoothstep(1.2, 0.3, c.y) - 0.10 * smoothstep(1.4, 3.0, c.y);
    if (abs(c.x) > open) {
        let fold = 0.5 + 0.5 * sin(c.x * 85.0 + 2.0 * sin(c.y * 1.1 + r0 * 9.0));
        return vec3f(0.50, 0.46, 0.38) * (0.25 + 0.75 * fold) * 0.75;
    }
    let blind = 1.5 + 1.2 * r1;
    if (c.y > blind) { return vec3f(0.55, 0.50, 0.40) * 0.42 * (0.94 + 0.06 * sin(c.y * 200.0)); }
    let fade = exp(-1.2 * max(-d.z, 0.0)) ;
    let deep = p + d * (4.5 / dz);
    var col = vec3f(0.050, 0.044, 0.036) * (0.6 + 0.8 * fade);
    let lamp = length(deep.xy - vec2f(1.5 * (r0 - 0.5), 1.9)) ;
    col += vec3f(0.9, 0.5, 0.2) * step(0.82, r1) * (0.10 / (0.3 + lamp * lamp));
    return col;
}

// 1 on the drive, 0 on the lawn. The same oval as on_drive() in land.rs.
fn drive(w: vec3f) -> f32 {
    let q = length(vec2f(w.x / 33.0, (w.z - 34.0) / 10.5));
    let e = 0.004;
    return smoothstep(0.70 - e, 0.70 + e, q) * smoothstep(1.12 + e, 1.12 - e, q);
}

// 1 on gravel or paving round the Zwinger, 0 on its lawns. The same line as zwinger_lawn() in land.rs.
fn zwinger_path(w: vec3f) -> f32 {
    let ax = abs(w.x); let az = abs(w.z);
    if (ax > 102.0 || az > 58.0) {
        let lawn = w.z < 58.0 && w.x < 110.0 && !(w.z > -90.0 && ax < 125.0);
        return select(1.0, 0.0, lawn);
    }
    let e = 0.05;
    var lawn = smoothstep(8.0 - e, 8.0 + e, ax) * smoothstep(7.0 - e, 7.0 + e, az) * smoothstep(49.0 + e, 49.0 - e, az);
    let end = 80.0 - max(az - 29.0, 0.0) * 0.8;
    lawn *= smoothstep(end + e, end - e, ax);
    let basin = smoothstep(11.0 + e, 11.0 - e, abs(ax - 32.6)) * smoothstep(7.5 + e, 7.5 - e, abs(az - 22.0));
    return 1.0 - lawn * (1.0 - basin);
}

fn look(s: ScatterSurface, n0: vec3f, v: vec3f, dist: f32) -> Look {
    let w = s.world_pos;
    let r = h1(s.seed); let r2 = h1(s.seed + 3u); let r3 = h1(s.seed + 7u);
    let near = smoothstep(30.0, 6.0, dist);
    var o = Look(vec3f(0.4), 0.8, 0.04, 0.0, 1.0, n0, vec3f(0.0), 0.0);
    switch s.material {
        case 2u: {                                             // slate
            var c = mix(vec3f(0.060, 0.068, 0.078), vec3f(0.115, 0.122, 0.130), r);
            c *= 0.8 + 0.4 * fbm3(w * 6.0);
            o.albedo = c; o.rough = 0.45; o.f0 = 0.05;
        }
        case 3u, 4u: {                                         // white paint on stone or wood
            var c = vec3f(0.655, 0.645, 0.615);
            if (s.material == 4u) { c = vec3f(0.68, 0.675, 0.655); }
            // coats of different age, thin rain runs, grey in the hollows
            c *= 0.965 + 0.05 * r;
            c *= 0.93 + 0.12 * fbm3(w * 0.8 + 3.0);
            let run = vnoise(vec3f(w.x * 9.0, w.y * 0.7, w.z * 9.0)) * vnoise(vec3f(w.x * 2.0, w.y * 0.25, w.z * 2.0) + 9.0);
            c = mix(c, c * vec3f(0.80, 0.785, 0.74), smoothstep(0.28, 0.62, run) * (1.0 - abs(n0.y)) * 0.55);
            c = mix(c, vec3f(0.52, 0.49, 0.43), smoothstep(0.1, -0.8, n0.y) * 0.22);
            c = mix(c, vec3f(0.50, 0.49, 0.44), smoothstep(0.75, 1.0, n0.y) * smoothstep(0.35, 0.7, fbm3(w * 2.5)) * 0.35);
            c = mix(c, vec3f(0.38, 0.38, 0.30), smoothstep(1.4, 0.0, w.y) * smoothstep(0.35, 0.65, fbm3(w * 2.0)) * 0.22 * step(s.a, 0.5));
            c *= 1.0 - 0.05 * s.aux;
            o.albedo = c; o.rough = 0.60; o.f0 = 0.04;
            if (s.material == 3u) { o.n = bump(w, n0, 60.0, 0.035 * near); }
        }
        case 5u: {                                             // painted joinery of doors and shops: green, oxblood, navy, black
            let k = u32(r * 4.0);
            var c = vec3f(0.030, 0.075, 0.050);
            if (k == 1u) { c = vec3f(0.150, 0.030, 0.028); }
            if (k == 2u) { c = vec3f(0.025, 0.040, 0.085); }
            if (k == 3u) { c = vec3f(0.018, 0.018, 0.020); }
            c *= 0.9 + 0.2 * fbm3(w * 1.5);
            o.albedo = c; o.rough = 0.32; o.f0 = 0.05;
        }
        case 12u: {                                            // zinc: blue grey, duller in streaks where water runs
            var c = mix(vec3f(0.30, 0.32, 0.34), vec3f(0.40, 0.42, 0.43), r);
            c *= 0.86 + 0.22 * fbm3(w * vec3f(0.6, 3.0, 0.6));
            c = mix(c, vec3f(0.22, 0.23, 0.24), smoothstep(0.55, 0.8, vnoise(vec3f(w.x * 1.7, w.y * 0.2, w.z * 1.7))) * 0.4);
            o.albedo = c; o.rough = 0.38; o.f0 = 0.35; o.metal = 0.6;
        }
        case 14u: {                                            // lime plaster of party walls and backs
            var c = mix(vec3f(0.46, 0.43, 0.38), vec3f(0.56, 0.53, 0.47), r);
            c *= 0.84 + 0.28 * fbm3(w * 0.7 + 2.0);
            c = mix(c, vec3f(0.30, 0.28, 0.25), smoothstep(0.55, 0.85, fbm3(w * vec3f(0.5, 0.12, 0.5))) * 0.4);
            o.albedo = c; o.rough = 0.9;
            o.n = bump(w, n0, 9.0, 0.06 * near);
        }
        case 15u: {                                            // Eiffel Tower paint: bronze brown, three shades lighter going up
            let up = clamp(w.y / 300.0, 0.0, 1.0);
            var c = mix(vec3f(0.135, 0.085, 0.050), vec3f(0.30, 0.205, 0.120), up);
            c *= 0.9 + 0.2 * fbm3(w * 0.9) + 0.06 * r;
            o.albedo = c; o.rough = 0.5; o.f0 = 0.05;
        }
        case 16u: {                                            // paint on iron and steel; a: 0 Tower Bridge blue, 1 white, 2 3 4 Owen Jones blue, red, yellow, 5 bare deal boards
            var c = vec3f(0.13, 0.34, 0.60);
            if (s.a > 0.5) { c = vec3f(0.66, 0.67, 0.65); }
            if (s.a > 1.5) { c = vec3f(0.030, 0.080, 0.30); }
            if (s.a > 2.5) { c = vec3f(0.42, 0.040, 0.030); }
            if (s.a > 3.5) { c = vec3f(0.64, 0.46, 0.09); }
            o.rough = 0.42; o.f0 = 0.05;
            if (s.a > 4.5) {
                let grain = vnoise(vec3f(w.x * 0.4, w.y * 30.0, w.z * 30.0) + r * 13.0);
                c = mix(vec3f(0.36, 0.25, 0.14), vec3f(0.50, 0.37, 0.22), r) * (0.82 + 0.3 * grain);
                o.rough = 0.7;
            }
            c *= 0.92 + 0.12 * fbm3(w * 1.3) + 0.04 * r;
            // soot and rain: duller on what faces down, streaked on the uprights
            c = mix(c, c * 0.62, smoothstep(0.1, -0.8, n0.y) * 0.3);
            let run = vnoise(vec3f(w.x * 5.0, w.y * 0.4, w.z * 5.0));
            c *= 1.0 - 0.12 * smoothstep(0.6, 0.85, run) * (1.0 - abs(n0.y));
            o.albedo = c;
        }
        case 6u: {                                             // old glass
            o.n = bump(w, n0, 1.6, 0.012);
            o.glow = room(s, v, n0);
            o.albedo = vec3f(0.006); o.rough = 0.02; o.f0 = 0.10;
        }
        case 7u: {                                             // ironwork painted near black, a little green or brown
            o.albedo = mix(vec3f(0.018, 0.020, 0.019), vec3f(0.030, 0.034, 0.028), r); o.rough = 0.42;
        }
        case 8u: {                                             // lead
            o.albedo = mix(vec3f(0.16, 0.17, 0.18), vec3f(0.26, 0.27, 0.28), fbm3(w * 2.0)) * (0.92 + 0.16 * r); o.rough = 0.5; o.f0 = 0.08;
        }
        case 9u: { o.albedo = vec3f(0.55, 0.36, 0.14); o.rough = 0.3; o.metal = 1.0; }
        case 10u: {                                            // terracotta
            var c = mix(vec3f(0.33, 0.135, 0.065), vec3f(0.44, 0.23, 0.13), r);
            c *= 0.75 + 0.45 * fbm3(w * 3.0);
            c = mix(c, vec3f(0.16, 0.14, 0.09), smoothstep(0.5, 0.75, fbm3(w * 1.3 + 4.0)) * 0.5);
            o.albedo = c; o.rough = 0.85;
        }
        case 11u: {                                            // light paving
            var c = mix(vec3f(0.40, 0.375, 0.325), vec3f(0.52, 0.49, 0.43), r);
            c *= 0.80 + 0.36 * fbm3(w * 2.2);
            c *= mix(1.0, 0.86 + 0.28 * vnoise(w * 70.0), near);
            o.albedo = c * (1.0 - 0.15 * s.aux); o.rough = 0.8;
        }
        case 17u: {                                            // leaves; a: 0 broad tree, 1 dark shrub, 2 box hedge, 3 olive and dry scrub
            var c = mix(vec3f(0.050, 0.088, 0.018), vec3f(0.115, 0.150, 0.034), r);
            if (s.a > 0.5) { c = mix(vec3f(0.026, 0.056, 0.016), vec3f(0.055, 0.090, 0.024), r); }
            if (s.a > 1.5) { c = mix(vec3f(0.055, 0.092, 0.020), vec3f(0.085, 0.125, 0.032), r); }
            if (s.a > 2.5) { c = mix(vec3f(0.115, 0.125, 0.066), vec3f(0.21, 0.185, 0.095), r); }
            c *= 0.65 + 0.7 * vnoise(s.local_pos * 9.0 + r * 40.0);
            o.albedo = c * (0.55 + 0.45 * smoothstep(0.5, 1.0, s.aux)); o.rough = 0.5; o.f0 = 0.03;
            o.occ = 0.35 + 0.65 * smoothstep(0.45, 1.0, s.aux);
        }
        case 27u: {                                            // flowers
            var c = mix(vec3f(0.50, 0.020, 0.018), vec3f(0.62, 0.06, 0.03), r);
            if (s.a > 0.5) { c = mix(vec3f(0.72, 0.66, 0.50), vec3f(0.78, 0.55, 0.12), step(0.6, r)); }
            c = mix(vec3f(0.05, 0.10, 0.02), c, smoothstep(-0.45, 0.05, s.local_pos.y));
            o.albedo = c; o.rough = 0.6; o.occ = 0.5 + 0.5 * s.aux;
        }
        case 18u, 19u: {
            // mown lawn: stripes along the fall of the ground, patches, clover
            let stripe = smoothstep(-0.25, 0.25, sin((w.x + w.z * 0.35) * 1.75));
            var c = mix(vec3f(0.088, 0.128, 0.028), vec3f(0.135, 0.172, 0.044), stripe * 0.75);
            c *= 0.72 + 0.55 * fbm3(w * 0.45);
            c = mix(c, vec3f(0.20, 0.19, 0.075), smoothstep(0.52, 0.75, fbm3(w * vec3f(0.9, 0.0, 0.9) + 40.0)) * 0.35);
            if (s.material == 18u) {
                c *= (0.60 + 0.65 * s.aux) * (0.85 + 0.3 * r);
                o.albedo = c * 1.05; o.rough = 0.55; o.occ = 0.6 + 0.4 * s.aux;
            } else if (s.a < 0.9) {
                c *= mix(1.0, 0.55 + 0.9 * vnoise(w * vec3f(38.0, 1.0, 38.0)), smoothstep(60.0, 10.0, dist)) * 0.92;
                var road = drive(w);
                if (s.a > 0.65) { road = zwinger_path(w); } else if (s.a > 0.4) { road = smoothstep(28.6, 28.2, w.z) * smoothstep(9.0, 12.0, w.z + 0.0 * w.x) * smoothstep(60.0, 26.0, abs(w.x)); }
                var g = vec3f(0.36, 0.33, 0.28) * (0.82 + 0.3 * fbm3(w * 1.2));
                g *= 0.75 + 0.5 * vnoise(w * vec3f(55.0, 1.0, 55.0));
                c = mix(c, g, road);
                // kerb line
                o.albedo = c; o.rough = 0.9;
                o.n = bump(w * vec3f(1.0, 0.0, 1.0), n0, 30.0, 0.16 * smoothstep(60.0, 8.0, dist));
            } else {
                // weathered grey limestone, warm where it broke, thin dry grass on the flats
                let steep = smoothstep(0.90, 0.72, n0.y);
                var g = mix(vec3f(0.40, 0.365, 0.305), vec3f(0.54, 0.49, 0.405), fbm3(w * 0.7));
                g = mix(g, vec3f(0.50, 0.36, 0.22), smoothstep(0.48, 0.72, fbm3(w * 0.33 + 8.0)) * 0.45);
                g *= 0.74 + 0.5 * fbm3(w * 5.0);
                // beds and joints of the stone, soot-grey lichen on the faces
                let bed = vnoise(vec3f(w.x * 0.22, w.y * 5.0 + 1.5 * vnoise(w * 0.8), w.z * 0.22));
                let joint = vnoise(vec3f(w.x * 2.4, w.y * 0.35, w.z * 2.4) + 3.0);
                g *= 1.0 - steep * (0.38 * smoothstep(0.55, 0.80, bed) + 0.34 * smoothstep(0.58, 0.80, joint));
                g = mix(g, vec3f(0.27, 0.265, 0.25), steep * 0.55 * smoothstep(0.35, 0.62, fbm3(w * 0.9 + 21.0)));
                g *= 0.70 + 0.60 * fbm3(w * vec3f(9.0, 14.0, 9.0));
                g *= mix(1.0, 0.62 + 0.76 * fbm3(w * vec3f(31.0, 44.0, 31.0)), smoothstep(75.0, 12.0, dist));
                g *= vec3f(0.47, 0.475, 0.49);
                g = mix(g, vec3f(0.21, 0.205, 0.185), smoothstep(0.50, 0.70, fbm3(w * 1.9 + 14.0)) * 0.55);
                let turf = (1.0 - steep) * smoothstep(0.30, 0.44, fbm3(w * 0.42 + 30.0) + 0.14 * (vnoise(w * 9.0) - 0.5));
                var t = mix(vec3f(0.200, 0.165, 0.092), vec3f(0.115, 0.120, 0.060), fbm3(w * 0.8 + 3.0));
                t *= 0.6 + 0.8 * vnoise(w * vec3f(31.0, 3.0, 31.0));
                o.albedo = mix(g, t, turf * 0.94); o.rough = 0.92;
                o.n = bump(w, n0, 1.7, 0.60 * smoothstep(160.0, 30.0, dist));
                o.n = bump(w, o.n, 6.5, 0.55 * smoothstep(110.0, 15.0, dist));
            }
        }
        case 20u: {                                            // Pentelic marble, honey coloured with age
            var c = mix(vec3f(0.50, 0.42, 0.30), vec3f(0.62, 0.55, 0.435), r);
            c = mix(c, vec3f(0.66, 0.62, 0.55), smoothstep(0.75, 0.95, r2) * 0.8);
            let vein = abs(vnoise(w * vec3f(0.9, 2.6, 0.9) + r * 20.0) - 0.5);
            c *= 0.90 + 0.20 * smoothstep(0.0, 0.10, vein);
            c *= 0.80 + 0.36 * fbm3(w * 1.4 + r * 5.0);
            // iron stain on what the rain washes, black crust under ledges
            c = mix(c, vec3f(0.54, 0.37, 0.20), smoothstep(0.50, 0.72, fbm3(w * vec3f(1.3, 0.35, 1.3) + 11.0)) * 0.42);
            c = mix(c, vec3f(0.15, 0.135, 0.115), smoothstep(0.1, -0.7, n0.y) * 0.42 * (0.4 + vnoise(w * 3.0)));
            let run = vnoise(vec3f(w.x * 6.0, w.y * 0.5, w.z * 6.0));
            c *= 1.0 - 0.30 * smoothstep(0.62, 0.85, run) * (1.0 - abs(n0.y));
            c = mix(c, vec3f(0.30, 0.29, 0.25), smoothstep(0.7, 1.0, n0.y) * smoothstep(0.35, 0.65, fbm3(w * 1.6 + 2.0)) * 0.6);
            let pit = smoothstep(0.70, 0.80, vnoise(w * 23.0)) * smoothstep(0.4, 0.7, vnoise(w * 2.1));
            c *= 1.0 - 0.35 * pit * smoothstep(70.0, 15.0, dist);
            c *= 1.0 - 0.10 * s.aux;
            o.albedo = c; o.rough = 0.65;
            o.n = bump(w, n0, 14.0, 0.05 * smoothstep(80.0, 10.0, dist));
        }
        case 21u, 24u: {                                       // loose rock and limestone; a = 1 clean
            var c = mix(vec3f(0.38, 0.345, 0.285), vec3f(0.56, 0.51, 0.42), r) * select(1.0, 0.66, s.material == 21u);
            c *= 0.74 + 0.5 * fbm3(w * 3.0 + r * 9.0);
            c = mix(c, vec3f(0.22, 0.21, 0.185), smoothstep(0.45, 0.70, fbm3(w * 2.1 + 6.0)) * 0.55 * step(s.a, 0.5));
            c = mix(c, vec3f(0.16, 0.14, 0.115), smoothstep(0.1, -0.7, n0.y) * 0.35);
            let run = vnoise(vec3f(w.x * 7.0, w.y * 0.6, w.z * 7.0));
            c *= 1.0 - 0.22 * smoothstep(0.6, 0.85, run) * (1.0 - abs(n0.y));
            o.albedo = c; o.rough = 0.88;
            o.n = bump(w, n0, select(24.0, 5.0, s.material == 21u), select(0.05, 0.40, s.material == 21u));
        }
        case 22u: {                                            // water
            o.n = normalize(vec3f(0.10 * (vnoise(w * vec3f(7.0, 1.0, 7.0)) - 0.5) + 0.05 * (vnoise(w * vec3f(23.0, 1.0, 23.0)) - 0.5), 1.0, 0.10 * (vnoise(w * vec3f(7.0, 1.0, 7.0) + 9.0) - 0.5) + 0.05 * (vnoise(w * vec3f(23.0, 1.0, 23.0) + 9.0) - 0.5)));
            o.albedo = vec3f(0.035, 0.060, 0.058); o.rough = 0.06; o.f0 = 0.03;
        }
        case 23u: { o.albedo = vec3f(0.85, 0.88, 0.90); o.rough = 0.3; o.glow = vec3f(0.55, 0.58, 0.62); }
        case 28u: {                                            // flag
            var c = select(vec3f(0.62, 0.61, 0.58), vec3f(0.42, 0.022, 0.030), fract(s.uv.y * 6.5) < 0.5);
            if (s.uv.x < 0.40 && s.uv.y > 0.4615) {
                let q = vec2f(s.uv.x / 0.40 * 6.0, (s.uv.y - 0.4615) / 0.5385 * 5.0);
                let star = min(length(fract(q) - 0.5), length(fract(q + 0.5) - 0.5));
                c = mix(vec3f(0.62), vec3f(0.018, 0.028, 0.095), smoothstep(0.14, 0.20, star));
            }
            o.albedo = c; o.rough = 0.8;
        }
        case 40u: {                                            // float glass: a = 0 windows, 1 silvered mirror, 2 clear panes
            if (s.a > 0.5 && s.a < 1.5) {
                // a mirror shows the bright dome over it more than the floor
                let m = reflect(-v, n0);
                o.albedo = vec3f(0.03); o.rough = 0.05; o.f0 = 0.6;
                o.glow = sky(normalize(vec3f(m.x, abs(m.y) + 0.15, m.z))) * 0.55 * (0.9 + 0.1 * r);
            } else {
                // clear panes let most of what is behind through: every other fine grain of the
                // pane is left out, so that the structure behind shows when samples are averaged
                if (s.a > 1.5 && h3(vec3i(floor(w * 230.0))) < 0.62) { discard; }
                o.albedo = vec3f(0.010, 0.012, 0.012); o.rough = 0.04; o.f0 = 0.05;
                let d = -v;
                o.glow = sky(normalize(vec3f(d.x, max(d.y, 0.0) + 0.10, d.z))) * vec3f(0.55, 0.60, 0.60) * (0.92 + 0.08 * r);
                if (s.a < 0.5) { o.glow = room(s, v, n0) * 1.4; }
            }
        }
        case 42u: {                                            // copper weathered to verdigris, streaked darker down the slope
            let g = fbm3(w * vec3f(3.0, 0.6, 3.0));
            var c = mix(vec3f(0.20, 0.36, 0.30), vec3f(0.33, 0.50, 0.42), g);
            c = mix(c, vec3f(0.10, 0.14, 0.11), 0.35 * smoothstep(0.55, 0.9, fbm3(w * vec3f(9.0, 0.4, 9.0))));
            o.albedo = c * (0.92 + 0.1 * r); o.rough = 0.62; o.f0 = 0.04;
        }
        case 41u: {                                            // steel painted white-grey
            var c = vec3f(0.62, 0.63, 0.62) * (0.95 + 0.06 * fbm3(w * 0.8));
            o.albedo = c; o.rough = 0.42; o.f0 = 0.05;
        }
        case 26u: {
            let g = fbm3(w * vec3f(9.0, 2.0, 9.0));
            o.albedo = mix(vec3f(0.075, 0.060, 0.045), vec3f(0.19, 0.16, 0.125), g); o.rough = 0.9;
            o.n = bump(w, n0, 12.0, 0.4);
        }
        default: { o.albedo = vec3f(0.02); o.rough = 0.9; }
    }
    return o;
}

fn sun_at(p: vec3f, n: vec3f, turn: f32) -> f32 {
    let q = env.sun_vp * vec4f(p + n * env.misc.z + normalize(SUN) * env.misc.z, 1.0);
    let uv = q.xy * vec2f(0.5, -0.5) + 0.5;
    if (max(abs(q.x), abs(q.y)) >= 1.0) { return 1.0; }
    var lit = 0.0;
    for (var i = 0; i < 14; i = i + 1) {
        let r = sqrt((f32(i) + 0.5) / 14.0) * env.misc.y;
        let a = f32(i) * 2.3999632 + turn;
        lit += textureSampleCompareLevel(sun_map, cmp, uv + r * vec2f(cos(a), sin(a)), q.z);
    }
    return lit / 14.0;
}

fn scatter_gbuffer(s: ScatterSurface, n0: vec3f) -> GBufferOut {
    let cam = frame.cam_pos_proj_scale.xyz;
    let dist = distance(cam, s.world_pos);
    let v = (cam - s.world_pos) / dist;
    let k = look(s, n0, v, dist);
    let n = k.n;
    let p = s.world_pos;
    let turn = 6.2831853 * h3(vec3i(floor(p * 1931.0)));
    let l = normalize(SUN);
    let ndl = max(dot(n, l), 0.0) * smoothstep(-0.02, 0.06, dot(n0, l));
    var sun = 0.0;
    if (ndl > 0.0) { sun = sun_at(p, n0, turn); }
    // sky light, each direction with its own shadow map
    // the maps get coarser with the size of the view
    let gap = max(0.050, 0.010 + 0.0000078 / env.misc.y);
    var amb = vec3f(0.0); var open = 0.0; var total = 0.0;
    let soft = max(1.3 / SKY_SIZE, 0.16 / (0.01456 / env.misc.y));
    for (var i = 0u; i < SKY_VIEWS_U; i = i + 1u) {
        let d = env.sky_dir[i].xyz;
        let c = dot(n, d);
        let c0 = dot(n0, d);
        total += max(c0, 0.0);
        if (c <= 0.0 || c0 <= 0.0) { continue; }
        let q = env.sky_vp[i] * vec4f(p + n0 * gap + d * gap * 0.5, 1.0);
        var vis = 1.0;
        if (max(abs(q.x), abs(q.y)) < 0.995) {
            // three taps over a patch, turned per pixel, melt the edges of the 24 shadows together
            let uv = q.xy * vec2f(0.5, -0.5) + 0.5;
            vis = 0.0;
            for (var t = 0; t < 3; t = t + 1) {
                let a = turn + f32(t) * 2.0943951 + f32(i) * 1.7;
                vis += textureSampleCompareLevel(sky_maps, cmp, uv + soft * (0.35 + 0.32 * f32(t)) * vec2f(cos(a), sin(a)), i, q.z) / 3.0;
            }
        }
        amb += sky(d) * (c * vis); open += c0 * vis;
    }
    amb *= 2.0 / f32(SKY_VIEWS_U) * 0.86;
    open = open / max(total, 1e-3);
    // light off the sunny ground, dimmer the deeper a place is
    let down = clamp(0.5 - 0.5 * n.y, 0.0, 1.0);
    let rocky = s.material == 20u || s.material == 21u || s.material == 24u || (s.material == 19u && s.a > 0.9);
    let off_ground = select(vec3f(0.30, 0.28, 0.17), vec3f(0.44, 0.35, 0.24), rocky);
    amb += off_ground * down * mix(0.40, 1.0, open);
    // white walls light each other in the shade
    if (s.material == 3u || s.material == 4u) { amb += vec3f(0.24, 0.225, 0.195) * (1.0 - open); }
    if (s.material == 20u) { amb += vec3f(0.17, 0.135, 0.09) * (1.0 - open); }
    amb *= k.occ;

    let ndv = max(dot(n, v), 1e-3);
    let hv = normalize(l + v);
    let ndh = max(dot(n, hv), 0.0);
    let f0 = mix(vec3f(k.f0), k.albedo, k.metal);
    let a = k.rough * k.rough;
    let den = ndh * ndh * (a * a - 1.0) + 1.0;
    let D = a * a / (3.14159 * den * den + 1e-6);
    let V = 0.25 / (mix(ndv, 1.0, a) * mix(max(ndl, 0.02), 1.0, a) + 0.05);
    let Fs = f0 + (1.0 - f0) * pow(1.0 - max(dot(hv, v), 0.0), 5.0);
    let spec = min(D * V, 60.0) * Fs * ndl;
    let gloss = 1.0 - k.rough;
    let F = f0 + (max(vec3f(gloss), f0) - f0) * pow(1.0 - ndv, 5.0);
    let r = reflect(-v, n);
    var mirror = outside(r);
    let blur = smoothstep(0.12, 0.6, k.rough);
    let env_spec = mix(mirror, amb * 0.9 + 0.03, blur) * F * mix(open, 1.0, 0.35 * (1.0 - blur));
    var c = k.albedo * (1.0 - k.metal) * (SUN_COL * ndl * sun + amb);
    c += SUN_COL * spec * sun + env_spec;
    if (s.material == 6u || s.material == 40u) { c = c + k.glow * (1.0 - F.x); }
    if (s.material == 23u) { c = c * 0.6 + k.glow; }
    // sun through leaves and grass
    if (s.material == 17u || s.material == 18u || s.material == 27u) {
        let back = max(dot(-n0, l), 0.0) * 0.55 + 0.10;
        c += k.albedo * vec3f(1.15, 1.25, 0.55) * SUN_COL * back * sun_at(p, l, turn) * k.occ;
    }
    var o: GBufferOut;
    o.color = vec4f(c, 1.0);
    // mirror weight for wet ground, resolved on screen afterwards
    o.nrm = vec4f(n, k.mirror * F.x * mix(open, 1.0, 0.35));
    return o;
}
