// SPDX-License-Identifier: MPL-2.0
// Stone, metal and sand of the tomb. Materials: 1 limestone, 2 granite, 3 gold, 4 bronze,
// 5 alabaster, 6 the ball, 7 flame, 8 sand, 9 clay, 10 wood. The tint says which part of the tomb it is.

struct GBufferOut { @location(0) color: vec4f, @location(1) nrm: vec4f };
struct Look { albedo: vec3f, rough: f32, f0: vec3f, occ: f32, n: vec3f, glow: vec3f };

fn h1(x: u32) -> f32 {
    var h = x * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    return f32((h >> 22u) ^ h) / 4294967295.0;
}
fn has(k: i32) -> bool { return room.have[k / 4][k % 4] > 0.5; }

// ---- relief by position: q runs over the face (metres), d is a depth in metres ----
// Strokes of a point chisel: short grooves side by side, each patch struck from its own side.
fn chisel(q: vec2f, seed: f32) -> f32 {
    let patch_ = floor(q * 2.1 + 0.6 * vec2f(vnoise(vec3f(q * 1.7, seed)), vnoise(vec3f(q * 1.7, seed + 9.0))));
    let r = h3(vec3i(vec2i(patch_), i32(seed * 17.0)));
    let a = 0.75 + (r - 0.5) * 0.8;
    let u = vec2f(q.x * cos(a) + q.y * sin(a), q.y * cos(a) - q.x * sin(a));
    let row = u.y / 0.021 + 0.8 * vnoise(vec3f(u.x * 6.0, u.y * 9.0, seed));
    let i = floor(row);
    let g = fract(row) - 0.5;
    let len = 0.10 + 0.10 * h3(vec3i(i32(i), 5, i32(r * 99.0)));
    let s = u.x / len + h3(vec3i(i32(i), 8, i32(r * 99.0))) * 7.0;
    let e = fract(s);
    let hit = smoothstep(0.0, 0.15, e) * smoothstep(1.0, 0.55, e) * (0.5 + 0.5 * h3(vec3i(i32(i), i32(floor(s)), 3)));
    return -0.0042 * hit * (1.0 - 4.0 * g * g);
}
fn stone(q: vec2f, seed: f32, rough: f32) -> f32 {
    let p = vec3f(q, seed);
    var d = 0.010 * (fbm3(p * vec3f(2.2, 2.2, 1.0)) - 0.5) + 0.0035 * (fbm3(p * vec3f(14.0, 14.0, 1.0)) - 0.5) * min(rough * 3.0 + 0.3, 1.0);
    // spalls: where a flake came off the ground lies deeper, with a sharp edge
    d -= 0.0045 * smoothstep(0.60, 0.625, fbm3(p * vec3f(3.1, 3.1, 1.0) + 40.0)) * rough;
    d -= 0.002 * smoothstep(0.62, 0.80, vnoise(p * vec3f(70.0, 70.0, 1.0))) * clamp(rough * 4.0 - 0.5, 0.0, 1.0);
    return d + chisel(q, seed) * rough;
}
fn granite(q: vec2f, seed: f32, rough: f32) -> f32 {
    return 0.006 * (fbm3(vec3f(q * 1.3, seed)) - 0.5) + 0.0012 * (vnoise(vec3f(q * 38.0, seed)) - 0.5) - 0.004 * smoothstep(0.66, mix(0.80, 0.68, rough), fbm3(vec3f(q * 2.4, seed + 70.0)));
}

struct Face { u: vec3f, v: vec3f };
fn frame_of(n: vec3f) -> Face {
    let a = abs(n);
    if (a.y > max(a.x, a.z)) { return Face(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0)); }
    if (a.x > a.z) { return Face(vec3f(0.0, 0.0, 1.0), vec3f(0.0, 1.0, 0.0)); }
    return Face(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0));
}
fn height(kind: u32, q: vec2f, seed: f32, rough: f32) -> f32 {
    if (kind == 2u) { return granite(q, seed, rough); }
    return stone(q, seed, rough);
}

// ---- which wall picture belongs here: number, place on it, and the way right ----
struct Spot { page: i32, uv: vec2f, right: vec3f, up: vec3f };
fn spot(p: vec3f, n: vec3f, tone: f32) -> Spot {
    var s = Spot(-1, vec2f(0.0), vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0));
    if (tone == 1.0) {
        if (n.x > 0.8 && p.x < 0.02 && p.x > -0.02) { s.page = 0; s.uv = vec2f((2.1 - p.z) / 4.2, p.y / 3.2); s.right = vec3f(0.0, 0.0, -1.0); }
        if (n.z > 0.8) { s.page = 1; s.uv = vec2f(p.x / 7.2, p.y / 3.2); }
        if (n.z < -0.8) { s.page = 2; s.uv = vec2f(1.0 - p.x / 7.2, p.y / 3.2); s.right = vec3f(-1.0, 0.0, 0.0); }
        if (n.x < -0.8 && p.x > 7.0) { s.page = 3; s.uv = vec2f((p.z + 2.1) / 4.2, p.y / 3.2); s.right = vec3f(0.0, 0.0, 1.0); }
    }
    if (tone == 6.0 && p.x > -0.06) { s.page = 0; s.uv = vec2f((2.1 - p.z) / 4.2, p.y / 3.2); s.right = vec3f(0.0, 0.0, -1.0); }
    if (tone == 2.0) {
        let x = (p.x + 11.6) / 10.0;
        if (n.x > 0.8 && p.x < -11.58) { s.page = 4; s.uv = vec2f((5.0 - p.z) / 10.0, p.y / 5.0); s.right = vec3f(0.0, 0.0, -1.0); }
        if (n.z > 0.8 && p.z < -4.98) { s.page = 5; s.uv = vec2f(x, p.y / 5.0); }
        if (n.z < -0.8 && p.z > 4.98) { s.page = 6; s.uv = vec2f(1.0 - x, p.y / 5.0); s.right = vec3f(-1.0, 0.0, 0.0); }
        if (n.x < -0.8 && p.x > -1.62) { s.page = 7; s.uv = vec2f((p.z + 5.0) / 10.0, p.y / 5.0); s.right = vec3f(0.0, 0.0, 1.0); }
    }
    if (tone == 4.0 && p.x < -1.6 && n.y < -0.8) { s.page = 8; s.uv = vec2f((p.x + 11.6) / 10.0, (p.z + 5.0) / 10.0); s.up = vec3f(0.0, 0.0, 1.0); }
    if (tone == 2.0 && p.x < -1.62 && abs(n.y) < 0.2) {
        // the four pillars
        let q = vec2f(abs(p.x + 6.6), abs(p.z)) - 2.9;
        if (max(abs(q.x), abs(q.y)) < 0.425 && p.y < 4.4) {
            s.page = 9; s.uv = vec2f(0.0, p.y / 4.4);
            if (abs(n.x) > 0.8) { s.uv.x = 0.5 - sign(n.x) * (p.z - 2.9 * sign(p.z)) / 0.84; s.right = vec3f(0.0, 0.0, -sign(n.x)); }
            else { s.uv.x = 0.5 + sign(n.z) * (p.x + 6.6 - 2.9 * sign(p.x + 6.6)) / 0.84; s.right = vec3f(sign(n.z), 0.0, 0.0); }
        }
    }
    if (tone == 21.0 && p.z > -0.3) {
        // the great gallery: along the slope and square to it, six gates from the foot to the top
        let up = vec2f(0.44275, 0.89665);
        let along = max(p.z * up.y + p.y * up.x - 0.268, 0.0);
        let high = p.y * up.y - p.z * up.x;
        s.right = vec3f(0.0, up.x, up.y); s.up = vec3f(0.0, up.y, -up.x);
        let gate = min(floor(along / 7.68), 5.0);
        if (n.y < -0.5 && high > 7.5) {
            s.page = 6; s.uv = vec2f(fract(along / 10.48), (p.x - 29.3) / 5.24); s.up = vec3f(1.0, 0.0, 0.0);
        } else if (abs(n.x) > 0.6 || n.y < -0.5) {
            s.page = i32(gate);
            // the fronts of the benches carry the large line of text again
            let v = select((high - 0.543) / 7.18, 0.222 + 0.100 * clamp(high / 0.543, 0.0, 1.0), high < 0.541);
            s.uv = vec2f(clamp(along / 7.68 - gate, 0.0, 1.0), min(v, 0.9995));
        }
        // a gate goes all the way round: its colour lies on the floor, the benches and the roof too
        let in_ = along - gate * 7.68;
        if (in_ < 1.02 && (s.page < 0 || s.page == 6)) {
            s.page = i32(gate); s.uv = vec2f(clamp(in_, 0.01, 1.01) / 7.68, 0.107 + 0.004 * vnoise(p * 9.0));
        }
    }
    if (tone == 22.0) {
        // the king's room, with its west wall at x 20.05
        let q = vec2f((p.x - 20.05) / 10.48, p.z / 5.242);
        let y = p.y / 5.844;
        if (n.x > 0.8 && q.x < 0.01) { s.page = 0; s.uv = vec2f(1.0 - q.y, y); s.right = vec3f(0.0, 0.0, -1.0); }
        if (n.z > 0.8 && q.y < 0.01) { s.page = 1; s.uv = vec2f(q.x, y); }
        if (n.z < -0.8 && q.y > 0.99) { s.page = 2; s.uv = vec2f(1.0 - q.x, y); s.right = vec3f(-1.0, 0.0, 0.0); }
        if (n.x < -0.8 && q.x > 0.99) { s.page = 2; s.uv = vec2f(q.y * 0.5, y); s.right = vec3f(0.0, 0.0, 1.0); }
        if (n.y < -0.8 && y > 0.98) { s.page = 3; s.uv = vec2f(q.x, q.y); s.up = vec3f(0.0, 0.0, 1.0); }
        s.uv = clamp(s.uv, vec2f(0.0), vec2f(1.0));
    }
    if (any(s.uv < vec2f(0.0)) || any(s.uv > vec2f(1.0)) || (s.page >= 0 && !has(max(s.page, 0)))) { s.page = -1; }
    return s;
}

fn look(s: ScatterSurface, n0: vec3f, dist: f32) -> Look {
    let w = s.world_pos;
    var o = Look(vec3f(0.4), 0.9, vec3f(0.04), 1.0, n0, vec3f(0.0));
    let tone = floor(s.a + 0.1);
    let r = h1(s.seed);
    let f = frame_of(n0);
    // the door keeps its marks while it sinks
    let here = select(w, s.local_pos, tone == 6.0);
    let q = vec2f(dot(here, f.u), dot(here, f.v));
    let seed = r * 60.0 + 3.0;
    let e = 0.0011 + dist * 0.0004;
    var rough = 1.0;
    if (tone == 6.0) { rough = 0.10; }
    if (tone == 7.0) { rough = 0.35; }
    if (tone == 3.0) { rough = 0.30; }
    // the real rooms are dressed smooth
    if (tone >= 20.0 && tone < 23.0) { rough = 0.12; }
    if (s.material <= 2u) {
        let d = height(s.material, q, seed, rough);
        let g = vec2f(height(s.material, q + vec2f(e, 0.0), seed, rough) - d, height(s.material, q + vec2f(0.0, e), seed, rough) - d) / e;
        o.n = normalize(n0 - (f.u * g.x + f.v * g.y));
        o.occ = clamp(1.0 + d * 60.0, 0.45, 1.0);
    }
    let blot = fbm3(vec3f(q * 1.4, seed));
    let grain = vnoise(vec3f(q * 160.0, 1.0));
    switch s.material {
        case 1u: {
            var c = mix(vec3f(0.50, 0.40, 0.275), vec3f(0.66, 0.565, 0.43), clamp(0.2 + 0.5 * r + 0.6 * (blot - 0.4), 0.0, 1.0));
            c *= 0.86 + 0.26 * grain;
            // brown water stains from the joints above
            c = mix(c, vec3f(0.27, 0.175, 0.105), 0.55 * smoothstep(0.55, 0.78, vnoise(vec3f(q.x * 3.2, q.y * 0.55, 4.0))) * smoothstep(0.4, 0.7, blot));
            if (tone == 5.0) { c *= 0.86; }
            if (tone == 6.0) {
                // painted to look like red granite, worn at the edges
                let speck = vnoise(vec3f(q * 95.0, 2.0));
                var paint = mix(vec3f(0.31, 0.092, 0.050), vec3f(0.115, 0.040, 0.028), smoothstep(0.52, 0.60, speck));
                paint = mix(paint, vec3f(0.42, 0.20, 0.125), smoothstep(0.70, 0.76, vnoise(vec3f(q * 70.0, 6.0))));
                let gone = smoothstep(0.60, 0.66, fbm3(vec3f(q * 3.4, 8.0)) + 0.10 * grain + 0.10 * smoothstep(0.5, 0.0, here.y));
                c = mix(paint, c, gone);
            }
            if (tone == 4.0) {
                // soot over the lamps
                let a = distance(w.xz, vec2f(1.15, -1.35)); let b = distance(w.xz, vec2f(1.15, 1.35));
                c *= 1.0 - 0.72 * exp(-min(a, b) * 1.7) * (0.6 + 0.6 * blot);
            }
            o.albedo = c;
        }
        case 2u: {
            let sp = vnoise(vec3f(q * 230.0, 3.0)) * smoothstep(9.0, 2.0, dist); let big = fbm3(vec3f(q * 60.0, 7.0));
            var c = mix(vec3f(0.024, 0.023, 0.026), vec3f(0.060, 0.054, 0.052), smoothstep(0.35, 0.70, big));
            c = mix(c, vec3f(0.15, 0.125, 0.11), smoothstep(0.76, 0.90, sp));
            if (tone >= 20.0) {
                // rose granite of Aswan, dark with age and hands
                c = mix(vec3f(0.115, 0.082, 0.068), vec3f(0.215, 0.135, 0.105), smoothstep(0.30, 0.75, fbm3(vec3f(q * 95.0, 7.0)))) * (0.62 + 0.6 * r) * (0.65 + 0.7 * blot);
                c = mix(c, vec3f(0.035, 0.030, 0.030), smoothstep(0.60, 0.72, vnoise(vec3f(q * 190.0, 9.0))));
                c = mix(c, vec3f(0.34, 0.27, 0.22), 0.7 * smoothstep(0.78, 0.92, sp));
                // every roof beam of the King's Chamber is cracked near the south wall
                if (n0.y < -0.8 && w.y > 5.0) {
                    let line = 4.62 + 0.30 * (r - 0.5) + 0.16 * (fbm3(vec3f(w.x * 2.6, seed, 1.0)) - 0.5) + 0.02 * vnoise(vec3f(w.x * 40.0, seed, 2.0));
                    c *= 1.0 - 0.9 * smoothstep(0.012, 0.004, abs(w.z - line));
                }
            }
            o.albedo = c * (0.8 + 0.4 * blot);
            o.rough = select(0.20, 0.42, tone >= 20.0) + 0.40 * blot; o.f0 = vec3f(0.05);
        }
        case 3u: {
            let rub = fbm3(w * 5.0 + r * 9.0);
            o.albedo = vec3f(0.0);
            o.f0 = mix(vec3f(0.95, 0.64, 0.27), vec3f(0.50, 0.26, 0.11), smoothstep(0.52, 0.72, rub) * 0.8);
            o.rough = 0.24 + 0.32 * rub;
            // the lines in the floor still carry something
            if (tone == 8.0) { o.glow = vec3f(3.2, 1.45, 0.34) * smoothstep(0.30, 0.62, rub) * (0.5 + 0.5 * sin(distance(w.xz, vec2f(-6.6, 0.0)) * 5.0)); }
        }
        case 4u: {
            let green = smoothstep(0.46, 0.66, fbm3(w * 6.0 + r * 5.0));
            o.f0 = mix(vec3f(0.62, 0.36, 0.19), vec3f(0.05), green);
            o.albedo = vec3f(0.10, 0.22, 0.17) * green;
            o.rough = mix(0.34, 0.85, green);
        }
        case 5u: {
            let vein = abs(sin(w.y * 26.0 + 5.0 * fbm3(w * vec3f(2.0, 3.0, 2.0) + r * 6.0)));
            o.albedo = mix(vec3f(0.40, 0.27, 0.15), vec3f(0.56, 0.45, 0.31), smoothstep(0.1, 0.7, vein));
            o.rough = 0.32;
        }
        case 6u: {
            // slow light in a ball of glass
            let v = normalize(room.cam.xyz - w);
            let swirl = fbm3(s.local_pos * 5.0 + 2.0 * fbm3(s.local_pos * 3.0));
            let rim = pow(1.0 - max(dot(n0, v), 0.0), 2.0);
            o.albedo = vec3f(0.02); o.rough = 0.08;
            o.glow = mix(vec3f(0.35, 2.1, 2.0), vec3f(3.6, 3.3, 2.0), smoothstep(0.40, 0.70, swirl)) * (0.55 + 1.2 * smoothstep(0.35, 0.65, swirl)) * (1.0 - 0.5 * rim);
        }
        case 7u: { o.albedo = vec3f(0.0); o.glow = mix(vec3f(34.0, 16.0, 4.5), vec3f(26.0, 7.0, 1.0), smoothstep(1.28, 1.48, w.y)); }
        case 9u: {
            o.albedo = vec3f(0.42, 0.185, 0.095) * (0.7 + 0.5 * fbm3(w * vec3f(9.0, 40.0, 9.0) + r * 9.0)); o.rough = 0.8;
        }
        case 10u: {
            // cedar, or wood under paint: 30 red, 31 blue, 32 green
            let ring = fbm3(s.local_pos * vec3f(3.0, 34.0, 34.0) + r * 20.0);
            var c = mix(vec3f(0.115, 0.052, 0.022), vec3f(0.24, 0.125, 0.056), ring);
            if (tone >= 30.0) {
                var hue = vec3f(0.33, 0.070, 0.030);
                if (tone == 31.0) { hue = vec3f(0.030, 0.130, 0.290); }
                if (tone == 32.0) { hue = vec3f(0.055, 0.200, 0.115); }
                // rubbed off at places down to the wood
                c = mix(hue * (0.75 + 0.5 * ring), c, smoothstep(0.60, 0.68, fbm3(w * 6.0 + r * 9.0) + 0.05 * ring));
            }
            o.albedo = c; o.rough = 0.62;
        }
        default: {
            let fine = vnoise(w * 260.0);
            o.albedo = mix(vec3f(0.50, 0.375, 0.235), vec3f(0.60, 0.475, 0.32), fbm3(w * 3.0)) * (0.78 + 0.44 * fine);
            let g = vec2f(vnoise(w * 24.0) - 0.5, vnoise(w * 24.0 + 30.0) - 0.5);
            o.n = normalize(n0 + vec3f(g.x, 0.0, g.y) * 0.35 + vec3f(fine - 0.5, 0.0, h1(u32(fine * 9999.0)) - 0.5) * 0.25);
            o.rough = 0.97;
        }
    }
    // ---- carved and painted walls ----
    let at = spot(here, n0, tone);
    if (at.page >= 0) {
        let level = clamp(log2(max(dist * 0.0009 / 0.002, 1.0)), 0.0, 6.0);
        let uv = vec2f(at.uv.x, 1.0 - at.uv.y);
        let c = textureSampleLevel(wall_colour, smooth_, uv, at.page, level);
        let g = textureSampleLevel(wall_form, smooth_, uv, at.page, level);
        o.albedo = c.rgb; o.rough = max(c.a, 0.12);
        o.f0 = vec3f(0.04);
        o.occ = min(g.b * 2.0, 1.0);
        o.f0 = mix(o.f0, max(c.rgb, vec3f(0.55, 0.36, 0.14)), g.a); o.albedo *= 1.0 - g.a;
        o.glow = c.rgb * max(g.b * 2.0 - 1.0, 0.0) * select(1.2, 5.0, at.page >= 4);
        o.n = normalize(mix(n0, o.n, 0.35) - (at.right * (g.r - 0.5) + at.up * (g.g - 0.5)) * select(5.5, 1.6, tone == 6.0));
    }
    // ---- sand and dust that came to rest ----
    if (s.material <= 5u && n0.y > 0.5) {
        let lie = smoothstep(0.42, 0.62, fbm3(w * vec3f(0.9, 1.0, 0.9) + 20.0) + 0.16 * (grain - 0.5) + select(0.0, 0.10, tone == 3.0) - 0.10 * f32(w.x < -1.6));
        let sand = vec3f(0.52, 0.40, 0.26) * (0.75 + 0.5 * vnoise(w * 240.0));
        let k = lie * smoothstep(0.6, 0.95, n0.y) * select(0.45, 0.92, tone == 3.0);
        o.albedo = mix(o.albedo, sand, k); o.rough = mix(o.rough, 0.95, k); o.f0 = mix(o.f0, vec3f(0.04), k);
        o.n = normalize(mix(o.n, n0, k * 0.6));
    }
    return o;
}

fn scatter_gbuffer(s: ScatterSurface, n0: vec3f) -> GBufferOut {
    let cam = room.cam.xyz;
    let p = s.world_pos;
    let dist = distance(cam, p);
    let v = (cam - p) / dist;
    let turn = 6.2831853 * h3(vec3i(floor(p * 1931.0)));
    let k = look(s, n0, dist);
    let a = max(k.rough * k.rough, 0.006);
    let ndv = max(dot(k.n, v), 1e-3);
    var c = k.glow;
    // light thrown back by the walls of the same room
    let hall = smoothstep(-1.0, -2.2, p.x);
    var round_ = vec3f(0.0);
    for (var i = 0; i < i32(room.cam.w); i = i + 1) {
        let L = room.lamps[i];
        let d = L.at.xyz - p;
        let r2 = dot(d, d);
        let l = d / sqrt(r2);
        let mine = mix(1.0 - hall, hall, f32(L.at.x < -1.6));
        round_ += L.colour.xyz * mix(vec3f(0.42, 0.33, 0.22), vec3f(0.13, 0.12, 0.11), f32(L.at.x < -1.6)) * mine * 0.06 / (1.0 + 0.22 * r2);
        let flat_ = dot(n0, l);
        let ndl = max(dot(k.n, l), 0.0) * smoothstep(-0.02, 0.10, flat_);
        if (ndl <= 0.0) { continue; }
        let lit = seen(i, p + n0 * (0.006 + 0.004 * sqrt(r2)) + l * 0.012, 14, turn);
        if (lit <= 0.0) { continue; }
        let hv = normalize(l + v);
        let ndh = max(dot(k.n, hv), 0.0);
        // a wide lamp makes a wide highlight
        let aw = clamp(a + L.at.w * 0.5 / sqrt(r2), a, 1.0);
        let den = ndh * ndh * (aw * aw - 1.0) + 1.0;
        let D = a * a / (3.14159 * den * den);
        let V = 0.25 / (mix(ndv, 1.0, a) * mix(max(ndl, 0.02), 1.0, a) + 0.02);
        let F = k.f0 + (1.0 - k.f0) * pow(1.0 - max(dot(hv, v), 0.0), 5.0);
        c += L.colour.xyz * lit * ndl / (r2 + 0.01) * (k.albedo * (1.0 - F) + min(D * V, 40.0) * F * 3.14159) * mix(1.0, k.occ, 0.5);
    }
    let low = 0.75 + 0.25 * k.n.y;
    let F = k.f0 + (max(vec3f(1.0 - k.rough), k.f0) - k.f0) * pow(1.0 - ndv, 5.0);
    c += round_ * k.occ * (k.albedo * low + F * mix(1.6, 0.8, k.rough) * (1.0 + 2.2 * k.f0.r) * (0.55 + 0.9 * vnoise(reflect(-v, k.n) * 3.0)));
    var o: GBufferOut;
    o.color = vec4f(c, f32(k.glow.r > 0.0));
    o.nrm = vec4f(n0, 0.0);
    return o;
}
