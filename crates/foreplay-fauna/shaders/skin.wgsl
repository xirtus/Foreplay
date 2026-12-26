// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// The skin of animals up close: the same sums as src/skin.rs, which explains them.
// Covers: 0 wet, 1 fine scales, 2 a shark's teeth, 3 barbs, 4 scutes, 5 leather, 6 paw, 7 scales, 8 horn, 9 fur, 10 a wolf eel's hide, 11 slime.
struct PeltTouch {
    n: vec3<f32>, shade: f32,
    lie: vec3<f32>, nap: f32,
    rough: vec2<f32>, gloss: f32, scar: f32,
};
fn pelt_ease(a: f32, b: f32, x: f32) -> f32 { let t = clamp((x - a) / (b - a), 0.0, 1.0); return t * t * (3.0 - 2.0 * t); }
fn pelt_hash(c: vec3<i32>, k: u32) -> f32 {
    var h = (bitcast<u32>(c.x) * 0x8DA6B343u) ^ (bitcast<u32>(c.y) * 0xD8163841u) ^ (bitcast<u32>(c.z) * 0xCB1AB31Fu) ^ (k * 0x9E3779B1u);
    h = (h ^ (h >> 15u)) * 0x2C1B3C6Du;
    h = (h ^ (h >> 12u)) * 0x297A2D39u;
    return f32((h ^ (h >> 15u)) >> 8u) / 16777216.0;
}
fn pelt_three(c: vec3<i32>) -> vec3<f32> { return vec3(pelt_hash(c, 1u), pelt_hash(c, 2u), pelt_hash(c, 3u)); }
fn pelt_near(k: i32) -> vec3<i32> { return vec3(k % 3 - 1, (k / 3) % 3 - 1, k / 9 - 1); }
fn pelt_noise(p: vec3<f32>) -> f32 {
    let i = floor(p); let c = vec3<i32>(i); var t = p - i; t = t * t * (3.0 - 2.0 * t);
    var o = 0.0;
    for (var k = 0; k < 8; k++) {
        let d = vec3(k & 1, (k >> 1u) & 1, k >> 2u);
        let w = 1.0 - t + vec3<f32>(d) * (2.0 * t - 1.0);
        o += pelt_hash(c + d, 7u) * w.x * w.y * w.z;
    }
    return o;
}
fn pelt_tiles(q: vec3<f32>, n: vec3<f32>, g: vec3<f32>, wild: f32, ridges: f32) -> vec4<f32> {
    let b = cross(n, g); let c = vec3<i32>(floor(q));
    var best = -1.0; var out = vec4(0.0, 0.0, 0.45, 0.5);
    for (var k = 0; k < 27; k++) {
        let i = c + pelt_near(k);
        let e = q - (vec3<f32>(i) + 0.5 + (pelt_three(i) - 0.5) * wild);
        let u = dot(e, b) / 0.68; let v = dot(e, g) / 0.90; let z = abs(dot(e, n)); let r2 = u * u + v * v;
        if (r2 > 1.0 || z > 0.9) { continue; }
        let h = 0.50 * v - 0.30 * r2 * r2 - 0.35 * z;
        if (h > best) {
            best = h; let luck = pelt_hash(i, 4u);
            out = vec4(-1.1 * r2 * u + ridges * sin(u * 9.4) * (1.0 - r2) + 0.30 * (luck - 0.5), 0.42 - 0.9 * r2 * v, 0.55 + 0.45 * pelt_ease(-0.75, -0.10, h), luck);
        }
    }
    return out;
}
struct PeltCobble { fall: vec3<f32>, open: f32, luck: f32 };
fn pelt_cobbles(q: vec3<f32>, soft: f32) -> PeltCobble {
    let c = vec3<i32>(floor(q));
    var a = vec4(0.0, 0.0, 0.0, 9.0); var b = a; var luck = 0.5;
    for (var k = 0; k < 27; k++) {
        let i = c + pelt_near(k);
        let e = q - (vec3<f32>(i) + 0.5 + (pelt_three(i) - 0.5) * 0.8); let r = length(e);
        if (r < a.w) { b = a; a = vec4(e, r); luck = pelt_hash(i, 4u); } else if (r < b.w) { b = vec4(e, r); }
    }
    let edge = 1.0 - pelt_ease(0.0, soft, b.w - a.w);
    return PeltCobble((a.xyz / max(a.w, 1e-4) - b.xyz / max(b.w, 1e-4)) * edge, 1.0 - 0.55 * edge, luck);
}
fn pelt_lines(q: vec3<f32>, across: vec3<f32>, waves: f32) -> f32 {
    let c = vec3<i32>(floor(q)); var o = 0.0;
    for (var k = 0; k < 27; k++) {
        let i = c + pelt_near(k); let e = q - (vec3<f32>(i) + pelt_three(i)); let r2 = dot(e, e);
        if (r2 < 1.0) { o += sin(dot(e, across) * waves * 6.2831853) * (1.0 - r2) * (1.0 - r2); }
    }
    return o;
}
fn pelt_scratches(q: vec3<f32>, n: vec3<f32>, g: vec3<f32>, often: f32, wide: f32, px: f32) -> f32 {
    let b = cross(n, g); let c = vec3<i32>(floor(q)); var o = 0.0;
    for (var k = 0; k < 27; k++) {
        let i = c + pelt_near(k);
        if (pelt_hash(i, 5u) > often) { continue; }
        let e = q - (vec3<f32>(i) + pelt_three(i)); let turn = (pelt_hash(i, 6u) - 0.5) * 2.4;
        let x = dot(e, b); let y = dot(e, g); let s = sin(turn); let co = cos(turn);
        let v = co * y - s * x; let bent = co * x + s * y + 0.12 * v * v;
        let w = wide * (0.5 + pelt_hash(i, 8u)) * max(1.0 - 1.3 * v * v, 0.0);
        let near = 1.0 - pelt_ease(0.4, 1.0, abs(bent) / max(max(w, px), 1e-6));
        o = max(o, near * (w / max(max(px, w), 1e-6)) * pelt_ease(0.8, 0.5, abs(dot(e, n))));
    }
    return o;
}
fn pelt_strewn(q: vec3<f32>) -> vec2<f32> {
    let c = vec3<i32>(floor(q)); var best = vec2(9.0, 0.0);
    for (var k = 0; k < 27; k++) {
        let i = c + pelt_near(k); let r = distance(q, vec3<f32>(i) + 0.5 + (pelt_three(i) - 0.5) * 0.8);
        if (r < best.x) { best = vec2(r, pelt_hash(i, 4u)); }
    }
    return best;
}
fn pelt_bent(q: vec3<f32>, much: f32) -> vec3<f32> { return q + much * vec3(pelt_noise(q * 0.7), pelt_noise(q * 0.7 + 7.0), pelt_noise(q * 0.7 + 13.0)); }
fn pelt_seen(px: f32, size: f32) -> f32 { return 1.0 - pelt_ease(0.22, 0.75, px / size); }
// p in metres and n on the animal at rest, `grain` the way the skin lies, `px` metres of skin to a pixel
fn pelt_touch(kind: u32, p: vec3<f32>, n: vec3<f32>, grain: vec3<f32>, px: f32) -> PeltTouch {
    var g = grain - n * dot(grain, n);
    if (dot(g, g) < 1e-8) { g = cross(n, select(vec3(1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0), abs(n.x) > 0.7)); }
    let lie = normalize(g); let b = cross(n, lie);
    let blotch = pelt_noise(p * 9.0) * 0.6 + pelt_noise(p * 37.0) * 0.4 - 0.5;
    var o = PeltTouch(n, 1.0 + 0.16 * blotch, lie, 0.0, vec2(0.4), 0.03, 0.0);
    if (kind == 0u) {
        o.gloss = 0.034; o.rough = vec2(0.24, 0.27);
        let k = pelt_seen(px, 0.0016);
        if (k > 0.0) { o.n = normalize(n - lie * (0.030 * k * pelt_lines(p / 0.006, lie, 4.0))); }
        if (px < 0.012) { o.scar = 0.45 * pelt_scratches(p / 0.16, n, lie, 0.10, 0.006, px / 0.16); }
    } else if (kind == 10u) {
        o.gloss = 0.030; o.rough = vec2(0.40, 0.44);
        let w = pelt_bent(p / 0.0030, 1.3); let a = 0.48 * pelt_noise(w) + 0.32 * pelt_noise(w * 2.1 + 3.0) + 0.20 * pelt_noise(w * 4.9 + 9.0);
        let soft = 0.060 + 0.25 * min(px / 0.0030, 1.0); let much = 0.34 * (pelt_noise(p * 62.0) - 0.5);
        var ink = 0.46 + much + pelt_seen(px, 0.0030) * (0.94 * pelt_ease(0.5 - soft, 0.5 + soft, a + 0.35 * much) - 0.46 - much);
        let e = pelt_strewn(p / 0.0125); let r = 0.12 + 0.26 * e.y * e.y;
        ink = max(ink, pelt_seen(px, 0.007) * (1.0 - pelt_ease(r - 0.05, r + 0.05, e.x + 0.5 * (a - 0.5))));
        let g2 = pelt_strewn(p / 0.046 + 5.0); let high = pelt_ease(0.05, 0.35, n.y) * pelt_ease(0.35, 0.40, g2.y) * pelt_seen(px, 0.03);
        let d2 = g2.x + 0.25 * (a - 0.5); let r2 = 0.15 + 0.12 * g2.y;
        ink *= 1.0 - high * 0.75 * (1.0 - pelt_ease(r2 + 0.06, r2 + 0.11, d2));
        ink = max(ink, high * (1.0 - pelt_ease(r2 - 0.02, r2 + 0.03, d2)));
        o.shade *= 1.0 - min(0.74 + 0.36 * pelt_noise(p * 260.0), 0.95) * ink;
        let k = pelt_seen(px, 0.0016);
        if (k > 0.0) { let t = pelt_lines(p / 0.0050, b, 3.0); o.n = normalize(n - b * (0.13 * k * t)); o.shade *= 1.0 - 0.16 * k * pelt_ease(0.3, 1.2, -t); }
        let m = pelt_seen(px, 0.0011);
        if (m > 0.0) { let t = pelt_cobbles(p / 0.0011, 0.5); o.n = normalize(o.n - (t.fall - n * dot(t.fall, n)) * (0.13 * m)); o.shade *= 1.0 + 0.4 * m * (t.open - 0.80); }
    } else if (kind == 11u) {
        o.gloss = 0.032; o.rough = vec2(0.36, 0.42);
        let w = pelt_bent(p / 0.0050, 0.9); let a = 0.6 * pelt_noise(w) + 0.4 * pelt_noise(w * 2.3 + 3.0);
        o.shade *= 1.0 + 0.9 * (pelt_noise(p * 55.0) - 0.5) + 0.9 * pelt_seen(px, 0.004) * (a - 0.5);
        let k = pelt_seen(px, 0.0034);
        if (k > 0.0) {
            let t = pelt_lines(p / 0.0095, lie, 2.6); let u = pelt_lines(p / 0.0130, b, 3.0);
            o.n = normalize(n - (lie * (0.17 * t) + b * (0.22 * u)) * k);
            o.shade *= 1.0 - k * (0.20 * pelt_ease(0.2, 1.2, -t) + 0.30 * pelt_ease(0.4, 1.3, -u));
        }
        let m = pelt_seen(px, 0.00075);
        if (m > 0.0) { let t = pelt_cobbles(p / 0.00075, 0.6); o.n = normalize(o.n - (t.fall - n * dot(t.fall, n)) * (0.16 * m)); o.shade *= 1.0 + 0.40 * m * (t.open * (0.80 + 0.40 * t.luck) - 0.80); }
        let e = pelt_strewn(p / 0.0085); o.shade *= 1.0 + 1.1 * pelt_seen(px, 0.0014) * step(0.70, e.y) * (1.0 - pelt_ease(0.05, 0.10, e.x));
    } else if (kind == 12u) {
        o.gloss = 0.020; o.rough = vec2(0.66, 0.78); o.nap = 0.05;
        let c = p / 0.0095; let d = c + 0.9 * vec3(pelt_noise(c * 1.7), pelt_noise(c * 1.7 + 7.0), pelt_noise(c * 1.7 + 13.0));
        o.shade *= 1.0 + (0.65 * pelt_noise(d) + 0.35 * pelt_noise(d * 2.7 + 3.0) - 0.5);
        let sway = vec3(pelt_noise(p * 210.0), pelt_noise(p * 210.0 + 7.0), pelt_noise(p * 210.0 + 13.0));
        let q = p - lie * (0.60 * dot(p, lie)) + 0.0013 * sway; let close = pelt_noise(p * 330.0 + 21.0);
        let k = pelt_seen(px, 0.0012);
        if (k > 0.0) {
            let a = 0.6 * pelt_noise(q / 0.00060) + 0.4 * pelt_noise(q / 0.00028 + 3.0); let fold = pelt_lines(q / 0.0030, b, 2.2);
            o.n = normalize(n - b * (0.08 * k * fold)); o.shade *= 1.0 + k * (0.75 * (a - 0.5) - 0.06 * pelt_ease(0.2, 1.2, -fold));
        }
        let m = pelt_seen(px, 0.00055);
        if (m > 0.0) {
            let a = 0.7 * pelt_noise(q / 0.00052 + 5.0) + 0.3 * pelt_noise(q / 0.00019 + 11.0);
            let thread = (1.0 - pelt_ease(0.0, 0.12, abs(a - 0.5))) * pelt_ease(0.25, 0.80, close);
            o.shade *= 1.0 + m * (0.48 * thread - 0.10); o.gloss += 0.025 * m * thread;
        }
        let w = pelt_seen(px, 0.00030);
        if (w > 0.0) { o.shade *= 1.0 + 1.1 * w * (0.5 * pelt_noise(p / 0.00016) + 0.5 * pelt_noise(p / 0.00008 + 9.0) - 0.5); }
    } else if (kind == 2u) {
        o.gloss = 0.030; o.rough = vec2(0.36, 0.56); o.nap = 0.20;
        o.n = normalize(n - lie * 0.10);
        let k = pelt_seen(px, 0.00030);
        if (k > 0.0) {
            let t = pelt_tiles(p / 0.00030, n, lie, 0.7, 0.55);
            o.n = normalize(n - b * (0.55 * k * t.x) - lie * (0.10 + k * (0.55 * t.y - 0.10)));
            o.shade *= 1.0 + k * (t.z * (0.92 + 0.16 * t.w) - 0.93);
            o.rough = mix(o.rough, vec2(0.24, 0.30), k);
        } else {
            let w = pelt_seen(px, 0.0032);
            if (w > 0.0) { o.shade *= 1.0 + 0.10 * w * (pelt_noise(p * 1300.0) - 0.5); }
        }
        if (px < 0.012) { o.scar = 0.34 * pelt_scratches(p / 0.13, n, lie, 0.09, 0.007, px / 0.13); }
    } else if (kind == 1u || kind == 7u) {
        let size = select(0.0036, 0.0062, kind == 7u);
        o.gloss = select(0.085, 0.036, kind == 7u); o.rough = vec2(0.34, 0.40); o.n = normalize(n - lie * 0.05);
        let k = pelt_seen(px, size);
        if (k > 0.0) {
            let t = pelt_tiles(p / size, n, lie, 0.35, 0.0);
            o.n = normalize(n - (b * t.x + lie * t.y) * (0.15 * k));
            o.shade *= 1.0 + k * (t.z * (0.90 + 0.20 * t.w) - 0.93);
            o.gloss *= 1.0 + k * select(0.8, 0.3, kind == 7u) * (t.w - 0.4);
            o.rough = mix(o.rough, vec2(0.24, 0.27), k);
        }
    } else if (kind == 3u) {
        o.gloss = 0.022; o.rough = vec2(0.55, 0.42); o.nap = 0.06;
        let k = pelt_seen(px, 0.0011);
        if (k > 0.0) {
            let w = normalize(b + lie * select(-0.55, 0.55, pelt_noise(p * 70.0) > 0.5));
            let t = pelt_lines(p / 0.005, w, 5.5);
            o.n = normalize(n - w * (0.17 * k * t)); o.shade *= 1.0 + 0.10 * k * t;
        }
    } else if (kind == 8u) {
        o.gloss = 0.045; o.rough = vec2(0.26, 0.32);
        let k = pelt_seen(px, 0.0005);
        if (k > 0.0) {
            let t = pelt_lines(p / 0.0016, b, 3.5);
            o.n = normalize(n - b * (0.045 * k * t)); o.shade *= 1.0 + 0.05 * k * t;
        }
    } else if (kind == 9u) {
        o.gloss = 0.040; o.rough = vec2(0.30, 0.70);
        let tuft = pelt_seen(px, 0.0034);
        if (tuft > 0.0) {
            let t = pelt_tiles((p - lie * (0.67 * dot(p, lie))) / 0.0034, n, lie, 0.9, 0.25);
            o.n = normalize(o.n - b * (0.30 * tuft * t.x) - lie * (0.22 * tuft * t.y)); o.shade *= 1.0 + 0.8 * tuft * (t.z * (0.90 + 0.2 * t.w) - 0.93);
        }
        for (var j = 0; j < 2; j++) {
            let size = select(0.0021, 0.016, j == 0); let waves = select(4.0, 5.0, j == 0); let deep = select(0.22, 0.12, j == 0);
            let k = pelt_seen(px, size / waves * 1.4);
            if (k > 0.0) { let t = pelt_lines(p / size, b, waves); o.n = normalize(o.n - b * (deep * k * t)); o.shade *= 1.0 + 0.5 * deep * k * t; }
        }
    } else {
        var size = 0.0007; var soft = 0.30; var deep = 0.22;
        if (kind == 5u) { size = 0.0050; soft = 0.30; deep = 0.34; }
        if (kind == 6u) { size = 0.0013; soft = 0.42; deep = 0.34; }
        o.gloss = select(0.034, 0.040, kind == 5u); o.rough = select(vec2(0.36, 0.40), vec2(0.52), kind == 4u);
        let k = pelt_seen(px, size);
        if (k > 0.0) {
            let t = pelt_cobbles(p / size, soft); let fall = t.fall - n * dot(t.fall, n);
            o.n = normalize(n - fall * (deep * k)); o.shade *= 1.0 + select(1.0, 0.55, kind == 5u) * k * (t.open * (0.92 + 0.16 * t.luck) - 0.95);
        }
        let w = pelt_seen(px, size * 0.18);
        if (w > 0.0) { o.n = normalize(o.n - b * (0.09 * w * pelt_lines(p / (size * 0.5), b, 2.6))); }
    }
    return o;
}
// light from l to an eye at v: how much of the plain light stays (about 1), and what is mirrored, slant included
fn pelt_light(t: PeltTouch, l: vec3<f32>, v: vec3<f32>) -> vec2<f32> {
    let plain = max(1.0 - t.nap * (dot(v, t.lie) + 0.5 * dot(l, t.lie)), 0.3);
    let nl = dot(t.n, l); let nv = max(dot(t.n, v), 0.02);
    if (nl <= 0.0) { return vec2(plain, 0.0); }
    let h = normalize(l + v + t.n * 1e-4); let x = normalize(t.lie - t.n * dot(t.lie, t.n) + 1e-5); let y = cross(t.n, x);
    let a = t.rough * t.rough; let e = vec3(dot(h, x) / a.x, dot(h, y) / a.y, dot(h, t.n)); let q = dot(e, e);
    let d = 1.0 / (3.14159265 * a.x * a.y * q * q);
    let f = t.gloss + max(1.0 - t.rough.x - t.gloss, 0.0) * pow(1.0 - clamp(dot(h, v), 0.0, 1.0), 5.0);
    let r = 0.5 * (a.x + a.y); let g = 0.5 / (nl * (nv * (1.0 - r) + r) + nv * (nl * (1.0 - r) + r));
    return vec2(plain, d * g * f * nl);
}
