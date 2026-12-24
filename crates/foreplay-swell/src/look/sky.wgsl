// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// The sky, worked out once: air, sun, and heaped clouds over the sea.
struct Out { @builtin(position) clip: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex fn full(@builtin(vertex_index) i: u32) -> Out {
    let p = vec2(f32((i << 1u) & 2u), f32(i & 2u));
    var o: Out; o.clip = vec4(p * vec2(2.0, -2.0) + vec2(-1.0, 1.0), 0.0, 1.0); o.uv = p; return o;
}
fn air(d: vec3<f32>) -> vec3<f32> {
    // one bounce in a thin round shell of air, blue scattered most
    let up = max(d.y, 0.0);
    let mass = 1.0 / (up + 0.10 * pow(1.0 - up, 6.0) + 0.025);
    let c = dot(d, f.sun.xyz);
    let sm = 1.0 / (max(f.sun.y, 0.02) + 0.06);
    let ray = vec3(0.030, 0.072, 0.165);
    let mie = 0.0062;
    let sunny = exp(-(ray + mie) * sm * 0.7);
    let depth = 1.0 - exp(-(ray + mie) * mass);
    let g = 0.80;
    let hg = (1.0 - g * g) / pow(1.0 + g * g - 2.0 * g * c, 1.5) / (4.0 * PI);
    let rp = 0.0597 * (1.0 + c * c);
    var s = f.sun_c.rgb * sunny * depth * (ray * vec3(0.8, 1.0, 1.12) * rp * 24.0 + mie * hg * 2.4) / (ray + mie);
    // light that bounced more than once whitens the horizon
    s += f.sun_c.rgb * vec3(0.007, 0.024, 0.060) * (0.25 + 0.75 * depth);
    return s;
}
fn dens(p: vec3<f32>) -> f32 {
    let h = clamp((p.y - 900.0) / 1500.0, 0.0, 1.0);
    let where_ = fbm3(vec3(p.x, 0.0, p.z) * 0.00019 + vec3(3.1, 0.0, 7.7), 4);
    let top = ease(0.0, 0.08, h) * (1.0 - ease(0.25, 1.0, h));
    let shape = where_ + top * 0.17 - 0.690;
    if (shape < -0.08) { return 0.0; }
    let d = fbm3(p * 0.0026 + 5.0, 6) - 0.5;
    return clamp((shape + d * 0.42) * 16.0 * top, 0.0, 1.0);
}
@fragment fn paint(i: Out) -> @location(0) vec4<f32> {
    let a = (i.uv.x - 0.5) * 2.0 * PI; let v = 1.0 - 2.0 * i.uv.y;
    let y = sign(v) * v * v; let r = sqrt(max(1.0 - y * y, 0.0));
    let d = vec3(sin(a) * r, y, -cos(a) * r);
    var c = air(normalize(vec3(d.x, max(d.y, 0.0), d.z)));
    if (d.y > 0.012) {
        var left = 1.0; var lit = vec3(0.0);
        let t0 = 900.0 / d.y; let t1 = min(2400.0 / d.y, t0 + 11000.0);
        let n = 72; let ds = (t1 - t0) / f32(n);
        var t = t0 + ds * hash3(vec3(i.clip.xy, 1.0));
        let cs = dot(d, f.sun.xyz);
        for (var k = 0; k < n; k++) {
            let p = d * t;
            let q = dens(p);
            if (q > 0.0) {
                var od = 0.0;
                for (var j = 1; j < 6; j++) { od += dens(p + f.sun.xyz * f32(j * j) * 26.0) * f32(2 * j - 1) * 26.0; }
                let beer = exp(-od * 0.010) * 0.75 + exp(-od * 0.0022) * 0.30;
                let silver = 0.46 + 1.5 * pow(max(cs, 0.0), 10.0) + 0.35 * max(-cs, 0.0);
                let e = f.sun_c.rgb * beer * silver * 0.33 + air(vec3(0.0, 1.0, 0.0)) * (0.95 + 0.75 * clamp((p.y - 900.0) / 1100.0, 0.0, 1.0));
                let tr = exp(-q * ds * 0.0060);
                lit += left * e * (1.0 - tr); left *= tr;
                if (left < 0.01) { break; }
            }
            t += ds;
        }
        let away = exp(-t0 * 0.000055);
        c = mix(c, c * left + lit, away * ease(0.012, 0.05, d.y));
    }
    let s = dot(d, f.sun.xyz);
    c += f.sun_c.rgb * (ease(0.99985, 0.99995, s) * 40.0 + 0.05 * pow(max(s, 0.0), 900.0));
    if (d.y < 0.0) { c = mix(c, vec3(0.010, 0.055, 0.075) * f.sun_c.rgb * 0.4, 0.75); }
    return vec4(c, 1.0);
}
@fragment fn show(i: Out) -> @location(0) vec4<f32> {
    let p = f.back * vec4(i.uv * vec2(2.0, -2.0) + vec2(-1.0, 1.0), 0.5, 1.0);
    let way = normalize(p.xyz / p.w - f.eye.xyz);
    if (f.sun.w > 0.5) { return vec4(deep_glow(way), 1.0); }
    let c = sky(way);
    // the eye sees less of the glare than the water gets
    let l = dot(c, vec3(0.2126, 0.7152, 0.0722));
    return vec4(max(mix(vec3(l), c, 1.25), vec3(0.0)) * mix(0.62, 1.0, ease(1.2, 5.0, l)), 1.0);
}
