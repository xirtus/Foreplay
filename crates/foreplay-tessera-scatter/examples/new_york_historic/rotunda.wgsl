// Light inside the rotunda of Federal Hall: daylight falls through the skylight and the windows of
// the east and west bays, lamps on the balconies, and light that dome, walls and floor give each
// other. Sizes as in `nyc_federal_rooms`.
const SKYLIGHT = vec3f(0.0, 17.2, 0.0);
const OPEN_SKY = vec3f(1.75, 1.95, 2.2);

fn soft_light(p: vec3f, n: vec3f, c: vec3f, face: vec3f, area: f32) -> f32 {
    let d = c - p; let q = dot(d, d); let l = d / sqrt(q);
    return area * max(dot(n, l) * 0.85 + 0.15, 0.0) * max(-dot(face, l), 0.0) / (3.14159 * (q + area * 0.32));
}
fn rotunda_light(s: ScatterSurface, k: Look, n0: vec3f, p: vec3f, v: vec3f) -> GBufferOut {
    var o: GBufferOut;
    let n = k.n;
    let r = length(p.xz);
    let y = p.y - 2.97;
    // panes against the sky
    if (s.material == 50u) {
        o.color = vec4f(OPEN_SKY * 0.9, 1.0); o.nrm = vec4f(n, 0.0);
        return o;
    }
    // the bays behind the columns see less of the middle
    let bay = smoothstep(9.4, 10.8, r) * step(y, 10.0);
    var e = OPEN_SKY * soft_light(p, n, SKYLIGHT, vec3f(0.0, -1.0, 0.0), 12.5) * 5.2 * (1.0 - 0.75 * bay);
    for (var a = -1.0; a < 2.0; a = a + 2.0) {
        for (var i = 0; i < 6; i = i + 1) {
            let z = (f32(i % 3) - 1.0) * 3.57;
            let h = select(5.3, 9.3, i > 2);
            e += OPEN_SKY * soft_light(p, n, vec3f(a * 11.1, h, z), vec3f(-a, 0.0, 0.0), 4.0) * 2.2 * (1.0 - 0.5 * bay * step(a * p.x, 0.0));
        }
    }
    // warm lamps in the four bays under the balconies and over the cornice
    let lamp = vec3f(1.0, 0.76, 0.48);
    for (var i = 0; i < 4; i = i + 1) {
        let t = 1.5708 * f32(i);
        for (var j = 0; j < 2; j = j + 1) {
            let d = vec3f(sin(t) * 10.4, 2.97 + select(4.2, 8.6, j == 1), cos(t) * 10.4) - p;
            let q = dot(d, d); let l = d / sqrt(q);
            e += lamp * 2.6 * max(dot(n, l) * 0.8 + 0.2, 0.0) / (q + 1.4);
        }
    }
    let cove = max(1.0 - abs(length(vec2f(r - 8.9, p.y - 12.6))) / 9.0, 0.0);
    e += lamp * 0.35 * cove * cove * step(12.4, p.y);
    var amb = vec3f(0.42, 0.39, 0.34) * (0.9 - 0.18 * n.y);
    let foot = select(1.0, 0.75 + 0.25 * smoothstep(0.0, 1.0, y), abs(n0.y) < 0.5);
    amb *= foot * k.occ;
    // corners where the balcony meets the wall, and the soffits of the capitals
    e = e * foot * k.occ + amb;
    let f0 = mix(vec3f(k.f0), k.albedo, k.metal);
    let F = f0 + (max(vec3f(1.0 - k.rough), f0) - f0) * pow(1.0 - max(dot(n, v), 1e-3), 5.0);
    let b = reflect(-v, n);
    // polished floor and gilding see the dome and its bright eye
    var seen = mix(vec3f(0.22, 0.20, 0.17), vec3f(0.80, 0.78, 0.72), smoothstep(-0.2, 0.7, b.y));
    if (b.y > 0.05) {
        let h = p.xz + b.xz * (SKYLIGHT.y - p.y) / b.y;
        seen = mix(seen, OPEN_SKY * 1.6, smoothstep(2.3, 1.7, length(h)));
    }
    let blur = smoothstep(0.15, 0.6, k.rough);
    o.color = vec4f(k.albedo * (1.0 - k.metal) * e + mix(seen, e * 0.7, blur) * F, 1.0);
    o.nrm = vec4f(n, 0.0);
    return o;
}
