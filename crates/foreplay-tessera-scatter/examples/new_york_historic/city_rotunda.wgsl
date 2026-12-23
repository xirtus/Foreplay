// Light inside the rotunda of City Hall: daylight through the eye of the dome, lamps on the walls
// of the ground floor and behind the columns, and light that stone and plaster give each other.
// Sizes as in `nyc_city_rooms`.
const MIDDLE = vec3f(0.0, 0.0, -8.93);
const EYE = vec3f(0.0, 14.3, -8.93);
const OPEN_SKY = vec3f(1.75, 1.95, 2.2);

fn rotunda_light(s: ScatterSurface, k: Look, n0: vec3f, p: vec3f, v: vec3f) -> GBufferOut {
    var o: GBufferOut;
    let n = k.n;
    if (s.material == 50u) {
        o.color = vec4f(OPEN_SKY * 0.9, 1.0); o.nrm = vec4f(n, 0.0);
        return o;
    }
    let q0 = p - MIDDLE;
    let r = length(q0.xz);
    let up = smoothstep(7.7, 7.95, p.y);
    // what lies behind the columns or under the upper floor sees little of the eye
    let hidden = smoothstep(4.95, 5.6, r);
    let c = EYE - p; let q = dot(c, c); let l = c / sqrt(q);
    var e = OPEN_SKY * 4.2 * max(dot(n, l) * 0.85 + 0.15, 0.0) * max(l.y, 0.0) * 4.2 / (3.14159 * (q + 1.4)) * (1.0 - 0.85 * hidden) * 3.0;
    let lamp = vec3f(1.0, 0.77, 0.50);
    for (var i = 0; i < 6; i = i + 1) {
        let t = 1.0472 * (f32(i) + 0.5);
        for (var j = 0; j < 2; j = j + 1) {
            let at = MIDDLE + vec3f(sin(t) * select(4.2, 5.7, j == 1), select(5.0, 11.2, j == 1), cos(t) * select(4.2, 5.7, j == 1));
            let d = at - p; let z = dot(d, d); let m = d / sqrt(z);
            e += lamp * 1.15 * max(dot(n, m) * 0.8 + 0.2, 0.0) / (z + 1.0);
        }
    }
    let foot = select(1.0, 0.75 + 0.25 * smoothstep(0.0, 1.0, abs(p.y - select(2.2, 7.9, up > 0.5))), abs(n0.y) < 0.5);
    let amb = vec3f(0.42, 0.39, 0.34) * (0.85 - 0.2 * n.y) * mix(0.8, 1.0, up);
    e = (e + amb) * foot * k.occ;
    let f0 = mix(vec3f(k.f0), k.albedo, k.metal);
    let F = f0 + (max(vec3f(1.0 - k.rough), f0) - f0) * pow(1.0 - max(dot(n, v), 1e-3), 5.0);
    let b = reflect(-v, n);
    var seen = mix(vec3f(0.22, 0.20, 0.17), vec3f(0.80, 0.78, 0.72), smoothstep(-0.2, 0.7, b.y));
    if (b.y > 0.05) {
        let h = q0.xz + b.xz * (EYE.y - p.y) / b.y;
        seen = mix(seen, OPEN_SKY * 1.6, smoothstep(1.4, 1.0, length(h)));
    }
    let blur = smoothstep(0.15, 0.6, k.rough);
    o.color = vec4f(k.albedo * (1.0 - k.metal) * e + mix(seen, e * 0.7, blur) * F, 1.0);
    o.nrm = vec4f(n, 0.0);
    return o;
}
