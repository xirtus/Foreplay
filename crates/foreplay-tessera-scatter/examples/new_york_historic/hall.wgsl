// Light inside the main hall of Grand Central: daylight from the end windows and the lunettes,
// rows of bulbs on the cornice, ten chandeliers, and light that walls and floor give each other.
// The hall's floor lies at HALL_Y; sizes as in `nyc_concourse`.
const HALL_Y = -4.2;
const DAYLIGHT = vec3f(1.65, 1.95, 2.35);

fn in_hall(p: vec3f) -> bool {
    return abs(p.x) < 43.6 && abs(p.z) < 29.4 && p.y > HALL_Y - 0.6 && p.y < HALL_Y + 38.9;
}
fn pane_light(p: vec3f, n: vec3f, c: vec3f, face: vec3f, area: f32) -> f32 {
    let d = c - p; let q = dot(d, d); let l = d / sqrt(q);
    return area * max(dot(n, l) * 0.9 + 0.1, 0.0) * max(-dot(face, l), 0.0) / (3.14159 * (q + area * 0.32));
}
fn end_window(y: f32, z: f32) -> f32 {
    var lit = 0.0;
    for (var i = -1; i < 2; i = i + 1) {
        let u = abs(z - 12.2 * f32(i));
        let top = 26.3 + sqrt(max(15.2 - u * u, 0.0));
        lit = max(lit, smoothstep(3.95, 3.75, u) * smoothstep(12.8, 13.0, y) * smoothstep(top + 0.1, top - 0.1, y));
    }
    return lit;
}
// what a polished surface sees along r
fn hall_mirror(p: vec3f, r: vec3f, soft: f32) -> vec3f {
    let q = vec3f(p.x, p.y - HALL_Y, p.z);
    let half = vec3f(41.9, 0.0, 18.6);
    let tx = (sign(r.x) * half.x - q.x) / (r.x + sign(r.x) * 1e-5);
    let tz = max((sign(r.z) * half.z - q.z) / (r.z + sign(r.z) * 1e-5), 0.05);
    let ty = select((33.0 - q.y) / max(r.y, 1e-4), (0.0 - q.y) / min(r.y, -1e-4), r.y < 0.0);
    let t = min(tx, min(tz, ty));
    let h = q + r * t;
    let wall = vec3f(0.52, 0.40, 0.24) * mix(0.55, 1.0, clamp(h.y / 20.0, 0.0, 1.0));
    if (t == tx) { return mix(wall * 0.8, DAYLIGHT, end_window(h.y, h.z)); }
    if (t == ty) { return select(vec3f(0.06, 0.15, 0.13), vec3f(0.30, 0.24, 0.17), r.y < 0.0); }
    // piers and the darker openings between them, the lit cornice, the vault above
    let bay = abs(fract(h.x / 15.08 + 0.5) - 0.5) * 15.08;
    var c = mix(wall * 0.40, wall, smoothstep(5.0, 5.5, bay));
    if (h.y > 22.4) { c = wall * 1.1; }
    c += vec3f(1.6, 1.15, 0.62) * exp(-pow((h.y - 25.2) / 0.35, 2.0));
    if (h.y > 26.3) { c = mix(vec3f(0.05, 0.14, 0.125), DAYLIGHT, smoothstep(5.0, 4.8, bay) * smoothstep(32.4, 32.0, h.y)); }
    return c;
}

fn hall_light(s: ScatterSurface, k: Look, n0: vec3f, p: vec3f, v: vec3f) -> GBufferOut {
    var o: GBufferOut;
    let n = k.n;
    let y = p.y - HALL_Y;
    if (s.material == 50u) {
        let rim = 0.72 + 0.28 * max(dot(n, v), 0.0);
        o.color = vec4f(k.glow * rim, 1.0); o.nrm = vec4f(n, 0.0);
        return o;
    }
    let aisle = smoothstep(18.4, 21.5, abs(p.z));
    var e = vec3f(0.0);
    // daylight
    var day = 0.0;
    for (var i = -1; i < 2; i = i + 1) {
        for (var a = -1.0; a < 2.0; a = a + 2.0) {
            day += pane_light(p, n, vec3f(a * 42.3, HALL_Y + 21.5, 12.2 * f32(i)), vec3f(-a, 0.0, 0.0), 125.0) * (1.0 - 0.72 * aisle);
        }
    }
    for (var i = -2; i < 3; i = i + 1) {
        for (var a = -1.0; a < 2.0; a = a + 2.0) {
            let own = step(0.0, a * p.z);
            day += pane_light(p, n, vec3f(15.08 * f32(i), HALL_Y + 29.2, a * 18.5), vec3f(0.0, 0.0, -a), 46.0) * (1.0 - aisle * mix(0.7, 1.0, own));
        }
    }
    e += DAYLIGHT * day * 1.35;
    // cornice bulbs as two long lines, brightest on what is near
    let bulbs = vec3f(1.0, 0.72, 0.40);
    for (var a = -1.0; a < 2.0; a = a + 2.0) {
        let d = vec2f(HALL_Y + 25.3 - p.y, a * 17.4 - p.z);
        let l = max(length(d), 0.35);
        let c = max(dot(n, vec3f(0.0, d.x, d.y) / l) * 0.85 + 0.15, 0.0);
        e += bulbs * 1.9 * c / (l + 0.7) * (1.0 - 0.8 * aisle * step(0.0, a * p.z));
    }
    // chandeliers
    for (var i = -2; i < 3; i = i + 1) {
        for (var a = -1.0; a < 2.0; a = a + 2.0) {
            let d = vec3f(15.08 * f32(i), HALL_Y + 15.0, a * 23.5) - p;
            let q = dot(d, d); let l = d / sqrt(q);
            e += bulbs * 26.0 * max(dot(n, l) * 0.85 + 0.15, 0.0) / (q + 2.0);
        }
    }
    // light from the warm floor and walls; less deep under galleries and in corners
    let low = smoothstep(0.0, 9.0, y);
    var amb = vec3f(0.40, 0.33, 0.235) * (0.85 + 0.25 * n.y * mix(1.0, -0.6, low));
    amb *= mix(1.0, 0.62, aisle * smoothstep(7.0, 4.0, y));
    let foot = select(1.0, 0.72 + 0.28 * smoothstep(0.0, 1.3, y), abs(n0.y) < 0.5);
    let under = 1.0 - 0.45 * smoothstep(0.35, 0.95, -n0.y) * step(y, 22.0);
    amb *= foot * under * k.occ;
    // the sky is lit from the cornice on purpose
    if (s.material == 49u && s.a < 0.5) { amb += vec3f(0.42, 0.46, 0.44) * (0.75 + 0.25 * smoothstep(36.0, 27.0, y)); }
    e = e * foot * k.occ + amb;
    let f0 = mix(vec3f(k.f0), k.albedo, k.metal);
    let ndv = max(dot(n, v), 1e-3);
    let gloss = 1.0 - k.rough;
    let F = f0 + (max(vec3f(gloss), f0) - f0) * pow(1.0 - ndv, 5.0);
    let r = reflect(-v, n);
    let blur = smoothstep(0.15, 0.6, k.rough);
    let spec = mix(hall_mirror(p, r, k.rough), e * 0.7, blur) * F;
    // gold leaf lines on the sky catch the cornice light
    let leaf = select(0.0, 0.75, s.material == 53u && y > 26.0);
    o.color = vec4f(k.albedo * (1.0 - k.metal) * e + spec + k.albedo * leaf, 1.0);
    o.nrm = vec4f(n, 0.0);
    return o;
}
