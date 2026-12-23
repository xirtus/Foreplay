// Light inside the main reading room of the Public Library: daylight from the round-arched windows
// of both long walls, eighteen chandeliers, the lamps on the tables, and light that walls, oak and
// tiles give each other. Its paints are here too. Sizes as in `nyc_reading_room`.
const ROOM_LO = vec3f(-43.94, 14.9, -38.65);
const ROOM_HI = vec3f(43.94, 29.15, -16.05);
const ROOM_SKY = vec3f(1.75, 1.92, 2.15);
const ROOM_LAMP = vec3f(1.0, 0.74, 0.44);
const ROOM_PITCH = 9.96;

fn cloud_cover(w: vec3f) -> f32 {
    let q = vec3f(w.x, 0.0, w.z) * 0.16;
    let warp = vec3f(fbm3(q * 1.7 + 3.0), 0.0, fbm3(q * 1.7 + 17.0)) * 1.6;
    return smoothstep(0.38, 0.66, fbm3(q + warp) * 0.72 + 0.28 * fbm3(q * 4.3 + warp * 2.0));
}

struct RoomPaint { c: vec3f, rough: f32, metal: f32, n: vec3f, glow: vec3f }
fn room_paint(s: ScatterSurface, k: Look, n0: vec3f, p: vec3f, v: vec3f, dist: f32) -> RoomPaint {
    var o: RoomPaint;
    o.c = k.albedo; o.rough = k.rough; o.metal = k.metal; o.n = k.n; o.glow = vec3f(0.0);
    let r = h1(s.seed); let r2 = h1(s.seed ^ 0x51u);
    let near = smoothstep(14.0, 2.0, dist);
    switch s.material {
        case 54u: {                                            // oak, waxed and dark with age
            let grain = fbm3(s.local_pos * vec3f(9.0, 1.3, 9.0) + r * 31.0);
            let fine = vnoise(s.local_pos * vec3f(170.0, 7.0, 170.0));
            o.c = mix(vec3f(0.135, 0.066, 0.028), vec3f(0.270, 0.148, 0.066), grain) * (0.86 + 0.24 * r);
            o.c *= mix(1.0, 0.82 + 0.34 * fine, near);
            o.rough = 0.36 + 0.14 * grain; o.metal = 0.0; o.n = n0;
        }
        case 55u: {                                            // spines of books: one colour a book, gold on some
            let id = u32(abs(floor((s.local_pos.x + 40.0) / 0.047)) * 7.0 + abs(floor((s.local_pos.y + 9.0) / 0.337)) * 131.0) ^ (s.seed & 0xffu);
            let a = h1(id); let b = h1(id ^ 0x33u);
            var c = mix(vec3f(0.17, 0.045, 0.030), vec3f(0.035, 0.060, 0.045), step(0.36, a));
            c = mix(c, vec3f(0.040, 0.048, 0.090), step(0.55, a));
            c = mix(c, vec3f(0.150, 0.088, 0.042), step(0.70, a));
            c = mix(c, vec3f(0.330, 0.270, 0.180), step(0.90, a));
            o.c = c * (0.6 + 0.7 * b);
            o.rough = 0.62; o.metal = 0.0; o.n = n0;
        }
        case 56u: {                                            // floor: quarry tiles 9 in wide, waxed
            let q = vec2f(p.x, p.z) / 0.2286;
            let f = 0.5 - abs(fract(q) - 0.5);
            let t = h1(u32(abs(floor(q.x)) * 113.0 + abs(floor(q.y)) * 3571.0));
            let d = min(f.x, f.y);
            o.c = mix(vec3f(0.225, 0.084, 0.044), vec3f(0.330, 0.140, 0.078), t) * (0.88 + 0.2 * fbm3(p * 1.4));
            o.c = mix(o.c, vec3f(0.155, 0.120, 0.095), (1.0 - smoothstep(0.012, 0.030 + dist * 0.002, d)) * smoothstep(40.0, 10.0, dist) * 0.8);
            o.rough = 0.24 + 0.10 * vnoise(p * 2.0); o.metal = 0.0; o.n = n0;
        }
        case 57u: {                                            // plaster: 6 painted as gilded wood, 7 the clouds
            if (s.a > 6.5) {
                let cover = cloud_cover(p);
                // the cloud is lit from one side
                let edge = cloud_cover(p + vec3f(0.9, 0.0, -0.7)) - cover;
                let blue = mix(vec3f(0.115, 0.245, 0.420), vec3f(0.310, 0.450, 0.560), fbm3(p * 0.11 + 5.0));
                let white = mix(vec3f(0.80, 0.70, 0.60), vec3f(0.52, 0.46, 0.46), smoothstep(-0.25, 0.35, edge));
                o.c = mix(blue, mix(white, vec3f(0.83, 0.60, 0.46), 0.35 * fbm3(p * 0.35 + 9.0)), cover);
                o.rough = 0.8; o.metal = 0.0; o.n = n0;
            } else if (s.a > 5.5) {
                let g = fbm3(p * vec3f(0.9, 6.0, 5.0));
                o.c = mix(vec3f(0.200, 0.098, 0.045), vec3f(0.315, 0.175, 0.083), g);
                // gold rubbed on what stands out, red and green in the hollows
                let gold = smoothstep(0.35, 0.95, -n0.y) * 0.35 + smoothstep(0.3, 0.75, abs(n0.y) * (1.0 - abs(n0.y)) * 3.6) * 0.45;
                o.c = mix(o.c, vec3f(0.62, 0.40, 0.155), gold);
                o.rough = 0.45; o.metal = 0.0; o.n = n0;
            }
        }
        case 58u: {                                            // bronze
            o.c = mix(vec3f(0.27, 0.160, 0.070), vec3f(0.40, 0.25, 0.115), vnoise(p * 7.0));
            o.rough = 0.38; o.metal = 0.85; o.n = n0;
        }
        case 53u: { o.c = vec3f(0.70, 0.46, 0.175) * (0.8 + 0.35 * fbm3(p * 5.0)); o.rough = 0.42; o.metal = 0.6; o.n = n0; }
        case 59u: { o.glow = ROOM_SKY * (0.75 + 0.35 * smoothstep(19.0, 26.0, p.y)) * (0.92 + 0.12 * fbm3(p * 0.4)); }
        case 50u: { o.glow = vec3f(5.0, 3.7, 2.1) * (0.75 + 0.25 * max(dot(n0, v), 0.0)); }
        default: {}
    }
    return o;
}

fn room_pane(p: vec3f, n: vec3f, c: vec3f, face: f32) -> f32 {
    let d = c - p; let q = dot(d, d); let l = d / sqrt(q);
    let area = 26.0;
    return area * max(dot(n, l) * 0.9 + 0.1, 0.0) * max(-face * l.z, 0.0) / (3.14159 * (q + area * 0.32));
}

fn reading_light(s: ScatterSurface, k: Look, n0: vec3f, p: vec3f, v: vec3f, dist: f32) -> GBufferOut {
    var o: GBufferOut;
    let m = room_paint(s, k, n0, p, v, dist);
    let n = m.n;
    o.nrm = vec4f(n, 0.0);
    if (s.material == 59u || s.material == 50u) { o.color = vec4f(m.glow, 1.0); return o; }
    let y = p.y - ROOM_LO.y;
    var day = 0.0;
    for (var i = -4; i < 5; i = i + 1) {
        let x = ROOM_PITCH * f32(i);
        day += room_pane(p, n, vec3f(x, ROOM_LO.y + 8.8, ROOM_LO.z), 1.0);
        // the block with the catalogue room stands before the middle windows of the other wall
        if (abs(i) > 1) { day += room_pane(p, n, vec3f(x, ROOM_LO.y + 8.8, ROOM_HI.z), -1.0) * 0.7; }
    }
    var e = ROOM_SKY * day * 1.15;
    for (var i = -4; i < 5; i = i + 1) {
        for (var a = -1.0; a < 2.0; a = a + 2.0) {
            let d = vec3f(ROOM_PITCH * f32(i), ROOM_LO.y + 7.9, -27.35 + a * 5.05) - p;
            let q = dot(d, d); let l = d / sqrt(q);
            e += ROOM_LAMP * 15.0 * max(dot(n, l) * 0.8 + 0.2, 0.0) / (q + 2.5);
        }
    }
    // pools under the lamps on the tables: four rows of them along the room
    let mid = abs(p.z + 27.35) - 5.05;
    if (abs(mid) < 5.0 && y < 1.5) {
        let row = abs(p.x) - 5.2;
        let along = (fract((mid / 1.72) + 0.0) - 0.5) * 1.72;
        // tables stand 3.1 m apart, eleven on one side of the desk and ten on the other
        let gap = select(36.14 / 10.0, 36.14 / 11.0, p.x < 0.0);
        let side = (fract(row / gap) - 0.5) * gap;
        let q = along * along + side * side;
        e += ROOM_LAMP * 0.62 * max(n.y, 0.10) * step(0.0, row) * step(0.6, y) * step(abs(mid), 3.5) * (exp(-q / 0.16) + 0.25 * exp(-q / 0.6));
    }
    // what floor, oak and stone give back
    var amb = mix(vec3f(0.30, 0.225, 0.160), vec3f(0.36, 0.305, 0.235), smoothstep(0.0, 9.0, y)) * (0.92 + 0.12 * n.y);
    let wall = min(min(p.x - ROOM_LO.x, ROOM_HI.x - p.x), min(p.z - ROOM_LO.z, ROOM_HI.z - p.z));
    // under the gallery, behind the books, and in the coffers
    let under = 1.0 - 0.45 * smoothstep(1.15, 0.3, wall) * smoothstep(1.2, 2.8, y) * step(y, 2.94);
    let deep = 1.0 - 0.45 * smoothstep(0.05, 0.45, p.y - ROOM_HI.y) * step(s.a, 6.5);
    let legs = mix(0.62, 1.0, smoothstep(0.0, 0.7, y)) ;
    let foot = select(1.0, legs, abs(n0.y) < 0.6 || s.material != 56u);
    // tables and chairs stand on a floor they shade
    let shade = select(1.0, 1.0 - 0.30 * smoothstep(4.1, 3.3, abs(mid)), s.material == 56u && abs(p.x) > 5.2);
    e = (e + amb) * under * deep * foot * shade * k.occ;
    let f0 = mix(vec3f(0.045), m.c, m.metal);
    let ndv = max(dot(n, v), 1e-3);
    let F = f0 + (max(vec3f(1.0 - m.rough), f0) - f0) * pow(1.0 - ndv, 5.0);
    let b = reflect(-v, n);
    var seen = mix(vec3f(0.16, 0.10, 0.065), vec3f(0.46, 0.37, 0.27), smoothstep(-0.3, 0.4, b.y));
    let tz = max((select(ROOM_LO.z, ROOM_HI.z, b.z > 0.0) - p.z) / (b.z + sign(b.z) * 1e-5), 0.05);
    let h = p + b * tz;
    let u = abs(fract(h.x / ROOM_PITCH + 0.5) - 0.5) * ROOM_PITCH;
    let high = h.y - ROOM_LO.y;
    let pane = smoothstep(2.4, 2.1, u) * smoothstep(5.4, 5.8, high) * smoothstep(12.0, 11.4, high);
    seen = mix(seen, ROOM_SKY, pane);
    let blur = smoothstep(0.15, 0.6, m.rough);
    o.color = vec4f(m.c * (1.0 - m.metal) * e + mix(seen, e * 0.75, blur) * F, 1.0);
    return o;
}
