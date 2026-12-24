struct Volume {
    // from the world to steps of the grid
    m: mat3x4f,
    count: vec3u,
    start: u32,
    // metres of a step, length of the stretch that repeats along x in steps (0: none)
    step: f32,
    round: f32,
    start_x: f32,
    pad: f32,
}
struct Mirror { m: mat3x4f, at: vec4f, lo: vec4f, hi: vec4f }
struct Which { base: u32, corners: u32, car: u32, pad: u32 }

@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(2) var<storage, read> coats: array<vec4f>;
@group(0) @binding(5) var<storage, read> runs: array<vec2u>;
@group(0) @binding(6) var<storage, read> seen: array<vec2u>;
@group(0) @binding(7) var<storage, read> movers: array<Mover>;
@group(0) @binding(8) var<storage, read> volumes: array<Volume>;
@group(0) @binding(9) var<storage, read> probes: array<array<u32, 8>>;
@group(0) @binding(10) var<uniform> mirrors: array<Mirror, 128>;
@group(0) @binding(11) var cubes: texture_cube_array<f32>;
@group(0) @binding(12) var smooth_: sampler;
@group(1) @binding(0) var<uniform> which: Which;
@group(2) @binding(0) var shade: texture_2d<f32>;

struct Out {
    @invariant @builtin(position) clip: vec4f,
    @location(0) world: vec3f,
    @location(1) laid: vec3f,   // before the mover: what the finish is worked out from
    @location(2) own: vec3f,
    @location(3) normal: vec3f, // before the mover
    @location(4) @interpolate(flat) id: vec2u,
}

fn unpack(n: u32) -> vec3f {
    let v = vec2f(unpack2x16snorm(n));
    var d = vec3f(v, 1.0 - abs(v.x) - abs(v.y));
    let t = max(-d.z, 0.0);
    d.x -= select(-t, t, d.x >= 0.0);
    d.y -= select(-t, t, d.y >= 0.0);
    return normalize(d);
}
/// how directions square to a surface turn: works for stretched and mirrored pieces alike
fn squared(n: vec3f, m: mat3x4f) -> vec3f {
    let a = vec3f(m[0].x, m[1].x, m[2].x);
    let b = vec3f(m[0].y, m[1].y, m[2].y);
    let c = vec3f(m[0].z, m[1].z, m[2].z);
    let bc = cross(b, c);
    let way = select(-1.0, 1.0, dot(a, bc) >= 0.0);
    return normalize((bc * n.x + cross(c, a) * n.y + cross(a, b) * n.z) * way);
}

@vertex
fn corner(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> Out {
    var o: Out;
    let s = seen[which.base + i];
    let run = runs[s.y & 0xffffffu];
    let mover = s.y >> 24u;
    if v >= run.y * 3u {
        o.clip = vec4f(0.0, 0.0, -1.0, 1.0);
        return o;
    }
    let id = s.x & ~BACK;
    let p = piece_at(id);
    // a mirrored piece needs its corners the other way round to keep its face outside, and so does
    // the back of an open one
    let at = select(v, v / 3u * 3u + 2u - v % 3u, ((p.coat & FLIPPED) != 0u) != (s.x != id));
    let c = corner_at(index_at(run.x + at));
    o.own = c.pos;
    o.laid = moved(o.own, p.m);
    o.normal = squared(unpack(c.normal), p.m);
    o.world = moved(o.laid, movers[mover].m);
    o.clip = view.clip * vec4f(o.world, 1.0);
    o.id = vec2u(id, mover);
    return o;
}

// ---- light ----
struct Sun { a: vec3f, x: vec3f, y: vec3f, z: vec3f }
fn within(v: Volume, p: vec3f) -> bool {
    let q = moved(p, v.m);
    return all(q >= vec3f(-0.01)) && all(q <= vec3f(v.count) - 0.99);
}
fn gauge(v: Volume, p: vec3f) -> Sun {
    var q = moved(p, v.m);
    if v.round > 0.0 {
        q.x -= v.round * floor((q.x - v.start_x) / v.round);
    }
    q = clamp(q, vec3f(0.0), vec3f(v.count) - 1.001);
    let i = vec3u(q);
    let f = q - vec3f(i);
    var s = Sun(vec3f(0.0), vec3f(0.0), vec3f(0.0), vec3f(0.0));
    var all_ = 0.0;
    for (var k = 0u; k < 8u; k++) {
        let c = vec3u(k & 1u, (k >> 1u) & 1u, k >> 2u);
        let t = mix(1.0 - f, f, vec3f(c));
        let e = min(i + c, v.count - 1u);
        let n = v.start + e.x + v.count.x * (e.y + v.count.y * e.z);
        let b = probes[n];
        let w = t.x * t.y * t.z * f32(b[6]);
        if w <= 0.0 { continue; }
        let h0 = unpack2x16float(b[0]); let h1 = unpack2x16float(b[1]); let h2 = unpack2x16float(b[2]);
        let h3 = unpack2x16float(b[3]); let h4 = unpack2x16float(b[4]); let h5 = unpack2x16float(b[5]);
        s.a += w * vec3f(h0, h1.x); s.x += w * vec3f(h1.y, h2); s.y += w * vec3f(h3, h4.x); s.z += w * vec3f(h4.y, h5);
        all_ += w;
    }
    let g = 1.0 / max(all_, 1e-4);
    s.a *= g; s.x *= g; s.y *= g; s.z *= g;
    return s;
}
fn one(r0: f32, r1: vec3f, n: vec3f) -> f32 {
    let l = length(r1);
    if r0 <= 1e-7 || l <= 1e-7 { return max(r0, 0.0); }
    let k = min(l / r0, 0.98);
    let q = 0.5 * (1.0 + dot(r1 / l, n));
    let p = 1.0 + 2.0 * k;
    let a = (1.0 - k) / (1.0 + k);
    return r0 * (a + (1.0 - a) * (p + 1.0) * pow(max(q, 0.0), p));
}
/// light falling on a surface that looks towards n, over pi
fn falls(s: Sun, n: vec3f) -> vec3f {
    return vec3f(one(s.a.x, vec3f(s.x.x, s.y.x, s.z.x), n), one(s.a.y, vec3f(s.x.y, s.y.y, s.z.y), n), one(s.a.z, vec3f(s.x.z, s.y.z, s.z.z), n));
}
fn open_sky(n: vec3f) -> Sun {
    let c = mix(view.horizon.xyz, view.sky.xyz, 0.45) * 0.62;
    return Sun(c, vec3f(0.0), c * 0.45, vec3f(0.0));
}
fn light_at(p: vec3f, laid: vec3f, n: vec3f, piece: Piece, m: Mover) -> Sun {
    let inner = (piece.light >> 12u) & 0xfffu;
    var outer = piece.light & 0xfffu;
    if inner != 0u {
        // a car carries its own light with it
        let v = volumes[inner];
        let q = select(p, laid, outer == FROM_CAR);
        if within(v, q + n * 0.10) { return gauge(v, q + n * v.step * 0.35); }
    }
    if outer == FROM_CAR { outer = select(m.light.x, m.light.y, laid.x > m.cut.x); }
    if outer == 0u { return open_sky(n); }
    let v = volumes[outer];
    return gauge(v, p + n * v.step * 0.35);
}
const LEVELS = 6.0;
fn mirrored(id: u32, p: vec3f, r: vec3f, rough: f32) -> vec3f {
    let m = mirrors[id];
    let q = moved(p, m.m);
    let d = turned(r, m.m);
    // thrown back on the walls of the place the picture was taken in
    let t = max((m.lo.xyz - q) / d, (m.hi.xyz - q) / d);
    let far = clamp(min(t.x, min(t.y, t.z)), 0.3, 400.0);
    return textureSampleLevel(cubes, smooth_, q + d * far - m.at.xyz, id, sqrt(clamp(rough, 0.0, 1.0)) * (LEVELS - 1.0) * 1.15).xyz;
}
fn fresnel(f0: vec3f, c: f32) -> vec3f { let q = 1.0 - c; let q2 = q * q; return f0 + (1.0 - f0) * (q2 * q2 * q); }
/// share a rough surface sends back in all (Karis's fit)
fn sent(f0: vec3f, rough: f32, nv: f32) -> vec3f {
    let r = rough * vec4f(-1.0, -0.0275, -0.572, 0.022) + vec4f(1.0, 0.0425, 1.04, -0.04);
    let a = min(r.x * r.x, exp2(-9.28 * nv)) * r.x + r.y;
    let ab = vec2f(-1.04, 1.04) * a + r.zw;
    return f0 * ab.x + ab.y;
}
fn grey(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }

fn seen_sky(d: vec3f) -> vec3f {
    let up = max(d.y, 0.0);
    var c = mix(view.horizon.xyz, view.sky.xyz, pow(up, 0.45));
    let s = max(dot(d, view.sun.xyz), 0.0);
    c += view.sunlight.xyz * (0.035 * pow(s, 8.0) + 0.10 * pow(s, 90.0));
    if d.y > 0.02 {
        let q = vec3f(d.x / d.y, 0.0, d.z / d.y) * 0.9;
        let n = noise(q) * 0.5 + noise(q * 2.2 + 3.0) * 0.27 + noise(q * 4.7 + 1.0) * 0.15 + noise(q * 9.9) * 0.08;
        let k = clamp((n - (0.78 - 0.55 * view.sun.w)) * 4.0, 0.0, 1.0) * min(d.y * 6.0, 1.0);
        c = mix(c, view.horizon.xyz * 1.22 * (0.75 + 0.4 * (1.0 - n)), k * 0.85);
    }
    return select(c, c * 0.35, d.y < 0.0);
}
fn air(c: vec3f, far: f32) -> vec3f {
    let t = exp(-far * view.sunlight.w);
    return c * t + view.horizon.xyz * (0.62 * (1.0 - t));
}

/// light that falls out of the windows of trains, and from their headlamps, over pi
fn passing(p: vec3f, n: vec3f) -> vec3f {
    var out = vec3f(0.0);
    for (var i = 0u; i < 16u; i += 2u) {
        let c = view.cars[i];
        let d = p - c.xyz;
        if c.w == 0.0 || dot(d, d) > 400.0 { continue; }
        let a = view.cars[i + 1u].xyz;
        let on = dot(d, a);
        let side = d - a * on;
        let wide = length(side.xz);
        // the strip of windows is seen at a slant past the ends of the car, and not from under it
        let to = vec3f(-side.x, -side.y, -side.z) - a * (on - clamp(on, -8.4, 8.4));
        let far = max(length(to), 0.35);
        let l = to / far;
        let give = smoothstep(1.50, 1.85, wide) * wide / max(length(side), 0.2);
        // dark between one window and the next
        let gaps = mix(1.0, 0.45 + 0.55 * smoothstep(-0.5, 0.3, cos(on * 1.396 + 0.4)), exp(-max(wide - 1.6, 0.0) * 0.8));
        out += vec3f(1.0, 0.96, 0.86) * 0.34 * give * gaps * max(dot(n, l) * 0.85 + 0.15, 0.0) / far * smoothstep(20.0, 14.0, length(d));
    }
    for (var i = 0u; i < 4u; i += 2u) {
        let h = view.heads[i];
        let d = p - h.xyz;
        let far2 = dot(d, d);
        if h.w == 0.0 || far2 > 22500.0 || d.y > 3.0 { continue; }
        let l = d / sqrt(far2);
        let c = dot(l, view.heads[i + 1u].xyz);
        if c <= 0.3 { continue; }
        let beam = pow(c, 60.0) + 0.10 * pow(c, 6.0);
        out += vec3f(1.0, 0.86, 0.62) * h.w * beam * max(-dot(n, l), 0.0) / max(far2, 1.0) * smoothstep(150.0, 90.0, sqrt(far2));
    }
    return out;
}
/// lamps in a car are kept low enough to see out
const CAR_LAMPS = 0.55;

struct Look { light: vec3f, clear: f32 }
fn look(o: Out, front: bool, glass: bool) -> Look {
    let piece = piece_at(o.id.x);
    let mover = movers[o.id.y];
    let coat = coats[piece.coat & 0x1fffffu];
    let to = view.eye.xyz - o.world;
    let far = length(to);
    let v = to / far;
    let finish = u32(coat.w);
    if finish == LAMP {
        return Look(air(coat.xyz * mix(1.0, mover.cut.z, select(0.0, 1.0, o.id.y > 0u)), far), 0.0);
    }
    var n = normalize(o.normal);
    let back = turned(v, transposed(mover.m));
    if dot(n, back) < 0.0 { n = -n; }
    let px = far * view.eye.w;
    let k = skin(coat.xyz, finish, Spot(o.laid, o.own, n, piece.seed, px));
    let bent = select(n, k.normal, dot(k.normal, back) > 0.0);
    let wn = turned(bent, mover.m);
    let flat_n = turned(n, mover.m);
    let nv = clamp(dot(wn, v), 1e-3, 1.0);
    // a car's own light and mirror picture live in the axes of the car
    let inner = (piece.light >> 12u) & 0xfffu;
    let car = o.id.y > 0u && inner != 0u && within(volumes[inner], o.laid + n * 0.10);
    var light = light_at(o.world, o.laid, select(flat_n, n, car), piece, mover);
    if car { light.a *= CAR_LAMPS; light.x *= CAR_LAMPS; light.y *= CAR_LAMPS; light.z *= CAR_LAMPS; }
    var extra = vec3f(0.0);
    if o.id.y == 0u { extra = passing(o.world, wn); }
    let ln = select(wn, bent, car);
    let ao = select(textureLoad(shade, vec2i(o.clip.xy), 0).x, 1.0, glass);
    var id = piece.coat >> 24u;
    if o.id.y > 0u && !car { id = mover.light.z; }
    let mp = select(o.world, o.laid, car);
    let r = reflect(-select(v, back, car), ln);
    // the mirror picture was taken some way off: bring it to the brightness of this place
    let rl = falls(light, r) + extra * 0.6;
    var out = vec3f(0.0);
    let blurred = mirrored(id, mp, r, 1.0);
    let scale = clamp(grey(rl) / max(grey(blurred), 1e-4), 0.05, 3.0);
    let shut = clamp(pow(nv + ao, exp2(-16.0 * k.rough - 1.0)) - 1.0 + ao, 0.0, 1.0);
    if k.clear > 0.0 {
        var f = 0.04 + 0.96 * pow(1.0 - nv, 5.0);
        f = 2.0 * f / (1.0 + f);
        out = mirrored(id, mp, r, k.coat_rough * 0.5) * scale * f + falls(light, ln) * 0.25 * (1.0 - k.clear);
        let t = (1.0 - f) * k.clear * grey(k.base);
        return Look(air(out, far) - air(vec3f(0.0), far) * t, t);
    }
    if finish == JEWEL {
        let f = sent(vec3f(0.04), k.coat_rough, nv) * mirrored(id, mp, r, k.coat_rough) * scale * shut;
        return Look(air(k.base * mix(1.0, mover.cut.z, select(0.0, 1.0, o.id.y > 0u)) + f, far), 0.0);
    }
    let f0 = mix(vec3f(0.04), k.base, k.metal);
    let fc = k.coat * fresnel(vec3f(0.04), nv).x;
    let spread = sent(f0, k.rough, nv);
    out = k.base * (1.0 - k.metal) * (1.0 - spread) * (falls(light, ln) * ao + extra * (0.4 + 0.6 * ao));
    out += spread * mirrored(id, mp, r, k.rough) * scale * shut;
    out *= 1.0 - fc;
    if k.coat > 0.0 { out += k.coat * sent(vec3f(0.04), k.coat_rough, nv) * mirrored(id, mp, r, k.coat_rough) * scale * shut; }
    if k.through > 0.0 { out += k.base * vec3f(1.5, 1.4, 0.7) * k.through * falls(light, -ln) * ao; }
    return Look(air(out, far), 0.0);
}
fn transposed(m: mat3x4f) -> mat3x4f {
    return mat3x4f(vec4f(m[0].x, m[1].x, m[2].x, 0.0), vec4f(m[0].y, m[1].y, m[2].y, 0.0), vec4f(m[0].z, m[1].z, m[2].z, 0.0));
}

@fragment
fn solid(o: Out, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    return vec4f(min(look(o, front, false).light, vec3f(400.0)), 1.0);
}
@fragment
fn pane(o: Out, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    let l = look(o, front, true);
    return vec4f(l.light, l.clear);
}

struct Sheet { @builtin(position) clip: vec4f, @location(0) way: vec3f }
@vertex
fn sheet(@builtin(vertex_index) i: u32) -> Sheet {
    let q = vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
    return Sheet(vec4f(q, 0.0, 1.0), view.ahead.xyz + view.right.xyz * q.x * view.right.w + view.up.xyz * q.y * view.up.w);
}
@fragment
fn heaven(s: Sheet) -> @location(0) vec4f {
    return vec4f(seen_sky(normalize(s.way)) * view.sky.w, 1.0);
}
