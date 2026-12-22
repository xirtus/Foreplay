// Wetness chart: one material per row, five states per column (dry, damp, wet, soaked,
// standing water) plus a reference column. Each tile ray-marches a heightfield patch of a
// scanned (or procedural) material lit by an overcast forest sky.

struct Chart {
    res: vec4<f32>,        // width, height, tile px, rows
    cam: vec4<f32>,        // patch size (m), view elevation (rad), fov (rad), exposure
    flags: vec4<f32>,      // reference column on (1/0), time, -, -
    mats: array<vec4<f32>, 8>,   // disp scale (m), porosity gain, dark_k, mode
    mats2: array<vec4<f32>, 8>,  // uv scale, ref layer (-1 none), patch size (m, 0 = default), surface-dust darkening
};

@group(0) @binding(0) var<uniform> ch: Chart;
@group(0) @binding(1) var albedo: texture_2d_array<f32>;
@group(0) @binding(2) var data: texture_2d_array<f32>;   // nor.x, nor.y, rough, disp
@group(0) @binding(3) var env: texture_2d<f32>;
@group(0) @binding(4) var smp: sampler;

const PI: f32 = 3.14159265;
const MODE_SHEET: f32 = 0.0;   // porous or dense: darken by porosity, film coat, puddles
const MODE_BEADS: f32 = 1.0;   // waxy (leaf) or oily (skin): beads, little darkening
const MODE_CLOTH: f32 = 2.0;   // fibres: strong darkening, fibres cling, little film
const MODE_MUD: f32 = 3.0;     // dirt that turns to mud when soaked
const MODE_DENSE: f32 = 4.0;   // rock, asphalt, bark: water clings as an even film over everything

struct State { s: f32, coat: f32, pool: f32 };   // pore saturation, coat (m), pool depth over peaks (m)

fn state_of(col: i32, m: vec4<f32>) -> State {
    // dry, damp, wet, soaked, standing water
    if (col == 0) { return State(0.0, 0.0, -1.0); }
    if (col == 1) { return State(0.3, 0.0, -1.0); }
    if (col == 2) { return State(0.75, 0.00012, -1.0); }
    if (col == 3) { return State(1.0, 0.0005, -1.0); }
    return State(1.0, 0.0015, 0.004);
}

fn hash2(p: vec2<f32>) -> vec2<f32> {
    let q = vec2<f32>(dot(p, vec2<f32>(127.1, 311.7)), dot(p, vec2<f32>(269.5, 183.3)));
    return fract(sin(q) * 43758.5453);
}

fn env_at(d: vec3<f32>, lod: f32) -> vec3<f32> {
    let u = atan2(d.z, d.x) / (2.0 * PI) + 0.5;
    let v = acos(clamp(d.y, -1.0, 1.0)) / PI;
    return textureSampleLevel(env, smp, vec2<f32>(u, v), lod).rgb;
}

fn tex_uv(layer: i32, uv: vec2<f32>, lod: f32) -> vec4<f32> {
    return textureSampleLevel(data, smp, uv, layer, lod);
}

// Height of the material (m) at uv; mud smooths the surface as it slumps.
fn height(layer: i32, uv: vec2<f32>, scale: f32, lod: f32) -> f32 {
    return tex_uv(layer, uv, lod).w * scale;
}

fn ggx(nh: f32, r: f32) -> f32 {
    let a = max(r * r, 1e-4);
    let d = nh * nh * (a * a - 1.0) + 1.0;
    return a * a / (PI * d * d);
}

fn fres(c: f32, f0: f32) -> f32 { return f0 + (1.0 - f0) * pow(1.0 - clamp(c, 0.0, 1.0), 5.0); }

// Lekner & Dorf 1988: light scattered back up from a rough surface under water is partly
// trapped by total internal reflection (p = 0.475 for water) and gets more chances to be
// absorbed. Per channel, so dark channels darken relatively more (colours deepen).
fn wet_albedo_ld(a: vec3<f32>, q: f32) -> vec3<f32> {
    let p = 0.475 * clamp(q, 0.0, 1.2);
    return (1.0 - p) * a / (1.0 - p * a);
}

struct Hit { uv: vec2<f32>, t: f32, ok: bool };

// March a ray (origin o, dir d, patch coords: x,z in metres, y up) against the heightfield.
fn march(o: vec3<f32>, d: vec3<f32>, layer: i32, scale: f32, uvs: f32, lod: f32) -> Hit {
    var h: Hit;
    h.ok = false;
    let top = scale * 1.05;
    var t0 = 0.0;
    if (o.y > top) { t0 = (top - o.y) / d.y; }
    let t1 = (-0.002 - o.y) / d.y;
    var tp = t0;
    var prev = 1.0;
    let n = 96;
    for (var i = 0; i <= n; i = i + 1) {
        let t = t0 + (t1 - t0) * f32(i) / f32(n);
        let p = o + d * t;
        let gap = p.y - height(layer, p.xz * uvs, scale, lod);
        if (gap < 0.0) {
            // refine
            var a = tp;
            var b = t;
            for (var k = 0; k < 6; k = k + 1) {
                let m = 0.5 * (a + b);
                let q = o + d * m;
                if (q.y - height(layer, q.xz * uvs, scale, lod) < 0.0) { b = m; } else { a = m; }
            }
            h.t = 0.5 * (a + b);
            h.uv = (o + d * h.t).xz * uvs;
            h.ok = true;
            return h;
        }
        tp = t;
        prev = gap;
    }
    h.t = t1;
    h.uv = (o + d * t1).xz * uvs;
    h.ok = true;
    return h;
}

fn normal_at(layer: i32, uv: vec2<f32>, lod: f32, flat_k: f32) -> vec3<f32> {
    let t = tex_uv(layer, uv, lod);
    var nn = vec3<f32>(t.x * 2.0 - 1.0, 0.0, -(t.y * 2.0 - 1.0));
    nn = nn * (1.0 - flat_k);
    nn.y = sqrt(max(1.0 - nn.x * nn.x - nn.z * nn.z, 0.0));
    return normalize(nn);
}

// Smoothed normal of the height field (what a water coat follows).
fn coat_normal(layer: i32, uv: vec2<f32>, scale: f32, uvs: f32, lod: f32) -> vec3<f32> {
    let e = 0.004 * uvs;
    let hx = height(layer, uv + vec2<f32>(e, 0.0), scale, lod) - height(layer, uv - vec2<f32>(e, 0.0), scale, lod);
    let hz = height(layer, uv + vec2<f32>(0.0, e), scale, lod) - height(layer, uv - vec2<f32>(0.0, e), scale, lod);
    let w = 2.0 * e / uvs;
    return normalize(vec3<f32>(-hx, w, -hz));
}

// Shade the material itself at uv (diffuse + its own specular + damp sheen), state s.
fn shade_surface(layer: i32, uv: vec2<f32>, v: vec3<f32>, s: f32, m: vec4<f32>, m2: vec4<f32>, submerged: bool, mud: f32) -> vec3<f32> {
    let lodm = mud * 3.5;
    var a = textureSampleLevel(albedo, smp, uv, layer, lodm).rgb;
    let t = tex_uv(layer, uv, lodm);
    var rough = clamp(t.z, 0.05, 1.0);
    let mode = m.w;
    var flat_k = 0.0;
    if (mode == MODE_CLOTH) { flat_k = 0.55 * s; }   // wet fibres cling and lie flat
    flat_k = max(flat_k, mud * 0.8);
    let n = normal_at(layer, uv, lodm, flat_k);
    // Pore water: Lekner & Dorf with this material's porosity gain and early onset.
    let onset = 1.0 - exp(-max(s - 0.03, 0.0) * m.z);
    var q = m.y * onset;
    if (submerged) { q = max(q, m.y); }
    a = wet_albedo_ld(a, q);
    // Dense surfaces (rock, asphalt, bark) look pale dry because of a scattering layer of
    // dust and micro-cracks on top; water index-matches it away, so the true, darker
    // colour of the body shows (Jensen 1999, wet paper/rock). m2.w = how pale the dust makes it.
    a = a * mix(1.0, 1.0 - m2.w, onset);
    if (mud > 0.0) { rough = mix(rough, 0.28, mud); }
    let irr = env_at(n, 7.0);
    var c = a * irr;
    // the material's own (dry) specular
    let r = reflect(-v, n);
    let f = fres(dot(n, v), 0.04);
    c = c + env_at(r, rough * 7.0) * f * (1.0 - rough) * 0.6;
    // damp sheen: water menisci between grains, a broad lobe (sand's look)
    if (!submerged && mode != MODE_BEADS) {
        let sheen = onset * select(0.5, 0.25, mode == MODE_CLOTH);
        c = c + env_at(r, 4.0) * fres(dot(n, v), 0.02) * sheen;
    }
    return c;
}

fn tonemap(x: vec3<f32>) -> vec3<f32> {
    // Filmic (Narkowicz ACES fit) then sRGB is done by the target format.
    let a = 2.51; let b = 0.03; let c = 2.43; let d = 0.59; let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

// Beads (leaf, skin): spherical-cap drops scattered on a grid, sized by state.
struct Bead { hit: bool, n: vec3<f32>, p: vec3<f32>, t: f32 };
fn bead_hit(o: vec3<f32>, d: vec3<f32>, cover: f32, rmax: f32) -> Bead {
    var b: Bead;
    b.hit = false;
    b.t = 1e9;
    let cell = rmax * 3.2;
    // walk the cells under the ray footprint near the plane
    let tp = -o.y / d.y;
    let c0 = floor((o + d * tp).xz / cell);
    for (var j = -2; j <= 2; j = j + 1) {
        for (var i = -2; i <= 2; i = i + 1) {
            let c = c0 + vec2<f32>(f32(i), f32(j));
            let hsh = hash2(c);
            if (hsh.x > cover) { continue; }
            let hh = hash2(c + 17.0);
            let r = rmax * (0.35 + 0.65 * hh.x);
            // contact angle ~110 deg: centre slightly above the surface
            let ctr = vec3<f32>((c.x + 0.25 + 0.5 * hh.y) * cell, r * 0.35, (c.y + 0.25 + 0.5 * hsh.y) * cell);
            let oc = o - ctr;
            let bq = dot(oc, d);
            let cq = dot(oc, oc) - r * r;
            let disc = bq * bq - cq;
            if (disc > 0.0) {
                let t = -bq - sqrt(disc);
                let p = o + d * t;
                if (t > 0.0 && t < b.t && p.y > 0.0) {
                    b.hit = true; b.t = t; b.p = p; b.n = normalize(p - ctr);
                }
            }
        }
    }
    return b;
}

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let tile = ch.res.z;
    let col = i32(floor(pos.x / tile));
    let row = i32(floor(pos.y / tile));
    let local = (pos.xy - vec2<f32>(f32(col), f32(row)) * tile) / tile;
    if (row >= i32(ch.res.w)) { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
    // gutter
    if (any(local < vec2<f32>(0.012)) || any(local > vec2<f32>(0.988))) { return vec4<f32>(0.02, 0.02, 0.02, 1.0); }
    var m = ch.mats[row];
    let m2 = ch.mats2[row];
    var layer = row;
    var st = state_of(min(col, 4), m);
    if (col == 5) {
        if (m2.y < 0.0) {
            // no reference: dark hatch
            let h = fract((local.x + local.y) * 12.0);
            return vec4<f32>(vec3<f32>(select(0.03, 0.05, h < 0.5)), 1.0);
        }
        // A CC0 scan of the real wet surface, lit exactly like the others, as dry.
        layer = i32(m2.y);
        st = State(0.0, 0.0, -1.0);
        m.w = MODE_SHEET;
    }
    let mode = m.w;
    // Camera looking down at the patch centre.
    let size = select(ch.cam.x, m2.z, m2.z > 0.0);
    let elev = ch.cam.y;
    let fov = ch.cam.z;
    let dist = size * 0.5 / tan(fov * 0.5) * 1.15;
    let fwd = normalize(vec3<f32>(0.0, -sin(elev), -cos(elev)));
    let eye = vec3<f32>(0.0, dist * sin(elev), dist * cos(elev));
    let right = normalize(cross(fwd, vec3<f32>(0.0, 1.0, 0.0)));
    let up = cross(right, fwd);
    let ndc = (local * 2.0 - 1.0) * vec2<f32>(1.0, -1.0);
    let d = normalize(fwd + (right * ndc.x + up * ndc.y) * tan(fov * 0.5));
    let v = -d;
    let uvs = m2.x / size;   // metres -> uv
    let scale = m.x;
    var mud = 0.0;
    // soaked dirt starts to slump (a little smoothing); under standing water it is mud
    if (mode == MODE_MUD) { mud = smoothstep(0.75, 1.0, st.s) * select(0.3, 1.0, st.pool > 0.0); }
    let lod_h = mud * 3.5;
    var c = vec3<f32>(0.0);

    // Beads first (leaf, skin): drops standing on the surface act as little lenses.
    if (mode == MODE_BEADS && col > 0 && col < 5) {
        var covers = array<f32, 5>(0.0, 0.25, 0.55, 0.8, 0.95);
        var sizes = array<f32, 5>(0.0, 0.0012, 0.0022, 0.0032, 0.0045);
        let cover = covers[min(col, 4)];
        let rmax = sizes[min(col, 4)];
        let b = bead_hit(eye, d, cover, rmax);
        if (b.hit) {
            let f = fres(dot(b.n, v), 0.02);
            let refl = env_at(reflect(d, b.n), 0.0);
            // refract into the drop, out at the bottom: an inverted, magnified image of
            // the surface below
            let r1 = refract(d, b.n, 1.0 / 1.33);
            let tb = -b.p.y / min(r1.y, -0.05);
            let under = b.p + r1 * tb;
            let base = shade_surface(layer, under.xz * uvs, v, 0.0, m, m2, false, 0.0);
            c = mix(base * vec3<f32>(0.97, 0.99, 1.0), refl, f);
            return vec4<f32>(tonemap(c * ch.cam.w), 1.0);
        }
    }

    // Water above the surface: a pool (standing water) or a thin coat that follows the
    // smoothed surface.
    let hit = march(eye, d, layer, scale, uvs, lod_h);
    let p_hit = eye + d * hit.t;
    let peak = scale;
    if (st.pool > 0.0 && mode != MODE_BEADS && mode != MODE_CLOTH && m2.y > -2.0) {
        let wl = peak + st.pool * 0.25;
        let tw = (wl - eye.y) / d.y;
        if (tw < hit.t) {
            let pw = eye + d * tw;
            // light ripples
            let rp = pw.xz * 140.0;
            let nw = normalize(vec3<f32>(0.012 * sin(rp.x * 0.9 + 1.7 * sin(rp.y * 0.6)), 1.0, 0.012 * sin(rp.y * 1.1 + 1.3 * sin(rp.x * 0.5))));
            let f = fres(dot(nw, v), 0.02);
            let refl = env_at(reflect(d, nw), 0.0);
            let rt = refract(d, nw, 1.0 / 1.33);
            let depth0 = max(wl - height(layer, pw.xz * uvs, scale, lod_h), 0.0);
            var hb: Hit;
            hb.uv = (pw.xz + rt.xz / max(-rt.y, 0.3) * depth0) * uvs;
            let depth = max(wl - height(layer, hb.uv, scale, lod_h), 0.0) / max(-rt.y, 0.3);
            var sigma = vec3<f32>(2.0, 0.6, 0.4);           // clear rain water (1/m)
            if (mode == MODE_MUD) { sigma = vec3<f32>(160.0, 230.0, 330.0); }  // muddy, brown
            let bed = shade_surface(layer, hb.uv, -rt, 1.0, m, m2, true, mud) * exp(-sigma * depth * 2.0);
            var turbid = vec3<f32>(0.0);
            if (mode == MODE_MUD) { turbid = vec3<f32>(0.11, 0.075, 0.045) * env_at(vec3<f32>(0.0, 1.0, 0.0), 7.0) * (1.0 - exp(-depth * 250.0)); }
            c = mix(bed + turbid, refl, f);
            return vec4<f32>(tonemap(c * ch.cam.w), 1.0);
        }
    }
    let uv = hit.uv;
    var cc = st.coat;
    if (mode == MODE_CLOTH) { cc = select(0.0, cc * 0.3, col == 4); }  // fibres drink it; only a soaked cloth shines
    if (mode == MODE_BEADS) { cc = select(0.0, 0.00004, col == 4); }  // a thin sheet only when running wet
    if (cc > 0.0) {
        var cover = 1.0;
        if (mode == MODE_DENSE || mode == MODE_BEADS) {
            // Water wets dense surfaces evenly: patchy at first, then a whole film.
            let nz = textureSampleLevel(data, smp, uv * 0.37 + 0.13, layer, 6.0).w;
            cover = select(smoothstep(0.35, 0.65, nz + 0.25), 1.0, col >= 3);
        } else {
            // Porous ground: valleys fill first. Coverage from how deep this point sits
            // below its smoothed neighbourhood plus the coat thickness.
            let hs = height(layer, uv, scale, 4.5 + lod_h);
            let h = height(layer, uv, scale, lod_h);
            cover = smoothstep(-cc * 0.5, cc, hs + cc - h);
        }
        let ncoat = coat_normal(layer, uv, scale, uvs, select(3.0, 1.5, mode == MODE_DENSE || mode == MODE_BEADS) + lod_h);
        // Lens: the coat bends the view of what is under it.
        let rt = refract(d, ncoat, 1.0 / 1.33);
        let shift = (rt.xz / max(-rt.y, 0.2) - d.xz / max(-d.y, 0.2)) * cc * 2.0 * uvs + ncoat.xz * cc * 3.0 * uvs;
        let under = shade_surface(layer, uv + shift * cover, v, st.s, m, m2, cover > 0.5, mud);
        let f = fres(dot(ncoat, v), 0.02);
        var rr = select(0.035, 0.12, mode == MODE_CLOTH);
        if (mode == MODE_MUD) { rr = 0.03; }
        if (mode == MODE_DENSE) { rr = 0.05; }
        let refl = env_at(reflect(d, ncoat), rr * 7.0);
        c = mix(under, refl, f * cover);
        // a little sky sparkle where the coat bulges
        c = c + env_at(reflect(d, ncoat), 0.0) * ggx(max(dot(ncoat, normalize(v + vec3<f32>(0.3, 0.9, -0.2))), 0.0), 0.06) * 0.004 * cover;
    } else {
        c = shade_surface(layer, uv, v, st.s, m, m2, false, mud);
    }
    return vec4<f32>(tonemap(c * ch.cam.w), 1.0);
}
