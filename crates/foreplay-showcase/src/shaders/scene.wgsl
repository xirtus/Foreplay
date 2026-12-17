// Sky, terrain and object passes. Prepended with common.wgsl.

// ================================================================== sky
struct SkyOut {
    @builtin(position) pos: vec4f,
    @location(0) ndc: vec2f,
}

@vertex
fn vs_fullscreen(@builtin(vertex_index) vi: u32) -> SkyOut {
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    var o: SkyOut;
    o.pos = vec4f(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    o.ndc = vec2f(x * 2.0 - 1.0, 1.0 - y * 2.0);
    return o;
}

@fragment
fn fs_sky(i: SkyOut) -> @location(0) vec4f {
    let w = g.inv_view_proj * vec4f(i.ndc, 0.5, 1.0);
    let dir = normalize(w.xyz / w.w - g.cam_pos.xyz);
    var c = sky(dir, true);
    if (dir.y < 0.0) {
        c = sky_base(vec3f(dir.x, 0.0, dir.z));
    }
    return vec4f(c, 1.0);
}

// ================================================================== terrain
struct TOut {
    @builtin(position) pos: vec4f,
    @location(0) world: vec3f,
}

@vertex
fn vs_terrain(@location(0) p: vec3f) -> TOut {
    var o: TOut;
    o.world = p;
    o.pos = g.view_proj * vec4f(p, 1.0);
    return o;
}

@vertex
fn vs_terrain_shadow(@location(0) p: vec3f) -> @builtin(position) vec4f {
    return g.shadow_mat * vec4f(p, 1.0);
}

fn cobble(p: vec2f) -> vec3f {
    // returns x = mortar mask (1 = stone), y = stone tint var, z = bump
    let v = voronoi(p * 3.2);
    let stone = smoothstep(0.02, 0.07, v.y);
    let tint = hash12(v.zw);
    return vec3f(stone, tint, (1.0 - v.x) * stone);
}

@fragment
fn fs_terrain(i: TOut) -> @location(0) vec4f {
    let p = i.world;
    let xz = p.xz;
    var n = terrain_n(xz);
    let v = normalize(g.cam_pos.xyz - p);
    let dist = length(g.cam_pos.xyz - p);
    let m = masks_at(xz);
    let slope = 1.0 - n.y;

    // macro variation
    let macro1 = fbm2(xz * 0.012, 4);
    let macro2 = fbm2(xz * 0.07 + 3.0, 3);
    let micro = vnoise(xz * 1.7) * 0.5 + vnoise(xz * 5.3) * 0.5;

    // detail normal (fades with distance)
    let dfade = 1.0 - smoothstep(60.0, 400.0, dist);
    let e = 0.15;
    let hb = fbm2(xz * 0.9, 3);
    let hx = fbm2((xz + vec2f(e, 0.0)) * 0.9, 3);
    let hz = fbm2((xz + vec2f(0.0, e)) * 0.9, 3);
    let dn = vec3f(-(hx - hb) / e, 0.0, -(hz - hb) / e) * 0.35 * dfade;

    // --- materials
    let sand_c = vec3f(0.78, 0.66, 0.46) * (0.9 + 0.2 * macro2);
    let wet_sand = vec3f(0.36, 0.29, 0.19);
    let grass_a = vec3f(0.085, 0.17, 0.035);
    let grass_b = vec3f(0.20, 0.25, 0.06);
    let grass_c = vec3f(0.05, 0.11, 0.03);
    var grass = mix(grass_a, grass_b, smoothstep(0.35, 0.75, macro1));
    grass = mix(grass, grass_c, smoothstep(0.55, 0.85, macro2) * 0.7);
    grass *= 0.85 + 0.3 * micro;
    let forest = mix(vec3f(0.06, 0.06, 0.03), vec3f(0.10, 0.08, 0.04), micro);
    let dirt = mix(vec3f(0.30, 0.21, 0.13), vec3f(0.40, 0.31, 0.20), micro);
    // basalt with horizontal strata and columns
    let strata = sin(p.y * 2.2 + fbm2(xz * 0.05, 2) * 6.0) * 0.5 + 0.5;
    let cols = voronoi(vec2f(p.x + p.z, p.y * 0.08) * 0.7);
    var rock = mix(vec3f(0.11, 0.10, 0.09), vec3f(0.24, 0.21, 0.18), strata * 0.5 + micro * 0.4);
    rock *= 0.75 + 0.5 * smoothstep(0.0, 0.08, cols.y);
    let moss = vec3f(0.07, 0.11, 0.03) * (0.8 + 0.4 * micro);
    let lichen = vec3f(0.30, 0.30, 0.22);

    var albedo: vec3f;
    var rough = 0.92;
    var spec = 0.5;
    var nn = normalize(n + dn);
    var ao = 1.0;

    if (p.y < 0.35) {
        // sea floor: sand with ripples, scattered weed/rock
        let rip = sin(dot(xz, vec2f(0.55, 0.85)) * 3.0 + vnoise(xz * 0.3) * 6.0);
        nn = normalize(n + vec3f(0.08 * rip, 0.0, 0.06 * rip) * dfade + dn * 0.6);
        let weed = smoothstep(0.6, 0.8, fbm2(xz * 0.03 + 11.0, 4)) * smoothstep(-1.0, -3.0, p.y);
        albedo = mix(vec3f(0.80, 0.72, 0.55), vec3f(0.62, 0.55, 0.42), macro2);
        albedo = mix(albedo, vec3f(0.12, 0.16, 0.06), weed * 0.7);
        albedo = mix(albedo, rock * 1.6, smoothstep(0.35, 0.7, slope));
        rough = 0.85;
    } else {
        // land
        let beach = (1.0 - smoothstep(1.4, 3.2, p.y)) * (1.0 - smoothstep(0.25, 0.45, slope));
        let wet = 1.0 - smoothstep(0.35, 0.9, p.y);
        let rocky = smoothstep(0.32, 0.55, slope + (macro2 - 0.5) * 0.15);
        albedo = mix(grass, forest, m.a * 0.85);
        albedo = mix(albedo, dirt, smoothstep(0.18, 0.32, slope) * 0.6);
        albedo = mix(albedo, sand_c, beach);
        albedo = mix(albedo, wet_sand, wet * beach);
        if (wet * beach > 0.3) { rough = 0.35; }
        // cliff rock, mossy where facing up
        var rk = rock;
        rk = mix(rk, moss, smoothstep(0.55, 0.85, n.y + 0.2 * micro) * 0.8);
        rk = mix(rk, lichen, smoothstep(0.75, 0.95, micro) * 0.25);
        // ferns and moss hanging on ledges of the cliff face, thinning out
        // where the rock is sheer and dry
        let ledge = smoothstep(0.55, 0.8, fbm2(vec2f(p.x * 0.09 + p.z * 0.05, p.y * 0.22), 4));
        let drip = smoothstep(0.5, 0.9, vnoise(vec2f(p.x * 0.6 + p.z * 0.3, p.y * 0.05)));
        rk = mix(rk, mix(moss * 1.3, vec3f(0.10, 0.16, 0.05), micro), max(ledge, drip * 0.6) * 0.85);
        // wet streaks below the falls / seeps
        rk *= 1.0 - 0.35 * smoothstep(0.6, 0.9, vnoise(vec2f(p.x * 0.4, p.y * 0.02)));
        albedo = mix(albedo, rk, rocky);
        if (rocky > 0.5) {
            // strong strata/column normals on cliffs
            let cn = vec3f(sin(p.x * 1.3 + p.z * 0.7) * 0.25, 0.0, cos(p.z * 1.1 - p.x * 0.5) * 0.25);
            nn = normalize(n + (dn * 2.0 + cn * (0.5 + 0.5 * cols.y)) * dfade + vec3f(0.0, (strata - 0.5) * 0.3, 0.0));
        }
        // painted paths
        let path = clamp(m.b, 0.0, 1.0);
        albedo = mix(albedo, dirt * vec3f(1.1, 1.0, 0.9), path);
        // road shoulders (gravel)
        albedo = mix(albedo, vec3f(0.22, 0.2, 0.18) * (0.8 + 0.4 * micro), clamp(m.r, 0.0, 1.0));
        // cobbles
        if (m.g > 0.01) {
            let cb = cobble(xz);
            let stone = mix(vec3f(0.42, 0.37, 0.30), vec3f(0.62, 0.56, 0.47), cb.y) * (0.85 + 0.3 * micro);
            let c = mix(vec3f(0.16, 0.14, 0.11), stone, cb.x);
            albedo = mix(albedo, c, m.g);
            nn = normalize(mix(nn, normalize(n + vec3f(0.0, 0.0, 0.0)), m.g));
            ao = mix(ao, 0.75 + 0.25 * cb.x, m.g);
            rough = mix(rough, 0.7, m.g);
        }
        // darken under forest canopy
        ao *= 1.0 - 0.62 * m.a;
    }

    var s: Surface;
    s.albedo = albedo;
    s.n = nn;
    s.rough = rough;
    s.metal = 0.0;
    s.ao = ao;
    s.transl = 0.0;
    s.emissive = vec3f(0.0);
    s.spec = spec;
    var sh = shadow_at(p, n) * cloud_shadow(p);
    var col = shade(s, p, v, sh);

    if (p.y < 0.35) {
        // caustics on the sea floor (light already attenuated by the water shader)
        let depth = max(-p.y, 0.0);
        let c = caustic(xz, g.cam_pos.w) * smoothstep(0.05, 1.0, depth);
        let c2 = caustic(xz * 1.06 + 0.7, g.cam_pos.w * 1.1);
        col += albedo * sun_radiance() * sh * (c * 0.30 + c2 * 0.15) * max(n.y, 0.0);
    }
    if (g.cam_pos.y > 0.0 || p.y > 0.0) {
        col = apply_fog(col, p);
    }
    return vec4f(col, 1.0);
}

// ================================================================== objects
struct VIn {
    @location(0) pos: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) color: vec4f,
    @location(4) mat: u32,
    @location(5) aux: f32,
    @location(6) wind: f32,
    @location(7) ao: f32,
    @location(8) m0: vec4f,
    @location(9) m1: vec4f,
    @location(10) m2: vec4f,
    @location(11) m3: vec4f,
    @location(12) n0: vec4f,
    @location(13) n1: vec4f,
    @location(14) n2: vec4f,
    @location(15) tint: vec4f,
}

struct VOut {
    @builtin(position) pos: vec4f,
    @location(0) world: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) color: vec4f,
    @location(4) @interpolate(flat) mat: u32,
    @location(5) aux: f32,
    @location(6) ao: f32,
    @location(7) local: vec3f,
}

fn animate(i: VIn) -> vec3f {
    var lp = i.pos;
    let t = g.cam_pos.w;
    let phase = i.tint.w;
    if (i.mat == 14u) {
        // swim: lateral wave from head (wind 0) to tail (wind 1), local +X is lateral
        lp.x += i.wind * i.wind * 0.18 * sin(t * 7.0 + phase * 6.28 - i.pos.z * 2.5);
    }
    return lp;
}

fn transform(i: VIn) -> VOut {
    let model = mat4x4f(i.m0, i.m1, i.m2, i.m3);
    let nmat = mat3x3f(i.n0.xyz, i.n1.xyz, i.n2.xyz);
    var wp = (model * vec4f(animate(i), 1.0)).xyz;
    let t = g.cam_pos.w;
    if (i.wind > 0.0 && i.mat != 14u) {
        let phase = i.tint.w * 6.28 + wp.x * 0.05 + wp.z * 0.04;
        let gust = 0.6 + 0.4 * sin(t * 0.7 + wp.x * 0.01);
        if (wp.y < -0.5) {
            // underwater current sway for kelp and sea grass
            wp += vec3f(sin(t * 0.8 + phase), 0.0, cos(t * 0.6 + phase * 1.3)) * i.wind * 0.6;
        } else {
            wp += vec3f(sin(t * 1.9 + phase), 0.0, cos(t * 1.6 + phase)) * i.wind * 0.12 * gust * g.params.w;
        }
    }
    var o: VOut;
    o.world = wp;
    o.pos = g.view_proj * vec4f(wp, 1.0);
    o.normal = normalize(nmat * i.normal);
    o.uv = i.uv;
    o.color = vec4f(i.color.rgb * i.tint.rgb, i.color.a);
    o.mat = i.mat;
    o.aux = i.aux;
    o.ao = i.ao;
    o.local = i.pos;
    return o;
}

@vertex
fn vs_object(i: VIn) -> VOut {
    return transform(i);
}

struct SOut {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
    @location(1) @interpolate(flat) mat: u32,
    @location(2) aux: f32,
}

@vertex
fn vs_object_shadow(i: VIn) -> SOut {
    let o = transform(i);
    var s: SOut;
    s.pos = g.shadow_mat * vec4f(o.world, 1.0);
    s.uv = i.uv;
    s.mat = i.mat;
    s.aux = i.aux;
    return s;
}

fn atlas_uv(uv: vec2f, cell: f32) -> vec2f {
    let c = u32(cell + 0.5);
    let cx = f32(c % 4u);
    let cy = f32(c / 4u);
    let inner = clamp(uv, vec2f(0.03), vec2f(0.97));
    return (vec2f(cx, cy) + inner) * 0.25;
}

@fragment
fn fs_object_shadow(i: SOut) {
    if (i.mat == 9u) {
        let a = textureSampleLevel(t_atlas, s_linear, atlas_uv(i.uv, i.aux), 1.0).a;
        if (a < 0.5) { discard; }
    }
}

// Tile/brick helper: returns (cell id, local uv in cell)
fn bricks(uv: vec2f, size: vec2f, offset: f32) -> vec4f {
    var q = uv / size;
    let row = floor(q.y);
    q.x += offset * (row % 2.0);
    let id = floor(q);
    return vec4f(id, fract(q));
}

@fragment
fn fs_object(i: VOut, @builtin(front_facing) ff: bool) -> @location(0) vec4f {
    let p = i.world;
    let v = normalize(g.cam_pos.xyz - p);
    var n = normalize(i.normal);
    if (!ff && i.mat != 9u) { n = -n; }
    let dist = length(g.cam_pos.xyz - p);
    let base = i.color.rgb;
    let uv = i.uv;
    var s: Surface;
    s.albedo = base;
    s.n = n;
    s.rough = 0.8;
    s.metal = 0.0;
    s.ao = i.ao;
    s.transl = 0.0;
    s.emissive = vec3f(0.0);
    s.spec = 1.0;
    let micro = vnoise(uv * 6.0);
    switch i.mat {
        case 1u: { // plaster
            let grain = fbm2(uv * 3.0 + p.xz * 0.1, 4);
            let stain = smoothstep(0.55, 0.85, fbm2(vec2f(uv.x * 0.6, uv.y * 0.25) + p.xz * 0.05, 4));
            s.albedo = base * (0.88 + 0.22 * grain) * (1.0 - 0.25 * stain);
            // patches of exposed stone
            let patch_m = smoothstep(0.72, 0.78, fbm2(uv * 0.8 + p.x * 0.3, 3));
            s.albedo = mix(s.albedo, vec3f(0.42, 0.38, 0.32) * (0.8 + 0.4 * micro), patch_m * 0.8);
            s.rough = 0.92;
        }
        case 2u: { // roof tiles / shingles
            if (i.aux > 0.5) {
                let b = bricks(uv, vec2f(0.32, 0.22), 0.5);
                let h = hash12(b.xy);
                let edge = smoothstep(0.0, 0.08, b.w) * smoothstep(0.0, 0.03, b.z) * smoothstep(1.0, 0.97, b.z);
                s.albedo = base * (0.7 + 0.5 * h) * (0.6 + 0.4 * edge);
                s.rough = 0.9;
                s.ao *= 0.75 + 0.25 * b.w;
            } else {
                let w = 0.21;
                let row_h = 0.34;
                let row = floor(uv.y / row_h);
                let u = uv.x / w + 0.5 * (row % 2.0) * 0.0;
                let id = vec2f(floor(u), row);
                let fu = fract(u);
                let fv = fract(uv.y / row_h);
                let h = hash12(id);
                // barrel profile: alternating up (cap) and down (pan) tiles
                let cap = floor(u) % 2.0;
                let prof = sin(fu * PI);
                let shade_t = mix(0.55 + 0.45 * prof, 0.75 + 0.25 * prof, 1.0 - cap);
                var c = vec3f(0.50, 0.17, 0.075) * (0.75 + 0.5 * h);
                c = mix(c, vec3f(0.33, 0.25, 0.18), smoothstep(0.65, 0.95, hash12(id + 7.0)) * 0.6); // old greyed tiles
                c = mix(c, vec3f(0.18, 0.2, 0.1), smoothstep(0.75, 0.9, fbm2(p.xz * 0.4, 3)) * 0.4); // lichen
                s.albedo = c * base * 1.6 * shade_t;
                // overlap shadow at the bottom of each row
                s.ao *= 0.6 + 0.4 * smoothstep(0.0, 0.25, fv);
                let tng = normalize(cross(n, vec3f(0.0, 1.0, 0.0)) + vec3f(1e-4));
                s.n = normalize(n + tng * cos(fu * PI) * 0.6 * (1.0 - smoothstep(20.0, 120.0, dist)));
                s.rough = 0.7;
            }
        }
        case 3u: { // dressed stone blocks
            let b = bricks(uv, vec2f(0.62, 0.31), 0.5);
            let h = hash12(b.xy);
            let mortar = smoothstep(0.0, 0.04, b.z) * smoothstep(1.0, 0.96, b.z) * smoothstep(0.0, 0.07, b.w) * smoothstep(1.0, 0.93, b.w);
            let face = (0.82 + 0.3 * h) * (0.9 + 0.2 * fbm2(uv * 4.0, 3));
            s.albedo = mix(base * 0.55, base * face, mortar);
            s.ao *= 0.7 + 0.3 * mortar;
            let stain = smoothstep(0.6, 0.9, fbm2(vec2f(uv.x * 0.3, uv.y * 0.15), 4));
            s.albedo *= 1.0 - 0.3 * stain;
            s.rough = 0.88;
        }
        case 4u: { // planks
            let pw = 0.19;
            let id = floor(uv.x / pw);
            let fu = fract(uv.x / pw);
            let h = hash12(vec2f(id, floor(uv.y / 3.1 + hash12(vec2f(id, 1.0)))));
            let grain = vnoise(vec2f(uv.x * 40.0, uv.y * 1.5)) * 0.5 + vnoise(vec2f(uv.x * 90.0, uv.y * 4.0)) * 0.5;
            let gap = smoothstep(0.0, 0.06, fu) * smoothstep(1.0, 0.94, fu);
            s.albedo = base * (0.7 + 0.45 * h) * (0.85 + 0.3 * grain) * (0.35 + 0.65 * gap);
            s.rough = 0.85;
            s.transl = 0.0;
            // waterline darkening / algae
            s.albedo = mix(s.albedo, vec3f(0.06, 0.08, 0.04), smoothstep(0.6, -0.2, p.y));
        }
        case 5u: { // painted wood
            let grain = vnoise(vec2f(uv.x * 30.0, uv.y * 1.2));
            let chip = smoothstep(0.78, 0.82, fbm2(uv * 5.0, 3));
            s.albedo = mix(base * (0.92 + 0.12 * grain), vec3f(0.35, 0.28, 0.2), chip * 0.7);
            s.rough = 0.6;
        }
        case 6u: { // metal
            if (i.aux > 0.5) {
                let cor = sin(uv.x * 2.0 * PI / 0.076);
                let tng = normalize(cross(n, vec3f(0.0, 1.0, 0.0)) + vec3f(1e-4));
                s.n = normalize(n + tng * cor * 0.35);
                let rust = smoothstep(0.5, 0.8, fbm2(uv * 1.5, 4));
                s.albedo = mix(base, vec3f(0.25, 0.1, 0.04), rust * 0.6);
                s.metal = 0.6 * (1.0 - rust);
                s.rough = 0.45 + 0.4 * rust;
            } else {
                let brushed = vnoise(vec2f(uv.x * 200.0, uv.y * 3.0));
                s.albedo = base * (0.9 + 0.1 * brushed);
                s.metal = 0.75;
                s.rough = 0.32 + 0.12 * brushed;
            }
        }
        case 7u: { // dark window glass
            s.albedo = base * 0.08;
            s.rough = 0.04;
            s.spec = 1.2;
            // faint interior
            s.emissive = vec3f(0.03, 0.025, 0.02) * hash12(floor(p.xz * 0.5));
        }
        case 8u: { // asphalt road
            let lat = uv.x;
            let along = uv.y;
            let half = 4.25 - i.aux * 1.0;
            var c = vec3f(0.055, 0.055, 0.058) * (0.8 + 0.35 * fbm2(vec2f(along, lat) * 0.6, 3) + 0.2 * vnoise(p.xz * 9.0));
            // tyre wear tracks
            let track = exp(-pow((abs(lat) - half * 0.5) / 0.5, 2.0));
            c *= 1.0 - 0.18 * track;
            // markings
            let edge_line = smoothstep(0.08, 0.0, abs(abs(lat) - (half - 0.35)) - 0.06);
            var centre = 0.0;
            if (i.aux < 0.5) {
                let dash = step(0.45, fract(along / 9.0));
                centre = smoothstep(0.08, 0.0, abs(lat) - 0.07) * dash;
            }
            let wornm = 0.75 + 0.25 * vnoise(vec2f(along * 0.8, lat * 3.0));
            c = mix(c, vec3f(0.85, 0.84, 0.80), edge_line * wornm);
            c = mix(c, vec3f(0.85, 0.62, 0.12), centre * wornm);
            // shoulder blends into gravel
            c = mix(c, vec3f(0.2, 0.18, 0.15), smoothstep(half, half + 0.5, abs(lat)));
            s.albedo = c;
            s.rough = 0.8;
        }
        case 9u: { // foliage
            let t = textureSample(t_atlas, s_linear, atlas_uv(uv, i.aux));
            if (t.a < 0.5) { discard; }
            s.albedo = t.rgb * base * 1.35;
            // waxy but not mirror-like: a thin sheen only at grazing angles
            s.rough = 0.62;
            s.spec = 0.3;
            s.transl = 1.6;
            // leaves facing away from the sun still get skylight through the crown
            s.ao = mix(0.55, 1.0, i.ao);
            if (p.y < -0.3) { s.transl = 0.4; }
        }
        case 10u: { // bark
            var c = base;
            if (i.aux > 0.5 && i.aux < 1.5) {
                let ring = smoothstep(0.0, 0.15, fract(uv.y / 0.12)) * 0.4 + 0.6;
                c *= ring * (0.85 + 0.3 * vnoise(uv * vec2f(20.0, 3.0)));
            } else {
                let furrow = vnoise(vec2f(uv.x * 18.0, uv.y * 1.2)) * 0.6 + vnoise(vec2f(uv.x * 50.0, uv.y * 4.0)) * 0.4;
                c *= 0.6 + 0.6 * furrow;
                s.n = normalize(n + (furrow - 0.5) * 0.3 * vec3f(1.0, 0.0, 1.0));
            }
            s.albedo = c;
            s.rough = 0.9;
            s.albedo = mix(s.albedo, vec3f(0.05, 0.07, 0.03), smoothstep(0.5, -0.3, p.y) * 0.7);
        }
        case 11u: { // emissive
            s.albedo = vec3f(0.1);
            s.emissive = i.color.rgb;
            s.rough = 0.3;
        }
        case 13u: { // rock
            let tri = fbm3(p * 0.35, 4);
            let fine = vnoise3(p * 3.0);
            var c = base * (0.7 + 0.6 * tri) * (0.85 + 0.3 * fine);
            let mossy = smoothstep(0.55, 0.85, n.y + (tri - 0.5) * 0.5) * step(0.3, p.y);
            c = mix(c, vec3f(0.07, 0.11, 0.03) * (0.8 + 0.4 * fine), mossy * 0.85);
            // wet / barnacle band near sea level
            c = mix(c, c * 0.45, smoothstep(1.2, 0.0, p.y) * step(-0.5, p.y));
            s.albedo = c;
            s.n = normalize(n + (vec3f(vnoise3(p * 1.7), vnoise3(p * 1.7 + 5.0), vnoise3(p * 1.7 + 9.0)) - 0.5) * 0.5);
            s.rough = 0.85;
        }
        case 14u: { // skin (fish, sharks, rays)
            let top = smoothstep(-0.3, 0.6, n.y);
            s.albedo = mix(vec3f(0.85, 0.86, 0.85), base, mix(1.0, top, i.aux));
            s.albedo *= 0.9 + 0.2 * vnoise(i.local.xz * 8.0);
            s.rough = 0.35;
            s.spec = 1.0;
        }
        case 15u: { // gloss paint / gelcoat
            s.albedo = base;
            s.rough = 0.12;
            s.spec = 1.0;
            s.albedo = mix(s.albedo, vec3f(0.05, 0.08, 0.04), smoothstep(0.15, -0.4, p.y) * 0.8);
        }
        case 16u: { // cobble
            let cb = cobble(uv);
            let stone = mix(vec3f(0.42, 0.37, 0.30), vec3f(0.62, 0.56, 0.47), cb.y);
            s.albedo = mix(vec3f(0.16, 0.14, 0.11), stone, cb.x) * base;
            s.rough = 0.75;
        }
        case 17u: { // fabric
            let weave = (sin(uv.x * 600.0) * sin(uv.y * 600.0)) * 0.05;
            s.albedo = base * (0.95 + weave);
            s.rough = 0.95;
            s.spec = 0.3;
            s.transl = 0.6;
        }
        case 18u: { // coral
            let bumps = vnoise3(p * 6.0 + i.aux);
            s.albedo = base * (0.7 + 0.5 * bumps);
            s.n = normalize(n + (vec3f(vnoise3(p * 9.0), vnoise3(p * 9.0 + 3.0), vnoise3(p * 9.0 + 6.0)) - 0.5) * 0.8);
            s.rough = 0.8;
            s.transl = 0.2;
        }
        case 20u: { // copper / bronze
            let pat = clamp(i.aux + (fbm2(uv * 2.0 + p.xz * 0.2, 4) - 0.5) * 0.5, 0.0, 1.0);
            let streak = vnoise(vec2f(uv.x * 8.0, uv.y * 0.6));
            let copper = vec3f(0.80, 0.45, 0.30) * (0.7 + 0.3 * streak);
            let verd = vec3f(0.22, 0.50, 0.40) * (0.8 + 0.3 * streak);
            s.albedo = mix(copper, verd, smoothstep(0.3, 0.7, pat));
            s.metal = mix(1.0, 0.0, smoothstep(0.2, 0.6, pat));
            s.rough = mix(0.35, 0.75, pat);
        }
        case 21u: { // concrete
            let c = fbm2(uv * 2.0, 4);
            let pores = step(0.92, vnoise(uv * 40.0));
            s.albedo = base * (0.8 + 0.3 * c) * (1.0 - 0.3 * pores);
            s.rough = 0.9;
        }
        default: {}
    }
    var sh = 1.0;
    if (i.mat != 11u) {
        sh = shadow_at(p, n) * cloud_shadow(p);
    }
    var col = shade(s, p, v, sh);
    if (p.y < 0.0 && i.mat != 11u) {
        // underwater objects get caustics too
        let c = caustic(p.xz, g.cam_pos.w);
        col += s.albedo * sun_radiance() * sh * c * 0.3 * max(s.n.y, 0.0) * smoothstep(0.1, 1.0, -p.y);
    }
    if (g.cam_pos.y > 0.0 || p.y > 0.0) {
        col = apply_fog(col, p);
    }
    return vec4f(col, 1.0);
}
