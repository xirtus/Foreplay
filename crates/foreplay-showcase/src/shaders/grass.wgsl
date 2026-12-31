// ================================================================== ground foliage
// Per-blade grass tufts, ferns, wildflowers and pebbles from the engine's
// ground scatter (foreplay_render::mst_ground_system::GroundFoliageScatterGpu):
// instances streamed per 16 m tile around the camera (grassfield.rs), culled
// on the GPU (gpu_foliage_cull, 3 LOD tiers) and drawn with
// draw_indexed_indirect. Groups 1 and 2 (u_frame, u_species, instances,
// visible_indices) and eval_wind_gust / eval_trample come from
// mst_ground_system and are prepended by render.rs.
//
// Vertex encoding (grassfield.rs `push`): pos = centre line point (unit
// height), side = half-width vector (m), uv.x = element index + side,
// uv.y = position along the blade. uv.x >= 64: flower head (66 petals), >= 128: pebble.

struct GVIn {
    @location(0) pos: vec3f,
    @location(1) side: vec3f,
    @location(2) uv: vec2f,
    @builtin(instance_index) ii: u32,
}

struct GVOut {
    @builtin(position) @invariant pos: vec4f,
    @location(0) world: vec3f,
    @location(1) uv: vec2f,
    // species, palette 0..1, dryness, height (m)
    @location(2) @interpolate(flat) info: vec4f,
    @location(3) tone: vec3f,
    // gust 0..1, trample 0..1, blade hash, fade
    @location(4) misc: vec4f,
    // place in a pebble
    @location(5) stone: vec3f,
}

// Fraction of instances kept at camera distance d (grassfield::grass_keep).
fn grass_keep(d: f32) -> f32 {
    let k = mix(1.0, 0.42, smoothstep(8.0, 26.0, d)) * mix(1.0, 0.4, smoothstep(26.0, 58.0, d)) * (1.0 - smoothstep(56.0, 68.0, d));
    return clamp(k, 0.0, 1.0);
}
const GRASS_KEEP_BAND: f32 = 0.06;

@vertex
fn vs_grass(v: GVIn) -> GVOut {
    var o: GVOut;
    let inst = instances[visible_indices[u_species.lod_base_offset + v.ii]];
    let sp = u_species.species_id;
    var root = inst.pos_scale.xyz;
    root.y = terrain_mesh_h(root.xz);
    let cam = g.cam_pos.xyz;
    let d = distance(root, cam);
    // distance thinning: instances above the kept fraction shrink away
    let rank = f32(inst.species_flags.w & 0xffffu) / 65535.0;
    let keep = grass_keep(d);
    let fade = smoothstep(rank, rank + GRASS_KEEP_BAND, keep);
    if (fade <= 0.001) {
        o.pos = vec4f(2.0, 2.0, 2.0, 1.0);
        return o;
    }
    let flags = inst.species_flags.z;
    let S = inst.pos_scale.w;
    let seedf = f32(inst.species_flags.w >> 16u) / 65535.0;
    let site_h = f32((flags >> 8u) & 255u) / 255.0 * 1.3;
    let dry = f32((flags >> 16u) & 255u) / 255.0;
    var H = site_h;
    if (sp == 1u) {
        H = (0.36 + 0.26 * seedf) * S;
    } else if (sp == 2u) {
        H = max(site_h * 1.2, 0.2) + 0.14 * seedf;
    } else if (sp == 3u) {
        H = 0.075 * S;
    }
    // fewer, wider tufts with distance (coverage kept)
    let widen = inverseSqrt(max(keep, 0.22));
    let yaw = inst.bounds_wind.y;
    let cy = cos(yaw);
    let sy = sin(yaw);
    let rot = mat2x2f(cy, sy, -sy, cy);
    let element = floor(v.uv.x * 0.5);
    let bh = hash12(vec2f(f32(inst.species_flags.w & 4095u), element + 3.0));
    var lp: vec3f;
    if (sp == 3u) {
        lp = v.pos * H;
    } else {
        let hm = select(1.0, mix(0.7, 1.2, bh), sp == 0u);
        let spread = S * mix(1.0, widen, 0.6);
        lp = vec3f(v.pos.x * spread, v.pos.y * H * hm * mix(0.3, 1.0, fade), v.pos.z * spread);
    }
    // a flower's head: flat like a daisy, a cup, a thistle's tuft or a ball of clover
    let head = v.uv.x > 63.5 && v.uv.x < 127.5;
    var on_head = vec3f(0.0);
    if (head) {
        let k = u32(f32(inst.species_flags.y) / 255.0 * 4.0);
        let r = length(v.side.xz);
        var o = v.side;
        if (k == 0u) { o = vec3f(o.x * 0.72, o.y + 0.75 * r, o.z * 0.72); }
        if (k == 2u) { o = vec3f(o.x * 0.74, o.y + 0.95 * r, o.z * 0.74); }
        if (k >= 3u) { o = vec3f(o.x * 0.55, o.y * 2.0 + 1.0 * (0.012 - 0.55 * r), o.z * 0.55); }
        // never smaller than the eye can hold on to
        let far = d * 2.0 / (length(vec3f(g.view_proj[0][1], g.view_proj[1][1], g.view_proj[2][1])) * g.screen.y);
        on_head = o * S * clamp(1.1 * far / 0.018, 1.0, 2.6);
        let turned = rot * on_head.xz;
        on_head = vec3f(turned.x, on_head.y, turned.y);
    }
    let rxz = rot * lp.xz;
    let cl = vec3f(rxz.x, lp.y, rxz.y);
    // blade half width: grows with the thinning, and never thinner than ~half a pixel
    var sv = rot * v.side.xz * S * widen;
    let p11 = length(vec3f(g.view_proj[0][1], g.view_proj[1][1], g.view_proj[2][1]));
    let px = d * 2.0 / (p11 * g.screen.y);
    let sw = length(sv);
    // a pebble's `side` is its normal
    if (head || sp == 3u) { sv = vec2f(0.0); }
    if (sw > 1e-6 && !head && sp != 3u) {
        sv *= max(1.0, 0.55 * px / sw);
    }
    // wind gust waves + radial trample (mst_ground_system), scaled to the plant height
    let hf = clamp(v.pos.y, 0.0, 1.0);
    let flex = inst.bounds_wind.z;
    let air = local_wind(root.xz, 0.55 * masks_at(root.xz).a);
    let wv = vec3f(air.x, 0.0, air.y);
    let tsec = u_frame.camera_pos_time.w;
    var disp = eval_wind_gust(root, hf, wv, tsec, inst.bounds_wind.w) * flex * clamp(H / 0.45, 0.2, 1.6);
    let tr = eval_trample(root, hf, flex);
    disp += tr;
    // bend, don't stretch: keep each point's distance from the ground under it
    let base = vec3f(cl.x, 0.0, cl.z);
    var bent = vec3f(0.0, cl.y, 0.0) + disp;
    if (sp != 3u && cl.y > 1e-4) {
        bent = normalize(bent) * cl.y;
        bent.y = max(bent.y, 0.01 * hf);
    }
    let world = root + base + bent + vec3f(sv.x, 0.0, sv.y) + on_head;
    o.world = world;
    o.pos = g.view_proj * vec4f(world, 1.0);
    o.uv = v.uv;
    o.info = vec4f(f32(sp), f32(inst.species_flags.y) / 255.0, dry, H);
    o.tone = grass_tone(root.xz);
    let wdir = normalize(vec2f(wv.x, wv.z) + vec2f(1e-5, 0.0));
    let gust = 0.5 + 0.5 * sin(dot(root.xz, wdir) * 0.08 - tsec * 1.4);
    o.misc = vec4f(gust, clamp(length(tr) / max(H, 0.05), 0.0, 1.0), bh, fade);
    if (sp == 3u) {
        let turned = rot * v.side.xz;
        o.misc = vec4f(turned.x, v.side.y, turned.y, fade);
        o.stone = lp * 40.0 + vec3f(floor(root.x * 7.0), 0.0, floor(root.z * 5.0));
    }
    return o;
}

// 2x2 PCF (the blades are thin; the 25-tap filter of shadow_at is wasted here)
fn grass_shadow_cascade(m: mat4x4f, layer: i32, p: vec3f, texel: f32, bias: f32) -> vec2f {
    let s = m * vec4f(p + sun_dir() * texel, 1.0);
    let uv = vec2f(s.x * 0.5 + 0.5, 0.5 - s.y * 0.5);
    let e = max(abs(s.x), abs(s.y));
    if (e > 1.0 || s.z > 1.0 || s.z < 0.0) {
        return vec2f(1.0, 0.0);
    }
    let ts = 1.0 / vec2f(textureDimensions(t_shadow));
    let z = s.z - bias;
    var sum = textureSampleCompareLevel(t_shadow, s_shadow, uv + vec2f(-0.6, -0.6) * ts, layer, z);
    sum += textureSampleCompareLevel(t_shadow, s_shadow, uv + vec2f(0.6, -0.6) * ts, layer, z);
    sum += textureSampleCompareLevel(t_shadow, s_shadow, uv + vec2f(-0.6, 0.6) * ts, layer, z);
    sum += textureSampleCompareLevel(t_shadow, s_shadow, uv + vec2f(0.6, 0.6) * ts, layer, z);
    return vec2f(sum * 0.25, 1.0 - smoothstep(0.86, 0.98, e));
}

fn grass_shadow(p: vec3f) -> f32 {
    var near = vec2f(1.0, 0.0);
    if (g.cascade.w > 0.5) {
        near = grass_shadow_cascade(g.shadow_near, 1, p, g.cascade.x, g.cascade.y);
        if (near.y >= 0.999) {
            return near.x;
        }
    }
    let wide = grass_shadow_cascade(g.shadow_mat, 0, p, g.tunnel2.w, g.cascade.z);
    let w = select(1.0, wide.x, wide.y > 0.0);
    return mix(w, near.x, near.y);
}

// Foliage lighting: wrapped diffuse (blades scatter light around their edges),
// a narrow waxy sheen, sky / ground ambient like `shade`, and thin-leaf
// transmission. No environment reflection: on up-bent blade normals seen
// at grazing angles it turns the whole field sky-blue.
fn grass_light(alb: vec3f, n: vec3f, ng: vec3f, v: vec3f, sh: f32, ao: f32, transl: f32, sheen: f32) -> vec3f {
    let l = sun_dir();
    let sunc = sun_radiance() * sh;
    let nl = dot(n, l);
    let wrap = clamp((nl + 0.35) / 1.35, 0.0, 1.0);
    var col = alb * sunc * wrap / PI;
    let h = normalize(l + v);
    let nh = max(dot(n, h), 0.0);
    col += sunc * d_ggx(nh, 0.18) * 0.03 * sheen * clamp(nl, 0.0, 1.0) * ao;
    let sky_up = vec3f(0.34, 0.45, 0.62) * 1.05;
    let ground = vec3f(0.22, 0.20, 0.15) * 0.55;
    col += alb * mix(ground, sky_up, n.y * 0.5 + 0.5) * ao;
    // sub-surface transmission: warm-green light through blades facing away
    // from the sun, strongest looking toward it (forward scattering)
    let fwd = pow(clamp(dot(-v, l), 0.0, 1.0), 4.0);
    let thru = clamp(-dot(ng, l), 0.0, 1.0) * 0.35 + fwd * 0.9;
    col += alb * vec3f(1.05, 1.15, 0.45) * sunc * thru * ao * 0.55 * transl;
    return col;
}

@fragment
fn fs_grass(i: GVOut) -> @location(0) vec4f {
    let p = i.world;
    let cam = g.cam_pos.xyz;
    let v = normalize(cam - p);
    let dist = length(cam - p);
    var ng = normalize(cross(dpdx(p), dpdy(p)));
    if (dot(ng, v) < 0.0) {
        ng = -ng;
    }
    let sp = u32(i.info.x + 0.5);
    let pal = i.info.y;
    let dry = i.info.z;
    let t = clamp(i.uv.y, 0.0, 1.0);
    let up = vec3f(0.0, 1.0, 0.0);
    var s: Surface;
    s.metal = 0.0;
    s.emissive = vec3f(0.0);
    s.spec = 0.4;
    s.rough = 0.55;
    s.transl = 0.0;
    s.ao = 1.0;
    if (i.uv.x >= 127.5) {
        // pebbles: grey, brown and pale stone, speckled or banded, darker where they meet the soil
        let kind = hash12(floor(i.stone.xz * 0.02) + floor(p.xz * 0.9) + pal * 17.0);
        var c = mix(vec3f(0.15, 0.145, 0.135), vec3f(0.31, 0.28, 0.235), pal);
        c = mix(c, vec3f(0.40, 0.385, 0.35), step(0.82, kind));
        let q = i.stone * 1.6;
        let blot = fbm2(q.xz * 0.45 + q.y * 0.35, 4);
        let px = length(fwidth(i.stone));
        let speck = (vnoise(q.xy * 9.0 + q.z * 7.0) - 0.5) * (1.0 - smoothstep(0.05, 0.25, px));
        let band = smoothstep(0.42, 0.5, abs(fract(q.y * 0.55 + q.x * 0.16 + blot * 1.3) - 0.5)) * step(0.6, fract(kind * 7.0));
        c *= (0.72 + 0.56 * blot) * (1.0 + 0.5 * speck);
        c = mix(c, c * 1.55 + 0.02, band * 0.6);
        s.albedo = c;
        s.n = normalize(i.misc.xyz + vec3f(speck, 0.0, blot - 0.5) * 0.25);
        s.rough = 0.74;
        s.spec = 0.4;
        s.ao = mix(0.42, 1.0, smoothstep(0.05, 0.55, t));
    } else if (i.uv.x >= 63.5) {
        // flower heads: buttercup, daisy, knapweed, clover
        let k = floor(pal * 4.0);
        var pc = vec3f(0.78, 0.55, 0.04);
        if (k == 1.0) {
            pc = vec3f(0.80, 0.80, 0.76);
        } else if (k == 2.0) {
            pc = vec3f(0.40, 0.17, 0.52);
        } else if (k >= 3.0) {
            pc = vec3f(0.60, 0.16, 0.26);
        }
        if (i.uv.x > 65.0) {
            // petals: deeper towards their foot, paler at the edge, no two flowers alike
            s.albedo = pc * mix(0.62, 1.10, smoothstep(0.0, 0.7, t)) * (0.84 + 0.32 * i.misc.z);
        } else {
            // the middle: pollen on a green eye; the tufts have none
            let eye = mix(vec3f(0.30, 0.26, 0.03), vec3f(0.72, 0.46, 0.03), t);
            s.albedo = mix(eye, pc * 0.7, select(0.0, 1.0, k >= 2.0));
        }
        s.n = normalize(mix(ng, up, 0.6));
        s.rough = 0.45;
        s.spec = 0.3;
        s.transl = 0.6;
    } else if (sp == 1u) {
        // fern fronds
        let a = vec3f(0.05, 0.105, 0.025);
        let b = vec3f(0.115, 0.2, 0.045);
        var c = mix(a, b, 0.25 + 0.75 * t) * (0.8 + 0.4 * pal);
        c = mix(c, vec3f(0.2, 0.14, 0.05), dry * 0.35 * smoothstep(0.55, 1.0, t));
        s.albedo = c;
        s.n = normalize(mix(ng, up, 0.35));
        s.ao = mix(0.35, 1.0, t);
        s.transl = 0.75;
        s.spec = 0.45;
        s.rough = 0.5;
    } else {
        // grass blades (and flower stems): the terrain's macro tone, per-blade
        // variation, dark dense base, dry tips and a few dead straw blades
        let var_b = 0.8 + 0.4 * i.misc.z;
        let hue = mix(vec3f(1.0), vec3f(1.14, 1.02, 0.74), pal * 0.55);
        var c = i.tone * var_b * hue;
        c *= mix(0.5 + 0.3 * dry, 1.15, smoothstep(0.0, 0.9, t));
        let straw = vec3f(0.40, 0.34, 0.18) * (0.8 + 0.4 * pal);
        let dead = step(i.misc.z, 0.04 + 0.2 * dry);
        c = mix(c, straw, clamp(dry * smoothstep(0.4, 1.0, t) * 0.8 + dead * 0.75, 0.0, 1.0));
        // gust fronts: bent blades show their paler, glossier side
        c *= 1.0 + 0.25 * i.misc.x * t;
        s.albedo = c;
        s.n = normalize(mix(ng, up, mix(0.45, 0.85, smoothstep(4.0, 30.0, dist))));
        s.ao = mix(0.28 + 0.35 * dry, 1.0, pow(t, 0.7)) * (1.0 - 0.25 * i.misc.y);
        s.transl = 0.85;
        s.rough = mix(0.58, 0.9, smoothstep(4.0, 40.0, dist)) - 0.1 * i.misc.x;
        s.spec = 0.28;
    }
    let sh = grass_shadow(p + up * 0.02) * cloud_shadow(p);
    var col: vec3f;
    if (i.uv.x >= 127.5) {
        col = shade(s, p, v, sh);
    } else {
        col = grass_light(s.albedo, s.n, ng, v, sh, s.ao, s.transl, s.spec);
    }
    if (g.cam_pos.y > 0.0 || p.y > 0.0) {
        col = apply_fog(col, p);
    }
    return vec4f(col, 1.0);
}
