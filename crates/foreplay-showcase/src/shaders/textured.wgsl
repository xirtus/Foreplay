// Imported, texture-mapped models (PlayFrame.textured): glTF PBR
// metallic-roughness with a tangent-space normal map, lit exactly like the
// island objects (sun + cascaded shadows + cloud shadow, sky ambient, GTAO in
// post, caustics underwater, aerial fog).
//
// group(1): albedo (sRGB), normal (linear), metal-rough (linear: G rough,
// B metal), sampler. Vertex: color = base colour factor, aux = metallic
// factor, wind = roughness factor.

@group(1) @binding(0) var t_albedo: texture_2d<f32>;
@group(1) @binding(1) var t_normal: texture_2d<f32>;
@group(1) @binding(2) var t_mr: texture_2d<f32>;
@group(1) @binding(3) var s_tex: sampler;

struct TIn {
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

struct TOut {
    @builtin(position) pos: vec4f,
    @location(0) world: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) color: vec4f,
    @location(4) @interpolate(flat) mat: u32,
    @location(5) mr: vec2f,
    @location(6) ao: f32,
    @location(7) wet: f32,
    // place, normal and way to the eye in the model's own space, so that pile stands still while
    // the train runs
    @location(8) own: vec3f,
    @location(9) own_n: vec3f,
    @location(10) own_v: vec3f,
}

fn t_world(i: TIn) -> vec3f {
    let model = mat4x4f(i.m0, i.m1, i.m2, i.m3);
    return (model * vec4f(i.pos, 1.0)).xyz;
}

@vertex
fn vs_textured(i: TIn) -> TOut {
    let nmat = mat3x3f(i.n0.xyz, i.n1.xyz, i.n2.xyz);
    var o: TOut;
    o.world = t_world(i);
    o.pos = g.view_proj * vec4f(o.world, 1.0);
    o.normal = normalize(nmat * i.normal);
    o.uv = i.uv;
    o.color = i.color;
    o.mat = i.mat;
    o.mr = vec2f(i.aux, i.wind);
    o.ao = i.ao;
    o.wet = i.tint.w;
    o.own = i.pos;
    o.own_n = i.normal;
    o.own_v = (g.cam_pos.xyz - o.world) * mat3x3f(i.m0.xyz, i.m1.xyz, i.m2.xyz);
    return o;
}

struct TSOut {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
    @location(1) a: f32,
}

@vertex
fn vs_textured_shadow(i: TIn) -> TSOut {
    var o: TSOut;
    o.pos = g.shadow_mat * vec4f(t_world(i), 1.0);
    o.uv = i.uv;
    o.a = select(i.color.a, 1.0, i.mat == 33u || i.mat == 34u);
    return o;
}

@fragment
fn fs_textured_shadow(i: TSOut) {
    let a = textureSampleLevel(t_albedo, s_tex, i.uv, 1.0).a * i.a;
    if (a < 0.5) { discard; }
}

// Cotangent frame from screen-space derivatives (no per-vertex tangents needed).
fn perturb(n: vec3f, p: vec3f, uv: vec2f, tn: vec3f) -> vec3f {
    let dp1 = dpdx(p);
    let dp2 = dpdy(p);
    let duv1 = dpdx(uv);
    let duv2 = dpdy(uv);
    let dp2perp = cross(dp2, n);
    let dp1perp = cross(n, dp1);
    let t = dp2perp * duv1.x + dp1perp * duv2.x;
    let b = dp2perp * duv1.y + dp1perp * duv2.y;
    let len = max(dot(t, t), dot(b, b));
    if (len < 1e-20) { return n; }
    let inv = inverseSqrt(len);
    // glTF uv origin is top-left: flip the bitangent
    return normalize(t * inv * tn.x - b * inv * tn.y + n * tn.z);
}

// Standing wool or silk under the lamps of a room: colour sent to the eye for a light of 1.
fn room_pile(i: TOut, side: f32, dye: vec3f, wool: bool) -> vec3f {
    let far = length(i.own_v);
    let v = i.own_v / max(far, 1e-4);
    let n = normalize(i.own_n) * side;
    let px = max(length(dpdx(i.own)), length(dpdy(i.own))) * 0.7;
    let c = pile_kind(select(0u, 3u, wool));
    let nv = max(dot(n, v), 0.12);
    var q = i.own;
    var deep = 0.0;
    // near by one looks down between the tufts
    let near = solid_keep(c.pitch * 2.2, px);
    if (wool && near > 0.0) {
        let slant = (v - n * dot(n, v)) / nv;
        for (var k = 0; k < 9; k++) {
            deep = f32(k) / 9.0;
            q = i.own - slant * (deep * c.high * 0.8);
            let tuft = 0.62 + 0.75 * solid_noise(q / (c.pitch * 1.25)) + 0.22 * solid_noise(q * 1100.0);
            if (1.0 - deep <= tuft) { break; }
        }
    }
    let brush = select(vec3f(0.0, -1.0, 0.45), vec3f(0.0, 0.0, 1.0), wool);
    let s = pile_stand(c, q, n, brush, 5u, px);
    // chandeliers above, brackets on the walls: one light from over it, one from beside the eye
    let a = normalize(n * 0.7 + vec3f(0.0, 1.0, 0.0));
    let b = normalize(n + v * 0.6 + vec3f(0.35, 0.5, 0.35));
    let d = clamp(dye * s.tone, vec3f(0.0), vec3f(0.95));
    let sent = pile_glance(c, d, s.way, n, v, a) / max(dot(n, a), 0.3) + pile_glance(c, d, s.way, n, v, b) / max(dot(n, b), 0.3);
    return min(sent * 2.3, vec3f(1.5)) * mix(1.0, mix(1.12, 0.25, deep), near);
}

// What a looking glass in a carriage shows: the room as a long box, with windows, by lamplight.
fn room_mirror(p: vec3f, r: vec3f, lamp: f32) -> vec3f {
    let to = (select(vec3f(-1.33, 1.26, -60.0), vec3f(1.33, 3.62, 60.0), r > vec3f(0.0)) - p) / select(r, vec3f(1e-4), abs(r) < vec3f(1e-4));
    let t = max(min(to.x, to.y), 0.0);
    let q = p + r * t;
    let warm = vec3f(1.0, 0.80, 0.58) * (0.10 + lamp) * mix(1.0, 0.55, smoothstep(1.0, 9.0, t));
    if (to.y < to.x) {
        if (r.y > 0.0) {
            let rib = smoothstep(0.03, 0.05, abs(fract(q.z / 1.75) - 0.5) * 1.75);
            return mix(vec3f(0.09, 0.03, 0.015), vec3f(0.46, 0.38, 0.24) + 0.10 * solid_noise(q * 9.0), rib) * warm;
        }
        return (vec3f(0.16, 0.025, 0.02) + 0.10 * max(solid_noise(q * 7.0), 0.0)) * warm;
    }
    let bay = abs(fract((q.z + 7.4) / 1.85 + 0.5) - 0.5) * 1.85;
    let pane = (1.0 - smoothstep(0.38, 0.42, bay)) * smoothstep(2.08, 2.11, q.y) * (1.0 - smoothstep(2.80, 2.84, q.y));
    let drape = (1.0 - smoothstep(0.62, 0.66, bay)) * smoothstep(1.55, 1.60, q.y);
    var wall = mix(vec3f(0.17, 0.055, 0.022), vec3f(0.26, 0.02, 0.018) * (0.75 + 0.35 * sin(q.z * 95.0)), drape);
    wall = mix(wall, vec3f(0.75, 0.52, 0.18), smoothstep(0.012, 0.006, abs(q.y - 2.03)) * (1.0 - drape));
    return mix(wall * warm, sky_reflect(normalize(vec3f(r.x, abs(r.y) + 0.12, r.z))) * 0.8, pane);
}

fn textured_color(i: TOut, ff: bool) -> vec4f {
    let p = i.world;
    let v = normalize(g.cam_pos.xyz - p);
    var n = normalize(i.normal);
    if (!ff) { n = -n; }
    // the train's rooms: the alpha of the colour is lamplight
    let glass = i.mat == 35u;
    let room = i.mat == 33u || i.mat == 34u;
    let alb = textureSample(t_albedo, s_tex, i.uv) * vec4f(i.color.rgb, select(i.color.a, 1.0, room));
    let nt = textureSample(t_normal, s_tex, i.uv).xyz * 2.0 - 1.0;
    let mr = textureSample(t_mr, s_tex, i.uv);
    var s: Surface;
    s.albedo = alb.rgb;
    s.n = perturb(n, p, i.uv, normalize(vec3f(nt.xy, max(nt.z, 0.05))));
    s.metal = clamp(mr.b * i.mr.x, 0.0, 1.0);
    s.rough = clamp(mr.g * i.mr.y, 0.06, 1.0);
    s.ao = i.ao * cave_sky(p);
    s.transl = 0.0;
    s.emissive = vec3f(0.0);
    s.spec = 1.0;
    if (i.mat == 17u) {
        // fabric / skin: a touch of wrap (thin cloth, ears, fingers)
        s.transl = 0.12;
        s.spec = 0.6;
    }
    if (room) {
        if (i.color.a >= 1.0) {
            s.emissive = alb.rgb * min(i.color.a - 1.0, 9.0) * 0.6;
        } else {
            // light goes from wall to wall, so no corner of a room is quite without
            // the lamps hang high: carving shows by its lit upper edges and shaded lower ones
            let shape = 0.42 + 0.66 * max(dot(s.n, normalize(v + vec3f(0.25, 1.3, 0.15))), 0.0);
            // gold and brass mirror them, and the dark between them
            let r = reflect(-v, s.n);
            let glint = 0.22 + 0.50 * smoothstep(-0.3, 0.8, r.y) + 1.9 * pow(max(dot(r, normalize(vec3f(0.3, 0.9, 0.25))), 0.0), 14.0);
            s.emissive = alb.rgb * vec3f(1.0, 0.80, 0.58) * (0.10 + i.color.a * 0.92) * mix(shape * 1.12, glint, s.metal);
            s.ao = max(s.ao, 0.30);
            if (mr.r > 0.02) {
                let lit = room_pile(i, select(-1.0, 1.0, ff), alb.rgb, mr.a > 0.5);
                s.emissive = mix(s.emissive, lit * vec3f(1.0, 0.80, 0.58) * (0.05 + i.color.a * 0.95), mr.r);
                s.spec = mix(1.0, 0.25, mr.r);
            }
        }
    }
    if (glass) {
        s.metal = 0.0;
        s.emissive = alb.rgb * vec3f(1.0, 0.80, 0.58) * (0.05 + i.mr.x * 0.95);
        s.ao = max(s.ao, 0.30);
    }
    // wet (Lagarde's porous model): water fills the pores of rough
    // dielectrics (cloth, hair, matte plastic) and darkens them by up to ~2x;
    // a thin film on top makes everything glossier; metal and clear-coat
    // only gain the film (beads and streaks of water)
    let wet = clamp(i.wet, 0.0, 1.0);
    if (wet > 0.0) {
        let porous = (1.0 - s.metal) * smoothstep(0.25, 0.85, s.rough);
        let soak = wet * porous;
        s.albedo = s.albedo * mix(vec3f(1.0), s.albedo * 0.55 + vec3f(0.38), soak);
        let film = wet * (0.55 + 0.45 * smoothstep(0.35, 0.75, vnoise(p.xz * 9.0 + p.yy * 4.0)));
        s.rough = mix(s.rough, max(0.07, s.rough * 0.35), film);
        s.spec = mix(s.spec, 1.0, film);
    }
    let sh = shadow_at(p, n) * cloud_shadow(p);
    var col = shade(s, p, v, sh);
    var a = alb.a;
    let up = smoothstep(-0.2, 0.3, reflect(-v, n).y);
    let fr = 0.04 + 0.96 * pow(1.0 - max(dot(n, v), 0.0), 5.0);
    if (i.mat == 15u || i.mat == 34u) {
        // clear lacquer over the paint: the sky, and a sharp sun
        let h = normalize(sun_dir() + v);
        let sharp = d_ggx(max(dot(n, h), 0.0), 0.004) * 0.25 * (0.04 + 0.96 * pow(1.0 - max(dot(h, v), 0.0), 5.0));
        var seen = sky_reflect(reflect(-v, n)) * mix(0.12, 1.0, up);
        if (i.mat == 34u && i.color.a > 0.04) {
            // polished wood by lamplight shows the room, not the clouds
            let r = reflect(-normalize(i.own_v), normalize(i.own_n) * select(-1.0, 1.0, ff));
            seen = mix(seen, room_mirror(i.own, r, i.color.a), smoothstep(0.04, 0.16, i.color.a));
        }
        col = col * (1.0 - fr) + (seen * fr + sun_radiance() * sh * min(sharp, 40.0) * max(dot(n, sun_dir()), 0.0)) * s.ao;
    }
    if (room && s.metal > 0.9 && i.mr.y < 0.03) {
        // the looking glass, in the carriage's own space
        col = room_mirror(i.own, reflect(-normalize(i.own_v), normalize(i.own_n) * select(-1.0, 1.0, ff)), i.color.a) * vec3f(0.90, 0.93, 0.91);
    }
    if (glass) {
        // crystal and panes catch the lamps
        let r = reflect(-v, s.n);
        let spark = 2.2 * pow(max(dot(r, normalize(vec3f(0.3, 0.9, 0.25))), 0.0), 40.0) * min(i.mr.x, 1.0);
        let back = mix(vec3f(0.30, 0.20, 0.12) * i.mr.x, sky_reflect(r) * s.ao, clamp(s.ao, 0.0, 1.0));
        a = max(alb.a, min(fr + spark, 1.0));
        col = (s.emissive * alb.a + s.albedo * s.ao * 0.25 * alb.a + back * fr + vec3f(1.0, 0.82, 0.55) * spark) / a;
    }
    if (i.mat == 19u) {
        // clear glass: its own tint thinly, but the whole reflection
        var bare = s;
        bare.albedo = vec3f(0.0);
        let shine = shade(bare, p, v, sh);
        a = max(alb.a, fr);
        col = ((col - shine) * alb.a + shine) / a;
    }
    if (p.y < 0.0 && !way_in(p)) {
        let c = caustic(p.xz, g.cam_pos.w);
        col += s.albedo * sun_radiance() * sh * c * 0.3 * max(s.n.y, 0.0) * smoothstep(0.1, 1.0, -p.y);
    }
    if (g.cam_pos.y > 0.0 || p.y > 0.0) {
        col = apply_fog(col, p);
    }
    return vec4f(col, a);
}

@fragment
fn fs_textured(i: TOut, @builtin(front_facing) ff: bool) -> @location(0) vec4f {
    let c = textured_color(i, ff);
    if (c.a < 0.5) { discard; }
    return vec4f(c.rgb, 1.0);
}

@fragment
fn fs_textured_blend(i: TOut, @builtin(front_facing) ff: bool) -> @location(0) vec4f {
    let c = textured_color(i, ff);
    // premultiplied (the glass blend state is One / OneMinusSrcAlpha)
    return vec4f(c.rgb * c.a, c.a);
}
