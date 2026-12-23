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
    o.a = select(i.color.a, 1.0, i.mat == 32u || i.mat == 33u);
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

fn textured_color(i: TOut, ff: bool) -> vec4f {
    let p = i.world;
    let v = normalize(g.cam_pos.xyz - p);
    var n = normalize(i.normal);
    if (!ff) { n = -n; }
    // the train's rooms: the alpha of the colour is lamplight
    let room = i.mat == 32u || i.mat == 33u;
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
            s.emissive = alb.rgb * vec3f(1.0, 0.80, 0.58) * (0.035 + i.color.a * 0.95) * mix(1.0, 0.55, s.metal);
            s.ao = max(s.ao, 0.10);
        }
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
    if (i.mat == 15u || i.mat == 33u) {
        // clear lacquer over the paint: the sky, and a sharp sun
        let h = normalize(sun_dir() + v);
        let sharp = d_ggx(max(dot(n, h), 0.0), 0.004) * 0.25 * (0.04 + 0.96 * pow(1.0 - max(dot(h, v), 0.0), 5.0));
        col = col * (1.0 - fr) + (sky_reflect(reflect(-v, n)) * fr * mix(0.12, 1.0, up) + sun_radiance() * sh * min(sharp, 40.0) * max(dot(n, sun_dir()), 0.0)) * s.ao;
    }
    if (i.mat == 19u) {
        // clear glass: its own tint thinly, but the whole reflection
        var bare = s;
        bare.albedo = vec3f(0.0);
        let shine = shade(bare, p, v, sh);
        a = max(alb.a, fr);
        col = ((col - shine) * alb.a + shine) / a;
    }
    if (p.y < 0.0) {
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
