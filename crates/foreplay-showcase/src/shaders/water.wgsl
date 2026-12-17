// Sea, inland water, clear glass and waterfall curtains. Prepended with common.wgsl.

struct WIn {
    @location(0) pos: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) color: vec4f,
    @location(4) mat: u32,
    @location(5) aux: f32,
    @location(6) wind: f32,
    @location(7) ao: f32,
}

struct WOut {
    @builtin(position) pos: vec4f,
    @location(0) world: vec3f,
    @location(1) @interpolate(flat) kind: u32,
    @location(2) flow: vec2f,
    @location(3) foam: f32,
    @location(4) depth: f32,
    @location(5) swell_n: vec3f,
}

// Gerstner swell: (dir.xy, wavelength, amplitude)
const WAVES = array<vec4f, 6>(
    vec4f(0.78, 0.62, 64.0, 0.32),
    vec4f(0.55, 0.83, 33.0, 0.17),
    vec4f(-0.30, 0.95, 19.0, 0.08),
    vec4f(0.98, -0.18, 12.0, 0.05),
    vec4f(0.20, 0.97, 7.3, 0.03),
    vec4f(-0.70, 0.71, 4.6, 0.018),
);

fn swell(xz: vec2f, depth: f32, fade: f32, t: f32) -> mat2x3f {
    // returns (displacement, normal)
    var disp = vec3f(0.0);
    var nrm = vec3f(0.0, 1.0, 0.0);
    let shoal = 0.25 + 0.75 * smoothstep(0.5, 12.0, depth);
    for (var k = 0; k < 6; k++) {
        let w = WAVES[k];
        let d = normalize(w.xy);
        let kk = 2.0 * PI / w.z;
        let c = sqrt(9.81 / kk);
        var a = w.w * shoal;
        if (k >= 3) { a *= fade; }
        let q = 0.55 / (kk * a * 6.0 + 1e-4);
        let ph = kk * dot(d, xz) - c * kk * t;
        let cs = cos(ph);
        let sn = sin(ph);
        disp += vec3f(q * a * d.x * cs, a * sn, q * a * d.y * cs);
        nrm += vec3f(-d.x * kk * a * cs, -q * kk * a * sn, -d.y * kk * a * cs);
    }
    return mat2x3f(disp, normalize(nrm));
}

@vertex
fn vs_water(i: WIn) -> WOut {
    var o: WOut;
    var p = i.pos;
    let t = g.cam_pos.w;
    let ground = terrain_h(p.xz);
    var n = vec3f(0.0, 1.0, 0.0);
    if (i.mat == 100u) {
        let depth = max(-ground, 0.0);
        let fade = 1.0 - smoothstep(200.0, 1500.0, distance(p.xz, g.cam_pos.xz));
        let s = swell(p.xz, depth, fade, t);
        p += s[0];
        n = s[1];
        o.depth = depth;
    } else {
        o.depth = max(p.y - ground, 0.0);
    }
    o.world = p;
    o.pos = g.view_proj * vec4f(p, 1.0);
    o.kind = i.mat;
    o.flow = i.uv;
    o.foam = i.aux;
    o.swell_n = n;
    return o;
}

// Fine ripples: sum of sines with hashed directions (analytic gradient).
fn ripple_grad(xz: vec2f, t: f32, flow: vec2f, scale: f32, footprint: f32) -> vec2f {
    var gsum = vec2f(0.0);
    var amp = 0.035 * scale;
    var wl = 5.5;
    for (var k = 0; k < 12; k++) {
        let a = hash12(vec2f(f32(k), 3.7)) * 6.28318;
        let d = vec2f(cos(a), sin(a));
        let kk = 6.28318 / wl;
        // flow-map advection with two blended phases, so a spatially varying
        // flow never shears the pattern into bands
        let c = sqrt(9.81 / kk);
        let ph0 = kk * dot(d, xz) - c * kk * t * 0.8 + hash12(vec2f(f32(k), 1.1)) * 6.28;
        let ph = ph0 - kk * dot(d, flow) * fract(t * 0.25) * 4.0;
        // band-limit: drop octaves shorter than a few pixels (kills moire rings)
        let keep = smoothstep(footprint * 2.0, footprint * 6.0, wl);
        gsum += d * kk * amp * cos(ph) * keep;
        amp *= 0.78;
        wl *= 0.74;
    }
    return gsum;
}

fn water_normal(xz: vec2f, base_n: vec3f, t: f32, flow: vec2f, scale: f32, dist: f32, vy: f32) -> vec3f {
    let fade = 1.0 - smoothstep(15.0, 400.0, dist);
    let footprint = dist * 1.6 * g.screen.w / max(abs(vy), 0.12);
    let gr = ripple_grad(xz, t, flow, scale, footprint) * (0.12 + 0.88 * fade);
    // large-scale noise to break repetition
    let m = (fbm2(xz * 0.02 + t * 0.01, 3) - 0.5) * 0.6;
    return normalize(base_n + vec3f(-gr.x, 0.0, -gr.y) * (1.0 + m));
}

@fragment
fn fs_water(i: WOut, @builtin(front_facing) ff: bool) -> @location(0) vec4f {
    let p = i.world;
    let t = g.cam_pos.w;
    let vvec = g.cam_pos.xyz - p;
    let dist = length(vvec);
    let v = vvec / dist;
    let screen_uv = i.pos.xy * g.screen.zw;
    let ground = terrain_h(p.xz);
    let vdepth = max(p.y - ground, 0.0);

    var sigma = SEA_SIGMA;
    var scatter = SEA_SCATTER;
    var rough_scale = 1.0;
    if (i.kind == 101u) { // lake: deep green-blue, calm
        sigma = vec3f(0.55, 0.16, 0.13);
        scatter = vec3f(0.01, 0.07, 0.06);
        rough_scale = 0.45;
    } else if (i.kind == 102u || i.kind == 103u) { // river / pool
        sigma = vec3f(0.6, 0.2, 0.17);
        scatter = vec3f(0.015, 0.075, 0.065);
        rough_scale = 0.8;
    }
    // plunge pool: churn under the falls (i.foam = 0..1 boil mask from scene.rs)
    let churn = select(0.0, i.foam, i.kind == 103u);
    if (i.kind == 103u) { rough_scale = mix(0.8, 2.6, churn); }
    var n = water_normal(p.xz, i.swell_n, t, i.flow, rough_scale, dist, v.y);
    if (i.kind == 103u && churn > 0.01) {
        // boil domes: chaotic, fast-moving surface heaving outward from the impact
        let bq = p.xz * 0.9 + vec2f(sin(t * 0.7), t * 0.9) ;
        let e = 0.15;
        let b0 = fbm2(bq, 3);
        let bx = fbm2(bq + vec2f(e, 0.0), 3);
        let bz = fbm2(bq + vec2f(0.0, e), 3);
        n = normalize(n + vec3f(-(bx - b0), 0.0, -(bz - b0)) / e * 0.35 * churn);
    }
    // far field: swell facets average out over a pixel, so the surface reads
    // calmer (stops the mottled cloud reflections near the horizon)
    n = normalize(mix(n, vec3f(0.0, 1.0, 0.0), smoothstep(250.0, 2500.0, dist) * 0.65));
    let underwater_view = g.cam_pos.y < p.y - 0.05;

    // ---- view from below the surface (inside the tunnel / diving)
    if (underwater_view) {
        // inland water is only ever seen from above; its underside (e.g. the
        // outlet channel seen from the plunge pool) must not draw
        if (i.kind != 100u) { discard; }
        n = -n;
        let cosi = clamp(dot(v, n), 0.0, 1.0);
        let eta = 1.33;
        let sin2t = eta * eta * (1.0 - cosi * cosi);
        let snell = smoothstep(1.0, 0.92, sin2t);
        let rdir = refract(-v, n, eta);
        var above = vec3f(0.0);
        if (sin2t < 1.0) {
            above = sky(normalize(vec3f(rdir.x, abs(rdir.y), rdir.z)), true);
        }
        let deep = scatter * (sun_radiance() * 0.32 + vec3f(1.4)) * (0.8 + 0.4 * clamp(-v.y, 0.0, 1.0));
        let F = fresnel(cosi, vec3f(0.02));
        var col = mix(deep * 1.2, above * (1.0 - F.x), snell);
        return vec4f(col, 1.0);
    }

    // ---- refraction (through the surface onto the floor / tunnel)
    let scene_d = textureSampleLevel(t_scene_depth, s_clamp, screen_uv, 0);
    let surf_lin = dist;
    // screen-space refraction offset: small, from the ripples only (the swell
    // tilts the whole surface and would smear the floor), shrinking with range
    let off = (n.xz - i.swell_n.xz * 0.7) * 0.0045 * clamp(vdepth, 0.0, 2.5) / max(dist * 0.05, 1.0);
    var ruv = screen_uv + off;
    var rd = textureSampleLevel(t_scene_depth, s_clamp, ruv, 0);
    var floor_lin = linear_depth(rd);
    if (floor_lin < linear_depth(i.pos.z)) {
        ruv = screen_uv;
        rd = scene_d;
        floor_lin = linear_depth(rd);
    }
    // sky pixels (depth 0) -> very far
    if (rd <= 0.0) { floor_lin = surf_lin + 400.0; }
    let surf_z = linear_depth(i.pos.z);
    var thick = clamp((floor_lin - surf_z) * surf_lin / max(surf_z, 1e-3), 0.0, 400.0);
    let refr = textureSampleLevel(t_scene, s_clamp, ruv, 0.0).rgb;
    // light path: down to the floor (vertical depth) + back up the view ray
    let floor_depth = min(vdepth, thick * max(v.y, 0.05) + 0.5);
    let T = exp(-sigma * (thick + floor_depth * 0.85));
    let sun_in = sun_radiance() * max(sun_dir().y, 0.1);
    let inscatter = scatter * (sun_in * 0.09 + vec3f(0.30, 0.42, 0.55) * 0.55) * (1.0 - exp(-sigma * thick * 0.9 - 0.02));
    var under = refr * T + inscatter;
    if (i.kind == 103u) {
        // entrained bubbles: the churned water glows milky turquoise instead of
        // showing the dark bed
        let bub = churn * smoothstep(0.25, 0.65, fbm2(p.xz * 0.6 - vec2f(0.0, t * 0.8), 3) + 0.3 * churn);
        let aer_col = vec3f(0.30, 0.62, 0.60) * (sun_radiance() * 0.08 + vec3f(0.45, 0.55, 0.6));
        under = mix(under, aer_col, clamp(bub * 0.85 + churn * 0.45, 0.0, 0.92));
    }

    // ---- reflection
    let r = reflect(-v, n);
    var refl = sky_reflect(r);
    let F = fresnel(max(dot(n, v), 0.0), vec3f(0.02)).x;
    // sun glint
    let h = normalize(sun_dir() + v);
    let spec = d_ggx(max(dot(n, h), 0.0), 0.012 + dist * 0.00008) * 0.25 * F;
    var col = mix(under, refl, F) + sun_radiance() * spec * shadow_at(p, vec3f(0.0, 1.0, 0.0));

    // ---- foam
    var foam = 0.0;
    let fnoise = fbm2(p.xz * 0.35 + vec2f(t * 0.05, -t * 0.03), 4);
    if (i.kind == 100u) {
        // shore lap
        foam += smoothstep(0.55, 0.0, vdepth) * smoothstep(0.35, 0.6, fnoise + 0.25 * sin(vdepth * 9.0 - t * 2.0));
        // surf break: rolling foam lines in the surf zone (strongest on the SW beach)
        let sw = smoothstep(260.0, 60.0, distance(p.xz, vec2f(-340.0, 268.0)));
        let zone = smoothstep(4.5, 1.2, vdepth) * smoothstep(0.2, 0.8, vdepth);
        let lines = smoothstep(0.82, 0.98, sin(vdepth * 2.1 + t * 1.6 + fnoise * 2.0));
        foam += zone * lines * (0.25 + 0.75 * sw) * smoothstep(0.3, 0.6, fnoise + 0.15);
        // whitecaps on swell crests offshore
        foam += smoothstep(0.25, 0.45, (i.world.y - 0.25)) * smoothstep(0.55, 0.75, fnoise) * 0.5;
    } else {
        if (i.kind == 103u) {
            // churning white boil: dense foam cells advecting radially out of the
            // impact zones, breaking into lacy streaks and bubble rafts further out
            let q = p.xz * 0.45;
            let cells = fbm2(q * 0.8 + vec2f(t * 0.12, -t * 0.25), 4);
            let lace = fbm2(q * 2.6 + vec2f(-t * 0.4, t * 0.25) + cells * 2.5, 3);
            let core = smoothstep(0.42, 0.8, churn);
            let mid = smoothstep(0.64 - 0.55 * churn, 0.76 - 0.45 * churn, cells * 0.6 + lace * 0.4 + 0.2 * churn);
            foam += max(core * (0.75 + 0.25 * lace), mid * smoothstep(0.08, 0.35, churn));
            // drifting foam streaks downstream
            foam += smoothstep(0.62, 0.8, lace) * smoothstep(0.03, 0.2, churn) * 0.5;
        } else {
            foam += i.foam * smoothstep(0.3, 0.7, fnoise + 0.2 * sin(t * 3.0 + p.z * 0.8));
        }
        foam += smoothstep(0.35, 0.0, vdepth) * smoothstep(0.4, 0.7, fnoise) * 0.6;
    }
    foam = clamp(foam, 0.0, 1.0);
    let foam_col = vec3f(0.92, 0.95, 0.97) * (sun_radiance() * 0.11 * shadow_at(p, vec3f(0.0, 1.0, 0.0)) + vec3f(0.55, 0.62, 0.72));
    col = mix(col, foam_col, foam * 0.9);
    col = apply_fog(col, p);
    return vec4f(col, 1.0);
}

// ================================================================== clear glass (tunnel, domes)
struct GOut {
    @builtin(position) pos: vec4f,
    @location(0) world: vec3f,
    @location(1) normal: vec3f,
    @location(2) color: vec4f,
}

@vertex
fn vs_glass(i: WIn) -> GOut {
    var o: GOut;
    o.world = i.pos;
    o.pos = g.view_proj * vec4f(i.pos, 1.0);
    o.normal = i.normal;
    o.color = i.color;
    return o;
}

@fragment
fn fs_glass(i: GOut, @builtin(front_facing) ff: bool) -> @location(0) vec4f {
    let p = i.world;
    let v = normalize(g.cam_pos.xyz - p);
    var n = normalize(i.normal);
    if (!ff) { n = -n; }
    let cosv = abs(dot(n, v));
    let F = fresnel(cosv, vec3f(0.04)).x;
    let r = reflect(-v, n);
    var refl: vec3f;
    if (p.y < 0.0) {
        // underwater: reflect the lit water column, not the sky
        refl = SEA_SCATTER * (sun_radiance() * 0.12 + vec3f(0.5)) * (0.6 + 0.6 * max(r.y, 0.0));
        if (!ff) {
            // inside looking out: faint reflection of the warm interior lights
            refl = vec3f(0.18, 0.2, 0.22) * 0.6;
        }
    } else {
        refl = sky_reflect(r);
    }
    // thin bright edge highlight + slight tint
    let edge = pow(1.0 - cosv, 4.0);
    let rgb = refl * F + i.color.rgb * vec3f(0.01, 0.02, 0.025) + vec3f(0.6, 0.8, 0.9) * edge * 0.05;
    let a = clamp(F + 0.04 + edge * 0.15, 0.0, 0.95);
    return vec4f(rgb, a);
}

// ================================================================== waterfall curtains
// Aerated white-water body of the falls. With the FluidFlux systems active this
// layer is drawn over the library's glassy nappe: it is fully clear at the lip
// (so the green poured-glass crest shows), then the sheet breaks into white
// aerated ropes with open gaps a few metres down, and boils into a solid white
// skirt at the foot. Without them (fallback) the same layer is the whole fall.
@fragment
fn fs_falls(i: WOut2) -> @location(0) vec4f {
    let p = i.world;
    let t = g.cam_pos.w;
    let u = i.uv.x;
    let fall = i.uv.y;
    let width = i.extra.x;
    let side = i.extra.y;
    let v = normalize(g.cam_pos.xyz - p);
    let speed = 2.6 + sqrt(2.0 * 9.81 * max(fall, 0.0));
    // advect with the water: features keep their metre length as the sheet accelerates
    let xm = u * width + i.aux * 13.0;
    let birth = t - sqrt(2.0 * max(fall, 0.0) / 9.81);
    // ropes: 0.6-1.6 m wide columns that wander slowly and split lower down
    let wob = (fbm2(vec2f(fall * 0.05 - t * 0.2, i.aux * 7.0 + xm * 0.05), 3) - 0.5) * 1.6;
    let rope = fbm2(vec2f((xm + wob) * 0.85, birth * 0.35), 4);
    let strand = fbm2(vec2f((xm + wob) * 4.2 + 5.0, birth * 1.6 + fall * 0.07), 3);
    let clump = fbm2(vec2f(xm * 1.7 + 11.0, birth * 2.4 + fall * 0.16), 3);
    // ragged edges that fray outward
    let uu = u + (fbm2(vec2f(fall * 0.09 - t * 0.35, i.aux * 3.0), 3) - 0.5) * 0.25 * smoothstep(0.0, 8.0, fall);
    let edges = smoothstep(0.0, 0.10, uu) * smoothstep(1.0, 0.90, uu);
    // aeration: clear glass at the lip, white within a few metres, fully white at the foot
    let aer = smoothstep(mix(1.2, 0.3, side), mix(9.0, 3.5, side), fall);
    let foot = smoothstep(0.72, 1.0, i.tt);
    var dens = smoothstep(0.40, 0.54, rope * 0.6 + strand * 0.4 + 0.06 * aer);
    dens = max(dens, smoothstep(0.55, 0.72, clump) * 0.8);
    // gaps open up mid-fall, close again in the boiling skirt
    let gaps = mix(1.0, smoothstep(0.33, 0.43, rope), smoothstep(4.0, 14.0, fall) * (1.0 - foot));
    // a thin translucent veil of spray always fills between the ropes
    dens = clamp(mix(0.42 * smoothstep(0.25, 0.4, rope), 1.0, dens * gaps) + foot * 0.55 * smoothstep(0.3, 0.6, clump + 0.15), 0.0, 1.0);
    // lighting: multiple-scattering white water, shadowed and self-shadowed in the gaps
    let nrm = normalize(i.normal);
    let sh = shadow_at(p, nrm);
    let ndl = clamp(dot(nrm, sun_dir()) * 0.6 + 0.4, 0.0, 1.0);
    let fwd = pow(clamp(dot(-v, sun_dir()), 0.0, 1.0), 6.0);
    let thick = 0.55 + 0.45 * strand;
    let lit = sun_radiance() * 0.15 * ndl * (0.3 + 0.7 * sh) * (0.8 + 0.6 * fwd) * thick
        + vec3f(0.50, 0.60, 0.72) * (0.75 + 0.25 * strand);
    // cool blue-grey cores where the water is thickest and least lit
    let core = vec3f(0.30, 0.40, 0.46) * (0.6 + 0.4 * sh);
    let col = mix(core, lit, smoothstep(0.15, 0.75, dens * thick + 0.2));
    let a = clamp(pow(dens, 0.8) * aer * edges * 1.1 + 0.25 * foot * edges, 0.0, 0.97);
    if (a < 0.004) { discard; }
    return vec4f(apply_fog(col, p) * a, a);
}

struct WOut2 {
    @builtin(position) pos: vec4f,
    @location(0) world: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) aux: f32,
    @location(4) extra: vec2f,
    @location(5) tt: f32,
}

@vertex
fn vs_falls(i: WIn) -> WOut2 {
    var o: WOut2;
    // slight wobble of the sheet
    let t = g.cam_pos.w;
    var p = i.pos;
    p.z += sin(t * 3.0 + i.uv.x * 9.0 + i.uv.y * 0.4) * 0.12 * i.wind;
    o.world = p;
    o.pos = g.view_proj * vec4f(p, 1.0);
    o.normal = i.normal;
    o.uv = i.uv;
    o.aux = i.aux;
    o.extra = i.color.xy;
    o.tt = i.wind;
    return o;
}

// ================================================================== mist billboards
struct MOut {
    @builtin(position) pos: vec4f,
    @location(0) world: vec3f,
    @location(1) uv: vec2f,
    @location(2) seed: f32,
}

@vertex
fn vs_mist(i: WIn) -> MOut {
    // i.pos = centre, i.uv = corner (-1..1), i.aux = size, i.wind = seed
    let t = g.cam_pos.w;
    let fwd = normalize(i.pos - g.cam_pos.xyz);
    let right = normalize(cross(fwd, vec3f(0.0, 1.0, 0.0)));
    let up = cross(right, fwd);
    var c = i.pos;
    c.y += fract(t * 0.05 + i.wind) * 6.0;
    let size = i.aux * (0.8 + 0.4 * fract(t * 0.05 + i.wind));
    let p = c + (right * i.uv.x + up * i.uv.y) * size;
    var o: MOut;
    o.world = p;
    o.pos = g.view_proj * vec4f(p, 1.0);
    o.uv = i.uv;
    o.seed = i.wind;
    return o;
}

@fragment
fn fs_mist(i: MOut) -> @location(0) vec4f {
    let r = length(i.uv);
    if (r > 1.0) { discard; }
    let n = fbm2(i.uv * 2.0 + i.seed * 17.0 + g.cam_pos.w * 0.1, 4);
    var a = (1.0 - smoothstep(0.2, 1.0, r)) * smoothstep(0.25, 0.7, n) * 0.10;
    // soft particles against the scene depth
    let suv = i.pos.xy * g.screen.zw;
    let sd = linear_depth(textureSampleLevel(t_scene_depth, s_clamp, suv, 0));
    // both along the camera axis (view-z), not ray distance vs view-z
    let md = linear_depth(i.pos.z);
    a *= smoothstep(0.0, 3.0, sd - md);
    let v = normalize(g.cam_pos.xyz - i.world);
    let lit = sun_radiance() * 0.10 * (0.6 + 1.2 * hg(dot(-v, sun_dir()), 0.6)) + vec3f(0.55, 0.62, 0.72);
    return vec4f(lit * a, a);
}
