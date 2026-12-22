// Gaussian causal field splats composited into the island's HDR target.
//
// Each instance is a 3D Gaussian (centre, covariance). The vertex stage does
// the EWA projection of `cs_project_splats` (foreplay-render
// gaussian_causal_splats.rs: Sigma2 = J Sigma3 J^T + 0.3 I) but takes the
// Jacobian straight from the view-projection matrix, so it is exact for the
// showcase's reverse-Z infinite projection. The quad spans 3 sigma along the
// ellipse's eigen axes; the fragment stage evaluates the Gaussian, fades it
// against the scene depth (soft particles, reverse-Z: 0 = sky) and lights it
// with ambient sky + Henyey-Greenstein forward scattering of the sun.

struct U {
    view_proj: mat4x4f,
    inv_view_proj: mat4x4f,
    cam_pos: vec4f,       // w = time
    viewport: vec4f,      // w, h, 1/w, 1/h
    sun_dir: vec4f,       // xyz towards the sun, w = 1 if soft depth is bound
    sun_rad: vec4f,       // rgb radiance, w = exposure-neutral scale
    ambient: vec4f,       // rgb sky ambient, w = ground bounce
}

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var scene_depth: texture_depth_2d;

struct Inst {
    @location(0) center_opacity: vec4f,
    @location(1) cov_a: vec4f,   // xx xy xz yy
    @location(2) cov_b: vec4f,   // yz zz emissive phase_g
    @location(3) color: vec4f,   // rgb albedo, w = world radius
}

struct VOut {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
    @location(1) color: vec3f,
    @location(2) opacity: f32,
    @location(3) emissive: f32,
    @location(4) dist_radius: vec2f,
    @location(5) light: vec3f,
}

const CORNERS: array<vec2f, 4> = array<vec2f, 4>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0), vec2f(1.0, 1.0));

fn row(m: mat4x4f, i: u32) -> vec4f {
    return vec4f(m[0][i], m[1][i], m[2][i], m[3][i]);
}

fn hg4pi(cos_t: f32, g: f32) -> f32 {
    let g2 = g * g;
    return (1.0 - g2) / pow(max(1.0 + g2 - 2.0 * g * cos_t, 1e-4), 1.5);
}

@vertex
fn vs(@builtin(vertex_index) vi: u32, inst: Inst) -> VOut {
    var o: VOut;
    let c = inst.center_opacity.xyz;
    let clip = u.view_proj * vec4f(c, 1.0);
    o.pos = vec4f(0.0, 0.0, -1.0, 1.0);
    o.uv = vec2f(0.0);
    o.color = vec3f(0.0);
    o.opacity = 0.0;
    o.emissive = 0.0;
    o.dist_radius = vec2f(0.0);
    o.light = vec3f(0.0);
    if (clip.w < 0.05) {
        return o;
    }
    let w = clip.w;
    let r0 = row(u.view_proj, 0u);
    let r1 = row(u.view_proj, 1u);
    let r3 = row(u.view_proj, 3u);
    let half_px = 0.5 * u.viewport.xy;
    let j0 = (r0.xyz * w - clip.x * r3.xyz) * (half_px.x / (w * w));
    let j1 = (r1.xyz * w - clip.y * r3.xyz) * (half_px.y / (w * w));
    let s = mat3x3f(
        vec3f(inst.cov_a.x, inst.cov_a.y, inst.cov_a.z),
        vec3f(inst.cov_a.y, inst.cov_a.w, inst.cov_b.x),
        vec3f(inst.cov_a.z, inst.cov_b.x, inst.cov_b.y),
    );
    let sj0 = s * j0;
    let sj1 = s * j1;
    let a = dot(j0, sj0) + 0.3;
    let b = dot(j0, sj1);
    let cc = dot(j1, sj1) + 0.3;
    let mid = 0.5 * (a + cc);
    let det = a * cc - b * b;
    let disc = sqrt(max(mid * mid - det, 0.0));
    let l1 = mid + disc;
    let l2 = max(mid - disc, 0.1);
    var v1 = vec2f(1.0, 0.0);
    if (abs(b) > 1e-6) {
        v1 = normalize(vec2f(b, l1 - a));
    } else if (cc > a) {
        v1 = vec2f(0.0, 1.0);
    }
    let v2 = vec2f(-v1.y, v1.x);
    let k = CORNERS[vi];
    let r_major = min(3.0 * sqrt(l1), 1600.0);
    let r_minor = min(3.0 * sqrt(l2), 1600.0);
    let off = v1 * (k.x * r_major) + v2 * (k.y * r_minor);
    o.pos = clip + vec4f(off / half_px * w, 0.0, 0.0);
    o.uv = k * 3.0;
    o.opacity = inst.center_opacity.w;
    o.emissive = inst.cov_b.z;
    o.color = inst.color.rgb;
    let to_c = c - u.cam_pos.xyz;
    let dist = length(to_c);
    o.dist_radius = vec2f(dist, inst.color.w);
    // per-splat lighting (constant over its footprint)
    let cos_t = dot(to_c / max(dist, 1e-4), u.sun_dir.xyz);
    let phase = hg4pi(cos_t, inst.cov_b.w);
    let sun_h = clamp(u.sun_dir.y * 4.0, 0.0, 1.0);
    // a thin droplet cloud: normalised HG single scattering toward the sun,
    // a diffuse multiple-scattering floor, capped so a backlit puff glows
    // silver instead of out-shining the sun-lit sand (hg4pi / 4 pi, x 4 pi / 3)
    let single = min(phase / 3.0, 2.2);
    o.light = u.ambient.rgb * 0.9 + u.sun_rad.rgb * (0.24 + 0.76 * single) * sun_h * 0.42;
    return o;
}

@fragment
fn fs(i: VOut) -> @location(0) vec4f {
    let r2 = dot(i.uv, i.uv);
    if (r2 > 9.0) {
        discard;
    }
    var alpha = i.opacity * exp(-0.5 * r2);
    let dist = i.dist_radius.x;
    let radius = max(i.dist_radius.y, 0.05);
    if (u.sun_dir.w > 0.5) {
        let px = vec2i(i.pos.xy);
        let d = textureLoad(scene_depth, px, 0);
        if (d > 0.0) {
            let ndc = vec4f(i.pos.x * u.viewport.z * 2.0 - 1.0, 1.0 - i.pos.y * u.viewport.w * 2.0, d, 1.0);
            let wp = u.inv_view_proj * ndc;
            let scene = length(wp.xyz / wp.w - u.cam_pos.xyz);
            // soft intersection with geometry: fade over the splat's own size
            alpha = alpha * clamp((scene - dist + radius * 0.6) / (radius * 1.2), 0.0, 1.0);
        }
    }
    // fade splats that touch the camera
    alpha = alpha * clamp((dist - 0.4) / 1.6, 0.0, 1.0);
    if (alpha < 0.002) {
        discard;
    }
    let rgb = i.color * i.light * (1.0 - i.emissive) + i.color * i.emissive;
    return vec4f(rgb * alpha, alpha);
}
