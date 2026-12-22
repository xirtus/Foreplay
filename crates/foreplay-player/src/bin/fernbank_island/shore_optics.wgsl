// SPDX-License-Identifier: MPL-2.0
// The opaque receiver pass is shared by water and soft media. As in the
// Triton/Neptune reference, the receiver test uses the actual rendered depth.

@group(2) @binding(0) var shore_color: texture_2d<f32>;
@group(2) @binding(1) var shore_depth: texture_depth_2d;
// Baked Swash-style lace: Gaussian rank G of a hole network, stored as
// (G / 3) * 0.5 + 0.5, 6.4 m tile, +v = run-up direction (shore_foam_lace.rs).
@group(2) @binding(2) var shore_lace: texture_2d<f32>;
@group(2) @binding(3) var shore_lace_sampler: sampler;

const LACE_TILE_M: f32 = 6.4;
const LACE_RANGE: f32 = 3.0;
/// The lace once more, this much smaller, with this share of the thickness.
const LACE_CRUMB_SCALE: f32 = 4.5;
const LACE_CRUMB: f32 = 0.46;
/// Two drift phases carry the lace with the swash current; each lives this long.
const LACE_PHASE_S: f32 = 1.6;

@fragment
fn fs_shore_opaque(in: SkyOut) -> @location(0) vec4<f32> {
    return textureLoad(shore_color, vec2i(in.clip_pos.xy), 0);
}

fn shore_unproject(pixel: vec2f, depth: f32, size: vec2f) -> vec3f {
    let device_xy = (pixel / size * 2.0 - 1.0) * vec2f(1.0, -1.0);
    let p = frame.inv_view_proj * vec4f(device_xy, depth, 1.0);
    return p.xyz / max(0.00001, p.w);
}

struct ShoreReceiver {
    color: vec3f,
    position: vec3f,
    path: f32,
    direct: f32,
}

fn shore_receiver(in: TransVertOut, normal: vec3f, towards_eye: vec3f) -> ShoreReceiver {
    let dims = textureDimensions(shore_color);
    let size = vec2f(dims);
    let at = vec2i(in.clip_pos.xy);
    let base_color = textureLoad(shore_color, at, 0).rgb;
    let base_depth = textureLoad(shore_depth, at, 0);
    let surface = in.world_pos;
    let base = shore_unproject(vec2f(at) + 0.5, base_depth, size);
    let bend = refract(-towards_eye, normal, 1.0 / 1.333);
    let column = max(0.0, in.uv.x);
    let ray_y = max(0.25, -bend.y);
    let vertical = surface.y - base.y;
    let receiver_support = smoothstep(-0.18, 0.045, vertical)
        * select(1.0, 0.0, base_depth >= 0.999997);
    let trace_depth = mix(column, clamp(vertical, 0.0, column * 1.20 + 0.038), receiver_support);
    let trace_distance = trace_depth / ray_y;
    let guess = surface + bend * trace_distance;
    let hit = frame.view_proj * vec4f(guess, 1.0);
    let projected = (hit.xy / max(0.01, hit.w) * vec2f(0.5, -0.5) + 0.5) * size;
    let reach = clamp(size.y * (0.008 + 0.039 * smoothstep(0.025, 1.12, trace_depth)), 3.0, 62.0);
    let screen_delta = projected - in.clip_pos.xy;
    let xy = in.clip_pos.xy + screen_delta * min(1.0, reach / max(0.001, length(screen_delta)));
    let edge = min(min(xy.x, xy.y), min(size.x - xy.x, size.y - xy.y));
    let trace_support = receiver_support * smoothstep(0.0, 0.05, hit.w)
        * smoothstep(0.25, 5.0, edge) * smoothstep(0.007, 0.078, trace_depth);

    // Four texel centers with independent depth weights. A foreground rock
    // contributes no color through its silhouette, while a continuous bed
    // yields exactly bilinear filtering as the refracted point moves.
    let anchor = floor(xy - 0.5);
    let subpixel = xy - 0.5 - anchor;
    let limit = vec2i(dims) - vec2i(1);
    let eye = frame.camera_pos.xyz;
    let water_range = distance(eye, surface);
    var weight = 0.0;
    var sample_color = vec3f(0.0);
    var sample_position = vec3f(0.0);
    for (var j = 0; j < 4; j += 1) {
        let corner = vec2i(j % 2, j / 2);
        let pixel = clamp(vec2i(anchor) + corner, vec2i(0), limit);
        let fraction = mix(vec2f(1.0) - subpixel, subpixel, vec2f(corner));
        let tap_depth = textureLoad(shore_depth, pixel, 0);
        if tap_depth < 0.999997 {
            let tap = shore_unproject(vec2f(pixel) + 0.5, tap_depth, size);
            let separation = distance(eye, tap) - water_range;
            let submerged = smoothstep(-0.027, 0.061, surface.y - tap.y);
            let behind = smoothstep(-0.016, 0.052, separation);
            let vertical_match = 1.0 - smoothstep(0.055 + trace_depth * 0.26,
                0.30 + trace_depth * 0.39, abs(tap.y - base.y));
            let spatial_match = 1.0 - smoothstep(0.28 + trace_distance * 0.21,
                1.00 + trace_distance * 1.10, distance(tap, guess));
            let contribution = fraction.x * fraction.y * behind * submerged
                * vertical_match * spatial_match;
            weight += contribution;
            sample_color += contribution * textureLoad(shore_color, pixel, 0).rgb;
            sample_position += contribution * tap;
        }
    }
    // Keep the undistorted receiver when depth agreement falls away. Using
    // the unnormalized support for the blend avoids a sharp tap switch.
    let refracted = trace_support * smoothstep(0.012, 0.75, weight);
    let inverse_weight = 1.0 / max(0.0001, weight);
    let color = mix(base_color, sample_color * inverse_weight, refracted);
    let sample_pos = mix(base, sample_position * inverse_weight, refracted);
    let visible_path = min(length(sample_pos - surface), trace_distance * 1.34 + 0.044);
    let path_m = min(11.0, mix(trace_distance, visible_path, receiver_support * 0.78));
    let bed = mix(guess, sample_pos, receiver_support);
    return ShoreReceiver(color, bed, path_m, receiver_support);
}

/// Slow bend of the lace coordinates so the 6.4 m tile never lines up.
fn shore_lace_warp(p: vec2f) -> vec2f {
    let a = sin(p.yx * vec2f(0.83, 0.71) + vec2f(1.3, 4.1));
    let b = sin(p.yx * vec2f(0.37, 0.43) + a * 0.8 + vec2f(2.7, 0.4));
    return vec2f(a.x * 0.13 + b.x * 0.34, a.y * 0.15 + b.y * 0.31);
}

fn shore_lace_tap(p: vec2f, gx: vec2f, gy: vec2f) -> f32 {
    let main = textureSampleGrad(shore_lace, shore_lace_sampler, p / LACE_TILE_M,
        gx / LACE_TILE_M, gy / LACE_TILE_M).r;
    let fc = LACE_CRUMB_SCALE / LACE_TILE_M;
    let crumb = textureSampleGrad(shore_lace, shore_lace_sampler, p * fc + 0.71,
        gx * fc, gy * fc).r;
    let g_main = (main * 2.0 - 1.0) * LACE_RANGE;
    let g_crumb = (crumb * 2.0 - 1.0) * LACE_RANGE;
    return sqrt(1.0 - LACE_CRUMB * LACE_CRUMB) * g_main + LACE_CRUMB * g_crumb;
}

/// Lace rank G (about normal, mean 0) carried by `current` (m/s) in two
/// overlapping drift phases. Squared-sum weights keep the spread at 1, so
/// thresholds keep meaning "share of area" through every phase change.
fn shore_lace_g(xz: vec2f, current: vec2f, t: f32) -> f32 {
    let gx = dpdx(xz);
    let gy = dpdy(xz);
    let phase = t / LACE_PHASE_S;
    let a = fract(phase);
    let b = fract(phase + 0.5);
    let wa = 1.0 - abs(2.0 * a - 1.0);
    let wb = 1.0 - abs(2.0 * b - 1.0);
    let travel = current * LACE_PHASE_S;
    let pa = xz - travel * a + 3.7 * fract(floor(phase) * 0.618034) * vec2f(1.0, 1.7);
    let pb = xz - travel * b + 5.3 * fract(floor(phase + 0.5) * 0.414214) * vec2f(1.3, 0.9) + 2.9;
    let ga = shore_lace_tap(pa + shore_lace_warp(pa), gx, gy);
    let gb = shore_lace_tap(pb + shore_lace_warp(pb), gx, gy);
    return (ga * wa + gb * wb) / max(0.001, sqrt(wa * wa + wb * wb));
}

fn shade_shore_water(in: TransVertOut) -> vec4f {
    let depth = max(0.0, in.uv.x);
    let wp = in.world_pos;
    let t = frame.camera_pos.w;
    let sun = frame.sun_dir.xyz;
    let storm = frame.sun_dir.w;
    let v = safe_normalize(frame.camera_pos.xyz - wp);
    // The swash is an upward-facing heightfield. At a low viewing angle a
    // triangle can turn edge-on, but its optical medium and normal do not
    // reverse. Flipping here colors adjacent pieces of one wave differently.
    let n0 = safe_normalize(in.normal);
    let micro = ocean_wave_normal(wp.xz * 1.35, t, storm, vec3f(0.0, 1.0, 0.0));
    let ripple_fade = 1.0 - smoothstep(0.018, 0.54, max(length(dpdx(wp.xz)), length(dpdy(wp.xz))));
    let amplitude = mix(0.22, 0.56, smoothstep(0.05, 2.4, depth)) * ripple_fade;
    let tilted = safe_normalize(n0 + vec3f(micro.x, 0.0, micro.z) * amplitude);
    // An interpolated normal can turn away from the eye on a steep bore face.
    // Such a facet would reflect as a full mirror (dark blue slivers), so
    // bend it back to a grazing but visible slope.
    let n = safe_normalize(tilted + v * max(0.0, 0.10 - dot(tilted, v)));
    // Keep the reflective slope on steep crests. The refracted ray uses the
    // underlying smooth medium direction near the wet/dry boundary.
    let medium_n = safe_normalize(mix(vec3f(0.0, 1.0, 0.0), n, 0.67));
    let receiver = shore_receiver(in, medium_n, v);
    // Linear absorption per metre, fitted to the depth colours in Swash's
    // look-targets (orange-brown at 5 cm, green at 15 cm, blue-green at
    // 40 cm). The receiver is display encoded, so attenuate it in linear
    // light: x^2.2 * exp(-a d), encoded again, is x * exp(-a d / 2.2).
    let absorb = vec3f(1.25, 0.50, 0.42);
    let beam = exp(-receiver.path * absorb / 2.2);
    let surface_length = smoothstep(0.027, 0.29, receiver.path);
    let fresnel = 0.0204 + 0.9796 * pow(1.0 - max(dot(n, v), 0.002), 5.0)
        * mix(1.0, surface_length, receiver.direct);
    let ndotl = max(dot(n, sun), 0.0);
    let shadow = sample_shadow_pcf(receiver.position, vec3f(0.0, 1.0, 0.0), max(sun.y, 0.0));

    // Depth-addressed caustic focus. The two scales diffuse with depth and
    // fade with the pixel footprint. No caustic energy is painted onto air
    // or onto dry foreground selected by a rejected refraction tap.
    let bed_xz = receiver.position.xz - sun.xz * (wp.y - receiver.position.y) / max(0.24, sun.y);
    let focused = caustic_pattern(bed_xz * 0.71, t * 0.77);
    let secondary = caustic_pattern(bed_xz * 1.16 + 3.8, -t * 0.63);
    let detail = 1.0 - smoothstep(0.055, 0.34, max(length(dpdx(bed_xz)), length(dpdy(bed_xz))));
    let caustics = (focused * 0.60 + secondary * 0.20) * detail * shadow
        * smoothstep(0.035, 0.31, receiver.path) * exp(-0.68 * receiver.path)
        * receiver.direct * (1.0 - 0.84 * storm);
    let transmission = receiver.color * (1.0 + caustics * 0.92) * beam * (1.0 - fresnel);

    let sky = evaluate_sky(reflect(-v, n));
    let half_vector = safe_normalize(v + sun);
    let half_cos = max(dot(n, half_vector), 0.0);
    let sparkle = (pow(half_cos, 240.0) * 2.60 + pow(half_cos, 64.0) * 0.24)
        * shadow * (1.0 - storm * 0.77) * frame.sun_color.rgb;
    let scatter = vec3f(0.022, 0.060, 0.076) * (1.0 - beam) * (0.69 + ndotl * 0.40);
    let forward = pow(max(dot(v, -sun), 0.0), 4.0);
    let lit = sky * (fresnel * 0.56) + scatter + sparkle;
    let clear_water = transmission + agx_tonemap(lit) * (0.54 + fresnel * 0.46);

    // Foam after Zicore/swash (MIT): one continuous thickness T decides the
    // look. T compares the simulated density with a baked, rank-equalised
    // lace of holes (foam.wgsl `foam_pattern`/`foam_profile`), so the density
    // sets the share of area that is foam and the lace decides where: holes
    // of every size open, threads and knots survive, thick foam leads the
    // run-up with a crisp edge. The lace drifts with the swash current in
    // two overlapping phases so it never smears.
    let velocity_z = (in.uv.y - 0.5) / 0.22;
    // Velocity varies vertex to vertex; carrying the lace the full distance
    // would shear it into chevrons, so the drift follows the swash gently.
    let current = vec2f(-0.05, clamp(velocity_z, -1.5, 1.5) * 0.04 - 0.07);
    let density = clamp(in.foam, 0.0, 1.0);
    let lace_g = shore_lace_g(wp.xz, current, t);
    let lacing = mix(1.12, 1.0, smoothstep(0.004, 0.05, depth));
    // Neptune foam density 0..1 -> Swash bulk amount: 0.5 leaves about half
    // of the area open water between the lace threads.
    let D = max(density * 0.55, 1e-4);
    let k = 1.0 / (1.0 + 0.22 * D);
    let amount = D * k;
    let mean_t = 1.25 * amount - 0.12 + 0.3 * log(D / (D + 0.15));
    let spread_t = 0.28 + 0.32 * amount * lacing;
    let T = mean_t - spread_t * lace_g;
    let aa = clamp(fwidth(T), 0.002, 0.6);
    // Closed fine foam (white), and the two-flux reflectance of a thin layer.
    let fine = smoothstep(0.25 - aa, 0.95 + aa, T);
    let tau = 3.2 * max(T - 0.25, 0.0);
    let scatter_cover = min(1.0, 1.2 * tau / (1.0 + tau));
    // Below the closed raft: single bubbles and clusters, each with its own
    // threshold, read at this scale as a grainy veil inside the lace.
    let grain = noise2(wp.xz * 61.0 + lace_g * 3.1);
    let bubbles = smoothstep(-0.02 - aa, 0.5 + aa, T) * smoothstep(0.30, 0.78, grain + 0.35 * T);
    let veil = bubbles * 0.42 * (1.0 - fine);
    // A thin bright lip where the run-up front meets dry sand.
    let depth_edge = 1.0 - smoothstep(0.012, 0.09, depth);
    let lip = depth_edge * smoothstep(0.12, 0.45, density) * smoothstep(-0.35, 0.2, T) * 0.55;
    let cover = clamp(max(max(scatter_cover, veil), lip), 0.0, 0.97);
    let tone = 0.80 + 0.20 * smoothstep(0.2, 1.4, T);
    let white = agx_tonemap(vec3f(1.52, 1.56, 1.52)
        * (0.52 + 0.30 * ndotl + 0.36 * forward) * tone);
    let contact_m = 0.030 + 0.039 * noise2(wp.xz * 2.9);
    let wet_edge = smoothstep(0.003, contact_m + min(fwidth(in.uv.x), 0.046), depth);
    return vec4f(mix(clear_water, white, cover), wet_edge);
}

@fragment
fn fs_shore_translucent(in: TransVertOut, @builtin(front_facing) facing: bool) -> @location(0) vec4f {
    if in.kind == 5u {
        return shade_shore_water(in);
    }
    if in.kind == 15u {
        let eye = frame.camera_pos.xyz;
        let depth = textureLoad(shore_depth, vec2i(in.clip_pos.xy), 0);
        var opaque_end = 10000.0;
        if depth < 0.999997 {
            let size = vec2f(textureDimensions(shore_depth));
            opaque_end = distance(eye, shore_unproject(in.clip_pos.xy, depth, size));
        }
        let fire = shore_hearth_volume(
            in.uv, in.world_pos, in.normal, eye, frame.camera_pos.w, in.foam, opaque_end);
        return vec4f(agx_tonemap(fire.rgb), fire.a);
    }
    var color = shade_translucent(in, facing);
    // Let mist and smoke fade into nearby opaque geometry instead of forming
    // a hard billboard intersection against a boulder or a hearth stone.
    if in.kind == 6u || in.kind == 9u || in.kind == 12u {
        let dims = vec2f(textureDimensions(shore_depth));
        let depth = textureLoad(shore_depth, vec2i(in.clip_pos.xy), 0);
        if depth < 0.999997 {
            let scene = shore_unproject(in.clip_pos.xy, depth, dims);
            let separation = length(scene - frame.camera_pos.xyz) - distance(in.world_pos, frame.camera_pos.xyz);
            color.a *= smoothstep(0.014, 0.40, separation);
        }
    }
    return color;
}
