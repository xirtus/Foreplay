// SPDX-License-Identifier: MPL-2.0
// The opaque receiver pass is shared by water and soft media. As in the
// Triton/Neptune reference, the receiver test uses the actual rendered depth.

@group(2) @binding(0) var shore_color: texture_2d<f32>;
@group(2) @binding(1) var shore_depth: texture_depth_2d;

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
    let n = safe_normalize(n0 + vec3f(micro.x, 0.0, micro.z) * amplitude);
    // Keep the reflective slope on steep crests. The refracted ray uses the
    // underlying smooth medium direction near the wet/dry boundary.
    let medium_n = safe_normalize(mix(vec3f(0.0, 1.0, 0.0), n, 0.67));
    let receiver = shore_receiver(in, medium_n, v);
    let beam = exp(-receiver.path * vec3f(0.58, 0.206, 0.156));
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
    let scatter = vec3f(0.012, 0.175, 0.165) * (1.0 - beam) * (0.69 + ndotl * 0.40);
    let forward = pow(max(dot(v, -sun), 0.0), 4.0);
    let lit = sky * (fresnel * 0.56) + scatter + sparkle;
    let clear_water = transmission + agx_tonemap(lit) * (0.54 + fresnel * 0.46);

    // Neptune already transports density and the swash edge. Advect the
    // fine detail with continuous world-space phase. Multiplying each
    // triangle's velocity by elapsed time tears apart the pattern.
    let foam_at = wp.xz + vec2f(-0.059, -0.076) * t;
    let density = clamp(in.foam, 0.0, 1.0);
    // Irregular, domain-warped break-up instead of one evenly-gridded
    // swash_lace web. Two rotated, stretched cell lattices and a fbm drift
    // warp break the square repeat; foam density gates how much lace/froth
    // can appear, so the pattern never invents foam where the field is zero.
    let broad = vec2f(fbm2(foam_at * 0.32 + vec2f(4.1, 1.7)),
        fbm2(foam_at.yx * 0.39 + 19.3)) - 0.5;
    let curl = vec2f(fbm2(foam_at * 1.13 + broad * 2.6) - 0.5,
        fbm2(foam_at.yx * 1.31 + 7.4) - 0.5);
    let drift = foam_at + broad * 2.9 + curl * (0.55 + 0.55 * density);
    let cell_a = drift * vec2f(1.57, 1.12) + curl * 1.9;
    let cell_b = mat2x2<f32>(0.82, -0.57, 0.57, 0.82) * drift * vec2f(2.23, 1.61)
        + vec2f(curl.y, curl.x) * 1.4 + vec2f(13.7, 5.1);
    let thread = min(swash_lace(cell_a) * (0.65 + 0.55 * broad.x + 0.35 * broad.y),
        swash_lace(cell_b) * (0.74 + 0.34 * curl.x - 0.30 * curl.y));
    let patches = fbm2(drift * 0.71 + vec2f(2.3, 11.0)) * 0.76
        + noise2(drift * 3.7 + curl * 5.1) * 0.24;
    let fibrils = noise2(drift * 3.36 + curl * 6.8);
    let bubble_tone = smoothstep(0.26, 0.74, fibrils);
    let width = clamp(fwidth(thread), 0.008, 0.14);
    let voids = smoothstep(0.24, 0.64, fbm2(foam_at * vec2f(0.43, 0.57) + 7.8));
    let density_gate = smoothstep(0.02, 0.26, density);
    let lace = (1.0 - smoothstep(0.035, 0.105 + width * 0.60 + 0.07 * patches, thread))
        * density_gate;
    // Froth is a high-density response only: sparse film stays as thin lace.
    let froth = smoothstep(0.50, 0.76, patches + 0.06 * bubble_tone)
        * smoothstep(0.34, 0.82, density);
    let broken_film = max(lace * (0.18 + 0.66 * voids), froth * (0.46 + 0.54 * voids));
    let depth_edge = 1.0 - smoothstep(0.022, 0.17, depth);
    let lip_cover = depth_edge * smoothstep(0.10, 0.42, density) * (0.22 + 0.46 * froth);
    let whitewater = smoothstep(0.50, 0.90, density) * (0.40 + 0.44 * froth);
    let film = mix(broken_film, 0.44, 1.0 - ripple_fade);
    let body_cover = density * (0.14 + film * 0.90) + whitewater * 0.44;
    let cover = clamp(max(body_cover, lip_cover), 0.0, 0.98);
    let white = agx_tonemap(vec3f(1.58, 1.64, 1.58)
        * (0.56 + 0.30 * ndotl + 0.38 * forward) * (0.72 + 0.28 * fibrils));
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
