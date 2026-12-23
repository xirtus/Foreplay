// SPDX-License-Identifier: MPL-2.0
// World-space procedural fire with opaque-depth-clipped light transport.
// Original Foreplay shader. Study references for the separation of sourcing,
// reaction lifetime, disturbance, and emission from temperature/density:
// https://www.sidefx.com/docs/houdini/pyro/flames.html
// https://www.sidefx.com/docs/houdini/nodes/dop/pyrosolver_sparse.html
// https://www.sidefx.com/docs/houdini/pyro/shading.html
// https://github.com/georgevibing/raysynapse/blob/a3bb729c42f39a0dd704e712da84103c1ebdff1e/docs/pyro.md
// https://www-graphics.stanford.edu/papers/fire-sg02/
// The source sheets, velocity-style warp, and temperature ramp are procedural
// approximations. No Houdini assets or simulation code were imported.

fn hearth_hash(p: vec2f) -> f32 {
    let h = fract(vec3f(p.xyx) * vec3f(0.1031, 0.1013, 0.0973));
    let q = h + dot(h, h.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}

fn hearth_noise(p: vec2f) -> f32 {
    let cell = floor(p);
    let t = fract(p);
    let ease = t * t * (vec2f(3.0) - 2.0 * t);
    let left = mix(hearth_hash(cell), hearth_hash(cell + vec2f(0.0, 1.0)), ease.y);
    let right = mix(hearth_hash(cell + vec2f(1.0, 0.0)),
                    hearth_hash(cell + vec2f(1.0, 1.0)), ease.y);
    return mix(left, right, ease.x);
}

fn hearth_hash3(cell: vec3f) -> f32 {
    let h = fract(cell * vec3f(0.1031, 0.1030, 0.0973));
    let q = h + dot(h, h.yxz + 33.33);
    return fract((q.x + q.y) * q.z);
}

fn hearth_noise3(p: vec3f) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let z0y0 = mix(hearth_hash3(i), hearth_hash3(i + vec3f(1, 0, 0)), u.x);
    let z0y1 = mix(hearth_hash3(i + vec3f(0, 1, 0)), hearth_hash3(i + vec3f(1, 1, 0)), u.x);
    let z1y0 = mix(hearth_hash3(i + vec3f(0, 0, 1)), hearth_hash3(i + vec3f(1, 0, 1)), u.x);
    let z1y1 = mix(hearth_hash3(i + vec3f(0, 1, 1)), hearth_hash3(i + vec3f(1, 1, 1)), u.x);
    return mix(mix(z0y0, z0y1, u.y), mix(z1y0, z1y1, u.y), u.z);
}

fn hearth_grain_source(p: vec2f, base: vec2f, tip: vec2f, width: f32, variation: f32) -> f32 {
    let grain = tip - base;
    let along = clamp(dot(p - base, grain) / dot(grain, grain), 0.0, 1.0);
    let off = p - (base + along * grain);
    let crack = 0.57 + 0.43 * pow(abs(sin(along * 10.5 + variation)), 3.0);
    return exp(-dot(off, off) / (width * width)) * crack;
}

struct HearthMedium {
    heat: f32,
    flame: f32,
    soot: f32,
};

// Cross-sections are thick enough to sample and much wider than they are deep.
// A twisting sheet alternates between a narrow edge and a lit inner fold as
// the camera moves, while neighboring sheets leave open pockets of air.
fn hearth_tongue(
    p: vec2f,
    h: f32,
    time_s: f32,
    reach: f32,
    shape: vec3f,
    root: vec2f,
    drift: vec2f,
    noise: vec2f,
) -> vec2f {
    let vertical = h / reach;
    if vertical > 1.17 {
        return vec2f(0.0);
    }
    let sway = smoothstep(0.04, 0.58, h);
    let rise = time_s - h * (0.62 + 0.17 * h);
    let peel = rise * 8.9 + shape.z;
    let tip_motion = vec2f(sin(peel * 0.73), cos(peel * 0.94 + 1.2)) * sway * 0.063;
    let center = root + drift * vertical * (0.76 + vertical * 0.24) + tip_motion
                 + (noise - 0.5) * (0.018 + sway * 0.092);
    let turn = shape.y + sway * (0.59 * sin(peel * 0.66) + 0.31 * sin(peel * 1.29));
    let side = vec2f(cos(turn), sin(turn));
    let normal = vec2f(-side.y, side.x);
    let relative = p - center;
    let along = dot(relative, side);
    let narrow = max(0.08, 1.0 - vertical);
    let width = shape.x * (0.14 + 0.86 * sqrt(narrow)) * (0.83 + 0.17 * noise.x);
    let cross = dot(relative, normal) + sway * (0.016 + 0.034 * narrow) * sin(along * 18.0 + peel);
    let taper = abs(along) / width;
    let thickness = 0.085 * (0.49 + 0.51 * sqrt(narrow)) * (0.77 + 0.38 * noise.y);
    let wall = abs(cross) / thickness;
    let band = 1.0 - smoothstep(0.45, 1.04, wall);
    let side_fade = 1.0 - smoothstep(0.54, 1.0, taper);
    let top = 1.0 - smoothstep(0.68, 1.04, vertical + (noise.x - 0.5) * 0.21);
    let tip_flicker = mix(1.0, smoothstep(0.29, 0.75, noise.x + 0.18 * noise.y), sway * 0.64);
    let flame = band * side_fade * top * tip_flicker;
    let hot_fold = (1.0 - smoothstep(0.28, 0.82, wall))
                   * (1.0 - smoothstep(0.32, 0.83, taper))
                   * (1.0 - smoothstep(0.41, 0.93, vertical));
    return vec2f(flame, hot_fold);
}

fn hearth_medium(p: vec3f, time_s: f32, burn: f32, coal: f32, wind: f32) -> HearthMedium {
    let h = max(p.y - 0.19, 0.0);
    let h01 = clamp(h / 1.58, 0.0, 1.0);
    let rise_time = time_s - h * (0.62 + 0.17 * h);
    let stature = 0.27 + 0.73 * sqrt(burn);
    let pulse = 0.55 + 0.28 * sin(time_s * 7.3 + 1.1) + 0.14 * sin(time_s * 12.7 + 0.7);
    let sway = vec2f(
        h * (wind + 0.077 * sin(rise_time * 5.9 + 0.8)),
        h * 0.066 * cos(rise_time * 7.1 + 0.7),
    );
    let shifted = p.xz - sway;
    let envelope = 1.0 - smoothstep(0.62, 0.91, length(shifted * vec2f(0.95, 1.04)));
    if envelope <= 0.0001 {
        return HearthMedium(0.0, 0.0, 0.0);
    }

    let flow_pos = vec3f(shifted.x, h - time_s * 1.48, shifted.y);
    let large = hearth_noise3(flow_pos * vec3f(6.4, 5.0, 5.9));
    let shear = hearth_noise3((flow_pos + vec3f(large * 0.17, 0.0, -large * 0.14))
                              * vec3f(9.1, 12.7, 10.2) + vec3f(4.38, -2.6, 1.45));
    let breakup = vec2f(large, shear);
    let main = hearth_tongue(shifted, h, time_s, stature * (1.16 + 0.41 * pulse),
                             vec3f(0.28, 0.65, 0.4), vec2f(-0.23, -0.15), vec2f(0.14, -0.015), breakup);
    let lick = hearth_tongue(shifted, h, time_s, stature * (0.91 + 0.22 * sin(time_s * 10.1 + 2.02)),
                             vec3f(0.228, -0.13, 4.7), vec2f(0.16, 0.12), vec2f(0.24, 0.12), breakup.yx);
    let front = hearth_tongue(shifted, h, time_s, stature * (0.59 + 0.17 * sin(time_s * 12.4 - 0.40)),
                              vec3f(0.19, 1.36, 8.4), vec2f(-0.088, 0.225), vec2f(-0.27, 0.17), breakup);
    let lee = hearth_tongue(shifted, h, time_s, stature * (0.69 + 0.22 * pulse),
                            vec3f(0.108, 2.40, 11.2), vec2f(0.29, -0.13), vec2f(0.28, 0.035), breakup.yx);
    let sheet = max(max(main.x, lick.x * 0.86), max(front.x * 0.80, lee.x * 0.57));
    let hot_fold = max(max(main.x * main.y, lick.x * lick.y * 0.92), front.x * front.y * 0.73)
                   / max(sheet, 0.002);

    var base = 0.0;
    if h < 0.31 {
        let width = 0.060 + h * 0.17;
        base = max(
            hearth_grain_source(shifted, vec2f(-0.46, -0.16), vec2f(0.47, -0.09), width, 0.40),
            max(hearth_grain_source(shifted, vec2f(-0.35, 0.20), vec2f(0.45, 0.14), width, 1.80),
                hearth_grain_source(shifted, vec2f(-0.23, -0.42), vec2f(0.16, 0.39), width, 3.2)),
        );
        base *= 0.31 * (1.0 - smoothstep(0.10, 0.31, h)) * (0.32 + 0.74 * shear);
    }
    let foot = smoothstep(0.16, 0.25, p.y);
    let flame = burn * foot * envelope * max(base, sheet);
    let wake = 1.0 - smoothstep(0.13, 0.66, length(shifted - vec2f(h * 0.13, 0.0)));
    let soot = coal * wake * envelope * smoothstep(0.57, 1.06, h)
               * (1.0 - smoothstep(1.07, 1.63, h)) * large * (0.12 + 0.21 * (1.0 - sheet));
    let hot = clamp(0.14 + hot_fold * 0.79 + (1.0 - h01) * shear * 0.09, 0.0, 1.0);
    return HearthMedium(hot, flame, soot);
}

fn shore_hearth_volume(uv: vec2f, proxy: vec3f, _face_normal: vec3f, ray_origin: vec3f,
                       time_s: f32, intensity: f32, opaque_end: f32) -> vec4f {
    let center = frame.hearth_light.xyz - vec3f(0.0, 0.44, 0.0);
    let eye = ray_origin - center;
    let ray = normalize(proxy - ray_origin);
    let safe_ray = select(ray, select(vec3f(-0.00001), vec3f(0.00001), ray >= vec3f(0.0)),
                          abs(ray) < vec3f(0.00001));
    // Matches the conservative enclosing sphere in shore_hearth.rs.
    let a = (vec3f(-1.02, 0.10, -0.82) - eye) / safe_ray;
    let b = (vec3f(1.10, 1.88, 0.82) - eye) / safe_ray;
    let lo = min(a, b);
    let hi = max(a, b);
    let start = max(max(lo.x, max(lo.y, lo.z)), 0.0);
    let end = min(min(hi.x, min(hi.y, hi.z)), opaque_end - 0.004);
    if end <= start + 0.002 {
        return vec4f(0.0);
    }

    let burn = clamp(intensity, 0.0, 1.0);
    let coal = clamp(frame.hearth_light.w * 0.41 + max(frame.hearth_light.w - burn * 1.94, 0.0), 0.0, 1.0);
    // UV.x is a constant signed m/s value on kind 15, so opposing gusts bend
    // the plume in opposite directions without translating the timber roots.
    let wind = 0.116 * clamp(uv.x, -3.0, 3.0);
    let step_count = clamp(u32(ceil((end - start) * 19.0)), 16u, 32u);
    let ds = (end - start) / f32(step_count);
    var radiance = vec3f(0.0);
    var transmission = 1.0;
    for (var index = 0u; index < step_count; index += 1u) {
        let p = eye + ray * (start + (f32(index) + 0.5) * ds);
        let field = hearth_medium(p, time_s, burn, coal, wind);
        let extinction = 16.0 * field.flame + 0.46 * field.soot;
        if extinction <= 0.0001 {
            continue;
        }
        let amber = mix(vec3f(1.85, 0.12, 0.003), vec3f(4.9, 1.51, 0.041), field.heat * field.heat);
        let inner = vec3f(1.07, 0.75, 0.102) * smoothstep(0.68, 0.97, field.heat);
        let scatter = vec3f(0.092, 0.078, 0.069) * field.soot;
        let source = (amber + inner) * field.flame * 21.5 + scatter;
        let through = exp(-extinction * ds);
        radiance += transmission * source * (1.0 - through) / extinction;
        transmission *= through;
        if transmission < 0.016 {
            break;
        }
    }
    let opacity = 1.0 - transmission;
    return vec4f(radiance / max(opacity, 0.0001), opacity);
}

fn hearth_vapor(uv: vec2f, wp: vec3f, t: f32, strength: f32, forward_scatter: f32, steam: bool) -> vec4f {
    let q = 2.0 * uv - vec2f(1.0);
    let phase = wp.xz * vec2f(2.7, 2.3) + vec2f(0.19, -0.42) * t;
    let warp = hearth_noise(q * 2.9 + phase);
    let fibers = hearth_noise(q * vec2f(8.5, 5.6) + phase * 2.41 + warp * 1.4);
    let envelope = 1.0 - smoothstep(0.12, 1.0, length(q) + (warp - 0.5) * 0.28);
    let inside = smoothstep(0.18, 0.73, warp * 0.70 + fibers * 0.30);
    let height = wp.y - frame.hearth_light.y + 0.44;
    let flame_exclusion = mix(0.28, 1.0, smoothstep(0.53, 1.15, height));
    let tau = strength * envelope * (0.21 + 0.95 * inside) * (0.86 + 0.2 * fibers)
              * select(flame_exclusion * 0.58, 1.0, steam);
    let soot = mix(vec3f(0.074, 0.076, 0.085), vec3f(0.33, 0.32, 0.29), forward_scatter);
    let mist = mix(vec3f(0.54, 0.66, 0.72), vec3f(1.40, 1.38, 1.22), forward_scatter);
    return vec4f(select(soot, mist, steam), 1.0 - exp(-tau));
}

fn shore_hearth_sample(kind: u32, uv: vec2f, wp: vec3f, time_s: f32, strength: f32,
                       view_dir: vec3f, sun_dir: vec3f) -> vec4f {
    let weight = clamp(strength, 0.0, 1.0);
    if kind == 8u {
        let q = 2.0 * uv - vec2f(1.0);
        let radius = length(q * vec2f(1.0, 0.66));
        let shape = 1.0 - smoothstep(0.18, 0.74, radius);
        let scintillation = hearth_noise(wp.xz * 40.0 + vec2f(7.0, 5.0) * time_s);
        let hot = weight * (0.72 + 0.28 * scintillation);
        let color = mix(vec3f(1.65, 0.16, 0.018), vec3f(8.5, 2.52, 0.29), hot * hot);
        return vec4f(color, (1.0 - exp(-weight * shape * 2.9)) * (1.0 - smoothstep(0.8, 1.0, abs(q.y))));
    }
    let facing = pow(max(dot(-sun_dir, view_dir), 0.0), select(4.0, 5.0, kind == 12u));
    return hearth_vapor(uv, wp, time_s, weight, facing, kind == 12u);
}
