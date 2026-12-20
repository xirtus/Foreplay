// SPDX-License-Identifier: MPL-2.0
// Texture-free, footprint-filtered MatSynth rock shading for the hardware player.
struct LiveRockSplat {
    center_strength: vec4<f32>,
    inverse_sigma_channel: vec4<f32>,
};

struct LiveRock {
    base_grain: vec4<f32>,
    bedding: vec4<f32>,
    field: vec4<f32>,
    optics: vec4<f32>,
    relief: vec4<f32>,
    splats: array<LiveRockSplat, 4>,
};

fn rock_splat_attributes(rock: LiveRock, position_m: vec3<f32>, attributes: vec4<f32>) -> vec4<f32> {
    var blended = attributes;
    for (var index = 0u; index < 4u; index++) {
        let splat = rock.splats[index];
        if splat.center_strength.w > 0.0 {
            let delta = (position_m - splat.center_strength.xyz) * splat.inverse_sigma_channel.xyz;
            let weight = splat.center_strength.w * exp(-0.5 * dot(delta, delta));
            let channel = u32(splat.inverse_sigma_channel.w);
            blended[channel] += (1.0 - blended[channel]) * weight;
        }
    }
    return blended;
}

struct LiveRockSurface {
    albedo: vec3<f32>,
    roughness: f32,
    gradient: vec3<f32>,
    ao: f32,
};

fn rock_unpack(value: u32) -> vec4<f32> {
    return vec4<f32>(unpack4x8unorm(value));
}

fn rock_hash(cell: vec3<i32>, seed: u32) -> f32 {
    let p = bitcast<vec3<u32>>(cell);
    var n = seed ^ (p.x * 0x8da6b343u) ^ (p.y * 0xd8163841u) ^ (p.z * 0xcb1ab31fu);
    n = (n ^ (n >> 16u)) * 0x7feb352du;
    n = (n ^ (n >> 15u)) * 0x846ca68bu;
    return f32((n ^ (n >> 16u)) >> 8u) * (1.0 / 16777215.0);
}

fn rock_lattice(position: vec3<f32>, seed: u32) -> vec4<f32> {
    let q = fract(position);
    let b = q * q * q * (q * (q * 6.0 - 15.0) + 10.0);
    let db = 30.0 * q * q * (q - 1.0) * (q - 1.0);
    let i = vec3<i32>(floor(position));
    let v0 = vec4<f32>(rock_hash(i, seed), rock_hash(i + vec3<i32>(0, 1, 0), seed),
        rock_hash(i + vec3<i32>(0, 0, 1), seed), rock_hash(i + vec3<i32>(0, 1, 1), seed));
    let v1 = vec4<f32>(rock_hash(i + vec3<i32>(1, 0, 0), seed), rock_hash(i + vec3<i32>(1, 1, 0), seed),
        rock_hash(i + vec3<i32>(1, 0, 1), seed), rock_hash(i + vec3<i32>(1, 1, 1), seed));
    let x = mix(v0, v1, b.x);
    let y = mix(x.xz, x.yw, b.y);
    let vx = v1 - v0;
    let xy = mix(vx.xz, vx.yw, b.y);
    let derivative = vec3<f32>(mix(xy.x, xy.y, b.z), mix(x.y - x.x, x.w - x.z, b.z), y.y - y.x) * db;
    return vec4<f32>(mix(y.x, y.y, b.z), derivative);
}

fn rock_band(position: vec3<f32>, pitch: f32, footprint: f32, seed: u32) -> vec4<f32> {
    let weight = 1.0 - smoothstep(0.34, 0.92, footprint / pitch);
    if weight <= 0.0 {
        return vec4<f32>(0.5, 0.0, 0.0, 0.0);
    }
    let band = rock_lattice(position / pitch, seed);
    return vec4<f32>(mix(0.5, band.x, weight), band.yzw * (weight / pitch));
}

fn rock_warp(vector: vec3<f32>, bedding: vec4<f32>) -> vec3<f32> {
    return vector + bedding.xyz * (dot(vector, bedding.xyz) * bedding.w);
}

fn rock_surface(rock: LiveRock, position: vec3<f32>, footprint: f32,
                a: vec4<f32>, b: vec4<f32>, coating: vec3<f32>, rough: f32) -> LiveRockSurface {
    let seed = u32(rock.field.w);
    let pitch = rock.base_grain.w;
    let p = rock_warp(position, rock.bedding);
    let fine = rock_band(p, pitch, footprint, seed ^ 1u);
    let pockets = rock_band(p, pitch * 2.9, footprint, seed ^ 2u);
    let grain = fine.x;
    let mottle = rock_band(p, pitch * 20.0, footprint, seed ^ 3u).x;
    let stain = rock_band(p, pitch * 64.0, footprint, seed ^ 4u).x;
    let wet = b.y;
    let hollows = 1.0 - a.w;
    let dust = a.z * (1.0 - wet) * b.x;
    let pit = max(0.42 - pockets.x, 0.0);
    let raw = (fine.yzw * 0.45 + pockets.yzw * (8.0 * pit)) * (1.0 - b.z * 0.6);
    let gradient = raw + rock.bedding.xyz * (dot(raw, rock.bedding.xyz) * rock.bedding.w);
    let base = rock.base_grain.xyz;
    if rock.optics.x > 0.0 {
        let frost = clamp((grain * 0.55 + b.z * 0.30 + hollows * 0.15) * rock.optics.y, 0.0, 1.0);
        return LiveRockSurface(mix(base, vec3<f32>(0.87), frost * 0.42),
            clamp(rough + frost * 0.32, 0.04, 1.0), gradient * pitch * frost * 0.10, 1.0);
    }

    let bed = (a.y - 0.5) * (0.05 + rock.bedding.w * 0.16);
    let tone = 0.72 + bed + 0.15 * a.x + rock.optics.z * grain + 0.26 * mottle + 0.08 * (1.0 - b.x);
    let patina = max((stain - 0.42) * 0.8 + (mottle - 0.5) * 0.20, 0.0) * b.x * (1.0 - wet * 0.35);
    let bed_color = mix(base, base * vec3<f32>(0.93, 0.78, 0.62), (1.0 - a.y) * rock.optics.w);
    let oxide = base * vec3<f32>(1.26, 0.86, 0.51);
    var color = mix(mix(bed_color, oxide, patina) * (tone * (1.0 - pit * 0.66)),
        vec3<f32>(0.40, 0.36, 0.29), dust * 0.25) * (1.0 - 0.28 * wet);
    color = mix(color, vec3<f32>(0.46, 0.17, 0.065) * (0.77 + mottle * 0.4), coating.x * 0.75);
    color = mix(color, vec3<f32>(0.22, 0.29, 0.08) * (0.55 + mottle * 0.7), coating.y * (0.55 + pockets.x * 0.4));
    color = mix(color, vec3<f32>(0.71, 0.68, 0.59), coating.z * (0.25 + grain * 0.52));
    var normal_gradient = gradient * pitch * rough * select(0.55, 0.45, rock.bedding.w > 0.0);
    var occlusion = a.w;
    if rock.relief.x > 0.0 {
        let strength = min(1.0, rock.relief.x * 5.0);
        let weather = rock_band(position, 0.88, footprint, seed ^ 0x331u);
        let breaks = rock_band(p, 0.29, footprint, seed ^ 0x417u);
        let grain_edge = rock_band(p, 0.072, footprint, seed ^ 0x83u);
        let rock_height = dot(position, rock.bedding.xyz) + (weather.x - 0.5) * 0.18;
        let phase_scale = 6.2831853 / max(rock.relief.y, 0.075);
        let phase = rock_height * phase_scale;
        let band_weight = (1.0 - smoothstep(0.11, 0.40, footprint / rock.relief.y))
            * select(0.05, 1.0, rock.bedding.w > 0.0);
        let seam = pow(0.5 + 0.5 * sin(phase), 5.0);
        let edge = 2.5 * cos(phase) * pow(0.5 + 0.5 * sin(phase), 4.0) * phase_scale;
        let recess = max(0.57 - breaks.x, 0.0);
        let joints = recess * recess * 3.1;
        let bed_gradient = (rock.bedding.xyz + weather.yzw * 0.18) * edge * band_weight;
        let warped = breaks.yzw * (0.013 + recess * 0.13) + grain_edge.yzw * 0.009;
        normal_gradient += strength * (weather.yzw * 0.019 + rock_warp(warped, rock.bedding) - bed_gradient * 0.0045);

        let mineral_phase = dot(position, vec3<f32>(4.9, -2.7, 5.2)) + 4.1 * weather.x + 1.6 * breaks.x;
        let mineral_seam = (1.0 - smoothstep(0.045, 0.24, abs(sin(mineral_phase))))
            * smoothstep(0.44, 0.81, weather.x * 0.67 + breaks.x * 0.33)
            * (1.0 - smoothstep(0.012, 0.069, footprint));
        let contrast = 0.73 + weather.x * 0.35 + breaks.x * 0.37 - seam * band_weight * 0.29 - joints * 0.50;
        color *= mix(1.0, contrast, strength);
        color *= mix(vec3<f32>(1.0), vec3<f32>(0.79, 0.68, 0.56), strength * (1.0 - weather.x) * 0.64);
        color = mix(color, color * vec3<f32>(1.37, 1.26, 1.13), mineral_seam * strength);
        occlusion *= 1.0 - strength * (0.16 * seam * band_weight + 0.24 * joints);
    }
    return LiveRockSurface(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)),
        clamp(rough + pit * 0.16 + (grain - 0.5) * 0.12 + dust * 0.10 - wet * 0.28 + coating.z * 0.14 + coating.y * 0.09, 0.04, 1.0),
        normal_gradient, occlusion);
}

// Surface gradient in world space from material-height derivatives. Bounded at
// silhouettes and grazing angles to avoid normal flips and coarse-LOD shimmer.
fn rock_bump(normal: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>, hx: f32, hy: f32) -> vec3<f32> {
    let rx = cross(dy, normal);
    let ry = cross(normal, dx);
    let det = dot(dx, rx);
    let gradient = (rx * hx + ry * hy) * sign(det) / max(abs(det), 1e-8);
    return normalize(normal - gradient / max(1.0, length(gradient) * 1.6));
}
