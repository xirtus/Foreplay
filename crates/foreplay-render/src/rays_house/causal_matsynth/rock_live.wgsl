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
    strata: vec4<f32>,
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

// A fast-rise, slow-fall seam preserves the hard lip of a weathered bed.
fn rock_ledge(phase: f32, footprint: f32, pitch: f32) -> vec2<f32> {
    let weight = 1.0 - smoothstep(0.18, 0.58, footprint / pitch);
    let q = fract(phase);
    let lip = smoothstep(0.06, 0.24, q);
    let face = 1.0 - smoothstep(0.37, 0.96, q);
    let up = clamp((q - 0.06) / 0.18, 0.0, 1.0);
    let down = clamp((q - 0.37) / 0.59, 0.0, 1.0);
    let d = 6.0 * up * (1.0 - up) * face / 0.18 - 6.0 * down * (1.0 - down) * lip / 0.59;
    return vec2<f32>(lip * face, d) * weight;
}

// Recessed seam followed by a narrow broken shoulder. The pixel footprint
// broadens the transition and gradually removes it at a distance.
fn rock_rib(phase: f32, footprint: f32, pitch: f32) -> vec3<f32> {
    let pixel = footprint / pitch;
    let keep = 1.0 - smoothstep(0.14, 0.52, pixel);
    let q = fract(phase);
    let shoulder = 0.055 + min(pixel * 0.62, 0.17);
    let rising = clamp((q - 0.065) / shoulder, 0.0, 1.0);
    let falling = clamp((q - 0.32) / 0.64, 0.0, 1.0);
    let seam = 1.0 - smoothstep(0.018, 0.055 + shoulder, min(q, 1.0 - q));
    let crest = smoothstep(0.065, 0.065 + shoulder, q)
        * (1.0 - smoothstep(0.28, 0.72, q));
    let slope = 6.0 * (rising * (1.0 - rising) / shoulder - falling * (1.0 - falling) / 0.64);
    return vec3<f32>(crest, slope, seam) * keep;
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
    if rock.relief.z > 0.0 {
        let amount = min(1.0, rock.relief.z * 6.3);
        let chips = rock_band(position, 0.052, footprint, seed ^ 0x172du);
        if rock.bedding.w > 0.0 {
            // The metre-scale fold also drives the carved ridge profile.
            let cross = position.z * 0.68 - position.x * 0.53;
            let fold = position.x * 0.92 + position.z * 1.25 + sin(cross) * 0.62;
            let fold_axis = vec3<f32>(0.92, 0.0, 1.25)
                + cos(cross) * 0.62 * vec3<f32>(-0.53, 0.0, 0.68);
            let bed_height = dot(position, rock.bedding.xyz) + rock.relief.w * sin(fold);
            let bed_axis = rock.bedding.xyz + rock.relief.w * cos(fold) * fold_axis;
            let pitch_bed = max(0.07, rock.relief.y);
            let broad_pitch = max(0.26, pitch_bed * 2.55);
            let major = rock_ledge(bed_height / broad_pitch, footprint, broad_pitch);
            let narrow = rock_ledge(bed_height / pitch_bed + 0.19, footprint, pitch_bed);
            let shale_dust = rock_band(position, 0.53, footprint, seed ^ 0x2d51u).x;
            let continuous = rock_ledge(bed_height / max(0.055, pitch_bed * 0.56) + 0.27, footprint, pitch_bed * 0.56);
            let ribs = min(1.0, rock.relief.z * 8.9);
            // Quiet the isotropic pits on the layered faces so the nearer
            // bands track across the wall and onto the ceiling.
            normal_gradient *= 0.52;
            normal_gradient -= ribs * bed_axis * (major.y * 0.017 / broad_pitch
                + narrow.y * 0.008 / pitch_bed + continuous.y * 0.002 / max(0.055, pitch_bed * 0.56));
            normal_gradient += chips.yzw * (ribs * 0.0022);
            let laminations = 0.12 * major.x + 0.45 * narrow.x + 0.24 * continuous.x;
            color *= 1.0 + ribs * (laminations + 0.12 * shale_dust - 0.30);
            color *= mix(vec3<f32>(1.0), vec3<f32>(0.79, 0.89, 1.11),
                ribs * clamp(0.64 - narrow.x - 0.26 * major.x, 0.0, 0.60));
            occlusion *= 1.0 - ribs * 0.22 * (1.0 - narrow.x) * major.x;
            if rock.strata.x > 0.0 {
                // The main break follows the same folded horizons as the collider.
                let broad = rock_rib(bed_height / broad_pitch, footprint, broad_pitch);
                let fine = rock_rib(bed_height / pitch_bed + 0.19, footprint, pitch_bed);
                let definition = rock.strata.x * ribs;
                let continuity = 0.72 + 0.28 * shale_dust;
                let seam = broad.z * 0.33 + fine.z * 0.29;
                normal_gradient -= bed_axis * definition * continuity
                    * (broad.y * 0.030 / broad_pitch + fine.y * 0.009 / pitch_bed);
                color *= 1.0 + definition * continuity * (0.28 * broad.x + 0.19 * fine.x - seam);
                occlusion *= 1.0 - definition * seam * 0.36;
            }
        } else {
            let n1 = vec3<f32>(2.16, 0.72, -0.54);
            let n2 = vec3<f32>(-0.62, 1.45, 2.15);
            let kink1 = position.z * 1.18;
            let kink2 = position.x * 0.91 + position.y * 0.84;
            let phase1 = dot(position, n1) + 0.20 * sin(kink1);
            let phase2 = dot(position, n2) + 0.21 * sin(kink2);
            let a = rock_ledge(phase1, footprint, 0.43);
            let b = rock_ledge(phase2, footprint, 0.38);
            let a_axis = n1 + vec3<f32>(0.0, 0.0, 0.236 * cos(kink1));
            let b_axis = n2 + vec3<f32>(0.91, 0.84, 0.0) * (0.21 * cos(kink2));
            let spall = rock_band(position, 0.115, footprint, seed ^ 0x9d15u);
            normal_gradient += amount * (a_axis * a.y * 0.031 + b_axis * b.y * 0.022
                + spall.yzw * 0.012 + chips.yzw * 0.0048);
            let facets = 0.51 * a.x + 0.31 * b.x + 0.18 * spall.x;
            color *= 1.0 + amount * (facets - 0.45) * 0.75;
            occlusion *= 1.0 - amount * (1.0 - facets) * 0.18;
        }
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
