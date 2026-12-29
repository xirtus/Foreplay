// SPDX-License-Identifier: MPL-2.0
// The forest floor: Tessera's plants and litter in Flora's light and seasons. Follows Tessera's
// scatter.wgsl, whose `frame` is its own; Flora's is `flora` here.

@group(3) @binding(0) var<uniform> flora: FloraFrame;
@group(3) @binding(1) var canopy_tex: texture_2d<f32>;
@group(3) @binding(2) var lin: sampler;
@group(3) @binding(3) var shadow_tex: texture_depth_2d_array;
@group(3) @binding(4) var shadow_cmp: sampler_comparison;

struct GBufferOut {
    @location(0) hdr: vec4<f32>,
    @location(1) aux: vec4<f32>,
};

// How far autumn has got: green, then russet, and pressed brown under the snow.
fn autumn() -> f32 {
    return smoothstep(0.52, 0.75, flora.season.x) * (1.0 - smoothstep(0.985, 1.0, flora.season.x));
}

// Rock from here on; the number above it is the lithology.
const ROCK: u32 = 100u;

fn rock_colour(s: ScatterSurface) -> vec4<f32> {
    let cam = frame.cam_pos_proj_scale;
    let w = s.world_pos;
    let cover = canopy_at(w);
    let k = rock_look(RockAt(w, s.normal, vec3f(0.0, 1.0, 0.0), s.local_pos.y * s.scale, s.uv.x, s.uv.y, s.aux,
        s.material - ROCK, s.seed & 1023u, distance(w, cam.xyz) / cam.w, 0.60 - 0.25 * cover,
        clamp(0.12 + 0.75 * cover + 0.15 * wetness(), 0.0, 1.0), vec3f(0.050, 0.032, 0.018)));
    scatter_normal = k.normal;
    // autumn leaves caught on the ledges
    let caught = flora.terrain.w * cover * smoothstep(0.55, 0.85, s.normal.y) * smoothstep(0.50, 0.62, vnoise(w.xz * 9.0));
    let leaf = mix(vec3<f32>(0.36, 0.13, 0.03), vec3<f32>(0.42, 0.29, 0.05), hash21(floor(w.xz * 13.0)));
    return vec4<f32>(mix(k.albedo * mix(0.45, 0.88, s.aux), leaf * 0.6, caught * 0.8), 0.95 * s.aux * s.aux);
}

fn floor_colour(s: ScatterSurface) -> vec4<f32> {
    if (s.material >= ROCK) { return rock_colour(s); }
    // single yellow ferns are for autumn, below
    var plant = s;
    plant.a = select(s.a, min(s.a, 0.9), s.material == 5u);
    let c = undergrowth_colour(plant);
    let r = h1(s.seed ^ 77u);
    switch s.material {
        case 1u: { return vec4<f32>(c.rgb * 1.15, 0.38 + 0.62 * s.aux); }
        case 2u: {                                             // last year's leaves are brown, new ones bright
            let old = c.rgb * vec3<f32>(0.52, 0.52, 0.56);
            return vec4<f32>(mix(c.rgb * 0.95, old, step(flora.terrain.w * 0.85, r)), c.a);
        }
        case 5u: {                                             // bracken turns, one plant after the other
            let turn = clamp(autumn() * 1.5 - r * 0.5, 0.0, 1.0);
            let rust = mix(vec3<f32>(0.33, 0.20, 0.045), vec3<f32>(0.19, 0.085, 0.024), r);
            return vec4<f32>(mix(c.rgb, rust * (0.5 + 0.7 * s.aux), turn), c.a);
        }
        case 6u: { return vec4<f32>(mix(c.rgb, vec3<f32>(0.17, 0.13, 0.03), autumn() * 0.6), c.a); }
        case 7u: {                                             // grass: straw at the tips, all of it later
            let straw = mix(vec3<f32>(0.30, 0.25, 0.11), vec3<f32>(0.21, 0.17, 0.075), r);
            let dry = clamp(smoothstep(0.55, 1.0, s.aux) * 0.25 + autumn() * (0.45 + 0.5 * r), 0.0, 1.0);
            return vec4<f32>(mix(c.rgb * vec3<f32>(0.92, 0.86, 1.0), straw, dry), c.a);
        }
        default: { return c; }
    }
}

fn scatter_gbuffer(s: ScatterSurface, n_in: vec3f) -> GBufferOut {
    let c = floor_colour(s);
    let n = normalize(scatter_normal);
    let wp = s.world_pos;
    let wet = max(wetness(), s.sat * 0.4);
    let snow = flora.season.w * smoothstep(0.1, 0.6, n.y) * 0.9;
    var lit: vec3<f32>;
    if ((protos[s.proto].flags & 1u) != 0u) {
        lit = shade_leaf(c.rgb, n, wp, c.a, canopy_at(wp), wet, snow);
    } else {
        lit = shade_solid(c.rgb, n, wp, c.a, wet, snow);
    }
    var o: GBufferOut;
    o.hdr = vec4<f32>(apply_fog(lit, wp), 1.0);
    o.aux = vec4<f32>(min(distance(wp, flora.cam_pos.xyz), 200.0), 0.0, 0.0, 1.0);
    return o;
}
