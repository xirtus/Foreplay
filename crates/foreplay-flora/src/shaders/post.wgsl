// SPDX-License-Identifier: MPL-2.0
// Post: sun shafts in the haze, contact shade, screen-space reflections in puddles, exposure,
// film curve, sRGB.

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var hdr_tex: texture_2d<f32>;
@group(0) @binding(2) var aux_tex: texture_2d<f32>;
@group(0) @binding(3) var shafts_tex: texture_2d<f32>;
@group(1) @binding(0) var shadow_tex: texture_depth_2d_array;
@group(1) @binding(1) var shadow_cmp: sampler_comparison;

struct V {
    @builtin(position) clip: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_post(@builtin(vertex_index) vi: u32) -> V {
    var o: V;
    let p = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u)) * 2.0 - 1.0;
    o.clip = vec4<f32>(p, 0.0, 1.0);
    o.ndc = p;
    return o;
}

fn sky_simple(d: vec3<f32>) -> vec3<f32> {
    let hor = pow(1.0 - max(d.y, 0.0), 4.0);
    return mix(frame.sky_col.rgb, frame.horizon_col.rgb, hor);
}

fn to_screen(wp: vec3<f32>) -> vec3<f32> {
    let c = frame.view_proj * vec4<f32>(wp, 1.0);
    let n = c.xyz / c.w;
    return vec3<f32>((n.x * 0.5 + 0.5) * frame.screen.x, (0.5 - n.y * 0.5) * frame.screen.y, c.w);
}

fn view_dir(ndc: vec2<f32>) -> vec3<f32> {
    let w = frame.inv_view_proj * vec4<f32>(ndc, 0.5, 1.0);
    return normalize(w.xyz / w.w - frame.cam_pos.xyz);
}

// Even noise for stepping: neighbouring pixels differ a lot, so a small blur removes it.
fn grain(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

const SHAFT_STEPS: i32 = 40;
const SHAFT_REACH: f32 = 60.0;

// Sunlight that the haze between the eye and the surface catches: the share of the way that is lit,
// weighted by how thick the haze is there.
@fragment
fn fs_shafts(in: V) -> @location(0) vec4<f32> {
    if (frame.haze.x <= 0.0) {
        return vec4<f32>(0.0);
    }
    let px = min(vec2<i32>(in.clip.xy) * 2, vec2<i32>(textureDimensions(aux_tex)) - 1);
    let v = view_dir(in.ndc);
    let reach = min(textureLoad(aux_tex, px, 0).x, SHAFT_REACH);
    let step = reach / f32(SHAFT_STEPS);
    let j = grain(in.clip.xy);
    var lit = 0.0;
    var clear = 1.0;
    for (var i = 0; i < SHAFT_STEPS; i++) {
        let p = frame.cam_pos.xyz + v * (f32(i) + j) * step;
        let thick = frame.haze.x * exp(-max(p.y - frame.haze.y, 0.0) * frame.haze.z);
        var s = 0.0;
        for (var c = 0; c < 2; c++) {
            var q = frame.shadow0 * vec4<f32>(p, 1.0);
            if (c == 1) {
                q = frame.shadow1 * vec4<f32>(p, 1.0);
            }
            let uv = q.xy * vec2<f32>(0.5, -0.5) + 0.5;
            if (all(uv > vec2<f32>(0.0)) && all(uv < vec2<f32>(1.0)) && q.z < 1.0) {
                s = textureSampleCompareLevel(shadow_tex, shadow_cmp, uv, c, q.z);
                break;
            }
        }
        lit += s * thick * clear * step;
        clear *= exp(-thick * step);
    }
    return vec4<f32>(lit, 0.0, 0.0, 1.0);
}

fn shafts_at(px: vec2<f32>) -> f32 {
    let n = vec2<i32>(textureDimensions(shafts_tex)) - 1;
    let q = vec2<i32>(px * 0.5);
    var s = 0.0;
    var w = 0.0;
    for (var y = -3; y <= 3; y++) {
        for (var x = -3; x <= 3; x++) {
            let k = exp(-f32(x * x + y * y) * 0.14);
            s += k * textureLoad(shafts_tex, clamp(q + vec2<i32>(x, y), vec2<i32>(0), n), 0).r;
            w += k;
        }
    }
    return s / w;
}

// Contact shade: how much of a small ball around the point is filled. Leaves, stones and stems
// sit on the ground instead of floating over it.
fn contact(px: vec2<f32>, dist: f32) -> f32 {
    let r_world = 0.10 + 0.012 * dist;
    let r_px = clamp(r_world / dist * frame.lod_pos.w, 3.0, 0.08 * frame.screen.y);
    let turn = 6.2831853 * grain(px + 17.0);
    let n = vec2<i32>(textureDimensions(aux_tex)) - 1;
    var shade = 0.0;
    for (var k = 0; k < 14; k++) {
        let r = (f32(k) + 0.5) / 14.0;
        let a = turn + f32(k) * 2.3999632;
        let q = clamp(vec2<i32>(px + r * r_px * vec2<f32>(cos(a), sin(a))), vec2<i32>(0), n);
        let gap = (dist - textureLoad(aux_tex, q, 0).x) / r_world;
        shade += smoothstep(0.05, 0.6, gap / (0.3 + r)) * smoothstep(3.5, 1.2, gap);
    }
    return 1.0 - 0.6 * shade / 14.0 * smoothstep(60.0, 25.0, dist);
}

fn srgb(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

@fragment
fn fs_post(in: V) -> @location(0) vec4<f32> {
    let px = vec2<i32>(in.clip.xy);
    var c = textureLoad(hdr_tex, px, 0).rgb;
    let aux = textureLoad(aux_tex, px, 0);
    if (aux.y > 0.5) {
        // a puddle: march the reflected ray through the depth we drew
        let w = frame.inv_view_proj * vec4<f32>(in.ndc, 0.5, 1.0);
        let vd = normalize(w.xyz / w.w - frame.cam_pos.xyz);
        let wp = frame.cam_pos.xyz + vd * aux.x;
        let n = normalize(vec3<f32>(aux.z, 1.0, aux.w));
        let r = reflect(vd, n);
        var refl = sky_simple(r) * 0.9;
        var step_len = 0.15;
        var p = wp + r * 0.1;
        let dims = vec2<i32>(textureDimensions(aux_tex));
        for (var i = 0; i < 48; i++) {
            p += r * step_len;
            step_len *= 1.12;
            let s = to_screen(p);
            let sp = vec2<i32>(s.xy);
            if (any(sp < vec2<i32>(0)) || any(sp >= dims)) {
                break;
            }
            let scene = textureLoad(aux_tex, sp, 0).x;
            let pd = distance(p, frame.cam_pos.xyz);
            if (pd > scene + 0.05 && pd < scene + step_len * 2.0 + 0.5) {
                let edge = smoothstep(0.0, 40.0, f32(min(min(sp.x, sp.y), min(dims.x - sp.x, dims.y - sp.y))));
                refl = mix(refl, textureLoad(hdr_tex, sp, 0).rgb, edge);
                break;
            }
        }
        let fres = 0.04 + 0.96 * pow(1.0 - max(dot(-vd, n), 0.0), 5.0);
        c = c + refl * mix(0.35, 1.0, fres);
    }
    let v = view_dir(in.ndc);
    if (aux.x < 60.0) {
        c *= contact(in.clip.xy, aux.x);
    }
    let toward = max(dot(v, frame.sun_dir.xyz), 0.0);
    c += frame.sun_col.rgb * frame.sun_dir.w * vec3<f32>(1.0, 0.86, 0.55) * shafts_at(in.clip.xy) * (0.10 + 0.55 * pow(toward, 3.0));
    let exposure = frame.horizon_col.w;
    var t = tonemap_aces(c * exposure * vec3<f32>(1.03, 1.0, 0.95));
    t = max(mix(vec3<f32>(dot(t, vec3<f32>(0.2126, 0.7152, 0.0722))), t, 1.08), vec3<f32>(0.0));
    // gentle vignette
    let q = in.ndc;
    t *= 1.0 - 0.18 * dot(q, q) * 0.5;
    let d = (hash21(in.clip.xy) - 0.5) / 255.0;
    return vec4<f32>(srgb(t) + d, 1.0);
}
