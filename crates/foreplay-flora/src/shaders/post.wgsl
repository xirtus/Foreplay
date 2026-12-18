// SPDX-License-Identifier: MPL-2.0
// Post: screen-space reflections in puddles, exposure, tone map, sRGB.

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var hdr_tex: texture_2d<f32>;
@group(0) @binding(2) var aux_tex: texture_2d<f32>;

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
    let exposure = frame.horizon_col.w;
    var t = tonemap_aces(c * exposure);
    // gentle vignette
    let q = in.ndc;
    t *= 1.0 - 0.18 * dot(q, q) * 0.5;
    let d = (hash21(in.clip.xy) - 0.5) / 255.0;
    return vec4<f32>(srgb(t) + d, 1.0);
}
