// SPDX-License-Identifier: MPL-2.0
struct Scene {
    inv_view_proj: mat4x4f,
    eye: vec4f,                 // w = angle of a pixel
    sun_dir: vec4f,             // w = penumbra in map uv
    sun: vec4f,                 // rgb, w = sun map texel in metres
    sky: vec4f,                 // rgb zenith, w = exposure
    horizon: vec4f,             // rgb, w = haze per metre
    size: vec4f,                // target px, sky map count, room count
    ball: vec4f,                // centre and radius of the lit world
    fill: vec4f,                // rgb of light that bounced around, w unused
};
