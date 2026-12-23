// SPDX-License-Identifier: MPL-2.0
struct View {
    clip: mat4x4f,
    // from the picture back to directions: right, up, ahead; w = half width, half height, 0
    right: vec4f,
    up: vec4f,
    ahead: vec4f,
    // w: width of a picture point at one metre
    eye: vec4f,
    planes: array<vec4f, 5>,
    sun: vec4f,       // w clouds
    sunlight: vec4f,  // w haze per metre
    sky: vec4f,       // w sky seen at all
    horizon: vec4f,   // w coarseness of detail, picture points
    size: vec4f,      // picture points across and down, frame number, seconds
    cars: array<vec4f, 16>, // middle of each car at window height, 1 if there; its way ahead
    heads: array<vec4f, 4>, // front of each train at the headlamps, brightness; its way ahead
}
struct Mover {
    m: mat3x4f,
    // outer volumes on either side of a cut, first run, count of light
    light: vec4u,
    // cut at x (own axes of the mover, + goes to the second), light switch, brightness of lamps
    cut: vec4f,
}
struct Piece {
    m: mat3x4f,
    shape: u32,
    coat: u32,
    seed: u32,
    light: u32,
}
struct Shape {
    ball: vec4f,
    lods: array<vec2u, 5>,
    off: array<f32, 5>,
    pad: u32,
}
const FROM_CAR = 0xfffu;
const GLASS = 0x800000u;
const FLIPPED = 0x400000u;
const OPEN = 0x200000u;
/// in the list of what is seen: the back of a run
const BACK = 0x80000000u;
const PI = 3.14159265;

// rows of a 3x4 matrix are kept as the columns of mat3x4f, so a point goes on the left
fn moved(p: vec3f, m: mat3x4f) -> vec3f { return vec4f(p, 1.0) * m; }
fn turned(d: vec3f, m: mat3x4f) -> vec3f { return vec4f(d, 0.0) * m; }

fn hash3(q: vec3i) -> f32 {
    var h = (bitcast<u32>(q.x) * 0x8da6b343u) ^ (bitcast<u32>(q.y) * 0xd8163841u) ^ (bitcast<u32>(q.z) * 0xcb1ab31fu);
    h = (h ^ (h >> 15u)) * 0x2c1b3c6du;
    h = (h ^ (h >> 12u)) * 0x297a2d39u;
    return f32(h ^ (h >> 15u)) / 4294967295.0;
}
fn noise(p: vec3f) -> f32 {
    let i = floor(p);
    let f = p - i;
    let w = f * f * (3.0 - 2.0 * f);
    let q = vec3i(i);
    let a = mix(vec4f(hash3(q), hash3(q + vec3i(0, 1, 0)), hash3(q + vec3i(0, 0, 1)), hash3(q + vec3i(0, 1, 1))),
        vec4f(hash3(q + vec3i(1, 0, 0)), hash3(q + vec3i(1, 1, 0)), hash3(q + vec3i(1, 0, 1)), hash3(q + vec3i(1, 1, 1))), w.x);
    let b = mix(a.xz, a.yw, w.y);
    return mix(b.x, b.y, w.z);
}
fn fbm(p: vec3f) -> f32 {
    return noise(p) * 0.5 + noise(p * 2.1 + 7.3) * 0.28 + noise(p * 4.3 + 3.1) * 0.22;
}
