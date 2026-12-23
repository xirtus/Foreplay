// Late look (late_look.rs): the finished frame is turned to where the mouse is
// now. `latch` runs once, near the end of the frame, and reads the newest mouse
// sample from memory the host keeps writing after the frame was queued. `fs_warp`
// then redraws the frame from that camera, using its depth.

struct Params {
    // the camera the frame was drawn with: basis, and tan(half fov) in w of right / up
    eye0: vec4<f32>,
    right0: vec4<f32>,
    up0: vec4<f32>,
    fwd0: vec4<f32>, // w = near plane
    // what the camera turns around, w = its distance from the eye
    pivot: vec4<f32>,
    // yaw, pitch, radians per count, 1 = read the mouse
    look: vec4<f32>,
    // pointer position the frame already used, and motion it was still owed (radians)
    base: vec4<f32>,
    // tan(half fov) shown, pitch limits
    shown: vec4<f32>,
    // record slot, frame number
    slot: vec4<u32>,
};
struct Camera {
    eye: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    fwd: vec4<f32>,
};
// The late-input page (SexOS crates/sex-pdx/src/late_input.rs): 16 words of head,
// 64 samples of 8 words, then our own records of what each frame took.
const HEAD: u32 = 2u;
const SAMPLES_AT: u32 = 16u;
const SAMPLES: u32 = 64u;
const RECORDS_AT: u32 = 1024u;

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> page: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> cam_out: Camera;

fn low16(v: u32) -> f32 { return f32(bitcast<i32>(v << 16u) >> 16u); }
fn high16(v: u32) -> f32 { return f32(bitcast<i32>(v) >> 16u); }

fn basis(yaw: f32, pitch: f32) -> mat3x3<f32> {
    let s = sin(yaw);
    let c = cos(yaw);
    let right = vec3(c, 0.0, s);
    let fwd = vec3(s * cos(pitch), sin(pitch), -c * cos(pitch));
    return mat3x3(right, cross(right, fwd), fwd);
}

@compute @workgroup_size(1)
fn latch() {
    // the finished picture, bound only so this waits for it (always true)
    if (textureDimensions(color).x == 0u) { return; }
    var motion = p.base.zw;
    var seq = 0u;
    var tsc = vec2(0u);
    if (p.look.w > 0.5) {
        // A sample the writer laps while we read it is skipped.
        for (var i = 0; i < 4; i++) {
            let head = atomicLoad(&page[HEAD]);
            if (head == 0u) { break; }
            let at = SAMPLES_AT + ((head - 1u) % SAMPLES) * 8u;
            let s = atomicLoad(&page[at]);
            let pos = atomicLoad(&page[at + 5u]);
            let t = vec2(atomicLoad(&page[at + 6u]), atomicLoad(&page[at + 7u]));
            if (s == head && atomicLoad(&page[HEAD]) - head < SAMPLES - 1u) {
                motion += vec2(low16(pos) - p.base.x, p.base.y - high16(pos)) * p.look.z;
                seq = s;
                tsc = t;
                break;
            }
        }
    }
    motion = clamp(motion, vec2(-0.6), vec2(0.6));
    let yaw = p.look.x + motion.x;
    let pitch = clamp(p.look.y + motion.y, p.shown.z, p.shown.w);
    // the turn from the old look direction to the new one
    let turn = basis(yaw, pitch) * transpose(basis(p.look.x, p.look.y));
    cam_out.eye = vec4(p.pivot.xyz + turn * (p.eye0.xyz - p.pivot.xyz), 1.0);
    cam_out.right = vec4(turn * p.right0.xyz, 0.0);
    cam_out.up = vec4(turn * p.up0.xyz, 0.0);
    cam_out.fwd = vec4(turn * p.fwd0.xyz, 0.0);
    let r = RECORDS_AT + p.slot.x * 8u;
    atomicStore(&page[r + 1u], seq);
    atomicStore(&page[r + 2u], tsc.x);
    atomicStore(&page[r + 3u], tsc.y);
    atomicStore(&page[r + 4u], bitcast<u32>(motion.x));
    atomicStore(&page[r + 5u], bitcast<u32>(motion.y));
    atomicStore(&page[r], p.slot.y);
}

@group(0) @binding(3) var<storage, read> cam: Camera;
@group(0) @binding(4) var color: texture_2d<f32>;
@group(0) @binding(5) var depth: texture_depth_2d;
@group(0) @binding(6) var smp: sampler;

struct V { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex
fn vs_warp(@builtin(vertex_index) i: u32) -> V {
    let uv = vec2(f32((i << 1u) & 2u), f32(i & 2u));
    return V(vec4(uv * vec2(2.0, -2.0) + vec2(-1.0, 1.0), 0.0, 1.0), uv);
}

const FAR: f32 = 1.0e6;

// `back` is the closest look at something behind what the camera turns around.
struct Hit { uv: vec2<f32>, z: f32, err: f32, back: vec2<f32>, back_err: f32 };

// Follow one pixel's ray: guess how far the surface is, look up what the old
// frame drew there, take that surface's distance as the next guess.
fn follow(ray: vec3<f32>, ndc: vec2<f32>, start: f32) -> Hit {
    let dim = vec2<f32>(textureDimensions(depth));
    var z = start;
    var best = Hit(vec2(0.5), start, 1.0e9, vec2(0.5), 1.0e9);
    for (var i = 0; i < 6; i++) {
        let rel = cam.eye.xyz + ray * z - p.eye0.xyz;
        let w = max(dot(rel, p.fwd0.xyz), 1.0e-4);
        let old = vec2(dot(rel, p.right0.xyz) / (w * p.right0.w), dot(rel, p.up0.xyz) / (w * p.up0.w));
        let uv = clamp(old * vec2(0.5, -0.5) + 0.5, vec2(0.0), vec2(1.0));
        let d = textureLoad(depth, vec2<i32>(min(uv * dim, dim - 1.0)), 0);
        let z0 = min(p.fwd0.w / max(d, 1.0e-9), FAR);
        // the surface point there, seen from the new camera
        let q = p.eye0.xyz + (p.fwd0.xyz + p.right0.xyz * old.x * p.right0.w + p.up0.xyz * old.y * p.up0.w) * z0 - cam.eye.xyz;
        let zq = max(dot(q, cam.fwd.xyz), 1.0e-4);
        let now = vec2(dot(q, cam.right.xyz) / (zq * p.shown.x), dot(q, cam.up.xyz) / (zq * p.shown.y));
        let err = distance(now, ndc);
        if (err < best.err) { best.uv = uv; best.z = zq; best.err = err; }
        if (zq > p.pivot.w * 1.3 && err < best.back_err) { best.back = uv; best.back_err = err; }
        z = zq;
    }
    return best;
}

@fragment
fn fs_warp(v: V) -> @location(0) vec4<f32> {
    let ndc = v.uv * vec2(2.0, -2.0) + vec2(-1.0, 1.0);
    let ray = cam.fwd.xyz + cam.right.xyz * ndc.x * p.shown.x + cam.up.xyz * ndc.y * p.shown.y;
    let far = follow(ray, ndc, FAR);
    let near = follow(ray, ndc, max(p.pivot.w, 0.5));
    // Both starts can land on a surface that belongs here: the nearer one hides
    // the other. Where neither does, the turn uncovered it: the closest piece of
    // background stands in, never a second copy of the hero.
    let ok = 4.0 / f32(textureDimensions(depth).x);
    var uv = far.uv;
    if (near.err < ok && (far.err >= ok || near.z < far.z)) {
        uv = near.uv;
    } else if (far.err >= ok) {
        uv = select(near.uv, far.uv, far.err <= near.err);
        if (min(far.back_err, near.back_err) < 1.0e8) {
            uv = select(near.back, far.back, far.back_err <= near.back_err);
            // its own texel, not a blend with the hero's edge beside it
            let size = vec2<f32>(textureDimensions(color));
            return textureLoad(color, vec2<i32>(min(uv * size, size - 1.0)), 0);
        }
    }
    return textureSampleLevel(color, smp, uv, 0.0);
}
