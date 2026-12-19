// Generated from Ultra Water (MIT, (c) 2026 Humpalumps) src/water/OceanSim.js
// by tools/extract-shaders.mjs. Do not edit by hand: change the generator or port the change.
const N: u32 = 256u;
const PI: f32 = 3.14159265359;
const TWO_PI: f32 = 6.28318530718;
const G: f32 = 9.81;
const ST: f32 = 7.4e-5;
const LOOP_S: f32 = 300.0;

fn cmul(a: vec2f, b: vec2f) -> vec2f {
  return vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

fn omega(k: f32) -> f32 {
  return sqrt(G * k + ST * k * k * k);
}

fn cascadeLen(lengths: vec4f, c: u32) -> f32 {
  if (c == 0u) { return lengths.x; }
  if (c == 1u) { return lengths.y; }
  if (c == 2u) { return lengths.z; }
  return lengths.w;
}

fn cascadeCut(cuts: vec4f, c: u32) -> f32 {
  if (c == 0u) { return cuts.x; }
  if (c == 1u) { return cuts.y; }
  if (c == 2u) { return cuts.z; }
  return cuts.w;
}

const DISP_LAYERS = 3u;

struct StepUniforms {
  lengths: vec4f,
  params: vec4f, // x = time, y = lambda (choppiness), z = dt, w = foamRecovery
};

@group(0) @binding(0) var<uniform> u_step: StepUniforms;

var<workgroup> sm0: array<vec4f, 256>;
var<workgroup> sm1: array<vec4f, 256>;

struct Fields {
  a: vec4f,
  b: vec4f,
};

fn rotatePair(w: vec2f, v: vec4f) -> vec4f {
  return vec4f(cmul(w, v.xy), cmul(w, v.zw));
}


@group(0) @binding(1) var<storage, read> mid0Buf: array<vec4f>;
@group(0) @binding(2) var<storage, read> mid1Buf: array<vec4f>;
@group(0) @binding(3) var dispPrevTex: texture_2d_array<f32>;
@group(0) @binding(4) var dispOutTex: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(5) var slopeOutTex: texture_storage_2d_array<rgba16float, write>;

fn readPoint(y: u32, x: u32, c: u32) -> Fields {
  let idx = midIndex(x, y, c);
  // Both radix kernels keep identical barriers and independent A/B
  // butterflies. The last workgroup layer only needs the B transform.
  var a = vec4f(0.0);
  if (c < DISP_LAYERS) { a = mid0Buf[idx]; }
  return Fields(a, mid1Buf[idx]);
}

fn writePoint(tid: u32, x: u32, c: u32, raw0: vec4f, raw1: vec4f) {
  // Undo centred-k shift + assemble displacement, turbulence, and LEAN slope moments
  let shiftSgn = select(-1.0, 1.0, ((x + tid) & 1u) == 0u);
  let b = raw1 * shiftSgn; // Dyx, Dyz, Dxx, Dzz
  let lam = u_step.params.y;
  let dxx = lam * b.z;
  let dzz = lam * b.w;
  var slope = b.xy / max(vec2f(1.0 + dxx, 1.0 + dzz), vec2f(0.2));
  if (c < DISP_LAYERS) {
    let a = raw0 * shiftSgn; // Dx, Dz, Dy, Dxz
    let dt = u_step.params.z;
    let foamRec = u_step.params.w;
    let dxz = lam * a.w;
    let jac = (1.0 + dxx) * (1.0 + dzz) - dxz * dxz;
    
    let coupled = (b.xy * vec2f(1. + dzz, 1. + dxx) - b.yx * dxz) / max(jac,.25);
    slope = mix(slope, coupled, smoothstep(.19,.51,jac));
    let prev = textureLoad(dispPrevTex, vec2i(i32(x), i32(tid)), i32(c), 0).w;
    let turb = min(jac, prev + dt * foamRec / max(jac, 0.5));
    textureStore(dispOutTex, vec2i(i32(x), i32(tid)), i32(c), vec4f(lam * a.x, a.z, lam * a.y, turb));
  }
  textureStore(slopeOutTex, vec2i(i32(x), i32(tid)), i32(c), vec4f(slope.x, slope.y, slope.x * slope.x, slope.y * slope.y));
}


fn midIndex(x: u32, y: u32, c: u32) -> u32 {
  let tile = (y >> 4u) * 16u + (x >> 4u);
  return c * N * N + tile * 256u + (y & 15u) * 16u + (x & 15u);
}

struct Four {
  v0: vec4f,
  v1: vec4f,
  v2: vec4f,
  v3: vec4f,
};

// Positive exponent, unnormalised inverse transform. Multiplication by i
// amounts to swapping and negating components in both complex pairs.
fn butterfly(a: vec4f, b: vec4f, c: vec4f, d: vec4f) -> Four {
  let odd = b - d;
  let iOdd = vec4f(-odd.y, odd.x, -odd.w, odd.z);
  return Four((a + c) + (b + d), (a - c) + iOdd,
              (a + c) - (b + d), (a - c) - iOdd);
}

fn stageWrite(i: u32, m: u32, a: Four, b: Four) {
  sm0[i] = a.v0;
  sm0[i + m] = a.v1;
  sm0[i + 2u * m] = a.v2;
  sm0[i + 3u * m] = a.v3;
  sm1[i] = b.v0;
  sm1[i + m] = b.v1;
  sm1[i + 2u * m] = b.v2;
  sm1[i + 3u * m] = b.v3;
}

fn transform(tid: u32, line: u32, c: u32) {
  // Each lane reads four samples separated by N/4. Their digit-reversed
  // destinations are consecutive, so the unity-twiddle first stage can
  // execute directly in registers, before the first shared-memory write.
  let p0 = readPoint(tid, line, c);
  let p1 = readPoint(tid + 64u, line, c);
  let p2 = readPoint(tid + 128u, line, c);
  let p3 = readPoint(tid + 192u, line, c);
  let base = ((tid & 3u) << 6u) | ((tid & 12u) << 2u) | ((tid & 48u) >> 2u);
  stageWrite(base, 1u, butterfly(p0.a, p1.a, p2.a, p3.a),
                       butterfly(p0.b, p1.b, p2.b, p3.b));

  // The 64 butterflies in one stage own disjoint sets of four elements.
  // Only the three inter-stage boundaries require a barrier.
  for (var m = 4u; m <= 64u; m <<= 2u) {
    workgroupBarrier();
    let k = tid & (m - 1u);
    let i = (tid - k) * 4u + k;
    let angle = (0.5 * PI) * f32(k) / f32(m);
    let w = vec2f(cos(angle), sin(angle));
    let w2 = cmul(w, w);
    let w3 = cmul(w2, w);
    let a = butterfly(sm0[i], rotatePair(w, sm0[i + m]),
      rotatePair(w2, sm0[i + 2u * m]), rotatePair(w3, sm0[i + 3u * m]));
    let b = butterfly(sm1[i], rotatePair(w, sm1[i + m]),
      rotatePair(w2, sm1[i + 2u * m]), rotatePair(w3, sm1[i + 3u * m]));
    if (m == 64u) {
      writePoint(i, line, c, a.v0, b.v0);
      writePoint(i + 64u, line, c, a.v1, b.v1);
      writePoint(i + 128u, line, c, a.v2, b.v2);
      writePoint(i + 192u, line, c, a.v3, b.v3);
    } else {
      stageWrite(i, m, a, b);
    }
  }
}

@compute @workgroup_size(64, 1, 1)
fn cs_fft_vertical_assemble(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  transform(lid.x, wid.x, wid.z);
}
