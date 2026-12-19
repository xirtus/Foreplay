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


@group(0) @binding(1) var<storage, read> h0Buf: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> mid0Buf: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> mid1Buf: array<vec4f>;

fn pack2(a: vec2f, b: vec2f) -> vec2f {
  return vec2f(a.x - b.y, a.y + b.x);
}

fn readPoint(srcX: u32, y: u32, c: u32) -> Fields {
  let L = cascadeLen(u_step.lengths, c);
  let k = vec2f(f32(i32(srcX) - 128), f32(i32(y) - 128)) * (TWO_PI / L);
  let kl = length(k);
  let ik = select(0.0, 1.0 / kl, kl > 1e-6);
  let W0 = TWO_PI / LOOP_S;
  let ph = TWO_PI * fract(floor(omega(kl) / W0) * (u_step.params.x / LOOP_S));
  let e = vec2f(cos(ph), sin(ph));
  let h0 = h0Buf[(c * N + y) * N + srcX];
  let h = cmul(h0.xy, e) + cmul(h0.zw, vec2f(e.x, -e.y));
  let ih = vec2f(-h.y, h.x);

  let dx = ih * (k.x * ik);
  let dz = ih * (k.y * ik);
  let dxdx = -h * (k.x * k.x * ik);
  let dzdz = -h * (k.y * k.y * ik);
  let dxdz = -h * (k.x * k.y * ik);
  let dydx = ih * k.x;
  let dydz = ih * k.y;

  return Fields(vec4f(pack2(dx, dz), pack2(h, dxdz)),
                vec4f(pack2(dydx, dydz), pack2(dxdx, dzdz)));
}

fn writePoint(x: u32, y: u32, c: u32, a: vec4f, b: vec4f) {
  let idx = midIndex(x, y, c);
  if (c < DISP_LAYERS) { mid0Buf[idx] = a; }
  mid1Buf[idx] = b;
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
fn cs_fft_horizontal(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  transform(lid.x, wid.y, wid.z);
}
