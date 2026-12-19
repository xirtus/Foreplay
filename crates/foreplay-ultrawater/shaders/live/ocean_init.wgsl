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


struct InitUniforms {
  specA0: vec4f, // scale, angle, spreadBlend, swell
  specA1: vec4f,
  specB0: vec4f, // alpha, peakOmega, gamma, shortWavesFade
  specB1: vec4f,
  lengths: vec4f,
  cuts: vec4f,
  capFadeSeed: vec4f, // x = capFade, y = seed (as u32 bits via bitcast or float), zw = 0
};

@group(0) @binding(0) var<uniform> u_init: InitUniforms;
@group(0) @binding(1) var<storage, read_write> h0Buf: array<vec4f>;

fn pcg2d(vIn: vec2u) -> vec2u {
  var v = vIn * 1664525u + 1013904223u;
  v.x += v.y * 1664525u;
  v.y += v.x * 1664525u;
  v = v ^ (v >> vec2u(16u));
  v.x += v.y * 1664525u;
  v.y += v.x * 1664525u;
  v = v ^ (v >> vec2u(16u));
  return v;
}

fn gauss(id: vec2i, c: u32) -> vec2f {
  let seed = u32(u_init.capFadeSeed.y);
  let h = pcg2d(vec2u(id) + vec2u(c * 7919u, c * 104729u) + vec2u(seed));
  let u1 = (f32(h.x) + 1.0) / 4294967296.0;
  let u2 = f32(h.y) / 4294967296.0;
  let r = sqrt(-2.0 * log(u1));
  return r * vec2f(cos(TWO_PI * u2), sin(TWO_PI * u2));
}

fn jonswap(w: f32, a: vec4f, b: vec4f) -> f32 {
  let wp = b.y;
  let sigma = select(0.09, 0.07, w <= wp);
  let r = exp(-(w - wp) * (w - wp) / (2.0 * sigma * sigma * wp * wp));
  let iw = 1.0 / w;
  let q = wp * iw;
  return a.x * b.x * G * G * iw * iw * iw * iw * iw * exp(-1.25 * q * q * q * q) * pow(b.z, r);
}

fn normalisation(s: f32) -> f32 {
  let s2 = s * s;
  let s3 = s2 * s;
  let s4 = s3 * s;
  if (s < 5.0) { return -0.000564 * s4 + 0.00776 * s3 - 0.044 * s2 + 0.192 * s + 0.163; }
  return -4.80e-08 * s4 + 1.07e-05 * s3 - 9.53e-04 * s2 + 5.90e-02 * s + 3.93e-01;
}

fn directional(theta: f32, w: f32, a: vec4f, b: vec4f) -> f32 {
  let x = w / b.y;
  var s = select(6.97 * pow(x, 5.0), 9.77 * pow(x, -2.5), x > 1.0);
  s += 16.0 * tanh(min(x, 20.0)) * a.w * a.w;
  let t = theta - a.y;
  let cosine2s = normalisation(s) * pow(abs(cos(0.5 * t)), 2.0 * s);
  return mix((2.0 / PI) * cos(t) * cos(t), cosine2s, a.z);
}

fn evalH0(id: vec2i, c: u32) -> vec2f {
  let L = cascadeLen(u_init.lengths, c);
  let dk = TWO_PI / L;
  let k = vec2f(id - vec2i(i32(N / 2u))) * dk;
  let kl = length(k);
  let lo = select(cascadeCut(u_init.cuts, c - 1u), 1e-4, c == 0u);
  let hi = select(cascadeCut(u_init.cuts, c), 1e4, c == 3u);
  if (kl < lo || kl > hi) { return vec2f(0.0); }
  let w = omega(kl);
  let dwdk = (G + 3.0 * ST * kl * kl) / (2.0 * w);
  let theta = atan2(k.y, k.x);
  var S = 0.0;
  let specAs = array<vec4f, 2>(u_init.specA0, u_init.specA1);
  let specBs = array<vec4f, 2>(u_init.specB0, u_init.specB1);
  for (var i = 0u; i < 2u; i++) {
    if (specAs[i].x <= 0.0) { continue; }
    let fade = select(specBs[i].w, u_init.capFadeSeed.x, c == 3u);
    
    let shortPower = select(.39, .068, i == 1u) * smoothstep(17., 31., kl);
    S += select(1., shortPower, c == 3u) * jonswap(w, specAs[i], specBs[i]) * directional(theta, w, specAs[i], specBs[i]) * exp(-fade * fade * kl * kl);
  }
  return gauss(id, c) * sqrt(max(2.0 * S * dwdk / kl * dk * dk, 0.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_init_spectrum(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= N || gid.y >= N || gid.z >= 4u) { return; }
  let id = vec2i(i32(gid.x), i32(gid.y));
  let negId = vec2i((i32(N) - id.x) % i32(N), (i32(N) - id.y) % i32(N));
  let a = evalH0(id, gid.z);
  let b = evalH0(negId, gid.z);
  let idx = (gid.z * N + gid.y) * N + gid.x;
  h0Buf[idx] = vec4f(a.x, a.y, b.x, -b.y);
}
