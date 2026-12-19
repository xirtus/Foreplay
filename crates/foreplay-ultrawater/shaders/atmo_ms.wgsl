// Generated from Ultra Water (MIT, (c) 2026 Humpalumps) src/scene/atmosphere.js
// by tools/extract-shaders.mjs. Do not edit by hand: change the generator or port the change.
const PI: f32 = 3.14159265359;
const RB: f32 = 6360.0;
const RT: f32 = 6460.0;
const OBS_H: f32 = 0.01;
const H_TOP: f32 = 1132.2544;
const MIE_G: f32 = 0.8;
const GROUND_ALBEDO: f32 = 0.1;
const SKY_RES: vec2f = vec2f(192.0, 108.0);
const MS_RES_F: f32 = 32.0;

struct AtmoUniforms {
  rayleighIllum: vec4f, // xyz = rayleigh, w = sunIllum
  ozoneSunMu: vec4f,    // xyz = ozone, w = sunMu
  mieParams: vec4f,     // x = mieScattering, y = mieExtinction, z = cloudCoverage, w = first sky cube row
  sunDir: vec4f,        // xyz = sunDir
  sunColor: vec4f,      // xyz = sunColor
};

struct Medium {
  ray: vec3f,
  mie: f32,
  scat: vec3f,
  ext: vec3f,
};

fn toSub(u: vec2f, n: vec2f) -> vec2f { return u * (n - 1.0) / n + 0.5 / n; }
fn fromSub(u: vec2f, n: vec2f) -> vec2f { return (u - 0.5 / n) * n / (n - 1.0); }

fn altAt(h: f32, mu: f32, t: f32) -> vec2f {
  let q = h * (2.0 * RB + h) + t * (2.0 * (RB + h) * mu + t);
  let r = sqrt(RB * RB + q);
  return vec2f(q / (r + RB), r);
}

fn evalMedium(hIn: f32, u: AtmoUniforms) -> Medium {
  let h = max(hIn, 0.0);
  let dM = exp(-h / 1.2);
  let ray = u.rayleighIllum.xyz * exp(-h / 8.0);
  let mie = u.mieParams.x * dM;
  let scat = ray + vec3f(mie);
  let ext = ray + vec3f(u.mieParams.y * dM) + u.ozoneSunMu.xyz * max(0.0, 1.0 - abs(h - 25.0) / 15.0);
  return Medium(ray, mie, scat, ext);
}

fn distTop(r: f32, mu: f32) -> f32 {
  return max(-r * mu + sqrt(max(r * r * (mu * mu - 1.0) + RT * RT, 0.0)), 0.0);
}

fn transUv(h: f32, mu: f32) -> vec2f {
  let r = RB + h;
  let rho = sqrt(max(h, 0.0) * (2.0 * RB + h));
  let dMin = RT - r;
  let dMax = rho + H_TOP;
  return vec2f((distTop(r, mu) - dMin) / (dMax - dMin), rho / H_TOP);
}

fn sunVisible(h: f32, r: f32, muS: f32) -> f32 {
  return step(-sqrt(max(h, 0.0) * (2.0 * RB + h)) / r, muS);
}

fn rayleighPhase(c: f32) -> f32 { return 0.0596831 * (1.0 + c * c); }
fn miePhase(c: f32) -> f32 {
  let k = 1.0 + MIE_G * MIE_G - 2.0 * MIE_G * c;
  return (1.0 - MIE_G * MIE_G) / (4.0 * PI * k * sqrt(k));
}


@group(0) @binding(0) var<uniform> u_atmo: AtmoUniforms;
@group(0) @binding(1) var transTex: texture_2d<f32>;
@group(0) @binding(2) var linSmp: sampler;
@group(0) @binding(3) var dstTex: texture_storage_2d<rgba16float, write>;

struct IntOut { L: vec3f, fms: vec3f };

fn sampleTrans(h: f32, mu: f32) -> vec3f {
  return textureSampleLevel(transTex, linSmp, transUv(h, mu), 0.0).rgb;
}

fn integrateMs(h: f32, mu: f32, muS: f32, nu: f32) -> IntOut {
  let r0 = RB + h;
  let gd = r0 * r0 * (mu * mu - 1.0) + RB * RB;
  let ground = mu < 0.0 && gd >= 0.0;
  let tMax = select(distTop(r0, mu), max(-r0 * mu - sqrt(max(gd, 0.0)), 0.0), ground);
  let pIso = 1.0 / (4.0 * PI);
  var L = vec3f(0.0);
  var T = vec3f(1.0);
  var fms = vec3f(0.0);
  let k = tMax / 400.0; // 20*20
  for (var i = 0; i < 20; i++) {
    let fi = f32(i);
    let t = k * (fi + 0.5) * (fi + 0.5);
    let dt = k * (2.0 * fi + 1.0);
    let ar = altAt(h, mu, t);
    let ht = ar.x;
    let r = ar.y;
    let muSt = clamp((r0 * muS + t * nu) / r, -1.0, 1.0);
    let m = evalMedium(ht, u_atmo);
    let S = sampleTrans(ht, muSt) * sunVisible(ht, r, muSt) * (m.ray * pIso + vec3f(m.mie * pIso));
    let Ts = exp(-m.ext * dt);
    let seg = (1.0 - Ts) / max(m.ext, vec3f(1e-7));
    L += T * S * seg;
    fms += T * m.scat * seg;
    T *= Ts;
  }
  if (ground) {
    let muSg = clamp((r0 * muS + tMax * nu) / RB, -1.0, 1.0);
    L += T * sampleTrans(0.0, muSg) * max(muSg, 0.0) * (GROUND_ALBEDO / PI);
  }
  return IntOut(L, fms);
}

@compute @workgroup_size(8, 8, 1)
fn cs_ms(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= 32u || gid.y >= 32u) { return; }
  let rawUv = (vec2f(gid.xy) + 0.5) / vec2f(MS_RES_F);
  let uv = fromSub(rawUv, vec2f(MS_RES_F));
  let muS = uv.x * 2.0 - 1.0;
  let h = max(uv.y * (RT - RB), OBS_H);
  let sinS = sqrt(max(1.0 - muS * muS, 0.0));
  var L = vec3f(0.0);
  var F = vec3f(0.0);
  for (var j = 0; j < 8; j++) {
    let mu = 1.0 - 2.0 * (f32(j) + 0.5) / 8.0;
    let sinV = sqrt(1.0 - mu * mu);
    for (var i = 0; i < 8; i++) {
      let nu = cos(2.0 * PI * (f32(i) + 0.5) / 8.0) * sinV * sinS + mu * muS;
      let res = integrateMs(h, mu, muS, nu);
      L += res.L;
      F += res.fms;
    }
  }
  textureStore(dstTex, vec2i(gid.xy), vec4f((L / 64.0) / max(vec3f(1.0) - F / 64.0, vec3f(1e-4)), 1.0));
}
