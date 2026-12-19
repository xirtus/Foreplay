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
@group(0) @binding(2) var msTex: texture_2d<f32>;
@group(0) @binding(3) var linSmp: sampler;
@group(0) @binding(4) var dstTex: texture_storage_2d<rgba16float, write>;

fn sampleTrans(h: f32, mu: f32) -> vec3f {
  return textureSampleLevel(transTex, linSmp, transUv(h, mu), 0.0).rgb;
}

fn sampleMs(h: f32, muS: f32) -> vec3f {
  let uv = clamp(vec2f(muS * 0.5 + 0.5, h / (RT - RB)), vec2f(0.0), vec2f(1.0));
  return textureSampleLevel(msTex, linSmp, toSub(uv, vec2f(MS_RES_F)), 0.0).rgb;
}

@compute @workgroup_size(8, 8, 1)
fn cs_skyview(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= 192u || gid.y >= 108u) { return; }
  let rawUv = (vec2f(gid.xy) + 0.5) / SKY_RES;
  let uv = fromSub(rawUv, SKY_RES);
  let cosPhi = 1.0 - 2.0 * uv.x * uv.x;
  let elev = 0.5 * PI * uv.y * uv.y;
  let mu = sin(elev);
  let cosE = cos(elev);
  let v = vec3f(cosE * cosPhi, mu, cosE * sqrt(max(1.0 - cosPhi * cosPhi, 0.0)));
  let sunMu = u_atmo.ozoneSunMu.w;
  let s = vec3f(sqrt(max(1.0 - sunMu * sunMu, 0.0)), sunMu, 0.0);
  let nu = dot(v, s);

  let r0 = RB + OBS_H;
  let gd = r0 * r0 * (mu * mu - 1.0) + RB * RB;
  let ground = mu < 0.0 && gd >= 0.0;
  let tMax = select(distTop(r0, mu), max(-r0 * mu - sqrt(max(gd, 0.0)), 0.0), ground);
  let pR = rayleighPhase(nu);
  let pM = miePhase(nu);
  var L = vec3f(0.0);
  var T = vec3f(1.0);
  let k = tMax / 1024.0; // 32*32
  for (var i = 0; i < 32; i++) {
    let fi = f32(i);
    let t = k * (fi + 0.5) * (fi + 0.5);
    let dt = k * (2.0 * fi + 1.0);
    let ar = altAt(OBS_H, mu, t);
    let ht = ar.x;
    let r = ar.y;
    let muSt = clamp((r0 * sunMu + t * nu) / r, -1.0, 1.0);
    let m = evalMedium(ht, u_atmo);
    var S = sampleTrans(ht, muSt) * sunVisible(ht, r, muSt) * (m.ray * pR + vec3f(m.mie * pM));
    S += m.scat * sampleMs(ht, muSt);
    let Ts = exp(-m.ext * dt);
    let seg = (1.0 - Ts) / max(m.ext, vec3f(1e-7));
    L += T * S * seg;
    T *= Ts;
  }
  textureStore(dstTex, vec2i(gid.xy), vec4f(L * u_atmo.rayleighIllum.w, 1.0));
}
