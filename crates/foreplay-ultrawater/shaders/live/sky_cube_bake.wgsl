// Generated from Ultra Water (MIT, (c) 2026 Humpalumps) src/scene/sky.js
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


// Local tangent space, kilometres. A common condensation level gives cumulus flat bases.
const CLOUD_FLOOR: f32 = 1.3;
const CLOUD_DEPTH: f32 = 1.85;
const CLOUD_H: f32 = CLOUD_FLOOR + CLOUD_DEPTH * 0.5;
const WATER_BODY: vec3f = vec3f(0.02, 0.035, 0.045);

@group(0) @binding(0) var<uniform> u_atmo: AtmoUniforms;
@group(0) @binding(1) var transTex: texture_2d<f32>;
@group(0) @binding(2) var skyViewTex: texture_2d<f32>;
@group(0) @binding(3) var linSmp: sampler;
@group(0) @binding(4) var dstCube: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(5) var clouds: texture_3d<f32>;
@group(0) @binding(6) var repeatSmp: sampler;

fn sampleTrans(h: f32, mu: f32) -> vec3f {
  return textureSampleLevel(transTex, linSmp, transUv(h, mu), 0.0).rgb;
}

fn sampleSkyView(d: vec3f, sunDir: vec3f) -> vec3f {
  let v = sqrt(asin(clamp(d.y, 0.0, 1.0)) / (0.5 * PI));
  let cosPhi = dot(d.xz, sunDir.xz) * inverseSqrt(max(dot(d.xz, d.xz) * dot(sunDir.xz, sunDir.xz), 1e-12));
  let u = sqrt(clamp(0.5 - 0.5 * cosPhi, 0.0, 1.0));
  let clear = textureSampleLevel(skyViewTex, linSmp, toSub(vec2f(u, v), SKY_RES), 0.0).rgb;
  let seaLight = u_atmo.sunColor.rgb * (u_atmo.sunColor.w * max(sunDir.y, 0.0));
  let horizon = 1.0 - smoothstep(0.0, 0.54, d.y);
  return clear + seaLight * vec3f(0.017, 0.047, 0.064) * (0.34 + 0.66 * horizon);
}

fn faceDir(uv: vec2f, face: u32) -> vec3f {
  let c = uv * 2.0 - 1.0;
  if (face == 0u) { return vec3f( 1.0, -c.y, -c.x); }
  if (face == 1u) { return vec3f(-1.0, -c.y,  c.x); }
  if (face == 2u) { return vec3f( c.x,  1.0,  c.y); }
  if (face == 3u) { return vec3f( c.x, -1.0, -c.y); }
  if (face == 4u) { return vec3f( c.x, -c.y,  1.0); }
  return vec3f(-c.x, -c.y, -1.0);
}

fn cloudUV(p: vec3f) -> vec3f {
  // Wind shear displaces the high towers a little farther downwind than
  // their bases. Both the solar and viewing rays traverse the same volume.
  let rise = p.y - CLOUD_FLOOR;
  let q = p + vec3f(0.113, 0.0, -0.058) * (rise * rise);
  return q * vec3f(1.0, 1.18, 1.0) / 24.0 + vec3f(0.37, 0.61, 0.18);
}


fn channelCumulus(d:vec3f)->f32 {
  let centre=normalize(vec3f(.159,.91,.411));
  return smoothstep(.853,.936,dot(centre,d))*smoothstep(.524,.701,d.y);
}
fn channelShape(p:vec3f,h:f32,envelope:f32)->f32 {
  // Curl the noise with height. Wind carries the fine condensate along
  // the edge of a much larger rolling updraught. Both viewing and light
  // rays see the same lobes and gaps between them.
  let q=p+vec3f(.27,0.,-.17)*h*h;
  let drift=textureSampleLevel(clouds,repeatSmp,q.zxy*.194+vec3f(.18,.39,.54),0.);
  let w=q+.224*(drift.bgr-.49);
  let billow=textureSampleLevel(clouds,repeatSmp,w*vec3f(.235,.193,.235),0.);
  let edge=textureSampleLevel(clouds,repeatSmp,w.yzx*.593,0.);
  let spray=textureSampleLevel(clouds,repeatSmp,(w+.018*edge.rga)*1.315,0.);
  let swell=.66*billow.g+.34*drift.b;
  let dry=.55*edge.g+.45*edge.b;
  let margin=1.-smoothstep(-.045,.14,envelope);
  let knuckle=dot(drift.gr-.44,vec2f(.141,.074));
  let ridge=(.19+.096*margin)*(swell-.45)+knuckle;
  let fold=.08*(dry-.49)+.057*(spray.g-.45)+.036*(spray.a-.5);
  // The humid core stays together. Detached fine-scale flecks vanish
  // before the main bank as the entrained dry air cuts through a fold.
  return (envelope-.045+ridge+fold-.028*(1.-smoothstep(.022,.18,h)))*1.45;
}
fn cloudShape(p: vec3f, h: f32, threshold: f32, bank:f32) -> f32 {
  let offshore = u_atmo.sunColor.w * smoothstep(8.0, 70.0, dot(p.xz, p.xz));
  let winds = sin(vec3f(dot(p.xz, vec2f(0.37, 0.22)),
                        dot(p.xz, vec2f(-0.23, 0.44)),
                        dot(p.xz, vec2f(0.90, -0.21))));
  let drift = vec3f(1.45 * winds.y + 0.36 * winds.x,
                    0.77 * winds.x + 0.57 * winds.y,
                    1.07 * winds.x - 0.33 * winds.z);
  let field = textureSampleLevel(clouds, repeatSmp, cloudUV(p + offshore * drift), 0.0);
  let weather = field.r + 0.085 * (field.a - 0.5)
    + offshore * (dot(winds, vec3f(-0.027, 0.029, 0.008)) + 0.005)
    - u_atmo.sunColor.w * (0.058 * (field.g - 0.47) + 0.038 * (field.a - 0.5));
  let y = h - (0.23 + 0.072 * u_atmo.sunColor.w) - offshore * (0.169 * winds.y - 0.134 * winds.z);
  
  let shape=weather - threshold - 0.365 * y * y - 0.25 * smoothstep(0.78, 1.0, h);
  if(bank>0. && shape>-.22) {return mix(shape,channelShape(p,h,shape),bank);}
  return shape;
}

// Four increasingly broad steps along the solar ray. The multiple-scattering
// term below uses the same optical depth with a longer effective mean free path.
fn cloudShadow(p: vec3f, sun: vec3f, threshold: f32, bank: f32) -> f32 {
  var od = 0.0;
  var stepLen = 0.095;
  var t = 0.0;
  for (var j = 0; j < 4; j++) {
    let q = p + sun * (t + 0.5 * stepLen);
    let h = (q.y - CLOUD_FLOOR) / CLOUD_DEPTH;
    if (h >= 1.0 || h < 0.0) { break; }
    od += smoothstep(-0.035, 0.135, cloudShape(q, h, threshold, bank)) * stepLen;
    t += stepLen;
    stepLen *= 2.1;
  }
  return od * (8.0 + 3.2 * u_atmo.sunColor.w);
}

// Integrate premultiplied radiance and remaining transmission front to back.
// Sample on concentric shells centred on the observer. Neighbouring rays share
// sample radii even at grazing angles, avoiding horizon stripes and dither noise.
fn cloudLayer(d: vec3f, sunDir: vec3f, sun: vec3f, ambient: vec3f, coverage: f32) -> vec4f {
  let coast = u_atmo.sunColor.w;
  let threshold = 0.81 - coverage * 0.49 - 0.022 * coast;
  let bank=channelCumulus(d);
  let base = CLOUD_FLOOR - OBS_H;
  let logStep = log((base + CLOUD_DEPTH) / base) / 24.0;
  let first = floor(-log(d.y) / logStep) + 0.5;
  let mu = clamp(dot(d, sunDir), -1.0, 1.0);
  let silver = 0.07 / (1.07 - mu);
  var through = 1.0;
  var light = vec3f(0.0);
  for (var k = 0; k <= 24; k++) {
    let t = base * exp((first + f32(k)) * logStep);
    let h = (t * d.y - base) / CLOUD_DEPTH;
    if (h <= 0.0 || h >= 1.0) { continue; }
    let ds = t * logStep;
    let p = d * t + vec3f(0.0, OBS_H, 0.0);
    let shape = cloudShape(p, h, threshold, bank);
    let detailWeight = min(1.0, 0.20 / ds);
    if (shape < -0.018 - 0.13 * detailWeight) { continue; }
    // Resolve folds from about 200 m down to 25 m with a single lookup.
    // Fade their contribution on long, low rays near the horizon.
    let detail = textureSampleLevel(clouds, repeatSmp, cloudUV(p).zxy * 15.36, 0.0);
    let erosion = detailWeight * dot(detail - vec4f(0.495, 0.47, 0.5, 0.5), vec4f(0.083, 0.097, 0.046, 0.026));
    let density = smoothstep(-0.018, 0.119, shape + erosion*(1.-.84*bank)) * smoothstep(0.0, 0.089, h);
    if (density <= 0.0) { continue; }
    // Replace the coarse estimate for the first few metres of the solar
    // ray with local density. Thin wisps admit more light than their core.
    let local = density - smoothstep(-0.035, 0.135, shape);
    let od = max(0.0, cloudShadow(p, sunDir, threshold, bank) + (0.31+.58*bank)*local);
    let direct = exp(-od);
    let diffuse = exp(-0.29 * od);
    let sunlight = sun * (0.018 + 0.085 * diffuse + (0.175 + 0.5 * silver) * direct);
    let clearLight = ambient * (0.68 + 0.6 * h) + sunlight;
    let crown = smoothstep(0.04, 0.62, h);
    let baseLight = ambient * vec3f(0.78, 1.01, 1.28) * (0.88 + 0.42 * crown);
    let beam = 0.009 + 0.063 * diffuse + (0.213 + 0.085 * crown + 0.58 * silver) * direct;
    
    let filled=1.-exp(-.7*od);
    let core=bank*filled*(1.-.65*h);
    let incoming=mix(clearLight,baseLight+sun*beam,coast);
    let inscatter=incoming*(1.-vec3f(.54,.47,.31)*core+.62*bank*direct);
    let alpha = 1.0 - exp(-density * ds * 10.0);
    light += through * alpha * inscatter;
    through *= 1.0 - alpha;
    if (through < 0.008) { break; }
  }
  return vec4f(light, through);
}


@group(0) @binding(7) var cloudPlate: texture_2d<f32>;

fn oceanWeather(d: vec3f, sunDir: vec3f, clear: vec3f, volume: vec4f, coverage: f32, dusk: f32) -> vec4f {
  // Pole and horizon rays use the analytic atmosphere. The angle discontinuity
  // on the far meridian is hidden in the centre of the opposite projection.
  let day = smoothstep(.08, .33, sunDir.y) * (.75 + .25 * u_atmo.sunColor.w);
  let skyWeight = (day + dusk) * smoothstep(.0, .048, d.y) * (1. - smoothstep(.50, .68, d.y));
  if (skyWeight < .00001 || coverage <= .0) { return volume; }
  let axis = vec2f(.94551858, .32556815);
  let front = dot(d.xz, axis);
  let side = dot(d.xz, vec2f(-axis.y, axis.x));
  let a = atan2(side, front) / PI;
  let b = a + select(1., -1., a > 0.);
  let elevation = asin(d.y);
  let farBank = smoothstep(.438, .562, abs(a));

  // Different condensation heights and directions on the seaward and inland
  // sides of the island. Keep the dominant bank above the pier and breakers.
  let drift = textureSampleLevel(clouds, repeatSmp, d * .31 + vec3f(.17, .66, .45), 0.).rg - .5;
  let u = .5 + .84 * a + .08 * sin(2. * PI * a);
  let v = .995 - elevation * (1.49 + .04 * drift.x);
  let s = .446 - .71 * b - .047 * sin(2. * PI * b);
  let t = .998 - elevation * (1.26 + .18 * drift.y + .14 * cos(5. * b));
  let east = textureSampleLevel(cloudPlate, linSmp, vec2f(u, v), 0.).rgb;
  let west = textureSampleLevel(cloudPlate, linSmp, vec2f(s, t), 0.).rgb;
  let srgb = mix(east, west, farBank);
  let rgb = select(srgb / 12.92, pow((srgb + .055) / 1.055, vec3f(2.4)), srgb > vec3f(.04045));

  // Recover brighter-than-white scattering on the sunlit crowns. Retain
  // the measured cool undersides, without duplicating the analytic sun.
  let cloud = clamp(dot(rgb, vec3f(1., .19, -.15)) - .005, .0, 1.);
  let crown = cloud * cloud * cloud;
  let mu = max(.0, dot(d, sunDir));
  let silver = .08 / (1.08 - mu);
  let light = (.72 + .39 * sunDir.y) * (.95 + .33 * silver);
  let exposed = mix(rgb, vec3f(dot(rgb, vec3f(.25, .53, .22))), .145);
  let hdr = exposed * vec3f(1.025, 1., .971) * (3.02 + 1.63 * cloud + 8.74 * crown) * light;
  let aerosol = clear * (.34 - .21 * cloud + .68 * silver);
  let sunlight = 1. - .89 * smoothstep(.16, .93, cloud) * (1. - smoothstep(.947, .999, mu));
  let amount = skyWeight * clamp(.865 + .62 * (coverage - .26), .0, .953);
  var bankLight = hdr + aerosol;
  if (dusk > .0) {
    // At low sun use only the density and rim detail from the plate. Light
    // it with the reddened beam and leave the original solar halo visible.
    let thickness = smoothstep(.09,.77,cloud) * smoothstep(.036,.16,d.y);
    let rim = (.047 * cloud + .71 * crown) * (.42 + 1.07 * silver);
    let evening = clear * (1. - .49 * thickness) + u_atmo.sunColor.rgb * rim;
    bankLight = mix(bankLight, evening, dusk / (day + dusk));
  }
  return mix(volume, vec4f(bankLight, sunlight), amount);
}

@compute @workgroup_size(8, 8, 1)
fn cs_bake_sky_cube(@builtin(global_invocation_id) local: vec3u) {
  // The spare fourth Mie lane is zero for a full bake. A staged strip
  // uses the exact same integer texel coordinates and cloud integration.
  let gid = local + vec3u(0u, u32(u_atmo.mieParams.w), 0u);
  if (gid.x >= 1024u || gid.y >= 1024u || gid.z >= 6u) { return; }
  let uv = (vec2f(gid.xy) + 0.5) / f32(1024u);
  let d = normalize(faceDir(uv, gid.z));
  let sunDir = u_atmo.sunDir.xyz;
  let sunColor = u_atmo.sunColor.xyz;
  let cloudCov = u_atmo.mieParams.z;
  let up = sampleSkyView(vec3f(0.0, 1.0, 0.0), sunDir);

  if (d.y < 0.0) {
    let F = 0.02 + 0.98 * pow(1.0 + d.y, 5.0);
    let bounce = WATER_BODY + u_atmo.sunColor.w * vec3f(0.014, 0.045, 0.049);
    let body = bounce * (sunColor * max(sunDir.y, 0.0) + up);
    textureStore(dstCube, vec2i(gid.xy), i32(gid.z), vec4f(mix(body, sampleSkyView(vec3f(d.x, -d.y, d.z), sunDir), F), 1.0));
    return;
  }

  let clearSky = sampleSkyView(d, sunDir);
  var col = clearSky;
  var vis = 1.0;
  let dusk = smoothstep(-.07,.04,sunDir.y) * (1. - smoothstep(.08,.33,sunDir.y));
  let bankDepth = max(dusk,u_atmo.sunColor.w);
  let bankTop = .29 * bankDepth;
  if (d.y > max(.025, bankTop) && cloudCov > 0.0) {
    let c = dot(d, sunDir);
    let r0 = RB + OBS_H;
    let rc = RB + CLOUD_H;
    let t = -r0 * d.y + sqrt(r0 * r0 * d.y * d.y + (rc - r0) * (rc + r0));
    let muV = (r0 * d.y + t) / rc;
    let muS = clamp((r0 * sunDir.y + t * c) / rc, -1.0, 1.0);
    let sun = u_atmo.rayleighIllum.w * sampleTrans(CLOUD_H, muS) * sunVisible(CLOUD_H, rc, muS);
    let layer = cloudLayer(d, sunDir, sun, up, cloudCov * (1. - .49 * bankDepth * (1. - smoothstep(.44,.73,d.y))));
    let tv = clamp(sampleTrans(OBS_H, d.y) / max(sampleTrans(CLOUD_H, muV), vec3f(1e-4)), vec3f(0.0), vec3f(1.0));
    let fade = mix(smoothstep(0.025, 0.115, d.y), smoothstep(0.034, 0.161, d.y), u_atmo.sunColor.w) * smoothstep(bankTop, bankTop + .15 * bankDepth + .001, d.y);
    col = mix(col, layer.rgb + col * layer.a, tv * fade);
    vis = mix(1.0, layer.a, fade);
  }
  let bankLight = oceanWeather(d, sunDir, clearSky, vec4f(col, vis), cloudCov, dusk);
  col = bankLight.rgb;
  vis = bankLight.a;
  textureStore(dstCube, vec2i(gid.xy), i32(gid.z), vec4f(col, vis));
}
