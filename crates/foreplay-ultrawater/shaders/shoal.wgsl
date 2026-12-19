// Generated from Ultra Water (MIT, (c) 2026 Humpalumps) src/scene/shoal.js SHOAL_WGSL
// by tools/extract-shaders.mjs. Do not edit by hand: change the generator or port the change.
const PI: f32 = 3.14159265359;
const TWO_PI: f32 = 6.28318530718;
const N_TEX: f32 = 256.0;
const CAUSTIC_L: f32 = 12.0;
const CAUSTIC_TEXELS_PER_M: f32 = 42.6666667; // 512 / 12

struct WaterShared {
  viewProj: mat4x4f,            // 0
  invViewProj: mat4x4f,         // 16
  viewMat: mat4x4f,             // 32
  projMat: mat4x4f,             // 48
  invProjMat: mat4x4f,          // 64
  camWorld: mat4x4f,            // 80
  reflMatrix: mat4x4f,          // 96
  sunShadowMatrix: mat4x4f,     // 112
  floatShadowMatrix: mat4x4f,   // 128
  camPosTime: vec4f,            // 144: xyz = camPos, w = time
  camFwdSide: vec4f,            // 148: xyz = camForward, w = camSide
  resolutionNearFar: vec4f,     // 152: xy = res, z = near, w = far
  sunDirBias: vec4f,            // 156: xyz = sunDir, w = sunShadowBias
  sunColorFloatBias: vec4f,     // 160: xyz = sunColor, w = floatShadowBias
  cascadeLengths: vec4f,        // 164: [600, 85, 12, 2.1]
  shoreWave: vec4f,             // 168: amplitude, wavelength, speed, steepness
  shoreParams: vec4f,           // 172: shoreExtent, windSpeed, swellDir.x, swellDir.y
  waveDampGrid: vec4f,          // 176: dampSwell, dampChop, gridScale, cellStep
  absorptionSkyLod: vec4f,      // 180: xyz = absorption, w = skyMaxLod
  scatterGlint: vec4f,          // 184: xyz = scatterColor, w = glint
  foamTintCaustic: vec4f,       // 188: xyz = foamTint, w = causticStrength
  sssParams: vec4f,             // 192: peak, view, shadow, debugMode
  foamParams: vec4f,            // 196: bias, scale, shoreBand, brightness
  rockParams: vec4f,            // 200: heroRock x, z, radius, impact flag (-1 inland)
  opticsParams: vec4f,          // 204: roughness, refraction, reflDistort, fogDensity
  sprayParams: vec4f,           // 208: amount, size, maxDist, pxScale
  underParams: vec4f,           // 212: scattering, shafts, shaftRange, meniscus
  underFlags: vec4f,            // 216: fully submerged depth or zero, frameMod64, nearSurface, reflection active
  impacts: array<vec4f, 8>,     // 220..252: x, z, age, amplitude
  impactSizes: array<vec4f, 2>, // 252..260: 8 splash radii packed in 2 vec4f

  jet: vec4f,                   // enabled, speed, forward.xz
  jetTrack: array<vec4f, 33>,   // world xz, weighted forward
  jetNozzle: array<vec4f, 17>,  // nozzle xz, height, power
  jetAttitude: array<vec4f, 17>, // heading xz, forward.y, right.y

};

fn modPos(a: f32, b: f32) -> f32 {
  return a - b * floor(a / b);
}

fn linearDepthRZ(d: f32, nearP: f32, farP: f32) -> f32 {
  return (nearP * farP) / max(nearP + d * (farP - nearP), 1e-6);
}

// A camera above a trough can still cross the flat mirror's cutoff.
// Fade its premultiplied contribution to sky as the eye reaches that plane.
fn planarFade(eyeHeight: f32) -> f32 {
  return smoothstep(0.02, 0.55, eyeHeight);
}

// Distance through low-lying sea spray. Near the lens the air stays
// clear. Share the same extinction curve on both sides of the beach.
fn marineMist(d: f32, density: f32) -> f32 {
  return 1.0 - exp(-max(d - 6.0, 0.0) * density * (0.32 + 0.68 * smoothstep(6.0, 105.0, d)));
}

// Light scattered into a view ray by sea spray. A directional sun term
// and diffuse skylight keep individual cloud silhouettes out of the fog.
fn marineLight(dir: vec3f, sunDir: vec3f, sun: vec3f, sky: vec3f) -> vec3f {
  let alignment = clamp(dot(dir, sunDir), 0.0, 1.0);
  let forward = 0.15 / (1.15 - alignment);
  return sky * vec3f(0.82, 0.95, 1.04) + sun * (0.027 + 0.26 * forward * forward);
}

fn hash12(p: vec2f) -> f32 {
  var p3 = fract(vec3f(p.x, p.y, p.x) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

fn vnoise(p: vec2f) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash12(i), hash12(i + vec2f(1.0, 0.0)), u.x),
    mix(hash12(i + vec2f(0.0, 1.0)), hash12(i + vec2f(1.0, 1.0)), u.x),
    u.y
  );
}

@group(0) @binding(0) var<uniform> u_w: WaterShared;
@group(0) @binding(1) var linRepSmp: sampler;
@group(0) @binding(2) var causticsNearTex: texture_2d<f32>;
@group(0) @binding(3) var causticsDeepTex: texture_2d<f32>;

fn waveCaustic(entryXZ: vec2f, depth: f32, lod: f32) -> f32 {
  let uv = entryXZ * (1.0 / CAUSTIC_L);
  var v = 0.0;
  if (depth < 4.0) {
    v = textureSampleLevel(causticsNearTex, linRepSmp, uv, max(lod, 0.0)).r;
  }
  if (depth > 1.5) {
    let deepLod = max(lod - 1.0, 0.0) + log2(max(depth / 10.0, 1.0));
    let d = textureSampleLevel(causticsDeepTex, linRepSmp, uv, deepLod).rg;
    if (depth < 4.0) {
      v = mix(v, d.r, (depth - 1.5) / 2.5);
    } else {
      v = mix(d.r, d.g, clamp((depth - 4.0) / 6.0, 0.0, 1.0));
    }
  }
  return mix(1.0, v, clamp(depth / 1.5, 0.0, 1.0));
}

struct FishVertex {
  @builtin(position) clip: vec4f,
  @location(0) world: vec3f,
  @location(1) normal: vec3f,
  @location(2) markings: vec4f,
};

@vertex
fn vs_fish(@builtin(instance_index) index: u32, @location(0) p: vec4f, @location(1) n: vec3f,
           @location(2) pose: vec4f, @location(3) swim: vec4f) -> FishVertex {
  let f = normalize(swim.xyz);
  // Keep a fish's markings and bank when another school enters the draw.
  let id = f32(index % 15u);
  let reef = pose.w < 0.0;
  let variation = fract(id * .754878 + .23);
  // Roll gently into the turn on the narrow end of the orbit. Slow fins
  // correct the bank much less often than the tail beats.
  let bank = -(.25 + .11 * variation) * f.z * f.z + .11 * sin(1.91 * u_w.camPosTime.w + 2.57 * id);
  let lateral = normalize(cross(f, vec3f(0,1,0)));
  let side = normalize(lateral - bank * cross(lateral, f));
  let up = cross(side, f);
  let basis = mat3x3f(f, up, side);
  // Travel from the gill cover to the tail, increasing amplitude towards
  // the peduncle. Rotate the normal with the local slope of the spine.
  let t = .46 - p.x;
  let a = swim.w - 6.4 * t;
  let effort = .081 + .035 * smoothstep(.16, .98, length(swim.xyz));
  let swing = effort * t * t * sin(a);
  let slope = effort * t * (6.4 * t * cos(a) - 2.0 * sin(a));
  // Deeper-bodied silver jacks shelter beside the piles. Slender blue
  // and gold fusiliers cross the reef. Both retain the same forked tail.
  let shape = vec3f(1, select(.96, .74, reef) + .24 * variation, .91 + .22 * variation);
  // Shorten the spine by its mean squared slope / 2, integrated up to
  // this station. Rotate the cross section and normal in the same frame.
  let shorten = effort * effort * t * t * t * (.3333 + 2.048 * t * t);
  let c = inverseSqrt(1.0 + slope * slope);
  let transverse = vec3f(-slope * c, 0, c);
  var local = vec3f(p.x + shorten, p.y * shape.y, swing) + transverse * p.z * shape.z;
  let normal = n / shape;
  var rotated = vec3f(c * normal.x, normal.y, c * slope * normal.x) + transverse * normal.z;
  if (p.w > .39 && p.w < .41) {
    let beat = .5 * swim.w + 1.54 * sign(p.z);
    let spread = max(abs(p.z) - .07, 0.0);
    local.y += .36 * spread * sin(beat);
    local.z += .41 * sign(p.z) * spread * cos(beat);
    rotated.y -= .36 * sin(beat);
    rotated.x += .16 * cos(beat);
  }
  let world = pose.xyz + abs(pose.w) * (basis * local);
  let livery = select(variation, variation + 1.0, reef);
  return FishVertex(u_w.viewProj * vec4f(world, 1), world, basis * normalize(rotated), vec4f(p.xy, p.w, livery));
}

@fragment
fn fs_fish(i: FishVertex) -> @location(0) vec4f {
  let uv = i.markings.xy;
  let fin = i.markings.z;
  let eyeUV = uv - vec2f(.339, .028);
  let eye = length(eyeUV);
  let footprint = fwidth(uv);
  let pixel = max(footprint.x, footprint.y);
  let width = clamp(pixel, .002, .016);
  let reef = i.markings.w >= 1.0;
  let variation = fract(i.markings.w);
  let lateral = abs(uv.y - .027 + .24 * uv.x * uv.x);
  let accent = select(vec3f(.28,.47,.45), vec3f(.99,.59,.044), reef) * (.83 + .33 * variation);
  let n = normalize(i.normal);
  let view = normalize(u_w.camPosTime.xyz - i.world);
  let sun = -refract(-u_w.sunDirBias.xyz, vec3f(0,1,0), .752);
  let dotLN = dot(sun, n);
  let lit = select(max(0.0, dotLN), abs(dotLN), fin > 0.0);
  // Offset successive rows of scales. Suppress their highlights when
  // either axis foreshortens below two pixels, including the head-on view.
  let flank = smoothstep(-.36,-.22,uv.x) * (1.0 - smoothstep(.19,.24,uv.x));
  let scale = sin(uv.x * 246.0 + 1.41 * cos(uv.y * 137.0)) * sin(uv.y * 274.0)
            * (1.0 - smoothstep(.004,.011,pixel)) * flank * select(1.0,0.0,fin > 0.0);
  let facets = normalize(n + vec3f(.034, .078, -.034) * scale);
  let glint = pow(max(dot(normalize(view + sun), facets), 0.0), 52.0);
  // Silvery flanks reflect the bright surface for only a narrow range of
  // angles. Their visible highlight travels with the bank of each fish.
  let reflected = reflect(-view, facets);
  let flash = exp(-13.0 * (reflected.y - .62) * (reflected.y - .62));
  let dorsal = select(vec3f(.027,.138,.133), vec3f(.014,.073,.26), reef) * (.72 + .54 * variation);
  let shoulder = smoothstep(-.042,.085,uv.y + .32 * uv.x * uv.x);
  var skin = mix(vec3f(.64,.74,.76), dorsal, shoulder);
  let stripe = (1.0 - smoothstep(.007, .017 + width, lateral)) * (1.0 - smoothstep(.16,.31,uv.x));
  skin = mix(skin, accent, max(stripe * select(.43, .94, reef), 1.0 - smoothstep(-.36,-.25,uv.x)));
  skin *= 1.0 + .115 * scale;
  let plate = uv.x - .218 - 4.7 * (uv.y + .004) * (uv.y + .004);
  let gill = (1.0 - smoothstep(.001,.006 + width,abs(plate))) * (1.0 - smoothstep(.055,.103,abs(uv.y)));
  let mouth = (1.0 - smoothstep(.001,.004 + width,abs(uv.y + .021 - .095 * (uv.x - .397)))) * smoothstep(.386,.422,uv.x);
  skin *= 1.0 - .51 * gill - .69 * mouth;
  skin += vec3f(.078,.097,.113) * (1.0 - smoothstep(.002,.013 + width,abs(plate - .011)));
  // The small dark spot behind a jack's gill cover stays fixed to its
  // flank when the body rolls. Let it fade as it approaches pixel size.
  let spot = uv - vec2f(.198, .041);
  let speck = max(0.0, 1.0 - dot(spot, spot) * 1960.0);
  skin *= 1.0 - select(.81, 0.0, reef) * speck * (1.0 - smoothstep(.013, .042, pixel));
  skin = mix(skin, vec3f(.015,.022,.028), 1.0 - smoothstep(.029, .034 + width, eye));
  skin = mix(skin, vec3f(.83,.59,.20), 1.0 - smoothstep(.022, .027 + width, eye));
  let pupil = 1.0 - smoothstep(.012,.017 + width,eye);
  let reflection = 1.0 - smoothstep(.002, .005 + .44 * width, length(eyeUV - vec2f(.005,.008)));
  skin = mix(skin, vec3f(.004,.006,.01) + .69 * reflection, pupil);
  if (fin > 0.0) {
    let rays = .89 + .11 * cos(abs(uv.y) * 187.0 + uv.x * 79.0) * (1.0 - smoothstep(.006,.017,pixel));
    skin = mix(vec3f(.068,.151,.191), accent, fin * fin * (.65 + .30 * variation)) * rays;
    skin += vec3f(.027,.068,.066) * (1.0 - lit);
  }
  // Sunlight has travelled down through the water. The common underwater
  // post pass applies the remaining path from the fish to the eye.
  let trans = exp(u_w.absorptionSkyLod.xyz * (i.world.y / max(sun.y,.2)));
  let rim = pow(1.0 - min(1.0, abs(dot(n,view))), 3.0);
  let entry = i.world.xz - i.world.y * sun.xz / max(sun.y,.2);
  let caustic = clamp(waveCaustic(entry, -i.world.y, .48), .24, 3.2);
  let focus = mix(1.0, caustic, clamp(.68 * u_w.foamTintCaustic.w, 0.0, .86));
  let ambient = vec3f(.42,.57,.64) * (.8 + .56 * n.y);
  let direct = u_w.sunColorFloatBias.xyz * trans * focus;
  let gleam = glint * .63 + .036 * rim + (.139 + .115 * flank) * flash * (1.0 - .9 * fin);
  let radiance = skin * (ambient + direct * (.085 + .57 * lit)) + gleam * direct * (1.0 - .94 * pupil);
  return vec4f(radiance, 1.0);
}
