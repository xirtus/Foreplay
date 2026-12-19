// Generated from Ultra Water (MIT, (c) 2026 Humpalumps) src/water/Falls.js FALLS_WGSL
// by tools/extract-shaders.mjs. Do not edit by hand: change the generator or port the change.
const PI:f32=3.14159265;const INV_PI:f32=0.31830989;const TWO_PI:f32=6.28318531;
fn safeNormalize(v:vec3f,fb:vec3f)->vec3f{let d=dot(v,v);return select(fb,v*inverseSqrt(d),d>1e-30);}
fn fSch(c:f32,F:vec3f)->vec3f{let x=clamp(1.0-c,0.0,1.0);let x2=x*x;return F+(vec3f(1.0)-F)*(x2*x2*x);}
fn gSqrt(x:f32,a2:f32)->f32{return sqrt(x*x*(1.0-a2)+a2);}
fn dGgx(nh:f32,a:f32)->f32{let k=a/max(1.0-nh*nh+(nh*a)*(nh*a),1e-8);return k*k*INV_PI;}
fn vGgx(nv:f32,nl:f32,a:f32)->f32{let a2=a*a;return 0.5/max(nl*gSqrt(nv,a2)+nv*gSqrt(nl,a2),1e-5);}
fn envBrdfAB(r:f32,nv:f32)->vec2f{let a=r*r;let a2=a*a;let t=a/(nv+a);let x=1.0-nv;let x2=x*x;let E=clamp(1.0-(a2*(0.4*nv+0.2*a)+2.0*t*(1.0-t)*(0.1+a))/(1.0+0.5*a),0.05,1.0);let B=min((x2*x2*x+2.6*a*x2*x)/(1.0+80.0*a2+5.0*t*r),E);return vec2f(E-B,B);}
fn specE(F0:vec3f,ab:vec2f)->vec3f{return clamp((F0*ab.x+vec3f(ab.y))*(vec3f(1.0)+F0*(1.0/max(ab.x+ab.y,0.05)-1.0)),vec3f(0.0),vec3f(1.0));}
fn boxL(L0:vec3f,R:vec3f,aw:f32)->vec3f{let c=dot(L0,R)*R-L0;return safeNormalize(L0+c*clamp(aw/max(length(c),1e-4),0.0,1.0),L0);}
fn boxSp(nh:f32,nv:f32,nl:f32,a:f32,fl:f32)->f32{return dGgx(nh,a)*(PI*a*a)*clamp(4.0*nv*nl*vGgx(nv,nl,a),0.0,1.0)*fl;}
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
  jetWater: array<vec4f, 17>, // water y, slope along, slope across, pressure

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
@group(0) @binding(1) var foamTex: texture_2d<f32>;
@group(0) @binding(2) var linRep: sampler;
@group(0) @binding(3) var skyCube: texture_cube<f32>;
@group(0) @binding(4) var linClamp: sampler;
@group(0) @binding(5) var sunDepth: texture_depth_2d;
@group(0) @binding(6) var cmp: sampler_comparison;
@group(0) @binding(7) var flowField: texture_2d<f32>;
@group(1) @binding(0) var sceneTex: texture_2d<f32>;
@group(1) @binding(1) var depthTex: texture_depth_2d;

fn fallLip(x: f32, time: f32) -> f32 {
  let a = 2.87 * x - 4.16 * time;
  let b = 4.96 * x + 2.73 * time;
  return 16.25 + 0.028 * sin(a + 0.52 * cos(b)) + 0.019 * sin(b)
       + 0.014 * cos(10.31 * x + 5.47 * time + 0.71 * sin(a));
}

// The incoming current moves at 2 m/s. Carry its ripples across the
// boundary using the launch time of the parcel, in both vertex shaders.
fn lipSlope(x: f32, launch: f32) -> vec2f {
  let lateral = (fallLip(x + .045, launch) - fallLip(x - .045, launch)) / .09;
  let forward = (fallLip(x, launch - .025) - fallLip(x, launch + .025)) / .1;
  return vec2f(lateral, forward);
}

// Signed travel time is zero on the common edge. The same footprint,
// foam and sky reflection must cross it in either viewing direction.
fn brinkColor(q: vec2f, dx: vec2f, dy: vec2f, clip: vec4f, normal: vec3f, view: vec3f,
              sky: vec3f, sun: vec3f, repeatSmp: sampler, clampSmp: sampler) -> vec3f {
  let scale = vec2f(.47, .38);
  let foam = textureSampleGrad(foamTex, repeatSmp, q * scale, dx * scale, dy * scale);
  let along = vec3f(0., -normal.z, normal.y);
  let n = normalize(normal + .37 * (foam.b - .5) * vec3f(1.,0.,0.) - .24 * (foam.a - .5) * along);
  let r = reflect(-view, n);
  let visible = smoothstep(.18, .63, r.y - .31 * abs(r.x));
  let reflected = textureSampleLevel(skyCube, clampSmp, vec3f(r.x, max(0., r.y), r.z), 1.9).rgb;
  let gorge = mix(sky * vec3f(.088,.135,.113), reflected, visible);
  let fresnel = fSch(clamp(abs(dot(n, view)), 0., 1.), vec3f(.0204)).x;
  let light = sky + sun * max(.0, dot(n, u_w.sunDirBias.xyz));
  let jade = u_w.scatterGlint.rgb * vec3f(1.60, 1.42, 1.13) * (light + .12 * u_w.sunColorFloatBias.rgb);
  let body = mix(jade, vec3f(.12,.36,.34) * light, .33) * (.59 + .76 * foam.g);
  // Measure the submerged stone at this pixel. The refraction pass
  // already resolved its depth, so a tilted face or moving wavelet
  // needs no screen-space outline or circular proxy for the contact.
  let res = u_w.resolutionNearFar;
  let px = vec2i(clip.xy);
  let bedZ = linearDepthRZ(textureLoad(depthTex, px, 0), res.z, res.w);
  let waterZ = linearDepthRZ(clip.z, res.z, res.w);
  let path = max(.0, bedZ - waterZ) / max(.05, dot(-view, u_w.camFwdSide.xyz));
  let shallow = 1.0 - smoothstep(.02, .55, path);
  var water = mix(body, gorge, fresnel);
  if (shallow > .0) {
    let stone = textureLoad(sceneTex, px, 0).rgb;
    water = mix(water, stone * vec3f(.72, .91, .91), .71 * shallow);
  }
  // The entire submerged stone transmits colour, but only the ridge
  // breaking the surface agitates the water enough to leave foam.
  let contact = (1.0 - smoothstep(.06, .18, path)) * smoothstep(.0, .065, path);
  let air = smoothstep(.53, .85, .69 * foam.r + .31 * foam.g + .25 * contact);
  let white = u_w.foamTintCaustic.rgb * light * (.44 + .26 * foam.g);
  return mix(water, white, air * smoothstep(.0, .04, path));
}


const POOL_MID = 72.0;
const POOL_RADIUS = 19.0;
const POOL_STEP = 0.25;

fn riverUV(p: vec2f) -> vec2f {
  return vec2f(p.x * 0.015625 + 0.5, (p.y + 8.0) / 128.0);
}

// Return the displacement and two slopes. Only the river needs the slopes.
fn poolWave(p: vec2f, f: vec4f, time: f32) -> vec3f {
  let x = p.x;
  let z = p.y;
  // An elongated source at the foot of the sheets, with radially spreading
  // gravity waves and shorter, oblique standing waves along the banks.
  let q = vec2f(x - clamp(x, -3.3, 3.3), z - 3.6);
  let d = max(length(q), 0.01);
  let pulse = 0.087 * exp(-0.155 * d);
  let a = d * 2.46 - time * 5.5 + 0.32 * sin(x * 2.15);
  let b = dot(p,vec2f(1.8, 3.4)) - time * 6.4;
  let c = dot(p,vec2f(-2.1, 2.15)) - time * 4.6;
  let bank = smoothstep(-0.15, 0.6, f.z);
  let h = bank * (pulse * sin(a) + (0.009 + 0.035 * f.w) * sin(b) + 0.013 * sin(c));
  let tilt = bank * (pulse * 2.46 * cos(a) * q / d + (0.009 + 0.035 * f.w) * cos(b) * vec2f(1.8,3.4)
                     + 0.013 * cos(c) * vec2f(-2.1,2.15));
  return vec3f(h, tilt);
}


fn poolVertexHeight(cell: vec2f) -> f32 {
  let p = vec2f(POOL_RADIUS * (cell.x / POOL_MID - 1.0), cell.y * POOL_STEP);
  let f = textureSampleLevel(flowField, linClamp, riverUV(p), 0.0);
  return poolWave(p, f, u_w.camPosTime.w).x;
}

// Match the actual pool triangle at the depth cutoff. Its three vertex
// heights and diagonal follow RiverSurface's vertex shader and gridIndices.
fn poolSurfaceHeight(p: vec2f) -> f32 {
  let grid = vec2f((p.x / POOL_RADIUS + 1.0) * POOL_MID, p.y / POOL_STEP);
  let cell = floor(grid);
  let uv = grid - cell;
  let far = uv.x + uv.y > 1.0;
  let corner = select(vec2f(0.0), vec2f(1.0), far);
  let side = select(uv, vec2f(1.0) - uv.yx, far);
  let h = poolVertexHeight(cell + corner);
  let hx = poolVertexHeight(cell + vec2f(1.0, 0.0));
  let hz = poolVertexHeight(cell + vec2f(0.0, 1.0));
  return h + (hx - h) * side.x + (hz - h) * side.y;
}

const HEIGHT = 16.25;
const SPEED = 1.98;
// A faster surface keeps the three layers ordered despite local eddies.
const SPEED_STEP = 0.215;
const EDDY_RANGE = 0.11;
const GRAVITY = 9.81;
const FLIGHT = 1.8201499865385906;
const END_TIME = FLIGHT + 0.025;
const SHEET_ROWS = 45u;
const SHEET_STRIPS = SHEET_ROWS + 1u;
const SPOUT_SIDES = 5u;

// One filtered shadow lookup per vertex. The 9 cm spacing across the
// curtain resolves the cliff shadow at the existing sun-map resolution.
fn fallShadow(p: vec3f) -> f32 {
  let sc = u_w.sunShadowMatrix * vec4f(p, 1.0);
  let uv = sc.xy * vec2f(0.5, -0.5) + 0.5;
  return textureSampleCompareLevel(sunDepth, cmp, uv, sc.z - u_w.sunDirBias.w);
}

struct Current {
  speed: vec2f,
  flow: f32,
  split: f32,
};

// Sample the same release event for the curtain, its shed droplets and
// its splash at the pool. The two shallow spots separate the current into
// broad, persistent tongues. Shorter waves ride those tongues downstream.
fn releaseAt(x: f32, launch: f32, layer: f32) -> Current {
  let d = vec2f(x + 1.44, x - 2.17);
  let shoal = exp(-d * d * vec2f(5.6, 9.1));
  let split = shoal.x + shoal.y;
  let feed = vnoise(vec2f(x * 1.18, launch * 0.76));
  let eddy = vnoise(vec2f(4.8 * x, launch * 3.4 + layer * 2.7));
  let channel = sin(3.7 * x + 0.75 * sin(5.8 * x));
  let flow = 0.59 + 0.53 * (feed - 0.5) + 0.35 * (eddy - 0.5) + 0.14 * channel;
  let vx = 0.64 * dot(d, shoal) + 0.058 * sin(1.83 * x + 0.54 * launch)
         + 0.047 * x + 0.079 * (feed - 0.5);
  let vz = SPEED + 0.21 * channel + 0.35 * (feed - 0.5) - 0.19 * split
         + SPEED_STEP * (layer - 1.0) + EDDY_RANGE * (eddy - 0.5);
  return Current(vec2f(vx, vz), flow, split);
}

fn trajectory(x: f32, height: f32, speed: vec2f, age: f32) -> vec3f {
  // Crosswind acts on all the free water, gravity stretches the sheet.
  return vec3f(x + speed.x * age + 0.084 * age * age,
               height - 0.5 * GRAVITY * age * age, speed.y * age);
}

struct Curtain {
  @builtin(position) clip: vec4f,
  @location(0) world: vec3f,
  @location(1) stream: vec4f,
  @location(2) @interpolate(flat) layer: f32,
  @location(3) normal: vec3f,
  @location(4) detail: vec2f, // channel separation, sunlight
};

// A thin jet is a closed tube around a free-falling centreline. As its
// speed rises the cross section contracts at constant volume flux.
fn spout(vi: u32, strip: u32) -> Curtain {
  var roots = array<f32, 15>(-3.91, -3.72, -3.61, -2.54, -1.94, -1.81, -1.09, -0.36, 0.53, 1.56, 1.84, 2.51, 2.63, 3.66, 3.86);
  let id = strip / SPOUT_SIDES;
  let side = (strip % SPOUT_SIDES + (vi & 1u)) % SPOUT_SIDES;
  let x = roots[id];
  let f = f32(vi >> 1u) / 88.0;
  let age = f * END_TIME;
  let launch = u_w.camPosTime.w - age;
  let c = releaseAt(x, launch, 2.0);
  let h = hash12(vec2f(x, 9.73));
  let k = hash12(vec2f(x, 1.33));
  let wing = sign(x) * smoothstep(3.12, 3.86, abs(x));
  let speed = c.speed + vec2f(0.16 * wing + 0.24 * (h - 0.5), 0.06 + 0.21 * k);
  let centre = trajectory(x, fallLip(x, launch) - 0.09, speed, age);
  let v = vec3f(speed.x + 0.168 * age, -GRAVITY * age, speed.y);
  let lateral = normalize(vec3f(v.z, 0.0, -v.x));
  let up = normalize(cross(v, lateral));
  let angle = TWO_PI * f32(side) / f32(SPOUT_SIDES) + 2.6 * h + f * 1.4;
  let radial = cos(angle) * lateral + sin(angle) * up;
  let radius = (0.027 + 0.052 * h) * sqrt(length(speed) / length(v)) *
               (0.58 + 0.61 * c.flow + 0.14 * cos(23.0 * launch + h * 10.0));
  let world = centre + radial * radius;
  return Curtain(u_w.viewProj * vec4f(world, 1.0), world,
    vec4f(x + radius * cos(angle), age, c.flow, f), 3.0, radial, vec2f(0.0, fallShadow(world)));
}

// Along a view ray, height is monotone. Submit the strips on either
// side of eye level far to near, keeping the three layers in place.
// One extra strip splits the row crossing eye level. As the eye moves,
// only a zero-area strip ever switches ends of the draw sequence.
fn curtainRow(strip: u32, side: u32, layer: f32) -> f32 {
  let height = HEIGHT - .282 * (2.0 - layer);
  let fall = max(0.0, height - u_w.camPosTime.y);
  let age = sqrt(2.0 * fall / GRAVITY);
  let cut = min(1.0, age / END_TIME) * f32(SHEET_ROWS);
  let top = strip <= u32(cut);
  let row = select(SHEET_ROWS - strip + u32(cut), strip, top);
  let edge = f32(row + side);
  return select(max(edge, cut), min(edge, cut), top);
}

// The launch time travels with each parcel. Equally spaced time samples
// concentrate geometry at the rounded lip and stretch it in free fall.
@vertex fn vs_curtain(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> Curtain {
  if (ii >= SHEET_STRIPS * 3u) {
    return spout(vi, ii - SHEET_STRIPS * 3u);
  }
  // Centre the index before dividing so these round to the same f32
  // coordinates as the 89 vertices on the last row of buildHeadwaters.
  let x = (f32(vi >> 1u) - 44.0) * 8.0 / 88.0;
  // Keep the core behind the continuous surface that meets the river.
  // Reordering entire layers made opacity jump as the eye crossed the lip.
  let layer = f32(ii / SHEET_STRIPS);
  // Row zero shares the river boundary. An overlapping coplanar strip
  // double-blends the water when looking across it from upstream.
  let row = curtainRow(ii % SHEET_STRIPS, vi & 1u, layer);
  let f = f32(row) / 45.0;
  let age = f * END_TIME;
  let launch = u_w.camPosTime.w - age;
  let c = releaseAt(x, launch, layer);
  let height = fallLip(x, launch) - 0.282 * (2.0 - layer) * (1.0 - 0.34 * c.split);
  let world = trajectory(x, height, c.speed, age);
  var slope = vec2f(0.0);
  if (layer == 2.0 && f < .21) {
    slope = lipSlope(x, launch) * (1.0 - smoothstep(.0, .21, f));
  }
  let normal = normalize(vec3f(-slope.x, 1.0, GRAVITY * age / c.speed.y - slope.y));
  return Curtain(u_w.viewProj * vec4f(world, 1.0), world, vec4f(x, age, c.flow, f),
    layer, normal, vec2f(c.split, fallShadow(world)));
}

fn airLight(view: vec3f, shade: f32, sky: vec3f) -> vec3f {
  let sun = u_w.sunDirBias.xyz;
  let rim = max(0.0, -dot(sun, view));
  return 0.92 * sky + u_w.sunColorFloatBias.rgb * (0.14 + 0.86 * shade) *
    (0.30 + 0.55 * max(0.0, sun.y) + 0.94 * rim * rim * rim * rim);
}

@fragment fn fs_curtain(i: Curtain) -> @location(0) vec4f {
  let x = i.stream.x;
  let age = i.stream.y;
  let f = i.stream.w;
  let launch = age - u_w.camPosTime.w;
  let thread = i.layer > 2.5;
  let layer = min(2.0, i.layer);
  let breakup = smoothstep(0.10, 0.93, f);
  let wet = 1.0 - smoothstep(0.02, 0.40, f);
  // Flow coordinates stretch vertically as the sheet accelerates. Fine
  // air inclusions are advected with the larger turbulent folds.
  let fold = textureSample(foamTex, linRep, vec2f(0.092 * x, 0.38 * launch) + layer * 0.31);
  let u = x + (fold.g - 0.5) * (0.20 + 0.60 * breakup);
  let strand = textureSample(foamTex, linRep, vec2f(u * 0.39, launch * 0.24) + layer * 0.63);
  let flecks = textureSample(foamTex, linRep, vec2f(u * 0.63, launch * 1.54) + fold.ba * 0.015);
  // Deflection and opacity use the same shallow spots. The separated
  // ribbons gradually fill in with air as they reach the plunge pool.
  let cut = i.detail.x * (1.0 - 0.63 * breakup);
  let fibre = 0.39 * strand.r + 0.26 * strand.g + 0.12 * fold.r + 0.23 * flecks.r;
  let mass = i.stream.z + (fibre - 0.5) * (0.94 + breakup * 0.65) + 0.48 * (fold.g - 0.5) - 0.57 * cut;
  let threshold = 0.13 + 0.122 * layer + 0.21 * breakup;
  let sheet = smoothstep(threshold - 0.15, threshold + 0.21, mass + 0.18 * wet);
  let border = 1.0 - smoothstep(3.06, 4.0, abs(u) + 0.74 * (0.5 - fibre));
  let edge = mix(border, 1.0 - smoothstep(3.81, 4.0, abs(x)), wet);
  let drops = smoothstep(0.12, 0.64, mass + 0.19 * wet - 0.14 * breakup);
  // Water separates into beads along each detached runnel as it falls.
  // Break opacity at the same moving gaps as the surrounding spray.
  let beads = smoothstep(.29, .67, .72 * flecks.r + .28 * strand.g);
  let threadCover = drops * smoothstep(.06, .22, f) * mix(1., beads, smoothstep(.05, .31, f));
  let cover = select(sheet * edge, threadCover, thread);
  let view = normalize(u_w.camPosTime.xyz - i.world);
  // Derivatives follow the folding geometry. Keep the broad analytical
  // normal in the mix to suppress faceting on long, stretched triangles.
  let area = cross(dpdx(i.world), dpdy(i.world));
  let front = area * sign(dot(area, i.normal)) * inverseSqrt(max(dot(area, area), 1e-18));
  let base = select(mix(i.normal, front, 0.52 * smoothstep(.16, .52, f)), i.normal, thread);
  let slope = mix(fold.ba, strand.ba, 0.44) - 0.5;
  let n = normalize(base + vec3f(slope.x, slope.y, -slope.y * wet) * (0.72 - wet * 0.43));
  let glint = max(0.0, dot(reflect(-u_w.sunDirBias.xyz, n), view));
  let sky = textureSampleLevel(skyCube, linClamp, vec3f(0.0, 1.0, 0.0), u_w.absorptionSkyLod.w).rgb;
  let direct = u_w.sunColorFloatBias.rgb * i.detail.y;
  // A clear wet lip reflects the sky and the river's colour. Air takes
  // over progressively instead of colouring the entire drop white.
  let scatter = smoothstep(0.27, 0.94, fibre + breakup * 0.23 + 0.085 * layer
              + 0.18 * (mass - 0.55) - 0.31 * wet + select(0.0, 0.12, thread));
  let shade = max(0.09, 0.15 + 0.22 * layer + 0.26 * fibre + 0.62 * (fold.g - 0.5));
  let light = airLight(view, i.detail.y, sky);
  var jade = u_w.scatterGlint.rgb * vec3f(1.60, 1.42, 1.13) * light * (0.42 + fold.g + 0.44 * strand.g);
  if (wet > 0.0) {
    let reflected = textureSampleLevel(skyCube, linClamp, reflect(-view, n), 1.35 + 2.7 * scatter).rgb;
    let fresnel = 0.02 + 0.98 * pow(1.0 - min(abs(dot(view, n)), 1.0), 5.0);
    jade = mix(jade, reflected, fresnel * wet);
  }
  let facing = clamp(dot(n, u_w.sunDirBias.xyz), 0.0, 1.0);
  let white = light * shade * (0.43 + 0.78 * flecks.r) * (0.73 + 0.50 * facing);
  var color = mix(jade, white, scatter) + direct * pow(glint, 76.0) * (1.0 - 0.74 * breakup);
  // The two faces of a jet both blend. Keep the silhouette translucent.
  var opacity = cover * select(0.86 - 0.075 * layer, .13 + .21 * abs(dot(n, view)), thread);
  let q = vec2f(x, launch);
  let dx = dpdx(q);
  let dy = dpdy(q);
  if (i.layer == 2.0 && f < .35) {
    // The outer surface is optically deep until the falling water
    // stretches into ribbons. Vary the separation with the local flux.
    let depth = .17 + .09 * clamp(mass, 0., 1.);
    let skin = 1.0 - smoothstep(.10, depth + .09, f);
    let clear = brinkColor(q, dx, dy, i.clip, normalize(i.normal), view, sky, direct, linRep, linClamp);
    let mist = marineMist(distance(u_w.camPosTime.xyz, i.world), u_w.opticsParams.w);
    let wetColor = mix(clear, marineLight(-view, u_w.sunDirBias.xyz, u_w.sunColorFloatBias.rgb, sky), mist);
    color = mix(color, wetColor, 1.0 - smoothstep(.0, depth, f));
    // Feather only after leaving the bank. Keep the whole 8 m join
    // covered, but never expose a ruler-straight outside edge in air.
    let bank = smoothstep(.01, .14, f) * smoothstep(3.69, 4., abs(x) + .15 * (.5 - fibre));
    opacity = mix(opacity, 1.0 - bank, skin);
  } else if (thread && f < .35) {
    // The strands draw after the sheets. From above and upstream their
    // roots pass behind the opaque crest, then emerge in the broken flow.
    let behind = smoothstep(.24, .50, -view.z) * smoothstep(.0, .30, view.y);
    opacity *= 1.0 - behind * (1.0 - smoothstep(.20, .35, f));
  } else if (i.layer < 2.0) {
    opacity *= smoothstep(.07, .23, f);
  }
  // Blend into the foamy pool before the depth test cuts off each sheet.
  // The highest possible wave is 0.144 m, so the fade finishes below 0.34 m.
  if (i.world.y < 0.34) {
    let clearance = i.world.y - poolSurfaceHeight(i.world.xz);
    opacity *= smoothstep(0.0, 0.18, clearance);
  }
  return vec4f(color * opacity, opacity);
}

struct Plume {
  @builtin(position) clip: vec4f,
  @location(0) uv: vec2f,
  @location(1) @interpolate(flat) rgba: vec4f,
  @location(2) @interpolate(flat) detail: vec3f, // mist seed or droplet highlight, resolution
  @location(3) wallX: f32,
};

@vertex fn vs_plume(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> Plume {
  // Draw the low vapour first, then loose streams, then backlit splash.
  let upper = ii >= 3712u;
  let vapor = ii < 104u || (upper && (ii & 15u) == 0u);
  let falling = !vapor && ii < 2048u;
  let feather = falling && ii < 512u;
  let id = f32(ii);
  let life = select(select(select(1.04, FLIGHT, falling), 2.45, vapor), select(.63, 1.52, vapor), upper);
  let tick = u_w.camPosTime.w / life + hash12(vec2f(id, 2.73));
  let t = fract(tick);
  let age = t * life;
  let seed = vec2f(id, floor(tick));
  let a = hash12(seed + 1.37);
  let b = hash12(seed + 8.52);
  let c = hash12(seed + 19.3);
  let d = hash12(seed + 26.5);
  let x = select((a - 0.5) * 7.94, sign(a - 0.5) * (3.04 + 0.91 * d), feather);
  var pos: vec3f;
  var v: vec3f;
  var radius: f32;
  var opacity: f32;
  if (upper) {
    // Use the existing spray draw for both short drops as well as the
    // main cataract. These smaller splash arcs disperse in the flow.
    let origin = select(vec3f(-0.13380, 16.39110, -4.150), vec3f(0.65472, 20.33930, -11.450), ii >= 3904u);
    let launch = origin + vec3f((a - .5) * 5.7, .05, .38 * (d - .5));
    let speed = vec3f((a + b - 1.0) * 1.33, 1.19 + 2.51 * c * c, .62 + 1.9 * d);
    if (vapor) {
      v = vec3f(.24 * speed.x, .13 + .63 * c, .61 * speed.z);
      pos = launch + age * v;
      radius = .39 + .34 * age;
      opacity = .15;
    } else {
      let g = vec3f(0, -GRAVITY, 0);
      pos = launch + age * (speed + .5 * age * g);
      v = speed + age * g;
      radius = .006 + .013 * b;
      opacity = .69 * smoothstep(.0, .095, pos.y - origin.y);
    }
  } else if (ii < 24u) {
    // Part of the impact plume recirculates against the wet wall.
    // Spread these wisps along the toe, behind the main impact.
    let across = (id + a) / 24.0 - .5;
    v = vec3f(.53 * (b - .5), .73 + .86 * c, .16 + .21 * d);
    pos = vec3f(7.8 * across, .09, .79 + .25 * b) + age * v;
    radius = .49 + .32 * age;
    opacity = .23;
  } else if (falling) {
    let launch = u_w.camPosTime.w - age;
    let source = releaseAt(x, launch, 2.0);
    let speed = source.speed + vec2f((b - 0.5) * 1.11, 0.72 * (c - 0.36));
    pos = trajectory(x, fallLip(x, launch), speed, age);
    v = vec3f(speed.x + 0.168 * age, -GRAVITY * age, speed.y);
    radius = select(0.005 + 0.014 * d, 0.045 + 0.12 * t, feather);
    opacity = select(0.59, 0.14, feather) * smoothstep(0.15, 0.56, t) * (1.0 - source.split * 0.63);
  } else {
    // The plume follows the landing point of the same parcels, even when
    // a strong spout carries a pulse further out into the pool.
    let source = releaseAt(x, u_w.camPosTime.w - age - FLIGHT, 2.0 * b);
    let landing = trajectory(x, HEIGHT, source.speed, FLIGHT);
    let origin = vec3f(landing.x, 0.07, landing.z);
    let dir = vec2f(cos(TWO_PI * d), sin(TWO_PI * d));
    if (vapor) {
      v = vec3f(0.45 + 1.08 * dir.x + 0.22 * x, 0.16 + 1.63 * c * c, 0.71 + 0.54 * dir.y);
      pos = origin + age * v;
      radius = 0.54 + 0.38 * age;
      opacity = 0.21 * (0.64 + 0.55 * source.flow);
    } else {
      let velocity = vec3f(dir.x * 3.4, 1.68 + c * c * 5.75, 2.1 + dir.y * 2.5);
      let drag = exp(-1.33 * age);
      let terminal = vec3f(0.66, -GRAVITY / 1.33, 0.14);
      v = mix(terminal, velocity, drag);
      pos = origin + terminal * age + (velocity - terminal) * ((1.0 - drag) / 1.33);
      radius = 0.007 + 0.016 * b;
      opacity = 0.91 * smoothstep(0.0, 0.13, pos.y);
    }
  }
  let center = (u_w.viewMat * vec4f(pos, 1.0)).xyz;
  let speed = (u_w.viewMat * vec4f(v, 0.0)).xy;
  let along = normalize(speed + vec2f(0.0001, 0.0));
  var corners = array<vec2f, 3>(vec2f(-1.733, -1.0), vec2f(1.733, -1.0), vec2f(0.0, 2.0));
  let uv = corners[vi];
  let r = max(radius, -center.z * 0.72 / max(u_w.sprayParams.w, 1.0));
  let extent = select(r + min(0.006 * length(speed), 6.0 * r), select(1.52, 2.9, feather) * r, vapor || feather);
  let p = center.xy + along * (uv.x * extent) + vec2f(-along.y, along.x) * (uv.y * r);
  let clip = u_w.projMat * vec4f(p, center.z, 1.0);
  let plumeFade = smoothstep(0.0, 0.08, t) * (1.0 - smoothstep(0.56, 1.0, t));
  let fade = select(plumeFade, smoothstep(0.0, 0.8, pos.y), falling);
  let sky = textureSampleLevel(skyCube, linClamp, vec3f(0.0, 1.0, 0.0), u_w.absorptionSkyLod.w).rgb;
  let light = airLight(normalize(u_w.camPosTime.xyz - pos), fallShadow(pos), sky) * (0.89 + 0.48 * b);
  var detail = vec3f(a, 0.0, -1.0);
  if (!vapor && !feather) {
    // Resolve a glint on the sun-facing side of larger droplets. Project
    // into their velocity-aligned sprite coordinates once per vertex.
    let sun = (u_w.viewMat * vec4f(u_w.sunDirBias.xyz, 0.0)).xy;
    let glint = vec2f(dot(sun, along), dot(sun, vec2f(-along.y, along.x)));
    let pixels = radius * u_w.sprayParams.w / max(-center.z, .01);
    detail = vec3f(glint * .49, smoothstep(1.25, 4.0, pixels));
  }
  // Project each wall wisp's full footprint onto the bank axis. A fade
  // at the sprite centre alone leaves a sharp patch at the river edge.
  let wallX = select(0.0, pos.x + dot(u_w.viewMat[0].xy, p - center.xy), ii < 24u);
  return Plume(clip, uv, vec4f(light, opacity * fade * radius / r), detail, wallX);
}

@fragment fn fs_plume(i: Plume) -> @location(0) vec4f {
  let edge = max(0.0, 1.0 - dot(i.uv, i.uv));
  if (edge <= 0.0 || i.rgba.a < 0.0005) { discard; }
  var mask = smoothstep(0.01, 0.93, edge);
  if (i.detail.z < 0.0) {
    let noise = textureSampleLevel(foamTex, linRep, i.uv * 0.069 + i.detail.x, 1.0);
    mask = edge * edge * (0.08 + 0.76 * noise.g + 0.26 * noise.r);
    mask *= 1.0 - smoothstep(1.96, 2.94, abs(i.wallX));
  } else if (i.detail.z > 0.0) {
    // Let the curtain show through the centre. Keep distant drops at
    // their original integrated coverage once the glint is subpixel.
    let offset = i.uv - i.detail.xy;
    let sparkle = 1.0 - smoothstep(0.0, .16, dot(offset, offset));
    mask = mix(mask, mask * (.24 + .52 * (1.0 - edge)) + .62 * sparkle, i.detail.z);
  }
  let alpha = i.rgba.a * mask;
  return vec4f(i.rgba.rgb * alpha, alpha);
}
