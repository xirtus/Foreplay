// Generated from Ultra Water (MIT, (c) 2026 Humpalumps) src/water/RiverSurface.js RIVER_WGSL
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
@group(0) @binding(1) var repeatSmp: sampler;
@group(0) @binding(2) var clampSmp: sampler;
@group(0) @binding(3) var cmpSmp: sampler_comparison;
@group(0) @binding(4) var flowField: texture_2d<f32>;
@group(0) @binding(5) var slopes: texture_2d_array<f32>;
@group(0) @binding(6) var foamTex: texture_2d<f32>;
@group(0) @binding(7) var skyCube: texture_cube<f32>;
@group(0) @binding(8) var sunShadowTex: texture_depth_2d;
@group(0) @binding(9) var floatShadowTex: texture_depth_2d;
@group(0) @binding(10) var springCells: texture_2d<f32>;
@group(0) @binding(11) var springFilm: texture_2d<f32>;
@group(1) @binding(0) var sceneTex: texture_2d<f32>;
@group(1) @binding(1) var depthTex: texture_depth_2d;
@group(1) @binding(2) var reflTex: texture_2d<f32>;

fn sampleFloatShadow(p: vec3f) -> f32 {
  let bias = u_w.sunColorFloatBias.w;
  if (bias <= 0.0) { return 1.0; }
  let sc = u_w.floatShadowMatrix * vec4f(p, 1.0);
  let uv = vec2f(sc.x * 0.5 + 0.5, 0.5 - sc.y * 0.5);
  let z = sc.z;
  if (any(uv <= vec2f(0.0)) || any(uv >= vec2f(1.0)) || z <= 0.0 || z >= 1.0) { return 1.0; }
  return textureSampleCompareLevel(floatShadowTex, cmpSmp, uv, clamp(z - bias, 0.0, 1.0));
}

fn sampleSunShadowOnly(p: vec3f) -> f32 {
  let sc = u_w.sunShadowMatrix * vec4f(p, 1.0);
  let uv = vec2f(sc.x * 0.5 + 0.5, 0.5 - sc.y * 0.5);
  let z = sc.z;
  if (any(uv <= vec2f(0.0)) || any(uv >= vec2f(1.0)) || z <= 0.0 || z >= 1.0) { return 1.0; }
  return textureSampleCompareLevel(sunShadowTex, cmpSmp, uv, clamp(z - u_w.sunDirBias.w, 0.0, 1.0));
}

fn sampleCombinedShadow(p: vec3f) -> f32 {
  return min(sampleSunShadowOnly(p), sampleFloatShadow(p));
}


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


struct RiverVertex {
  @builtin(position) clip: vec4f,
  @location(0) wp: vec3f,
  @location(1) tilt: vec2f,
  @location(2) current: vec4f,
  @location(3) travel: vec2f,
};
fn field(p: vec2f) -> vec4f {
  
  let q=vec2f(p.x-54.*smoothstep(65.,125.,p.y),p.y);
  let f = textureSampleLevel(flowField, clampSmp, riverUV(q), 0.0);
  return mix(f, vec4f(.42,.95,6.,.06), smoothstep(115.0, 121.0, p.y));
}

@vertex fn vs(@builtin(vertex_index) index: u32) -> RiverVertex {
  let row = f32(index / 145u);
  let z = row * POOL_STEP;
  let along = max(z - 20.0, 0.0);
  let centre = 54.*smoothstep(65.,125.,z) + 6.0 * sin(along * 0.105) + 4.0 * sin(along * 0.053);
  let width = mix(POOL_RADIUS, 12.0, smoothstep(20.0, 34.0, z));
  let x = centre + width * (f32(index % 145u) / POOL_MID - 1.0);
  let p = vec2f(x,z);
  let wave = poolWave(p, field(p), u_w.camPosTime.w);
  var o: RiverVertex;
  o.wp = vec3f(x, mix(wave.x,.011,smoothstep(105.,116.,z)), z);
  o.travel.x=(x-centre)/width;
  o.tilt = wave.yz;
  o.clip = u_w.viewProj * vec4f(o.wp,1.0);
  return o;
}

fn depth(uv: vec2f) -> f32 {
  let res = u_w.resolutionNearFar;
  let px = clamp(vec2i(uv * res.xy), vec2i(0), vec2i(res.xy) - 1);
  return linearDepthRZ(textureLoad(depthTex, px, 0), res.z, res.w);
}

// The elevated channel shares the pool's refracted scene, shadow and wave
// maps. Longitudinal texture coordinates are elapsed travel time, so white
// streaks lengthen down a chute and gather at its foot.
@vertex fn vs_upper(@location(0) base: vec3f, @location(1) crossTime: vec2f,
                    @location(2) flow: vec3f) -> RiverVertex {
  let time = u_w.camPosTime.w;
  let x = base.x;
  let z = base.z;
  let across = crossTime.x;
  let grade = flow.x;
  let speed = 2.0 + 4.6 * smoothstep(0.06, 1.55, grade);
  let launch = time - crossTime.y;
  let height = fallLip(x, launch);
  let lip = 1.0 - smoothstep(0.0, 0.96, -z);
  let thread = sin(across * 21.0 + 1.2 * sin(z * 2.2 + 4.2 * across));
  let phase = (crossTime.y - time) * 7.1 + 3.2 * across;
  let wave = 0.043 * sin(phase) + 0.024 * cos(2.5 * phase + 2.3 * x);
  let roller = (0.038 * thread + 0.09 * sin(3.1 * z + 2.5 * across - time)) * flow.z;
  var o: RiverVertex;
  
  // The head of the spring runs into rock, never a vertical cut in air.
  let spring=3.6*smoothstep(128.,135.,-z);
  o.wp = vec3f(x,mix(base.y + wave + roller,height,lip)-spring,z);
  o.clip = u_w.viewProj * vec4f(o.wp, 1.0);
  o.tilt = vec2f(flow.y + 0.044 * cos(phase) + 0.057 * thread, -grade + 0.13 * cos(phase));
  if (lip > 0.0) {
    // Follow the ridges of the same water leaving the sill. A flat normal
    // here produced an unbroken strip of sky when looking downstream.
    o.tilt = mix(o.tilt, lipSlope(x, launch), lip);
  }
  // The UV clock already contains lateral advection on the upper mesh.
  // The fragment uses speed for froth and surface contact.
  o.current = vec4f(0.0, speed, 1.0,
    clamp(flow.z * (1.0 + 0.22 * thread) + (0.39 + 0.23 * thread) *
          (1.0 - smoothstep(0.0, 2.12, -z)), 0.0, 1.0));
  o.travel = crossTime;
  return o;
}

fn shadeRiver(i: RiverVertex, upper: bool) -> vec4f {
  let p = i.wp.xz;
  var f = i.current;
  if (!upper) { f = field(p); }
  let t = u_w.camPosTime.w;
  let eye = u_w.camPosTime.xyz - i.wp;
  let dist = length(eye);
  let V = eye / dist;
  var dx = dpdx(p); var dy = dpdy(p);
  // Overlapping phases hide the reset of each advected patch. Keep the
  // sample footprint continuous at the wrap and through narrow eddies.
  let a = fract(t / 2.8 + 0.052 * p.x + 0.031 * p.y);
  let b = fract(a + 0.5);
  let w = smoothstep(0.0, 1.0, abs(a * 2.0 - 1.0));
  var p0 = p - f.xy * (a - 0.5) * 2.8;
  var p1 = p - f.xy * (b - 0.5) * 2.8 + vec2f(2.73, 3.62);
  var dx1 = dx; var dy1 = dy;
  if (upper) {
    let s = i.travel;
    let shear = s.x * s.x * 0.64 + 0.075 * sin(6.1 * s.x + p.y);
    p0 = vec2f(s.x * 5.1, (s.y - t) * 2.8 + shear);
    p1 = vec2f(s.x * 3.4 + 0.37, (s.y - t) * 1.83 + 1.8 * shear);

    // The plunge jet decelerates and sheds two small counter-rotating
    // eddies into the shallow margins. Advect the same foam and normals
    // through the return current without a screen-space particle pass.
    if(p.y < -113. && p.y > -120.5){
      let side=select(-1.,1.,s.x>0.);
      let eddy=vec2f((s.x-.51*side)*3.8,p.y+117.74+.42*side);
      let weight=1.-smoothstep(.24,1.64,length(eddy));
      let angle=side*(1.47+.92*sin(t*2.63+.7*side))*weight;
      let delta=(cos(angle)-1.)*eddy+sin(angle)*vec2f(-eddy.y,eddy.x);
      p0+=delta*vec2f(1.28,1.4);
      p1+=delta*vec2f(.85,.91);
    }
    dx = dpdx(p0);
    dy = dpdy(p0);
    dx1 = dpdx(p1);
    dy1 = dpdy(p1);
  }
  let large = mix(textureSampleGrad(slopes, repeatSmp, p0 / 12.0, 2, dx / 12.0, dy / 12.0).xy,
                  textureSampleGrad(slopes, repeatSmp, p1 / 12.0, 2, dx1 / 12.0, dy1 / 12.0).xy, w);
  let small = mix(textureSampleGrad(slopes, repeatSmp, p0 / 2.1, 3, dx / 2.1, dy / 2.1).xy,
                  textureSampleGrad(slopes, repeatSmp, p1 / 2.1, 3, dx1 / 2.1, dy1 / 2.1).xy, w);
  let froth = mix(textureSampleGrad(foamTex, repeatSmp, p0 * 0.14, dx * 0.14, dy * 0.14),
                  textureSampleGrad(foamTex, repeatSmp, p1 * 0.14, dx1 * 0.14, dy1 * 0.14), w);
  let Q = vec2f(max(abs(p.x) - 3.1, 0.0), p.y - 3.65);
  let plume = select(1.0 - smoothstep(0.15, 5.3, length(Q) + 1.25 * (froth.g - 0.5)), f.w, upper);
  let mixing = max(f.w, plume);
  var slope = i.tilt + (large + small * 0.82) * (0.27 + 0.64 * mixing) + (froth.ba - 0.5) * mixing * 0.72;
  var lace = froth.r * 0.69 + froth.g * 0.31;
  var openness = 0.0;
  var entrainment = 1.0;
  let rapid = smoothstep(2.35, 4.85, f.y);
  if (upper) {
    // Use one advected streak map for the narrow ridges in the clear
    // water as well as the foam carried through them over the brink.
    let stretch = vec2f(.91, .19);
    // Bend and bunch the streaks on steep drops. Warp a bounded offset,
    // never the running clock, so a change of grade cannot shear the UVs
    // further apart over time. Include that distortion in the mip footprint.
    let drift = rapid * (.16 * large + .055 * small + .064 * (froth.gr - .5));
    let streaks = textureSampleGrad(foamTex, repeatSmp, p0 * stretch + .037 * froth.ba + drift,
                                   dx * stretch + dpdx(drift), dy * stretch + dpdy(drift));
    slope += (streaks.ba - 0.5) * vec2f(.31, .11) * (.45 + .55 * mixing);
    let strands = .68 * streaks.r + .32 * streaks.g;
    openness = smoothstep(.31, .69, mix(strands, froth.g, .32 * rapid));
    lace = mix(lace, strands, .38 - .14 * rapid);
    // A several-metre plume must still have small, clear holes in it.
    // Use the same travel clock at a shorter wavelength on steep drops.
    if (rapid > 0.0) {
      let scale = vec2f(1.67, 1.34);
      let cells = textureSampleGrad(foamTex, repeatSmp, p0 * scale + .6 * drift, dx * scale, dy * scale);
      let pores = smoothstep(.18, .68, .72 * cells.r + .28 * cells.g);
      entrainment = mix(1.0, .38 + .62 * pores, rapid);
      lace = mix(lace, cells.r, .32 * rapid);
    }
  }

  let springDx=dpdx(vec2f(p.x,p.y-.49*i.wp.y));
  let springDy=dpdy(vec2f(p.x,p.y-.49*i.wp.y));

  var springAir=0.;
  var microLight=1.;
  var intake=0.;
  if(upper && p.y < -109. && dist<72.){
    let detail=smoothstep(109.,114.,-p.y)*(1.-smoothstep(48.,72.,dist));
    let s=i.travel.x;
    let run=vec2f(p.x,p.y-.49*(i.wp.y-59.3));
    let stone=p-vec2f(-2.8,-121.05);
    let flanks=exp(-1.63*stone.x*stone.x-.62*stone.y*stone.y);
    let lee=p-vec2f(-1.2,-118.4);
    let spiral=vec2f(lee.y,-lee.x)*exp(-.82*dot(lee,lee));
    let drift=vec2f(-.41+flanks*stone.x*3.,1.5+2.8*rapid-.64*min(1.,abs(s)))+spiral*2.;
    let phase=fract(1.46*t+.075*p.x+.032*p.y);
    let turn=fract(phase+.5);
    let fade=smoothstep(0.,1.,abs(2.*phase-1.));
    let a0=run-drift*((phase-.5)*.685);
    let a1=run-drift*((turn-.5)*.685)+vec2f(1.36,3.71);
    let filmScale=vec2f(.49,.318);
    let tuft=mix(textureSampleGrad(springFilm,repeatSmp,a0*filmScale,springDx*filmScale,springDy*filmScale),
                 textureSampleGrad(springFilm,repeatSmp,a1*filmScale,springDx*filmScale,springDy*filmScale),fade);
    let folds=mix(textureSampleGrad(foamTex,repeatSmp,a0*.178,springDx*.178,springDy*.178),
                  textureSampleGrad(foamTex,repeatSmp,a1*.178,springDx*.178,springDy*.178),fade);
    let front=p.y+119.45+.48*sin(2.31*p.x)-.23*cos(4.21*p.x)+.63*(folds.r-.5);
    let plumeCore=exp(-.53*front*front-1.47*s*s);
    let trailing=smoothstep(-120.,-118.,p.y)*(1.-smoothstep(-118.,-111.,p.y));
    let returnFlow=trailing*(1.-smoothstep(.1,.5,abs(abs(s)-.51+.145*(folds.g-.5))));
    let flap=smoothstep(.23,.86,folds.r+.28*folds.g+.20*tuft.r);
    let tongues=clamp(.64*plumeCore+.33*flanks+.24*rapid+.28*returnFlow+
                       .37*length(spiral)+.11*mixing,0.,1.);
    let film=clamp(tuft.r+.82*(tuft.r-tuft.g),0.,1.);
    let raft=smoothstep(.74-.61*tongues,1.18-.61*tongues,film+.35*(flap-.4));
    let capScale=1.63;
    let cells=mix(textureSampleGrad(springCells,repeatSmp,a0*capScale,springDx*capScale,springDy*capScale),
                  textureSampleGrad(springCells,repeatSmp,a1*capScale,springDx*capScale,springDy*capScale),fade);
    let rim=cells.g-.41*cells.r;
    springAir=detail*clamp((.14+.86*raft)*tongues*(.99+.46*rim)+.13*flap*plumeCore,0.,1.);
    microLight=clamp(.8+.37*rim+.52*dot(tuft.ba-.5,u_w.sunDirBias.xz)+.32*folds.g,.42,1.48);
    intake=detail*clamp(.54*rapid+.63*plumeCore+.43*returnFlow,0.,1.);
    let wrinkle=sin(9.*a0.x+3.*a0.y+1.7*folds.g)*(1.-fade)+
                sin(9.*a1.x+3.*a1.y+1.7*folds.g)*fade;
    slope+=detail*((.24+.33*tongues)*(folds.ba-.5)+(.57+.87*tongues)*(tuft.ba-.5)+
            .21*springAir*(cells.ba-.5)+vec2f(.14*wrinkle,.13*(flap-.45)));
  }
  let N = normalize(vec3f(-slope.x, 1.0, -slope.y));
  let uv = i.clip.xy / u_w.resolutionNearFar.xy;
  let ns = (u_w.viewMat * vec4f(N.x,0.0,N.z,0.0)).xy * vec2f(1.0,-1.0);
  let wd = linearDepthRZ(i.clip.z, u_w.resolutionNearFar.z, u_w.resolutionNearFar.w);
  let sd = depth(uv);
  let cosV = max(dot(-V, u_w.camFwdSide.xyz), 0.05);
  let path = max(sd - wd, 0.0) / cosV;
  let ruv = uv + ns * u_w.opticsParams.y * min(path * 0.48, 0.69);
  let rd = depth(ruv);
  let keep = smoothstep(wd, wd + 0.28, rd) * (1.0 - smoothstep(0.35 + path * 0.3, 0.86 + path, abs(rd - sd)));
  let bed = textureSampleLevel(sceneTex, clampSmp, mix(uv, ruv, keep), 0.0).rgb;
  let thick = mix(path, max(rd - wd, 0.0) / cosV, keep);
  let L = u_w.sunDirBias.xyz;
  let sun = u_w.sunColorFloatBias.xyz;
  let direct = sun * sampleCombinedShadow(i.wp);
  let sky = textureSampleLevel(skyCube, clampSmp, vec3f(0,1,0), u_w.absorptionSkyLod.w).rgb;
  let light = sky + direct * max(L.y,0.0);
  let tr = exp(-u_w.absorptionSkyLod.xyz * thick);
  let tint = u_w.scatterGlint.xyz * vec3f(1.6,1.42,1.13) * (light + 0.12 * sun);
  var body = bed * tr + tint * (1.0 - tr);
  if (upper && p.y > -3.2) {
    // Behind the sill the depth texture suddenly sees the plunge pool
    // sixteen metres below. Transition from the submerged bed to the
    // transmitted colour of the falling sheet before that depth break.
    // -V.z is the downstream component of the incident ray.
    let lip = 1.0 - smoothstep(0.0, 3.2, -p.y);
    // Project this wave vertex onto the bed plane. The transmitted bed
    // must be fully faded before the ray clears its downstream edge.
    // Vary the start of the fade, keeping the far side of it opaque.
    let toBed = max(0.0, i.wp.y - 15.5) * max(0.0, -V.z) / max(.12, V.y);
    let exitDist = -p.y - toBed;
    let crest = (1.0 - smoothstep(.06, .82 + .48 * froth.g, exitDist))
              * (1.0 - smoothstep(2.42, 3.2, -p.y));
    let blend = mix(lip * lip, 1.0, crest) * smoothstep(0.03,0.55,path);
    let sheet = tint * (0.41 + 0.49 * froth.g + 0.29 * froth.r + 0.34 * (openness - 0.5));
    body = mix(body, sheet, blend);
  }
  let aerated = mixing * (0.38 + 0.62 * froth.g) * smoothstep(0.0,0.28,path);
  body = mix(body, vec3f(0.12,0.36,0.34) * light, aerated * 0.74);

  let R = reflect(-V,N);
  var refl = textureSampleLevel(skyCube, clampSmp, vec3f(R.x,max(0.0,R.y),R.z), 1.0 + mixing * 2.0).rgb;
  // The planar camera is mirrored in the pool at y=0. It cannot describe
  // the upper channel, which instead reflects the sky and shaded gorge.
  if (upper) {
    let visibleSky = smoothstep(0.18, 0.63, R.y - 0.31 * abs(R.x));
    refl = mix(sky * vec3f(0.088,0.135,0.113), refl, visibleSky);
  } else if (u_w.underFlags.w > 0.5) {
    let pc = u_w.reflMatrix * vec4f(p.x,0.0,p.y,1.0);
    let puv = pc.xy / max(abs(pc.w),1e-5) + ns * u_w.opticsParams.z * 1.52;
    let planar = textureSampleLevel(reflTex, clampSmp, puv, 0.45 + mixing * 2.1) * planarFade(u_w.camPosTime.y);
    refl = planar.rgb + refl * (1.0 - planar.a);
  }
  let ndv = clamp(dot(N,V),0.0,1.0);
  // The broad sky reflection and the sun have different incident angles.
  // Use the same Gelatin dielectric response as the sea. Filter unresolved
  // broken surfaces to keep subpixel glints stable as the current moves.
  let waterF0 = vec3f(0.0204);
  let F = fSch(ndv, waterF0).x;
  let nx = dpdx(N); let ny = dpdy(N);
  let rough = max(0.017, u_w.opticsParams.x) + 0.06 * mixing;
  let alpha = sqrt(rough * rough + min(.07, .2 * (dot(nx,nx) + dot(ny,ny))));
  let H = safeNormalize(L + V, N);
  let nl = max(dot(N,L), 0.0);
  let spec = dGgx(clamp(dot(H,N), 0.0, 1.0), alpha) * vGgx(ndv, nl, alpha) * nl;
  let sparkle = min(1.25, fSch(dot(V,H), waterF0).x * spec);
  var col = mix(body,refl,F) + direct * sparkle * u_w.scatterGlint.w;

  let speed = length(f.xy);
  let contact = (1.0 - smoothstep(0.04,0.52,path)) * smoothstep(0.06,0.5,speed);
  let wake = smoothstep(0.23,0.8,f.w);
  var air: f32;
  if (upper) {
    // Separate strands of glassy water survive between the foamy ones.
    // Carry the pattern downstream with the same clock as the rollers.
    let strand = sin(12.4 * p0.x + 1.3 * sin(3.7 * p0.x + .84 * p0.y));
    // The froth stretches along the flow over each steep step. Narrow,
    // irregular windows of clear water interrupt the sunlit white sheets.
    let ribbons = 1.0 - mix(.26, .43, rapid) * (1.0 - openness);
    let churn = mix(.16 * strand, .24 * (openness - .5), rapid);
    air = clamp(mixing * (.53 + .61 * froth.g + churn) * ribbons + contact * (.21 + .31 * openness), 0.0,1.0);
  } else {
    // The fastest current wraps the rock shoulders. Let clear channels
    // reach the stone in the slower eddies, without losing the plume.
    let drive = smoothstep(.4, 2.1, speed);
    let surge = smoothstep(.31, .71, lace + .12 * drive);
    // The flow field contains both obstacle proximity and downstream
    // turbulence in f.w. Avoid counting the same contact twice at the edge.
    let shelter = (1.0 - drive) * (1.0 - smoothstep(.0, .65, f.z));
    air = clamp(.86 * plume + (.59 - .26 * shelter) * wake + contact * (.06 + .29 * surge), 0.0, 1.0);
  }
  let filaments = smoothstep(0.74,0.95,lace + 0.14 * mixing) * smoothstep(0.34,1.7,speed);
  let cover = max(smoothstep(0.88 - 0.72 * air, 1.12 - 0.67 * air, lace) * air, 0.32 * filaments);
  let white = u_w.foamTintCaustic.xyz * (sky + direct * (0.32 + 0.68 * max(dot(N,L),0.0)))
    * (0.62 + 0.48 * froth.g) * select(1.0, .56, upper);
  col = mix(col,white,cover * entrainment * smoothstep(0.0,0.065,path));
  if (upper) {
    let q = vec2f(p.x, i.travel.y - t);
    let qx = dpdx(q);
    let qy = dpdy(q);
    if (p.y > -1.15) {
      let normal = normalize(vec3f(-i.tilt.x, 1.0, -i.tilt.y));
      let crestColor = brinkColor(q, qx, qy, i.clip, normal, V, sky, direct, repeatSmp, clampSmp);
      col = mix(col, crestColor, 1.0 - smoothstep(.0, 1.15, -p.y));
    }
  }

  if(upper && p.y < -112.) {
    // Sun and sky are occluded within the cleft. At the landing the
    // broken sheet entrains a narrow plume with transparent edge holes.
    col=mix(col,col*vec3f(.43,.67,.76),intake);
    col=mix(col,white*1.33*microLight,springAir*smoothstep(.0,.14,path));
    let vault=smoothstep(121.18,125.7,-p.y+.22*sin(2.3*p.x)+.48*abs(i.travel.x));
    col*=mix(vec3f(1.),vec3f(.042,.085,.098),vault);
  }
  let haze = marineLight(-V,L,sun,sky);
  return vec4f(mix(col,haze,marineMist(dist,u_w.opticsParams.w)),2.0);
}
@fragment fn fs(i: RiverVertex) -> @location(0) vec4f { return shadeRiver(i, false); }
@fragment fn fs_upper(i: RiverVertex) -> @location(0) vec4f { return shadeRiver(i, true); }
// The ocean owns the depth and underwater tag at the mouth. Put the
// standing riffles onto it gradually, with the line of the shear front
// advecting at the river's speed. Both shaders see the same bed.
@fragment fn fs_mouth(i:RiverVertex)->@location(0) vec4f {
  let color=shadeRiver(i,false);
  let p=i.wp.xz;
  let tide=u_w.camPosTime.w;
  let strand=sin(.93*p.x+.57*p.y-.79*tide)+.48*sin(.39*p.x-.63*tide);
  // At the seaward edge the banks descend into the bay. Feather the
  // sides while they are still under dry sand to hide the mesh outline.
  let side=smoothstep(117.,123.,p.y)*smoothstep(.67,1.,abs(i.travel.x));
  let fresh=(1.-side)*(1.-smoothstep(117.6,131.2,p.y+strand));
  return vec4f(color.rgb,fresh);
}
