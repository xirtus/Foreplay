// Generated from Ultra Water (MIT, (c) 2026 Humpalumps) src/water/waterWgsl.js SHORE_FUNCS_WGSL
// by tools/extract-shaders.mjs. Do not edit by hand: change the generator or port the change.
fn shoreSample(xz: vec2f) -> vec4f {
  let uv = xz / u_w.shoreParams.x + 0.5;
  if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) { return vec4f(-60.0, 1e4, 0.0, 0.0); }
  return textureSampleLevel(shoreTex, linClampSmp, uv, 0.0);
}

fn travelSample(xz: vec2f) -> vec4f {
  let uv = xz / u_w.shoreParams.x + 0.5;
  if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) { return vec4f(0.0); }
  return textureSampleLevel(travelTex, linClampSmp, uv, 0.0);
}

fn surfSample(xz: vec2f) -> f32 {
  let uv = xz / u_w.shoreParams.x + 0.5;
  if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) { return 6.0; }
  return textureSampleLevel(surfTex, linClampSmp, uv, 0.0).r;
}

// Two weak, oblique components travel along the crest. A crest advances
// through its group instead of repeating exactly the same curl on each tide.
// Shared phase keeps launch sites, wet sand, history and buoyancy in step.
fn crossingPhase(xz: vec2f) -> vec2f {
  let along = dot(xz, vec2f(-u_w.shoreParams.w, u_w.shoreParams.z));
  let t = u_w.camPosTime.w * u_w.shoreWave.z;
  return vec2f(.117, .315) * along + vec2f(.245, -.321) * t - vec2f(1.77, .35);
}

fn shortCrossK() -> vec2f {
  let w = sqrt(9.81 * TWO_PI / u_w.shoreWave.y) * u_w.shoreWave.z;
  return vec2f(-u_w.shoreParams.w, u_w.shoreParams.z) * (.08 * w);
}
fn shortPhase(xz: vec2f, primary: f32) -> f32 {
  return primary * 1.2803688 + 2.8 - dot(xz - vec2f(0.,144.), shortCrossK());
}

fn shoreNoisePhase(xz: vec2f) -> f32 {
  let bend = dot(vec2f(.69, .21), sin(crossingPhase(xz))) - .41;
  return vnoise(xz * 0.0042) * 9.0 + vnoise(xz * 0.011 + 7.0) * 2.5 + bend;
}

fn shoreGroup(xz: vec2f) -> f32 {
  let t = u_w.camPosTime.w;
  let envelope = 0.45 + 0.55 * vnoise(xz * 0.004 + vec2f(t * 0.021, -t * 0.017));
  return envelope * (.99 + dot(vec2f(.285, .134), cos(crossingPhase(xz))));
}

fn shoreExposure(dir: vec2f) -> f32 {
  return mix(0.25, 1.0, smoothstep(-0.3, 0.7, dot(dir, u_w.shoreParams.zw)));
}

fn shoreDir(sh: vec4f, tr: vec4f) -> vec2f {
  if (dot(tr.yz, tr.yz) > 0.25) { return normalize(tr.yz); }
  return -sh.zw / max(length(sh.zw), 1e-3);
}

// A breaking wave runs up quickly and then drains over a longer interval.
// Share its arrival and crest across the shore mesh, wet sand and history.
// Shore-parallel variation makes small tongues run ahead of the main sheet.
fn uprush(xz: vec2f, amp: f32, phase: f32) -> vec2f {
  let band = vnoise(xz * vec2f(0.65, 0.34));
  let direction=u_w.shoreParams.zw;
  let rills=xz-.84*dot(direction,xz)*direction;
  let ribs=vnoise(rills*1.73+.88*band);
  let reach = amp * (.455 + .352 * band + .102 * ribs);
  let s = fract(phase / TWO_PI + .086 + .048 * (band - .5) + .013 * (ribs - .5));
  return vec2f(reach, s);
}


const RUN_FRACTION = .41;
const RUN_SCALE = .75*RUN_FRACTION;
const EBB_SCALE = .75*(1.-RUN_FRACTION);
fn swashStroke(s:f32)->vec2f {
  let speed=select(-1./(1.-RUN_FRACTION),1./RUN_FRACTION,s<RUN_FRACTION);
  let x=clamp(1.+(s-RUN_FRACTION)*speed,0.,1.);
  let toe=max(.125-x,0.);
  let crest=max(x-.625,0.);
  let distance=(4./3.)*(x-.0625+4.*toe*toe-(4./3.)*crest*crest);
  let rate=(4./3.)*(1.-8.*toe-(8./3.)*crest)*speed;
  return vec2f(distance,rate);
}
fn swashLevel(s:f32)->f32 { return swashStroke(s).x; }

// Invert the two parabolic ends and the linear centre. The local bed
// height gives a physical arrival/departure time for spray and moisture.
fn swashCrossing(depthRatio:f32)->f32 {
  let d=clamp(depthRatio,0.,1.);
  if(d>.75){return 1.-.75*sqrt(1.-d);}
  if(d<1./12.){return sqrt(.1875*d);}
  return .0625+.75*d;
}
fn swashExcursion()->f32 {return min(1.9,2.6*u_w.shoreWave.x);}

fn swashWeight(bed: f32) -> f32 {
  return smoothstep(-0.54, 0.025, bed) * (1.0 - smoothstep(0.81, 1.25, bed));
}
