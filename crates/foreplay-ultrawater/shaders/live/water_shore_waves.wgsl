// Generated from Ultra Water (MIT, (c) 2026 Humpalumps) src/water/waterWgsl.js SHORE_WAVES_WGSL
// by tools/extract-shaders.mjs. Do not edit by hand: change the generator or port the change.
struct Breaker {
  strength: f32,
  foam: f32,
  lip: f32,
  residual: f32,
};

// One sample per active swell train. Rotate the lattice off the world axes
// and give each arriving crest its own patches of spilling water.
// Even where the depth limit is reached, only part of the crest spills.
fn breakerAt(xz: vec2f, ph: f32, train: f32, a: f32, rel: f32, limit: f32, c5: f32) -> Breaker {
  var b = Breaker(0.0, 0.0, 0.0, 0.0);
  if (rel <= 0.12 || limit <= 0.0) { return b; }
  let cycle = floor((ph + PI) / TWO_PI);
  let p = (0.116 * xz + 0.061 * vec2f(xz.y, -xz.x)) * (1.0 + 0.44 * train);
  let delay = vnoise(p + vec2f(cycle * 7.3, cycle * 3.1 + train * 31.0));
  let onset = smoothstep(.134+.073*delay,.245+.069*delay,rel);
  b.strength = onset * limit * (1.0 - smoothstep(0.41, 0.75, delay));
  let shallow = select(0.0, smoothstep(.15,.264,rel), train == 0.0);
  // Keep a low background in the troughs. The larger patch travelling
  // with a breaker vanishes before the cycle index rolls over.
  b.residual = shallow * limit * (0.11 + 0.19 * b.strength * c5);
  if (b.strength <= 0.0) { return b; }

  // Keep the peak at the physical crest. Strong pockets spread wider
  // and leave more spent foam. Both fade out at the trough before the
  // next cycle selects a new patch, so the history never sees a jump.
  let psi = ph - cycle * TWO_PI;
  let age = max(psi, 0.0) * (1.0 / PI);
  let spill = b.strength * max(0.0, 1.0 - age * age);
  let width = psi * (1.38 - .41*b.strength + .49*smoothstep(.16,.49,a)*smoothstep(0.,.79,psi));
  let big = smoothstep(0.2, 0.5, a);
  let tail = max(exp(-max(width, 0.0) * mix(0.58, 1.42, big)),
                 0.47 * smoothstep(.19,.267,rel) * (1.0 - smoothstep(0.3, 2.4, width)));
  b.foam = spill * smoothstep(mix(-.70, -.52, big), 0.0, width) * tail * mix(0.55, 1.0, big);
  if (train == 0.0) {
    b.lip = sqrt(b.strength) * c5 * (1.0 - smoothstep(-.12, .54, psi));
    b.residual += shallow * 0.51 * spill * smoothstep(-0.19, 0.33, psi);
  }
  return b;
}

// A height-limited wave can attain the same height on an exposed reef
// and on its sheltered side. Only the first receives the full incident
// energy. Retain that difference when deciding how much of the lip spills.
fn spillEnergy(a: f32, group: f32, exposure: f32) -> f32 {
  let fetch = smoothstep(0.20, 0.66, group * exposure);
  return smoothstep(0.03, 0.2, a) * mix(0.24, 1.0, fetch);
}

struct Shore {
  disp: vec3f,
  slope: vec2f,
  foam: f32,
  wave0: vec4f,
  breaking0: f32,
  dir: vec2f,
  lip: f32,
  residual: f32,
};

fn breakHead(depth:f32,shelter:f32,group:f32,k:f32)->f32 {
  // The maximum crest-to-trough range is (2.12 + 2*.34)*A. Limit
  // the combined height to .762 of the local depth and .134 wavelengths.
  let d = max(0.,min(depth,shelter));
  let ceiling = min(.272*d,.30/max(.001,k));
  return ceiling * (.81+.19*smoothstep(.34,1.25,group));
}

// Approximate k*a*coth(k*d) with a smooth transition from shallow a/d
// to deep k*a. The two wave trains and lip share one horizontal map.
// Reserve at least 23% of the original spacing at coincident crests.
fn orbitCompression(a: f32, k: f32, depth: f32, budget: f32) -> f32 {
  let d = max(depth, 0.55);
  return min(budget, u_w.shoreWave.w * a * sqrt(k * k + 1.0 / (d * d)));
}

fn waveHeight(c:f32,c6:f32,s:f32,pitchK:f32)->f32 {
  let load=2.42*pitchK;
  return c*(.57+(1.42-load)*c) + (.13+load)*c6 - .84682617
       + .1494140625*load + 1.61*pitchK*c*s*s*s;
}
fn faceRise(c:f32,s:f32,pitchK:f32)->f32 {
  // Analytic negative phase derivative for surface lighting.
  let load=2.42*pitchK;
  return (.285+(1.42-load)*c+(.39+3.*load)*c*c*c*c*c)*s
       - 1.61*pitchK*s*s*(3.*c*(2.*c-1.)-.5*s*s);
}

fn shoreWavesCore(xz: vec2f, sh: vec4f, S: f32, noisePhase: f32, group: f32, cell: f32) -> Shore {
  var o = Shore(vec3f(0.0), vec2f(0.0), 0.0, vec4f(0.0), 0.0, vec2f(0.0), 0.0, 0.0);
  let depth = -sh.x;
  let sdf = sh.y;
  let gl = length(sh.zw);
  var env = smoothstep(180.0, 70.0, sdf) * smoothstep(0.35, 0.8, gl) * smoothstep(-0.9, 0.5, depth);
  if (env <= 0.0 || u_w.shoreWave.x <= 0.0) { return o; }
  let tr = travelSample(xz);
  let dir = shoreDir(sh, tr);
  o.dir = dir;
  let exposure = shoreExposure(dir);
  env *= exposure;
  let shoal = select(pow(clamp(max(depth, 0.6) / 14.0, 0.04, 1.0), -0.25), tr.w, dot(tr.yz, tr.yz) > 0.25);
  let cel = sqrt(9.81 * clamp(depth, 0.3, 14.0));
  let wMain = sqrt(9.81 * TWO_PI / u_w.shoreWave.y) * u_w.shoreWave.z;
  let amax = breakHead(depth,S,group,wMain/cel);
  let gate = smoothstep(1.4, 1.05, depth / max(S, 0.05));
  var compression = vec2f(0.);
  for (var i = 0; i < 2; i++) {
    let lambda = u_w.shoreWave.y * select(0.61, 1.0, i == 0);
    let w = sqrt(9.81 * TWO_PI / lambda) * u_w.shoreWave.z;
    let k = w / cel;
    let a = min(u_w.shoreWave.x * env * shoal * group, amax) * select(.34,1.,i == 0);

    let primary = wMain * (tr.x + u_w.camPosTime.w) + noisePhase;
    let ph = select(shortPhase(xz, primary), primary, i == 0);
    let cosPh = cos(ph);
    let c = 0.5 + 0.5 * cosPh;
    let s = sin(ph);
    let rootC = sqrt(max(c, 0.));
    let rel = a / max(depth, 0.05);
    let energy = spillEnergy(a, group, exposure);
    var pitch = select(0.0, 2.0 * u_w.shoreWave.w * a * smoothstep(.135, .267, rel) * smoothstep(.22, .56, depth) * gate, i == 0);
    pitch = min(pitch, .195 / k);
    pitch *= 1.0 - smoothstep(0.03, 0.1, k * cell / TWO_PI);
    let qak = orbitCompression(a, k, depth, select(.13, .39 - .86 * pitch * k, i == 0));
    let c5 = c * c * c * c * c;
    let bl = 1.0 - smoothstep(0.1, 0.3, k * cell / TWO_PI);
    o.disp.y += bl * a * select(2. * rootC * c - .8488264, waveHeight(c,c5*c,s,pitch*k), i == 0);
    let dxz = bl * dir * ((qak / k) * s + pitch * c5 * c);
    o.disp.x += dxz.x;
    o.disp.z += dxz.y;
    let axis = select(dir + shortCrossK() / k, dir, i == 0);
    compression += axis * bl * (qak * cosPh - 3.0 * pitch * k * c5 * s);
    o.slope += bl * axis * (a * k * select(1.5 * rootC * s, faceRise(c,s,pitch*k), i == 0));
    let b = breakerAt(xz, ph, f32(i), a, rel, gate * energy, c5);
    o.foam += b.foam;
    if (i == 0) {
      o.wave0 = vec4f(a, k, w, ph);
      o.breaking0 = b.strength;
      o.lip = b.lip;
      o.residual = b.residual;
    }
  }
  o.slope += compression * (dot(dir, o.slope) / max(1. - dot(dir, compression), .2));
  return o;
}

fn shoreWavesWithSurf(xz: vec2f, sh: vec4f, S: f32, noisePhase: f32, group: f32, cell: f32) -> Shore {
  if (sh.y >= 180.0 || -sh.x <= -0.9 || u_w.shoreWave.x <= 0.0) {
    return Shore(vec3f(0.0), vec2f(0.0), 0.0, vec4f(0.0), 0.0, vec2f(0.0), 0.0, 0.0);
  }
  return shoreWavesCore(xz, sh, S, noisePhase, group, cell);
}

fn shoreWaves(xz: vec2f, sh: vec4f, cell: f32) -> Shore {
  let depth = -sh.x;
  if (sh.y >= 180.0 || depth <= -0.9 || u_w.shoreWave.x <= 0.0) {
    return Shore(vec3f(0.0), vec2f(0.0), 0.0, vec4f(0.0), 0.0, vec2f(0.0), 0.0, 0.0);
  }
  return shoreWavesCore(xz, sh, surfSample(xz), shoreNoisePhase(xz), shoreGroup(xz), cell);
}

// Lean fragment-only shore waves (unrolled i=0,1; skips unused disp, skips pow() on 99% of shore, skips exp() when breaking==0!)
struct ShoreFrag {
  slope: vec2f,
  foam: f32,
  wave0: vec4f,
  dir: vec2f,
  lip: f32,
  residual: f32,
};

fn shoreWavesFrag(xz: vec2f, sh: vec4f, coast: vec3f, cell: f32, flow: vec4f) -> ShoreFrag {
  let S = coast.x;
  var o = ShoreFrag(vec2f(0.0), 0.0, vec4f(0.0), vec2f(0.0), 0.0, 0.0);
  let depth = -sh.x;
  let sdf = sh.y;
  if (sdf >= 180.0 || depth <= -0.9 || u_w.shoreWave.x <= 0.0) { return o; }
  let gl = length(sh.zw);
  var env = smoothstep(180.0, 70.0, sdf) * smoothstep(0.35, 0.8, gl) * smoothstep(-0.9, 0.5, depth);
  if (env <= 0.0) { return o; }
  let tr = travelSample(xz);
  let dir = shoreDir(sh, tr);
  o.dir = dir;
  let exposure = shoreExposure(dir);
  env *= exposure;
  var shoal = tr.w;
  if (dot(tr.yz, tr.yz) <= 0.25) {
    shoal = inverseSqrt(sqrt(clamp(max(depth, 0.6) / 14.0, 0.04, 1.0)));
  }
  let invCel = inverseSqrt(9.81 * clamp(depth, 0.3, 14.0));
  
  let gate = smoothstep(1.4, 1.05, depth / max(S, 0.05));
  let noisePhase = coast.y;
  let group = coast.z;
  let invDepth = 1.0 / max(depth, 0.05);
  let baseAmp = u_w.shoreWave.x * env * shoal * group;
  let tTr = tr.x + u_w.camPosTime.w;
  let cellOver2Pi = cell * (1.0 / TWO_PI);

  // Wave 0 (primary swell train, with plunging lip & residual foam)
  let w0 = sqrt(9.81 * TWO_PI / u_w.shoreWave.y) * u_w.shoreWave.z;
  let k0 = w0 * invCel;
  let a0 = min(baseAmp,breakHead(depth,S,group,k0));
  let ph0 = w0 * tTr + noisePhase;
  o.wave0 = vec4f(a0, k0, w0, ph0);
  if (a0 == 0.) { return o; }
  let cos0 = cos(ph0);
  let c0 = 0.5 + 0.5 * cos0;
  let s0 = sin(ph0);
  let rel0 = a0 * invDepth;
  let energy0 = spillEnergy(a0, group, exposure);
  var pitch = 2.0 * u_w.shoreWave.w * a0 * smoothstep(.135, .267, rel0) * smoothstep(.22, .56, depth) * gate;
  pitch = min(pitch, .195 / k0) * (1.0 - smoothstep(0.03, 0.1, k0 * cellOver2Pi));
  let qak0 = orbitCompression(a0, k0, depth, .39 - .86 * pitch * k0);
  let c0_2 = c0 * c0;
  let c0_5 = c0_2 * c0_2 * c0;
  let bl0 = 1.0 - smoothstep(0.1, 0.3, k0 * cellOver2Pi);
  let compression0 = bl0 * (qak0 * cos0 - 3.0 * pitch * k0 * c0_5 * s0);

  let b0 = breakerAt(xz, ph0, 0.0, a0, rel0, gate * energy0, c0_5);
  o.foam = b0.foam;
  o.lip = b0.lip;
  o.residual = b0.residual;

  // Wave 1 (secondary crossed harmonic — pitch is identically 0, no c5, no lip/residual!)
  let w1 = w0 * 1.2803688; // 1 / sqrt(0.61)
  let k1 = w1 * invCel;
  let a1 = .34*a0;
  let ph1 = shortPhase(xz, ph0);
  let cos1 = cos(ph1);
  let c1 = 0.5 + 0.5 * cos1;
  let s1 = sin(ph1);
  let cp1 = sqrt(max(c1, 0.));

  let qak1 = orbitCompression(a1, k1, depth, .13);
  let bl1 = 1.0 - smoothstep(0.1, 0.3, k1 * cellOver2Pi);
  // Differentiate the combined surface, including the attenuated orbit
  // beside rock walls. The swash sheet already supplies its own normal.
  let axis0 = dir + flow.xy;
  let axis1 = axis0 + shortCrossK() / k1;
  let compression = flow.w * (axis0 * compression0 + axis1 * (bl1 * qak1 * cos1));
  let jacobian = max(1. - dot(dir, compression), .2);
  let rise = axis0 * (bl0 * a0 * k0 * faceRise(c0,s0,pitch*k0))
           + axis1 * (1.5 * bl1 * a1 * k1 * cp1 * s1);
  let sheet = select(0.0, swashWeight(sh.x), sdf < 60.0);
  o.slope = (1. - sheet) * (rise + compression * (dot(dir, rise) / jacobian));

  return o;
}

// Lean vertex-only shore displacement (skips breaking/foam/slope/lip/residual/vnoise!)
fn shoreDispOnly(xz: vec2f, sh: vec4f, S: f32, noisePhase: f32, group: f32, cell: f32) -> vec3f {
  let depth = -sh.x;
  let sdf = sh.y;
  if (sdf >= 180.0 || depth <= -0.9 || u_w.shoreWave.x <= 0.0) { return vec3f(0.0); }
  let gl = length(sh.zw);
  var env = smoothstep(180.0, 70.0, sdf) * smoothstep(0.35, 0.8, gl) * smoothstep(-0.9, 0.5, depth);
  if (env <= 0.0) { return vec3f(0.0); }
  let tr = travelSample(xz);
  let dir = shoreDir(sh, tr);
  env *= shoreExposure(dir);
  var shoal = tr.w;
  if (dot(tr.yz, tr.yz) <= 0.25) {
    shoal = inverseSqrt(sqrt(clamp(max(depth, 0.6) / 14.0, 0.04, 1.0)));
  }
  let invCel = inverseSqrt(9.81 * clamp(depth, 0.3, 14.0));
  
  let gate = smoothstep(1.4, 1.05, depth / max(S, 0.05));
  let baseAmp = u_w.shoreWave.x * env * shoal * group;
  let tTr = tr.x + u_w.camPosTime.w;
  let cellOver2Pi = cell * (1.0 / TWO_PI);

  let w0 = sqrt(9.81 * TWO_PI / u_w.shoreWave.y) * u_w.shoreWave.z;
  let k0 = w0 * invCel;
  let a0 = min(baseAmp,breakHead(depth,S,group,k0));
  if (a0 == 0.) { return vec3f(0.); }
  let ph0 = w0 * tTr + noisePhase;
  let c0 = 0.5 + 0.5 * cos(ph0);
  let s0 = sin(ph0);
  let rel0 = a0 / max(depth, 0.05);
  var pitch = 2.0 * u_w.shoreWave.w * a0 * smoothstep(.135, .267, rel0) * smoothstep(.22, .56, depth) * gate;
  pitch = min(pitch, .195 / k0) * (1.0 - smoothstep(0.03, 0.1, k0 * cellOver2Pi));
  let qak0 = orbitCompression(a0, k0, depth, .39 - .86 * pitch * k0);
  let c0_2 = c0 * c0;
  let c0_6 = c0_2 * c0_2 * c0_2;
  let bl0 = 1.0 - smoothstep(0.1, 0.3, k0 * cellOver2Pi);
  var disp = vec3f(0.0);
  disp.y = bl0 * a0 * (waveHeight(c0,c0_6,s0,pitch*k0));
  let dxz0 = bl0 * dir * ((qak0 / k0) * s0 + pitch * c0_6);
  disp.x = dxz0.x;
  disp.z = dxz0.y;

  let w1 = w0 * 1.2803688;
  let k1 = w1 * invCel;
  let a1 = .34*a0;
  let ph1 = shortPhase(xz, ph0);
  let c1 = 0.5 + 0.5 * cos(ph1);
  let s1 = sin(ph1);
  let cp1 = sqrt(max(c1, 0.));
  let qak1 = orbitCompression(a1, k1, depth, .13);
  let bl1 = 1.0 - smoothstep(0.1, 0.3, k1 * cellOver2Pi);
  disp.y += bl1 * a1 * (2. * cp1 * c1 - .8488264);
  let dxz1 = bl1 * dir * ((qak1 / k1) * s1);
  disp.x += dxz1.x;
  disp.z += dxz1.y;
  return disp;
}

