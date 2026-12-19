// Generated from Ultra Water (MIT, (c) 2026 Humpalumps) src/scene/shoal.js SQUID_WGSL (live build)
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

@group(0) @binding(4) var cmpSmp: sampler_comparison;
@group(0) @binding(5) var sunShadowTex: texture_depth_2d;
@group(0) @binding(6) var floatShadowTex: texture_depth_2d;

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


struct SquidVertex {
  @builtin(position) clip:vec4f,
  @location(0) world:vec3f,
  @location(1) normal:vec3f,
  @location(2) body:vec4f,
  @location(3) marks:vec4f,
}
@vertex fn squidVS(@location(0) body:vec4f, @location(1) section:vec4f,
                   @location(2) uv:vec2f, @location(3) pose:vec4f,
                   @location(4) swim:vec4f)->SquidVertex{
  let f=normalize(swim.xyz);
  let lateral=normalize(cross(f,vec3f(0.,1.,0.)));
  let time=swim.w;
  let bank=.077*sin(time*1.82)-.105*f.z;
  let side=normalize(lateral-bank*cross(lateral,f));
  let frame=mat3x3f(f,cross(side,f),side);
  let jet=pose.w;
  let flex=section.w;
  let pulse=1.-.081*jet+.012*sin(time*3.8);
  var p=body.xyz;
  var n=section.xyz;
  if(body.w<.5 || body.w>5.5){
    p.y *= pulse;
    p.z *= pulse;
    if(body.w>5.5){
      // Travelling bending wave. Rotate the outer normal with the two
      // local slopes, and draw the trailing edge in as the fin lifts.
      let hand=sign(p.z);
      let wave=8.1*time+52.*p.x-.56*flex+hand*.22;
      let span=max(.0,abs(p.z)-.026);
      let gain=(.33+.088*jet)*flex;
      let lift=gain*span*sin(wave);
      p.y+=lift;
      p.z-=hand*span*gain*gain*.5*sin(wave)*sin(wave);
      n=vec3f(-52.*span*gain*cos(wave),1.,
        -hand*gain*(1.75*sin(wave)-.56*flex*cos(wave)));
    }
  }else if(body.w>2.5 && body.w<4.5){
    let lag=3.15*time-5.*flex+127.*body.z;
    let bend=flex*flex*(1.-.43*jet);
    p.y+=.006*bend*sin(lag);
    p.z+=.007*bend*cos(.78*lag+1.5*body.y);
    n.x+=bend*(.32*cos(lag)*n.y-.27*sin(.78*lag)*n.z);
  }
  let world=pose.xyz+frame*p;
  return SquidVertex(u_w.viewProj*vec4f(world,1.),world,frame*normalize(n),body,vec4f(uv,flex,jet));
}

// Jittered pigment sacs. Filter the smallest cells towards their mean
// coverage when the animal is only a few pixels across in the reef.
fn pigment(st:vec2f,width:f32,growth:f32)->f32{
  var h=fract(floor(st).xyx*vec3f(.1031,.103,.0973));
  h+=dot(h,h.yzx+33.33);
  let r=fract((h.xxy+h.yzz)*h.zyx);
  let q=fract(st)-.5+(r.xy-.5)*.43;
  let radius=(.056+.222*r.z)*growth;
  let d=length(q);
  let k=clamp(width*.52,.013,.24);
  let ink=1.-smoothstep(radius-k,radius+k,d);
  return mix(ink,.111*growth*growth,smoothstep(.27,.86,width));
}
@fragment fn squidFS(i:SquidVertex)->@location(0) vec4f{
  let p=i.body.xyz;
  let kind=i.body.w;
  let uv=i.marks.xy;
  let flex=i.marks.z;
  let jet=i.marks.w;
  let view=normalize(u_w.camPosTime.xyz-i.world);
  var n=normalize(i.normal);
  if(kind>5.5 && dot(view,n)<0.){n=-n;}
  let sun=-refract(-u_w.sunDirBias.xyz,vec3f(0.,1.,0.),.752);
  let viewCos=clamp(dot(n,view),0.,1.);
  let rim=1.-viewCos;
  let incidence=dot(n,sun);
  let shine=max(0.,dot(n,normalize(sun+view)));
  let reflection=reflect(-view,n);
  let glimmer=exp(-12.*(reflection.y-.72)*(reflection.y-.72));
  let width=max(length(dpdx(uv)),length(dpdy(uv)));
  let eyePos=(p.xy-vec2f(.028,.0023))/vec2f(.0143,.0126);
  let eyeWidth=clamp(length(fwidth(eyePos)),.011,.25);
  let trans=exp(u_w.absorptionSkyLod.xyz*(i.world.y/max(sun.y,.2)));
  let entry=i.world.xz-i.world.y*sun.xz/max(sun.y,.2);
  let caustic=clamp(waveCaustic(entry,-i.world.y,.48),.24,3.2);
  let focus=mix(1.,caustic,clamp(.68*u_w.foamTintCaustic.w,0.,.86));
  let shadow=sampleCombinedShadow(vec3f(entry.x,0.,entry.y));
  let direct=u_w.sunColorFloatBias.xyz*trans*focus*shadow;
  let ambient=mix(vec3f(.175,.235,.21),vec3f(.56,.78,.93),.5+.5*n.y)*mix(vec3f(1.),trans,.44);

  let warp=sin(612.*uv.yx+196.*uv)*.00051+cos(174.*uv-85.*uv.yx)*.0026;
  let pore=uv+warp;
  let mottles=sin(151.*pore.x+2.6*sin(pore.y*157.))*cos(164.*pore.y+sin(211.*uv.x));
  let dorsal=smoothstep(-.014,.023,p.y-.006+.007*mottles);
  let bars=smoothstep(-.22,.94,cos(227.*pore.x+1.76*mottles+74.*p.y));
  let display=.87+.31*jet+.19*mottles+.21*bars;
  let spots=pigment(pore*492.,width*492.,display);
  let flecks=pigment(uv*1126.+4.07,width*1126.,display);
  let silver=mix(vec3f(.086,.362,.403),vec3f(.68,.64,.37),glimmer);
  let nacre=pigment(pore*vec2f(206.,359.)+.15,width*359.,.94);
  let pepper=clamp(.61*spots+.56*flecks,0.,1.);
  let back=mix(vec3f(.37,.201,.109),vec3f(.138,.027,.021),.18+.56*bars+.19*mottles+.18*jet);
  var skin=mix(vec3f(.50,.59,.48),back,dorsal);
  var gleam=.057*pow(shine,50.)+.021*rim*rim;
  var sheen=vec3f(.032,.078,.09)*glimmer*(1.-.57*pepper);
  var transmission=.087;
  var alpha=1.;
  if(kind<1.5){
    // An opalescent line along the flanks interrupted at the collar.
    let line=abs(p.y-.004+.018*p.x+.0018*mottles);
    let flank=1.-smoothstep(.001,.009+width,line);
    skin=mix(skin,silver,flank*(.35+.28*glimmer));
    skin=mix(skin,vec3f(.067,.012,.009),pepper);
    skin=mix(skin,silver,(.21+.27*glimmer)*nacre);
    let collar=1.-smoothstep(.0005,.006+width,abs(p.x-.0045));
    skin*=1.-.32*collar;
    if(kind>.5){
      let socket=length(eyePos);
      skin*=.68+.32*smoothstep(.71,1.32,socket);
      skin=mix(skin,silver,.32*(1.-smoothstep(.01,.095+eyeWidth,abs(socket-1.04))));
    }
    sheen+=vec3f(.21,.39,.49)*nacre*(.13+.37*glimmer+.4*flank);
    alpha=1.-.16*rim*(1.-pepper);
  }else if(kind<2.5){
    // Bulged cornea, pale limbus, dark oval aperture and a reflected
    // surface glint which moves as the eye changes its bearing.
    let radius=length(eyePos);
    let pupil=length(eyePos*vec2f(1.08,1.55)+vec2f(-.064,.058-.24*eyePos.x*eyePos.x));
    let aperture=1.-smoothstep(.56-eyeWidth,.56+eyeWidth,pupil);
    let lid=smoothstep(.28,.83,eyePos.y+.58*eyePos.x*eyePos.x);
    let iris=1.-smoothstep(.82-eyeWidth,.82+eyeWidth,radius+.17*lid);
    let line=1.-smoothstep(.72,.75+eyeWidth,radius);
    let angle=atan2(eyePos.y,eyePos.x+.0001);
    let fibre=.5+.32*sin(63.*angle+5.*radius)+.18*cos(137.*angle);
    let irisLight=mix(vec3f(.085,.123,.10),vec3f(.84,.83,.61),
        clamp(.31-.44*eyePos.y+.66*glimmer+.33*fibre,0.,1.));
    skin=mix(skin*(1.-.84*pepper),mix(vec3f(.027,.012,.009),irisLight,line),iris);
    skin=mix(skin,vec3f(.002,.004,.006),aperture);
    skin*=1.-.55*lid;
    let window=smoothstep(.54,.66,reflection.y);
    let imagePos=(eyePos-vec2f(-.23,.16)-.065*view.xy)*vec2f(.93,1.37);
    let image=exp(-135.*dot(imagePos,imagePos));
    sheen=iris*(vec3f(.103,.19,.21)*window+vec3f(.59,.75,.71)*image);
    gleam=.48*pow(shine,144.)+.056*glimmer*glimmer+.012*rim;
    transmission=0.;
  }else if(kind<5.5){
    // Two offset rows on each arm's inner surface. The raised rim
    // catches light opposite the small shadow of the sucker hollow.
    let angle=abs(uv.y)/select(.005,.002,kind>3.5);
    let inside=smoothstep(1.12,2.41,angle);
    let cell=vec2f(fract(24.*flex+.34*sign(uv.y))-.5,angle-2.08)*vec2f(2.7,2.11);
    let disk=length(cell);
    let cups=(1.-smoothstep(.79,1.09,disk))*(1.-smoothstep(.0005,.002,width));
    let lip=smoothstep(.39,.67,disk)*(.82-.31*cell.y);
    skin=mix(vec3f(.29,.10,.052),vec3f(.67,.56,.36),.18+.67*inside);
    skin*=1.-.63*pepper+.14*mottles;
    skin=mix(skin,vec3f(.11,.061,.032)+vec3f(.63,.54,.41)*lip,cups);
    skin=mix(skin,silver,.41*nacre);
    if(kind>4.5 && p.x>.0287){skin*=.14;}
  }else{
    // Transmitted daylight through the fin web, pale free edge, dark
    // pigment along the muscular base. The fins are drawn last.
    let edge=smoothstep(.87,.99,flex);
    skin=mix(back,silver,.24+.32*flex+.24*edge);
    skin=mix(skin,vec3f(.083,.024,.012),pepper);
    skin=mix(skin,silver,.33*nacre);
    transmission=.21;
    alpha=clamp(.87-.34*flex+.29*edge+.27*pepper,.48,.99);
  }
  // The arm crown and the fleshy web share colour where their folds
  // intersect. Fade to individual sucker rows outside the crown.
  if(kind<4.5 && p.x>.036){
    let crown=smoothstep(.036,.048,p.x)*(1.-smoothstep(.057,.085,p.x));
    let web=mix(vec3f(.395,.405,.33),vec3f(.25,.108,.061),smoothstep(-.019,.012,p.y));
    skin=mix(skin,web*(1.-.49*pepper+.12*mottles),.92*crown);
  }
  let diffuse=.086+.48*max(0.,incidence)+transmission*max(0.,-incidence);
  let radiance=skin*(ambient+direct*diffuse)+gleam*direct+sheen*trans;
  return vec4f(radiance*alpha,alpha);
}
