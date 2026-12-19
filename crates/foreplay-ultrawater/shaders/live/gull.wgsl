// Generated from Ultra Water (MIT, (c) 2026 Humpalumps) scripts/island/gulls.mjs gullShader()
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

struct Bird {
  centre: vec4f,  // world position and span scale
  ahead: vec4f,   // orthogonal frame and phase, effort and bank
  up: vec4f,
  across: vec4f,
}
struct GullFrame {
  vp: mat4x4f,
  eyeTime: vec4f,
  birds: array<Bird,9>,
}
@group(0) @binding(0) var<uniform> f:GullFrame;
@group(0) @binding(1) var<uniform> u_w:WaterShared;
@group(0) @binding(2) var skyCube:texture_cube<f32>;
@group(0) @binding(3) var skyIrrCube:texture_cube<f32>;
@group(0) @binding(4) var linClampSmp:sampler;
struct GullVertex {
  @builtin(position) clip: vec4f,
  @location(0) p: vec3f,
  @location(1) n: vec3f,
  @location(2) local: vec3f,
  @location(3) @interpolate(flat) material: u32,
  @location(4) uv: vec2f,
  @location(5) seed: f32,
  @location(6) up: f32,
}

fn gullRotate(v:vec2f,c:f32,s:f32)->vec2f{
  return vec2f(c*v.x+s*v.y,c*v.y-s*v.x);
}
fn bendGullWing(p:vec3f,n:vec3f,phase:f32,power:f32,bank:f32)->mat2x3f{
  let side=sign(p.z);
  let z=abs(p.z);
  let wing=smoothstep(.039,.087,z);
  let hand=smoothstep(.355,.477,z);
  let stroke=sin(phase);
  let velocity=cos(phase);
  let trim=clamp(bank,-.87,.87)*side;
  let a=wing*power*(.59*stroke+.095);
  let b=smoothstep(.154,.248,z)*power*(.092*stroke-.18*velocity);
  let c=hand*(power*(-.23*stroke-.39*velocity-.09)-.094*trim+.027*sin(.47*phase+side));
  let twist=wing*(power*(.063+.22*hand)*velocity+.074*hand*trim);
  let angles=vec4f(a,b,c,twist);
  let cs=cos(angles);
  let sn=sin(angles);
  let axis=vec2f(.026+.044*hand,.073);
  let section=axis+gullRotate(p.xy-axis,cs.w,sn.w);
  let normal=gullRotate(n.xy,cs.w,sn.w);
  let wrist=vec2f(.075,.40);
  let elbow=vec2f(.067,.193);
  let shoulder=vec2f(.032,.047);
  let fore=wrist+gullRotate(vec2f(section.y,z)-wrist,cs.z,sn.z);
  let upper=elbow+gullRotate(fore-elbow,cs.y,sn.y);
  let end=shoulder+gullRotate(upper-shoulder,cs.x,sn.x);
  let foreN=gullRotate(vec2f(normal.y,n.z*side),cs.z,sn.z);
  let upperN=gullRotate(foreN,cs.y,sn.y);
  let endN=gullRotate(upperN,cs.x,sn.x);
  return mat2x3f(vec3f(section.x,end.x,end.y*side),vec3f(normal.x,endN.x,endN.y*side));
}
@vertex fn vs_gull(@location(0) a:vec4i, @location(1) b:vec4f,
                   @location(2) uv:vec2f, @builtin(instance_index) j:u32)->GullVertex{
  let bird=f.birds[j];
  let basis=mat3x3f(bird.ahead.xyz,bird.up.xyz,bird.across.xyz);
  let rest=vec3f(a.xyz)*(1./32767.);
  var p=rest;
  var n=b.xyz;
  if(a.w>=16){
    let bend=bendGullWing(rest,n,bird.ahead.w,bird.up.w,bird.across.w);
    p=bend[0];
    n=bend[1];
  }
  let position=bird.centre.xyz+basis*(p*bird.centre.w);
  return GullVertex(f.vp*vec4f(position,1.),position,basis*n,rest,u32(a.w),uv,b.w,b.y);
}

fn gullInk(rank:f32,x:f32,t:f32,aa:f32)->f32{
  // P5 starts with a narrow broken subterminal band. The black area
  // extends towards the wrist over P6–10. Pale mirrors interrupt the
  // last two primaries, with a larger oval on the outermost feather.
  let outer=smoothstep(.37,1.,rank);
  let dark=smoothstep(.34,.58,rank);
  let end=.941+.032*x*x;
  let edge=.873-.51*outer+.075*x*x+.041*x;
  let start=smoothstep(edge-aa,edge+aa,t);
  let cap=smoothstep(end-aa,end+aa,t);
  let last=smoothstep(.89,.99,rank);
  let s=(t-.749-.031*last-.037*x)/(.062+.055*last);
  let radius=sqrt(x*x*1.06+s*s);
  let blur=min(.92,aa/(.062+.055*last));
  let spot=smoothstep(.79,.884,rank)*(1.-smoothstep(.78-blur,.94+blur,radius));
  return dark*start*(1.-cap)*(1.-spot);
}
fn gullAxis(v:vec3f)->vec3f{
  return v*inverseSqrt(max(dot(v,v),1.e-24));
}
@fragment fn fs_gull(i:GullVertex)->@location(0) vec4f{
  let ray=f.eyeTime.xyz-i.p;
  let dist=max(.0001,length(ray));
  let view=ray/dist;
  let sun=u_w.sunDirBias.xyz;
  let light=u_w.sunColorFloatBias.xyz;
  let H=gullAxis(view+sun);
  let mat=i.material;
  let wing=mat>=16u;
  let flight=mat>=17u;
  let feather=flight||mat==10u||mat==13u||mat==14u;
  let porcelain=vec3f(.744,.741,.706);
  let mantle=vec3f(.292,.341,.381);
  let charcoal=vec3f(.017,.019,.022);
  var cover=1.;
  var albedo=porcelain;
  var gloss=.012;
  var exponent=23.;
  var through=.0;
  var n=gullAxis(i.n);
  // The tail fan and body contour feathers are thin sheets. Keep the
  // illuminated and shadowed faces distinct when seen from below.
  let sheet=mat==10u||mat==13u||mat==14u||mat==15u;
  if(sheet&&dot(n,view)<0.){n=-n;}
  let eye=mat==2u||mat==4u||mat==9u;
  let uv=select(i.uv.yx,i.uv,wing);
  let ux=dpdx(uv);
  let uy=dpdy(uv);
  let dx=dpdx(i.p);
  let dy=dpdy(i.p);
  let mm=1000.*max(length(dx),length(dy));
  let footprint=abs(ux)+abs(uy);
  let base=i.local;
  let under=1.-smoothstep(-.17,.21,i.up);
  if(feather){
    let x=2.*uv.x-1.;
    let t=uv.y;
    let span=abs(x);
    let a=max(.008,.57*footprint.y+.05*footprint.x);
    let fade=1.-smoothstep(.16,.6,footprint.x);
    let flightTip=smoothstep(.57,.96,t);
    let shade=.96+.072*fract(i.seed*13.325);
    var ink=0.;
    if(mat==19u){
      ink=gullInk(i.seed,x,t,a);
      let cap=smoothstep(.89-a,.956+a,t);
      let baseGrey=mix(mantle*.86,porcelain,.67*under);
      let pearl=smoothstep(.78,.89,i.seed)*smoothstep(.42,.69,t);
      albedo=mix(mix(baseGrey,porcelain,max(cap,pearl)),charcoal,ink);
    }else if(mat==17u||mat==18u||mat==20u||mat==13u){
      let lengthwise=select(.94,.806,mat==17u)+.092*x*x;
      let fringe=smoothstep(lengthwise-.035-a,lengthwise+.016+a,t);
      albedo=mix(mantle,porcelain,max(.93*under,fringe*select(.48,1.,mat==17u)));
      if(mat==20u){albedo*=.63;}
    }
    // Soft overlap at the roots, a narrow seam on the side tucked
    // under the neighbouring vane, a gently worn exposed outer edge.
    let seam=smoothstep(.63,.98,span)*fade;
    let raised=smoothstep(.02,.79,t);
    let baseShadow=select(.73,.93,sheet);
    cover=mix(baseShadow,1.,raised)*(1.-seam*(.22-.12*flightTip));
    // Taper the shaft and follow the sweep of the barbs. Suppress fine
    // striations before they reach Nyquist; the broad fold survives.
    let taper=.032+.047*(1.-t);
    let width=max(.004,footprint.x);
    let shaft=(1.-smoothstep(max(0.,taper-width),taper+width,span))*min(1.,taper/width);
    let sweep=t-.13*span-.047*span*span;
    let scale=select(19.,39.,mat==17u||mat==19u);
    let phase=TWO_PI*(sweep*scale+6.2*i.seed+.13*sin(27.*sweep+5.*i.seed));
    let pixels=(footprint.y+.44*footprint.x)*scale;
    let textureBand=1.-smoothstep(.21,.52,pixels);
    let strands=1.-smoothstep(.054,.16,pixels);
    let ridges=textureBand*cos(phase)+.61*strands*sin(phase*3.17);
    let signUV=sign(ux.x*uy.y-ux.y*uy.x);
    let crossVane=signUV*gullAxis(dx*uy.y-dy*ux.y);
    let along=signUV*gullAxis(dy*ux.x-dx*uy.x);
    let bow=fade*(.086*x+.032*sign(x)*shaft+.039*ridges);
    n=gullAxis(n+crossVane*bow+along*(.044*ridges));
    albedo*=shade*(1.+.048*ridges+.097*shaft-.084*seam);
    albedo+=vec3f(.016,.015,.011)*shaft;
    let keratin=1.-.91*ink;
    through=keratin*(.048+.11*raised+.054*seam)*(1.-.65*shaft);
    if(mat==13u||mat==14u){
      // The opaque body backs these feathers. Only the free outer
      // edges transmit appreciable sunlight through the vane.
      through=.014+.029*flightTip;
      cover*=1.-.21*exp(-124.*abs(base.y-.015))*smoothstep(.012,.054,abs(base.z));
    }
    let tangent=along-n*dot(n,along);
    let fibre=dot(H,tangent);
    gloss=.013+.037*exp(-27.*fibre*fibre)*fade;
  }else if(mat==0u||mat==1u||mat==12u||mat==16u){
    // Short overlapping contour feathers. Evaluate in undeformed
    // metres so the grain stays on the bird through the turn.
    let nap=1.-smoothstep(.84,2.6,mm);
    let scaleBody=select(1.,1.87,mat==12u);
    let axis=vec2f(base.x-.12*base.y,base.z+.61*base.y)*scaleBody;
    let layers=vnoise(axis*vec2f(133.,272.));
    let fibres=nap*(vnoise(axis*vec2f(273.,1170.))-.5);
    if(mat==1u){albedo=mantle;}
    albedo*=1.+.118*(layers-.5)*(1.-smoothstep(1.2,4.1,mm))+.162*fibres;
    let shoulder=(base-vec3f(0.,.021,0.))*vec3f(9.,34.,1.);
    let shelter=1.-smoothstep(.012,.07,abs(abs(base.z)-.056));
    cover=1.-.37*shelter*exp(-dot(shoulder.xy,shoulder.xy))*(1.-.72*smoothstep(.017,.043,base.y));
    through=.021;
    if(mat==16u){
      // The leading edge curves around onto the white underwing. Three
      // staggered rows of coverts follow the chord towards the wrist.
      let chord=.5-.5*cos(PI*uv.x);
      let row=3.37*chord+.16*sin(10.8*uv.y);
      let lengthwise=fract(row);
      let lane=uv.y*24.3+.48*floor(row)+.35*chord;
      let vane=2.*fract(lane)-1.;
      let scaleUV=5.5*footprint.x+24.3*footprint.y;
      let resolved=1.-smoothstep(.19,.49,scaleUV);
      let stagger=hash12(vec2f(floor(row),floor(lane)))-.5;
      let distal=lengthwise-.859+.198*vane*vane+.089*stagger;
      let seam=(1.-smoothstep(.008,.132+scaleUV,abs(distal)))*min(1.,.08/max(.008,scaleUV));
      let shadow=smoothstep(.54,.97,abs(vane))*smoothstep(.21,.68,lengthwise);
      let pattern=resolved*(.055*stagger-.119*seam-.067*shadow+.029*lengthwise);
      albedo*=mix(mantle/porcelain,vec3f(.946+pattern),under);
      let wrist=smoothstep(.23,.48,abs(base.z));
      let joints=.19*exp(-205.*(abs(base.z)-.19)*(abs(base.z)-.19));
      let roots=.21*(1.-smoothstep(.055,.19,abs(base.z)));
      cover*=1.-under*(roots+joints*(.28+.72*chord));
      through=.023+.051*chord+.025*wrist;
    }
    gloss=.018;
  }else if(eye){
    // The pupil is dark under a clear cornea. A small reflected patch
    // of real sky follows the convex normal as the bird banks.
    albedo=select(vec3f(.69,.55,.243),vec3f(.002,.002,.004),mat==4u);
    let iris=(base.xy-vec2f(.1736,.0532))*vec2f(134.,148.);
    let spoke=atan2(iris.y,iris.x+.000001);
    let fleck=.127*cos(41.*spoke)+.069*cos(58.*spoke);
    if(mat==2u){
      albedo*=1.+fleck*(1.-smoothstep(.13,.44,mm))-.53*smoothstep(.79,1.02,length(iris));
    }
    if(mat==9u){albedo=porcelain;}
    exponent=193.;
    gloss=.56;
  }else if(mat==3u){
    albedo=vec3f(.87,.345,.018);
    through=.12;
  }else if(mat==6u||mat==7u){
    let wax=.94+.1*vnoise(base.xy*371.);
    albedo=select(vec3f(.884,.459,.025),vec3f(.64,.046,.009),mat==7u)*wax;
    gloss=.072;
    exponent=58.;
    through=.045;
  }else if(mat==8u||mat==15u){
    albedo=vec3f(.604,.255,.222);
    through=select(.092,.19,mat==15u);
  }else{
    albedo=charcoal;
  }
  let facing=max(0.,dot(n,view));
  let cosSun=dot(n,sun);
  let edge=clamp(1.-facing,0.,1.);
  let forward=max(0.,-dot(view,sun));
  let sky=textureSampleLevel(skyIrrCube,linClampSmp,n,0.).rgb;
  let down=max(0.,-n.y);
  let water=vec3f(.037,.043,.052)*down*max(0.,sun.y);
  let incident=sky*mix(vec3f(.87),vec3f(.79,.72,.81),down)+water*light;
  let diffuse=light*max(cosSun,0.);
  let back=through*max(0.,-cosSun)*(.76+.93*forward*forward);
  let translucent=light*vec3f(1.,.89,.7)*back;
  let crest=pow(max(0.,dot(H,n)),exponent);
  let sheen=light*(gloss*crest)*smoothstep(-.08,.22,cosSun);
  let fringe=.021*edge*edge*edge;
  var color=((incident+diffuse+translucent)*albedo+sheen+sky*fringe)*cover;
  if(eye){
    let r=reflect(-view,n);
    let env=textureSampleLevel(skyCube,linClampSmp,r,2.).rgb;
    color+=env*(.029+.28*edge*edge*edge);
  }
  let fog=marineMist(dist,u_w.opticsParams.w);
  let haze=marineLight(-view,sun,light,sky);
  return vec4f(max(vec3f(0.),mix(color,haze,fog)),1.);
}

