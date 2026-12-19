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
  // Keep conspecifics in adjacent lanes. Identity survives both school
  // culling and instance-buffer compaction. No per-frame species buffer.
  let butterfly=reef && (id==8. || id==10.);
  let tang=reef && id>=5. && id<12. && !butterfly;
  let deep=butterfly || tang;
  let species=select(select(0.,1.,reef),select(2.,3.,butterfly),deep);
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
  let effort = select(.077,.059,deep) + .035*smoothstep(.16,.98,length(swim.xyz));
  let swing = effort * t * t * sin(a);
  let slope = effort * t * (6.4 * t * cos(a) - 2.0 * sin(a));
  // Deeper-bodied silver jacks shelter beside the piles. Slender blue
  // and gold fusiliers cross the reef. Both retain the same forked tail.
  
  // The deep-bodied pair have a high back, a short peduncle and a
  // laterally compressed flank. Preserve the socket and fin roots.
  let disk=select(1.69,1.94,butterfly);
  let afterbody=smoothstep(-.345,-.216,p.x)*(1.-smoothstep(-.21,-.05,p.x));
  let depth=select(select(.98,.78,reef)+.21*variation,disk+.13*variation+.36*afterbody,deep);
  let barrel=select(1.29,1.13,butterfly)+.085*variation;
  let shape=vec3f(1.,depth,select(.91+.18*variation,barrel,deep));
  // Shorten the spine by its mean squared slope / 2, integrated up to
  // this station. Rotate the cross section and normal in the same frame.
  let shorten = effort * effort * t * t * t * (.3333 + 2.048 * t * t);
  let c = inverseSqrt(1.0 + slope * slope);
  let transverse = vec3f(-slope * c, 0, c);
  var local = vec3f(p.x + shorten, p.y * shape.y, swing) + transverse * p.z * shape.z;
  if(p.w<0.) {
    local.y=.028*depth+p.y-.028;
  }
  if(deep){
    // The extended dorsal and anal membranes follow the disk rather
    // than leaving the triangular profile of the fork-tailed swimmers.
    if(p.w>.50 && p.w<.60){
      let edge=smoothstep(.098,.148,p.y);
      let distance=(p.x+.045)*3.2;
      let crown=.16-.073*distance*distance;
      local.y=mix(local.y,crown*(depth-.26*afterbody),.94*edge);
      local.x-=.011*edge;
    }
    if(butterfly){
      local.x+=.035*smoothstep(.365,.46,p.x);
      local.y-=.022*smoothstep(.33,.46,p.x);
    }
  }
  var normal = n / select(shape,vec3f(1.),p.w<0.);
  if(p.w==0. && deep){
    // A tapering elliptical flank narrows into the dorsal musculature.
    // Transport the normal with the transverse derivative of that taper.
    let h=7.8*p.y;
    let fullness=1.-.24*h*h;
    local+=transverse*(p.z*shape.z*(fullness-1.));
    normal.z/=fullness;
    normal.y+=normal.z*(3.744*h*p.z*shape.z/depth);
  }
  var rotated = vec3f(c * normal.x, normal.y, c * slope * normal.x) + transverse * normal.z;
  if (p.w > .39 && p.w < .41) {
    let beat = .5 * swim.w + 1.54 * sign(p.z);
    let spread = max(abs(p.z) - .07, 0.0);
    local.y += .36 * spread * sin(beat);
    local.z += .41 * sign(p.z) * spread * cos(beat);
    rotated.y -= .36 * sin(beat);
    rotated.x += .16 * cos(beat);
  }

  if (p.w > .99) {
    let span = max(0., -.35 - p.x);
    
    // Broad rounded butterfly tail, shallow crescent on a tang and
    // distinct fork on jacks and snappers. The root stays on the spine.
    let rim=smoothstep(.009,.082,span);
    if(deep){
      let u=abs(p.y)*6.329114;
      let base=.087+.107*u-.016*u*(1.-u);
      let fan=select(.135+.034*u*u,.157-.041*u*u,butterfly);
      local.x+=(p.x+.346)*(fan/base-1.);
      local.y*=.49;
    }else{
      local.y*=1.+(.29*variation-.13)*rim;
    }
    let finPhase = a - .6 * abs(p.y) - 1.7 * span;
    local.z -= span * .24 * cos(finPhase);
    rotated.x += .24 * cos(finPhase) * rotated.z;
  }
  let world = pose.xyz + abs(pose.w) * (basis * local);
  let livery=species+variation;
  return FishVertex(u_w.viewProj * vec4f(world, 1), world, basis * normalize(rotated), vec4f(p.xy, p.w, livery));
}


fn fishLine(d:f32,r:f32,aa:f32)->f32 {
  return (1.-smoothstep(max(0.,r-aa),r+aa,abs(d)))*min(1.,r/aa);
}
fn falseEye(c:vec3f,uv:vec2f,aa:f32)->vec3f {
  // The dark ocellus spans the body and dorsal membrane without a seam.
  let q=(uv-vec2f(-.19,.063))*vec2f(1.,1.71);
  let r=length(q);
  let ring=mix(c,vec3f(.79,.75,.61),fishLine(r,.069,aa));
  return mix(ring,vec3f(.005,.009,.012),fishLine(r,.054,aa));
}
@fragment
fn fs_fish(i: FishVertex) -> @location(0) vec4f {
  let uv=i.markings.xy;
  let fin=i.markings.z;
  let species=u32(i.markings.w);
  let variation=fract(i.markings.w);
  let ux=dpdx(uv);
  let uy=dpdy(uv);
  let dx=dpdx(i.world);
  let dy=dpdy(i.world);
  let span=abs(ux)+abs(uy);
  let pixel=max(span.x,span.y);
  let aa=max(.0009,.58*pixel);
  let fine=1.-smoothstep(.005,.017,pixel);
  let view=normalize(u_w.camPosTime.xyz-i.world);
  let n=normalize(i.normal);
  let sun=-refract(-u_w.sunDirBias.xyz,vec3f(0.,1.,0.),.752);
  let depth=max(.0,-i.world.y);
  let path=depth/max(sun.y,.2);
  let trans=exp(-u_w.absorptionSkyLod.xyz*path);
  let entry=i.world.xz+path*sun.xz;
  let caustic=clamp(waveCaustic(entry,depth,.15+smoothstep(.014,.079,pixel)),.26,3.24);
  let sunlit=sampleCombinedShadow(vec3f(entry.x,0.,entry.y));
  let focused=clamp(caustic*(.67+.33*caustic),.21,4.3);
  let focus=mix(1.,focused,clamp(.94*u_w.foamTintCaustic.w,0.,.97));
  let direct=u_w.sunColorFloatBias.xyz*trans*(focus*sunlit);
  let halfRay=normalize(view+sun);
  let incidence=dot(n,sun);
  let rim=1.-clamp(abs(dot(n,view)),0.,1.);
  let baseLight=mix(vec3f(.21,.27,.23),vec3f(.92,1.24,1.48),.5+.5*n.y);
  let ambient=baseLight*mix(vec3f(1.),trans,.43)*(.73+.27*sunlit);

  if(fin < -.5) {
    // Convex cornea. Pigment radiates from the iris, but both the sun
    // and the surface reflection move with the actual optical normal.
    let pos=uv-vec2f(.339,.028);
    let r=length(pos);
    let spoke=atan2(pos.y,pos.x+.000001);
    let ridges=(.14*cos(31.*spoke)+.09*sin(47.*spoke))*fine;
    let silver=vec3f(.18,.304,.37);
    let copper=vec3f(.62,.315,.072);
    let iris=mix(silver,copper,select(.39+.52*variation,.08,species==2u));
    let edge=fishLine(r,.027,aa);
    let pupil=fishLine(length(pos-vec2f(.002,0.)),.018,aa);
    let tint=mix(vec3f(.012,.018,.019),iris*(.64+ridges-7.*pos.y),edge);
    let lens=mix(tint,vec3f(.001,.002,.005),pupil);
    let spot=pow(max(0.,dot(n,halfRay)),mix(36.,116.,fine));
    let sky=smoothstep(.47,.86,reflect(-view,n).y);
    let sheen=(ambient+.11*direct)*(sky*.16+.047*rim*rim);
    return vec4f(lens*(ambient+direct*(.13+.64*max(0.,incidence)))+sheen+direct*(1.7*spot),1.);
  }

  let yellow=vec3f(.91,.56,.032)*(.78+.26*variation);
  let blue=vec3f(.025,.123,.463)*(.74+.48*variation);
  let pale=vec3f(.64,.724,.68);
  let tail=1.-smoothstep(-.351,-.276,uv.x);
  let juvenile=1.-smoothstep(.23,.52,variation);
  if(fin>.1) {
    // Thin membranes are lit from either side. Fan the leading bones
    // from each fin root. Fade the striations below the pixel footprint.
    let fan=fin>.9;
    let arm=fin<.48;
    let angle=atan2(abs(uv.y),max(.004,-uv.x-.295));
    let sweep=select(uv.x+.68*abs(uv.y),uv.y-.18*uv.x,arm);
    let phase=select(sweep*258.,angle*88.,fan);
    let ray=(.5+.5*cos(phase))*fine;
    let hard=ray*ray*ray;
    let base=select(abs(uv.y)*6.,length(uv-vec2f(.21,0.))*5.6,arm);
    let extent=select(base,-6.*(uv.x+.34),fan);
    let border=smoothstep(.68,1.02,extent);
    var web=mix(vec3f(.087,.189,.193),vec3f(.37,.38,.178),fin*variation);
    if(species==1u){web=mix(vec3f(.31,.33,.135),yellow,select(.34,.96,fan));}
    if(species==2u){web=mix(blue,vec3f(.022,.31,.68),border);
                     web=mix(web,yellow,tail*(.06+.94*juvenile));}
    if(species==3u){web=falseEye(mix(pale*.54,vec3f(.033,.052,.062),.76*border),uv,aa);}
    let film=web*(.74+.31*hard-.17*border);
    let through=max(0.,dot(-view,sun));
    let back=max(-incidence,0.);
    let glowing=(.135+.47*back)*(.71+1.08*through)*(.57+.74*border);
    let scatter=mix(web,vec3f(.16,.31,.31),.28);
    let lit=film*(ambient+direct*(.113+.48*max(0.,incidence)))+scatter*direct*glowing;
    return vec4f(lit+ambient*vec3f(.031,.055,.052)*hard,1.);
  }

  let line=uv.y-.022+.21*uv.x*uv.x;
  let flank=smoothstep(-.34,-.18,uv.x)*(1.-smoothstep(.173,.235,uv.x));
  let shoulder=smoothstep(-.072,.078,line);
  let cheek=smoothstep(.155,.26,uv.x);
  let stripe=fishLine(line,.013,aa)*(1.-smoothstep(.245,.37,uv.x));
  let shade=.78+.38*variation;
  var skin=mix(pale,vec3f(.028,.119,.113)*shade,shoulder);
  if(species==0u){
    // Silver jack. Lateral scutes and the dark opercular spot stay
    // attached to the gill as the body banks through the shoal.
    let macula=length(uv-vec2f(.198,.041));
    skin=mix(skin,vec3f(.25,.43,.39),.5*stripe);
    skin*=1.-.91*fishLine(macula,.017,aa);
  }else if(species==1u){
    let dorsal=mix(vec3f(.084,.188,.238),vec3f(.083,.252,.246),variation);
    skin=mix(pale,dorsal,shoulder);
    let dots=fract(vec2f(uv.x*18.+10.*uv.y,22.*line))-.5;
    let spot=fishLine(length(dots),.135,aa*21.)*smoothstep(.013,.044,line)*flank;
    let streak=fishLine(line,.017+.012*tail,aa)*(1.-smoothstep(.29,.363,uv.x));
    skin=mix(skin,yellow,max(max(streak,tail),spot*.67));
  }else if(species==2u){
    let ribs=sin(392.*(line+.18*uv.x*uv.x))*(1.-smoothstep(.003,.009,pixel));
    skin=mix(vec3f(.048,.228,.469),blue*.73,shoulder)*(.94+.125*flank*ribs);
    skin=mix(skin,yellow,tail*juvenile);
    let spine=length((uv-vec2f(-.266,.004))*vec2f(.64,2.25));
    skin=mix(skin,yellow,fishLine(spine,.013,aa));
  }else{
    let lines=.5+.5*cos(176.*(uv.x+.91*abs(line)));
    let mask=fishLine(uv.x-.341+.33*(uv.y-.028),.036,aa);
    skin=mix(pale,vec3f(.423,.465,.425),shoulder);
    skin*=1.-.48*lines*lines*flank*(1.-smoothstep(.009,.019,pixel));
    skin=falseEye(mix(skin,vec3f(.008,.014,.019),mask),uv,aa);
  }
  // A narrow reflective lip borders the gill slit. Countershade the
  // jaw, keeping the mouth and eye socket readable at close distance.
  let plate=uv.x-.217-4.34*(uv.y+.004)*(uv.y+.004);
  let jaw=1.-smoothstep(.062,.116,abs(uv.y));
  let mouth=fishLine(uv.y+.018-.143*(uv.x-.406),.0034,aa)*smoothstep(.385,.415,uv.x);
  let height=select(select(.98,.78,species==1u)+.21*variation,
                    select(1.69,1.94,species==3u)+.13*variation,species>=2u);
  let socket=fishLine(length((uv-vec2f(.339,.028))*vec2f(1.,height)),.036,aa);
  skin*=1.-.38*jaw*fishLine(plate,.0036,aa)-.79*mouth-.48*socket;
  skin+=vec3f(.029,.039,.046)*fishLine(plate-.009,.004,aa)*jaw;

  // Stagger overlapping scales, letting the posterior border of one
  // row cover the next. Recover the tangent axes from this triangle's
  // UV and position derivatives so each facet rotates with the spine.
  var facets=n;
  let resolved=fine*flank;
  if(resolved>.001){
    let cell=vec2f(53.*(uv.x+.49*uv.y*uv.y),71.*line);
    let row=floor(cell.y);
    let y=fract(cell.y)-.5;
    let x=fract(cell.x+.5*row+.91*y*y)-.5;
    let lip=fishLine(abs(x)-.5,.066,aa*55.);
    let orientation=sign(ux.x*uy.y-ux.y*uy.x);
    let t=dx*uy.y-dy*ux.y;
    let b=dy*ux.x-dx*uy.x;
    let U=t*inverseSqrt(max(1.e-23,dot(t,t)));
    let B=b*inverseSqrt(max(1.e-23,dot(b,b)));
    facets=normalize(n+orientation*resolved*(U*(.21*x-.064*lip)+B*(.187*y)));
    skin*=1.+(.169*x-.22*lip+.052*cos(3.1*row))*resolved;
  }
  let glint=pow(max(dot(halfRay,facets),0.),mix(46.,102.,fine));
  let reflected=reflect(-view,facets);
  // Scales mirror the rim of Snell's window through a broad, tilted
  // lobe. Overlapping lamellae give a second muted seabed reflection.
  let flash=exp(-11.*(reflected.y-.51)*(reflected.y-.51));
  let bed=exp(-19.*(reflected.y+.36)*(reflected.y+.36));
  let nacre=select(.96,.54,species>=2u)*(.56+.44*flank);
  let silvering=smoothstep(.014,.13,max(skin.g,skin.b));
  let gleam=(.022+.37*flash+.088*bed)*nacre*(1.-.77*socket)*silvering;
  let foil=mix(vec3f(.40,.73,.79),vec3f(.91,.84,.58),variation);
  let pearl=select(foil,vec3f(.14,.55,.94),species==2u);
  let broad=max(0.,dot(facets,sun)+.19);
  let diffuse=skin*(ambient+direct*(.11+.71*broad));
  let scatter=skin*direct*(.102*max(0.,-incidence))*(.39+.61*cheek);
  let radiance=diffuse+scatter+pearl*gleam*(ambient+.87*direct)+direct*(.55*glint+.035*rim*rim)*(.14+.86*silvering);
  return vec4f(max(vec3f(0.),radiance),1.);
}
