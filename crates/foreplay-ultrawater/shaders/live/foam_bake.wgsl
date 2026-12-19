// Generated from Ultra Water (MIT, (c) 2026 Humpalumps) src/water/bakeTextures.js
// by tools/extract-shaders.mjs. Do not edit by hand: change the generator or port the change.
@group(0) @binding(0) var dstTex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(1) var sandTex: texture_storage_2d_array<rgba8unorm, write>;
@group(0) @binding(2) var strataTex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(3) var shingleTex: texture_storage_2d<rgba8unorm, write>;

fn hash22(p: vec2f) -> vec2f {
  var p3 = fract(vec3f(p.x, p.y, p.x) * vec3f(0.1031, 0.1030, 0.0973));
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.xx + p3.yz) * p3.zy);
}

fn mod2(a: vec2f, b: f32) -> vec2f {
  return a - b * floor(a / b);
}

fn voronoi(p: vec2f, period: f32) -> vec2f {
  let i = floor(p);
  let f = fract(p);
  var f1 = 8.0;
  var f2 = 8.0;
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      let g = vec2f(f32(x), f32(y));
      let o = hash22(mod2(i + g, period));
      let d = length(g + o - f);
      if (d < f1) { f2 = f1; f1 = d; }
      else if (d < f2) { f2 = d; }
    }
  }
  return vec2f(f1, f2);
}

// Wrap the lattice before hashing, including the finite differences at the seam.
fn swell(uv: vec2f, n: f32) -> vec2f {
  let i = floor(uv * n);
  let f = fract(uv * n);
  let t = f * f * (3.0 - 2.0 * f);
  let a = mix(hash22(mod2(i, n)), hash22(mod2(i + vec2f(1,0), n)), t.x);
  let b = mix(hash22(mod2(i + vec2f(0,1), n)), hash22(mod2(i + 1.0, n)), t.x);
  return mix(a, b, t.y) - 0.5;
}

fn billow(uv: vec2f) -> f32 {
  let p = uv + 0.066 * swell(uv, 6.0) + 0.023 * swell(uv, 21.0);
  let a = swell(p, 10.0);
  let b = swell(p + 0.017 * a, 26.0);
  let c = swell(p, 71.0);
  return clamp(0.51 + 0.61 * a.x + 0.38 * b.y + 0.24 * c.x - 0.16 * abs(b.x), 0.0, 1.0);
}

// The 4.8 m sand tile packs signed slope in RG, grains and fragments in B,
// and sediment sorting in A. Return height in metres and the local ripple
// phase so heavy grains can settle in the same troughs that catch shadow.

// RG outward slope in the unrotated tangent plane, B mineral value,
// A exposed height. The two largest heights mark the contact between
// fragments. No sun direction, camera position or clock enters this bake.
fn mineralBed(uv:vec2f) -> vec4f {
  let count=73.;
  let p=uv*count;
  let tile=floor(p);
  let f=fract(p);
  var top=-10.;
  var below=-10.;
  var face=vec2f(0.);
  var mineral=.5;
  for(var j=-1;j<=1;j++){
    for(var k=-1;k<=1;k++){
      let cell=vec2f(f32(k),f32(j));
      let id=mod2(tile+cell,count);
      let centre=.08+.84*hash22(id+17.);
      let form=hash22(id+81.);
      let pigment=hash22(id+133.);
      let packing=hash22(id+211.);
      let axis=normalize(hash22(id+41.)-vec2f(.513,.491));
      // Mix worn chips with fresh, elongated splinters. The largest
      // radius still fits the wrapped 3x3 neighbourhood.
      let radius=.37+.38*form.x+.21*smoothstep(.69,.98,packing.x);
      let d=(f-cell-centre)/radius;
      // Rounded sides and an inclined cleavage plane. The outer
      // silhouette and slope of both pieces share one support function.
      let bevel=d+(.07+2.38*form.y*form.y)*axis*dot(d,axis);
      let dome=1.-dot(d,bevel);
      let cut=.09+.57*packing.x;
      let flatFace=.46+.53*pigment.y-cut*dot(d,axis);
      let h=min(dome,flatFace)+.31*(packing.y-.5)+.11*(form.x-.5);
      below=max(below,min(h,top));
      if(h>top){
        top=h;
        face=select(bevel,.5*cut*axis,flatFace<dome)*(.57/radius);
        mineral=.53+.29*(pigment.x-.5)
                -.32*(1.-smoothstep(.06,.17,pigment.x))
                +.24*smoothstep(.78,.94,pigment.x);
      }
    }
  }
  let buried=1.-smoothstep(-.19,.22,top);
  let socket=(1.-smoothstep(.0,.30,top-below))*(1.-smoothstep(.45,.86,top));
  let lift=clamp(.28+.69*top-.19*socket,0.,1.);
  let value=mix(mineral,.32,buried)-.09*socket;
  return vec4f(.5+.39*face*(1.-buried),value,lift);
}

fn sandBed(uv: vec2f) -> vec2f {
  let drift = swell(uv, 3.0);
  let bent = uv + drift * 0.067 + swell(uv, 11.0) * 0.009;
  // Two wave trains overlap in patches. The second harmonic sharpens
  // the crests and leaves broad troughs. Integer cycles wrap at the seam.
  let a = sin(6.2831853 * dot(bent, vec2f(2, 14)));
  let b = sin(6.2831853 * dot(bent, vec2f(-1, 19)));
  let wave = mix(a, b, smoothstep(-0.23, 0.27, drift.x));
  let crest = wave + 0.36 * (wave * wave - 0.5);
  return vec2f(0.014 * drift.y + 0.0072 * crest, crest);
}

// A broken shell or basalt chip, embedded in a small compression rim.
// A radius <= 0.24 and a 1.36-radius rim stay inside the jittered cell.
// The shape and slope are baked together, including at grazing incidence.
fn sandChip(uv: vec2f, sorting: f32) -> vec3f {
  let cell = floor(uv * 32.0);
  let seed = hash22(cell + vec2f(33.0, 8.0));
  if (seed.x > 0.18 + sorting * 0.43) { return vec3f(0.0); }
  let shape = hash22(cell + vec2f(17.0, 57.0));
  let angle = 6.283185 * shape.x;
  let axis = vec2f(cos(angle), sin(angle));
  let local = fract(uv * 32.0) - (0.33 + 0.34 * hash22(cell));
  let radius = 0.090 + 0.150 * shape.y * shape.y;
  let q = vec2f(dot(local, axis), dot(local, vec2f(-axis.y, axis.x))) / radius;
  let ellipse = length(q * vec2f(1.0, 1.14 + 0.94 * seed.y));
  let chip = max(ellipse, max(0.68 * q.x - q.y + 0.63 * shape.x, q.y - 0.28 * q.x + 0.22));
  let cover = 1.0 - smoothstep(0.66, 1.12, chip);
  let lip = smoothstep(0.66, 1.0, chip) * (1.0 - smoothstep(1.0, 1.36, chip));
  // Tilt each face independently. Its shallow socket stays darker even
  // when the fragment happens to be lying with its bright face up.
  let face = select(-0.40, 0.51, seed.y > 0.38);
  let slope = axis * (0.31 * shape.y - 0.12) - 0.23 * local / radius;
  return vec3f(slope * cover, face * cover - 0.23 * lip);
}

// A tileable material shared by basalt, reef and wet timbers. R is relief,
// G is open fractures, B is vesicles and inclusions, A is growth rings.
// Do the cellular searches once, well away from the per-frame fragment cost.

// Six wrapping scales of measured contrast. The second lane supplies
// independent inclusions. The cloud fields move with the stone and sand.
fn shellBed(uv: vec2f) -> f32 {
  return swell(uv, 800.0).x * 0.26152 +
      swell(uv, 400.0).x * 0.29419 +
      swell(uv, 200.0).x * 0.24218 +
      swell(uv, 100.0).x * 0.16608 +
      swell(uv, 50.0).x * 0.11543 +
      swell(uv, 25.0).x * 0.08854;
}
fn basaltBody(uv: vec2f) -> f32 {
  return swell(uv, 800.0).y * 0.19847 +
      swell(uv, 400.0).y * 0.21105 +
      swell(uv, 200.0).y * 0.18803 +
      swell(uv, 100.0).y * 0.17340 +
      swell(uv, 50.0).y * 0.16338 +
      swell(uv, 25.0).y * 0.16063;
}
fn limeCrust(uv: vec2f) -> f32 {
  return swell(uv, 800.0).x * 0.31618 +
      swell(uv, 400.0).x * 0.35290 +
      swell(uv, 200.0).x * 0.33147 +
      swell(uv, 100.0).x * 0.30146 +
      swell(uv, 50.0).x * 0.25178 +
      swell(uv, 25.0).x * 0.24157;
}
fn gravelBody(uv: vec2f) -> f32 {
  return swell(uv, 800.0).y * 0.24395 +
      swell(uv, 400.0).y * 0.29144 +
      swell(uv, 200.0).y * 0.30146 +
      swell(uv, 100.0).y * 0.31828 +
      swell(uv, 50.0).y * 0.32867 +
      swell(uv, 25.0).y * 0.28240;
}
fn driftFibre(uv: vec2f) -> f32 {
  return swell(uv, 800.0).x * 0.28831 +
      swell(uv, 400.0).x * 0.31870 +
      swell(uv, 200.0).x * 0.30528 +
      swell(uv, 100.0).x * 0.28370 +
      swell(uv, 50.0).x * 0.27610 +
      swell(uv, 25.0).x * 0.23859;
}
// The mineral fragments have exposed domes and recessed interstices.
// Bake their normals and albedo together so their lighting can move.
fn sandFacets(uv: vec2f, sorting: f32) -> vec3f {
  let scale = 197.0;
  let p = scale * (uv + .0023 * swell(uv, 97.0));
  let i = floor(p);
  var gap = 2.;
  var offset = vec2f(0.);
  var tint = 0.;
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      let cell = vec2f(f32(x),f32(y));
      let id = mod2(i + cell, scale);
      let seed = hash22(id + 61.);
      let q = fract(p) - cell - .14 - .72 * hash22(id);
      let d = dot(q,q) * (1.53 - .81 * seed.y);
      if (d < gap) {
        gap = d;
        offset = q;
        tint = seed.x;
      }
    }
  }
  let light = smoothstep(.67, .96, tint);
  let heavy = 1. - smoothstep(.015,.13, tint - .061 * sorting);
  let mask = 1. - smoothstep(.064, .34, gap);
  return vec3f(-.22 * offset * mask, (.114 * light - .218 * heavy + .052) * mask - .042);
}

fn weathering(uv: vec2f, fold: vec2f, grain: vec2f) -> vec4f {
  let warp = 0.092 * fold + 0.025 * swell(uv, 17.0) + 0.005 * swell(uv, 55.0);
  let r = uv + warp;
  let vein = voronoi(r * 5.0, 5.0);
  let cells = voronoi((uv + 0.22 * warp) * 48.0, 48.0);
  let ridge = swell(r, 9.0);
  let grainBand = swell(r, 28.0);
  let crust = swell(uv, 85.0);
  let cracks = (1.0 - smoothstep(0.012, 0.085, vein.y - vein.x))
             * smoothstep(-0.19, 0.23, ridge.y + grainBand.x * 0.55);
  let pore = (1.0 - smoothstep(0.06, 0.26, cells.x)) * smoothstep(-0.3, 0.2, grainBand.y);
  let relief = 0.62 - 0.52 * abs(ridge.x) + 0.33 * grainBand.x + 0.15 * crust.y - 0.28 * cracks - 0.14 * pore;
  let cut = uv * vec2f(1.0, 7.0);
  let knot = swell(uv, 4.0).y;
  let fiber = swell(cut + knot * 0.066, 52.0);
  let ring = sin(6.2831853 * (uv.y * 27.0 + knot * 1.8 + 0.55 * fold.x + 0.12 * fiber.x));
  let wood = 0.55 + 0.46 * swell(cut, 12.0).x + 0.41 * fiber.x - 0.21 * smoothstep(0.55, 1.0, ring);
  
  let matrix = basaltBody(uv);
  let lime = limeCrust(uv.yx + vec2f(.37,.41));
  // Fractures follow dipping seams and dissolve into rough, pitted edges.
  let joint = abs(fract(uv.y * 6. - uv.x * 2. + .84 * fold.x + .29 * ridge.y + .072 * matrix) - .5);
  let seamCut = (1. - smoothstep(.001,.019, joint)) * smoothstep(-.22,.25,grainBand.y + .42 * matrix);
  let voids = smoothstep(.085,.36, -lime + .31 * pore + .13 * cracks);
  let veinEdge = (1. - smoothstep(.005,.028, abs(joint-.029))) * smoothstep(.13,.38, crust.y + .52 * matrix);
  let seam = max(cracks,seamCut) * clamp(.87 + matrix * 2.2, .39, 1.);
  let ridgeHeight = relief + .245 * matrix - .094 * voids - .174 * seamCut + .071 * veinEdge;
  let minerals = .545 + .29 * crust.x + .79 * matrix + .62 * lime + .42 * veinEdge - .25 * pore - .21 * voids;
  let splinter = smoothstep(.21,.41,fiber.y) * smoothstep(.02,.3,grainBand.y);
  let timber = driftFibre(uv * vec2f(1., 3.) + .005 * fold);
  return vec4f(ridgeHeight, seam, minerals, wood + .43 * timber - .18 * splinter);
}

// Two sizes of water-rounded fragments. Find the highest exposed dome
// in each footprint. Store its outward slope, mineral value and coverage
// so the light can move without baking the sun direction into the bed.
fn cobbles(uv: vec2f, count: f32, seed: vec2f) -> vec4f {
  let p = uv * count;
  let cell = floor(p);
  var highest = -0.3;
  var stone = vec4f(0.5, 0.5, 0.0, 0.0);
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      let off = vec2f(f32(x), f32(y));
      let id = mod2(cell + off, count) + seed;
      let shape = hash22(id + 37.0);
      let pigment = hash22(id + 95.0);
      let r = 0.16 + 0.44 * shape.x;
      let axis = normalize(hash22(id + 12.0) - vec2f(0.501, 0.494));
      let d = (fract(p) - off - 0.1 - 0.8 * hash22(id)) / r;
      let slope = d + axis * dot(axis, d) * (0.14 + 1.45 * shape.y);
      let h = 1.0 - dot(d, slope);
      if (h > highest) {
        highest = h;
        let tint = (0.14 + 0.77 * pigment.x * pigment.x) * (0.54 + 0.46 * max(h, 0.0));
        let ao = smoothstep(-0.27, 0.15, h);
        stone = vec4f(0.5 + 0.31 * slope * ao, tint * ao, smoothstep(-0.3, 0.07, h));
      }
    }
  }
  return stone;
}


fn bubblePack(uv:vec2f)->vec4f{
  let n=31.;
  let pt=uv*n+.58*swell(uv,9.)+.21*swell(uv,17.);
  let tile=floor(pt);
  let f=fract(pt);
  var first=8.;
  var second=8.;
  var cap=vec2f(0.);
  var shape=vec2f(0.);
  for(var j=-1;j<=1;j++){
    for(var k=-1;k<=1;k++){
      let g=vec2f(f32(k),f32(j));
      let id=mod2(tile+g,n);
      let pressure=hash22(id+113.);
      let step=f-g-(.053+.894*hash22(id+217.));
      let scaled=step/(.52+.79*pressure.x);
      let d=dot(scaled,scaled);
      second=min(second,max(d,first));
      if(d<first){first=d;cap=scaled;shape=pressure;}
    }
  }
  let radius=sqrt(first);
  let gap=sqrt(second)-radius;
  let wall=min(.55*gap,.475+.18*shape.y-radius);
  let opening=smoothstep(.018,.136,wall);
  let rim=1.-smoothstep(.011,.097,abs(wall-.043));
  return vec4f(opening*(.44+.56*shape.y),rim,
               .5+.84*cap*smoothstep(.0,.084,wall));
}

@compute @workgroup_size(8, 8, 1)
fn cs_bake_foam(@builtin(global_invocation_id) gid: vec3u) {
  let dim = textureDimensions(dstTex);
  if (gid.x >= dim.x || gid.y >= dim.y) { return; }
  let uv = (vec2f(gid.xy) + 0.5) / vec2f(dim);
  // The large structures are stretched eddies, with small entrained air
  // pockets and pinholes. Only the finest froth has a cellular structure.
  let fold = swell(uv, 5.0);
  let p = uv + 0.142 * fold + 0.041 * swell(uv + 0.08 * fold, 16.0) + 0.010 * swell(uv, 53.0);
  let curl = swell(p, 12.0);
  let flecks = swell(p, 45.0);
  let strands = 1.0 - smoothstep(0.018, 0.17, abs(curl.y + 0.32 * flecks.x));
  let cells = voronoi(p * 51.0, 51.0);
  let holes = 1.0 - smoothstep(0.07, 0.39, cells.x);
  let height = billow(uv);
  let v = 0.33 + 0.30 * height + 0.5 * curl.x + 0.22 * strands
        + 0.32 * flecks.y + 0.21 * swell(uv, 196.0).y - 0.27 * holes;
  let e = 1.0 / 1024.0;
  let g = vec2f(
    billow(uv + vec2f(e, 0.0)) - billow(uv - vec2f(e, 0.0)),
    billow(uv + vec2f(0.0, e)) - billow(uv - vec2f(0.0, e))
  ) / (2.0 * e);
  textureStore(dstTex, vec2i(gid.xy), vec4f(clamp(v, 0.0, 1.0), height, clamp(0.5 + g / 64.0, vec2f(0.0), vec2f(1.0))));
  let step = 1.0 / f32(dim.x);
  let u = vec2f(step, 0);
  let slope = vec2f(sandBed(uv + u).x - sandBed(uv - u).x, sandBed(uv + u.yx).x - sandBed(uv - u.yx).x) / (9.6 * step);
  let grain = hash22(vec2f(gid.xy)) - 0.5;
  let band = swell(uv + 0.044 * fold, 9.0);
  let grit = swell(uv, 179.0);
  // Cross-shore streaks of heavy mineral sand break up on the ridges.
  let drainage = uv + 0.027 * fold;
  let streak = swell(drainage * vec2f(5, 1), 11.0).x;
  // Returning water cuts short channels across the ripple train. Use
  // the same bent centreline for dark sediment and the two bank slopes.
  // Wrapping the integer lattices keeps the rills continuous at tile edges.
  let rill = swell(drainage * vec2f(4, 1), 6.0);
  let drift = fract(24.0 * drainage.x + 0.48 * rill.x + 0.11 * band.x) - 0.5;
  let channel = 1.0 - smoothstep(0.0, 0.21, abs(drift));
  let bank = 4.0 * channel * (1.0 - channel) * sign(drift);
  let flow = smoothstep(0.03, 0.46, rill.y + 0.41 * streak);
  // Only the sheltered patches develop regular ripple sorting. Deposits
  // on open sand are broader and interrupted by lateral drainage.
  let sheltered = smoothstep(-0.18, 0.37, band.x + 0.48 * fold.y);
  let sorting = 0.46 * band.y + 0.35 * streak - 0.145 * sheltered * sandBed(uv).y
              + (0.24 * channel - 0.05) * flow;
  let chip = sandChip(uv, sorting);
  let mineral = smoothstep(0.29, 0.47, grit.x + 0.29 * sorting);
  // A few angular grains and pinholes sit in the lee of each ripple.
  // Store them in the mip chain so even very small facets remain stable.
  let pits = smoothstep(0.32, 0.50, grain.y) * smoothstep(0.04, 0.36, grit.x + sorting);
  
  let mineralField = shellBed(uv);
  let grains = sandFacets(uv, sorting);
  let tone = .518 + .73 * mineralField + .92 * grains.z + .041 * grit.y - .117 * mineral + chip.z - .12 * pits + .18 * grain.x;
  let relief = slope + .063 * grain + grains.xy + chip.xy + vec2f(0.11 * bank * flow, 0.08 * pits);
  textureStore(sandTex, vec2i(gid.xy), 22, mineralBed(uv));
  textureStore(sandTex, vec2i(gid.xy), 23, bubblePack(uv));
  textureStore(sandTex, vec2i(gid.xy), 0, vec4f(0.5 + 2.1 * relief, tone, 0.5 + sorting));
  textureStore(strataTex, vec2i(gid.xy), weathering(uv, fold, grain));
  let gritBed = cobbles(uv, 48.0, vec2f(29.0, 41.0));
  let coarseBed = cobbles(uv + 0.006 * fold, 18.0, vec2f(0.0));
  let bed = mix(gritBed, coarseBed, coarseBed.a);
  textureStore(shingleTex, vec2i(gid.xy), vec4f(bed.xy, bed.z * (1.0 + .68 * gravelBody(uv)), max(gritBed.a, coarseBed.a)));
}
