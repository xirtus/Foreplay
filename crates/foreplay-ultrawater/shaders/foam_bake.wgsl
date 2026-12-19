// Generated from Ultra Water (MIT, (c) 2026 Humpalumps) src/water/bakeTextures.js
// by tools/extract-shaders.mjs. Do not edit by hand: change the generator or port the change.
@group(0) @binding(0) var dstTex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(1) var sandTex: texture_storage_2d<rgba8unorm, write>;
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
  return vec4f(relief, cracks, 0.56 + 0.55 * crust.x + 0.28 * grain.y - 0.49 * pore, wood);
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
  let tone = 0.535 + 0.35 * grain.x + 0.17 * grit.y - 0.32 * mineral + chip.z - 0.28 * pits;
  let relief = slope + 0.093 * grain + chip.xy + vec2f(0.11 * bank * flow, 0.08 * pits);
  textureStore(sandTex, vec2i(gid.xy), vec4f(0.5 + 2.1 * relief, tone, 0.5 + sorting));
  textureStore(strataTex, vec2i(gid.xy), weathering(uv, fold, grain));
  let gritBed = cobbles(uv, 48.0, vec2f(29.0, 41.0));
  let coarseBed = cobbles(uv + 0.006 * fold, 18.0, vec2f(0.0));
  let bed = mix(gritBed, coarseBed, coarseBed.a);
  textureStore(shingleTex, vec2i(gid.xy), vec4f(bed.xy, bed.z * (1.0 + 0.29 * grain.y), max(gritBed.a, coarseBed.a)));
}
