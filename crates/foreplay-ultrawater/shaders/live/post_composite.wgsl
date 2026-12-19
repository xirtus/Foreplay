// Generated from Ultra Water (MIT, (c) 2026 Humpalumps) src/engine/PostFX.js
// by tools/extract-shaders.mjs. Do not edit by hand: change the generator or port the change.
struct CompUniforms {
  expoParams: vec4f, // x = exposure, y = auto (0/1), z = keyValue, w = bloomStrength
  expoClamp: vec4f,  // x = minExp, y = maxExp, z = contrast, w = saturation
  dropParams: vec4f, // x = droplets (0..1), y = time, z = aspect, w = resY
  framePad: vec4f,   // x = frame (0..255)
};

@group(0) @binding(0) var<uniform> u_p: CompUniforms;
@group(0) @binding(1) var hdrTex: texture_2d<f32>;
@group(0) @binding(2) var bloomTex: texture_2d<f32>;
@group(0) @binding(3) var linSmp: sampler;
@group(0) @binding(4) var<storage, read> expState: array<vec4f, 1>;

struct PostOut {
  @builtin(position) clip: vec4f,
  @location(0) uv: vec2f,
  @location(1) @interpolate(flat) exposure: f32,
  @location(2) @interpolate(flat) streak0: vec4f,
  @location(3) @interpolate(flat) streak1: vec4f,
};

@vertex
fn vs_post(@builtin(vertex_index) v: u32) -> PostOut {
  let p = vec2f(f32((v << 1u) & 2u), f32(v & 2u)) * 2.0 - 1.0;
  var o: PostOut;
  o.clip = vec4f(p, 0.0, 1.0);
  o.uv = vec2f(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  // Compute frame-wide values at the three vertices of the screen triangle.
  o.exposure = u_p.expoParams.x;
  if (u_p.expoParams.y > 0.5) {
    o.exposure *= clamp(u_p.expoParams.z * exp2(-expState[0].x), u_p.expoClamp.x, u_p.expoClamp.y);
  }
  if (u_p.dropParams.x > 0.001) {
    o.streak0 = streakHead(0.0, 0.0625);
    o.streak1 = streakHead(1.0, 0.03125);
  }
  return o;
}

fn agxContrast(x: vec3f) -> vec3f {
  let x2 = x * x;
  let x4 = x2 * x2;
  return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

fn agxUltraWater(cIn: vec3f, contrast: f32, saturation: f32) -> vec3f {
  let SRGB_TO_REC2020 = mat3x3f(
    vec3f(0.6274, 0.0691, 0.0164),
    vec3f(0.3293, 0.9195, 0.0880),
    vec3f(0.0433, 0.0113, 0.8956)
  );
  let REC2020_TO_SRGB = mat3x3f(
    vec3f(1.6605, -0.1246, -0.0182),
    vec3f(-0.5876, 1.1329, -0.1006),
    vec3f(-0.0728, -0.0083, 1.1187)
  );
  let AGX_INSET = mat3x3f(
    vec3f(0.856627153315983, 0.137318972929847, 0.11189821299995),
    vec3f(0.0951212405381588, 0.761241990602591, 0.0767994186031903),
    vec3f(0.0482516061458583, 0.101439036467562, 0.811302368396859)
  );
  let AGX_OUTSET = mat3x3f(
    vec3f(1.1271005818144368, -0.1413297634984383, -0.14132976349843826),
    vec3f(-0.11060664309660323, 1.157823702216272, -0.11060664309660294),
    vec3f(-0.016493938717834573, -0.016493938717834257, 1.2519364065950405)
  );
  var c = AGX_INSET * (SRGB_TO_REC2020 * max(cIn, vec3f(0.0)));
  c = clamp((log2(max(c, vec3f(1e-10))) + 12.47393) / 16.5, vec3f(0.0), vec3f(1.0));
  c = agxContrast(c);
  c = pow(max(c, vec3f(0.0)), vec3f(contrast));
  let l = dot(c, vec3f(0.2126, 0.7152, 0.0722));
  c = vec3f(l) + saturation * (c - vec3f(l));
  c = AGX_OUTSET * c;
  let display = REC2020_TO_SRGB * pow(max(c, vec3f(0.0)), vec3f(2.2));
  let peak = max(display.r, max(display.g, display.b));
  let excess = max(0.0, peak - 0.89);
  let roll = excess * excess / ((0.11 + excess) * max(peak, 0.89));
  return clamp(display * (1.0 - u_p.framePad.y * roll), vec3f(0.0), vec3f(1.0));
}

fn hash33(pIn: vec3f) -> vec3f {
  var p = fract(pIn * vec3f(0.1031, 0.1030, 0.0973));
  p += dot(p, p.yxz + 33.33);
  return fract((p.xxy + p.yxx) * p.zyx);
}

fn lensDrop(d: vec2f, r: f32, seed: f32) -> vec3f {
  if (r < 1e-5 || dot(d, d) >= r * r) { return vec3f(0.0); }
  // Gravity flattens the lower lobe. Keep the entire footprint inside
  // the original radius, even for a tilted bead near a tile boundary.
  let axis = normalize(vec2f(1.0, (seed - 0.5) * 0.48));
  let q = d / r;
  let h = dot(q, vec2f(-axis.y, axis.x));
  let w = dot(q, axis) * (1.16 + 0.18 * seed + 0.14 * h);
  let dist = length(vec2f(w, h));
  // Ease back to the undisturbed image at the contact line. A displacement
  // smaller than d keeps the image upright through the centre of the bead.
  let cov = (1.0 - smoothstep(0.56, 1.0, dist)) * smoothstep(0.0, 1.5, r * u_p.dropParams.w);
  let rim = smoothstep(0.32, 0.85, dist) * cov;
  let shade = (0.055 + 0.21 * dot(q, vec2f(0.6, -0.8))) * rim;
  return vec3f(-d * 0.46 * cov, shade);
}

fn dropLayer(p: vec2f, scale: f32, density: f32, seed: f32) -> vec3f {
  let q = p * scale + seed * 17.31;
  let id = floor(q);
  let h = hash33(vec3f(id, seed));
  if (h.x > density) { return vec3f(0.0); }
  let g = hash33(vec3f(id + 57.0, seed));
  let fade = clamp((u_p.dropParams.x - g.x * 0.8) * 6.0, 0.0, 1.0);
  let rf = mix(0.10, 0.24, h.y * h.y);
  let c = vec2f(rf) + vec2f(h.z, g.y) * (1.0 - 2.0 * rf);
  return lensDrop((fract(q) - c) / scale, 0.80 * rf * fade / scale, g.z);
}

fn streakHead(id: f32, speed: f32) -> vec4f {
  let R = 0.016;
  let L = 0.45;
  let u = u_p.dropParams.y * speed + id * 0.37;
  let cyc = floor(u) - 128.0 * floor(floor(u) / 128.0);
  var f = fract(u);
  f += 0.012 * sin(f * 47.0);
  let h = hash33(vec3f(id, cyc, 5.1));
  let x0 = (0.08 + 0.84 * h.x) * u_p.dropParams.z;
  let hy = mix(1.0 + R, -R - L, f);
  let hx = x0 + 0.006 * sin(hy * 14.0 + h.y * 6.28);
  return vec4f(hx, hy, x0, h.y);
}

fn streak(p: vec2f, head: vec4f, amp: f32) -> vec3f {
  let R = 0.016;
  let L = 0.45;
  let W = 0.0035;
  let x0 = head.z;
  // The head and tail can drift by 0.006. Keep the half-pixel coverage
  // outside both radii even as a droplet evaporates.
  if (abs(p.x - x0) > 0.00601 + max(R * amp, W) + 0.5 / u_p.dropParams.w) {
    return vec3f(0.0);
  }
  var o = lensDrop(p - head.xy, R * amp, head.w);
  let ty = p.y - head.y;
  if (ty > 0.0 && ty < L) {
    // The head already bends the image. Let it clear a stationary bead
    // before the trailing film reaches its full strength.
    let a = smoothstep(0.0, 0.04, ty) * (1.0 - ty / L) * amp;
    let tx = (p.x - x0 - 0.006 * sin(p.y * 14.0 + head.w * 6.28)) / W;
    let cov = clamp((1.0 - abs(tx)) * W * u_p.dropParams.w + 0.5, 0.0, 1.0) * a;
    // Match the bead's bend at the centre. Ease back to undistorted
    // sampling at the rim so a sliding film never reverses the image.
    let rim = smoothstep(0.5, 1.0, abs(tx));
    o += vec3f(-tx * W * 0.46 * cov * (1.0 - rim), 0.0, 0.12 * rim * cov);
  }
  return o;
}

fn evalDroplets(uvYUp: vec2f, streak0: vec4f, streak1: vec4f) -> vec3f {
  let p = uvYUp * vec2f(u_p.dropParams.z, 1.0);
  let sa = smoothstep(0.0, 0.4, u_p.dropParams.x);
  let a = dropLayer(p, 6.0, 0.30, 0.0) + dropLayer(p, 10.0, 0.20, 1.0) + dropLayer(p, 17.0, 0.06, 2.0)
        + streak(p, streak0, sa) + streak(p, streak1, sa);
  return vec3f(a.x / u_p.dropParams.z, -a.y, min(a.z, 0.5));
}

@fragment
fn fs_post(i: PostOut) -> @location(0) vec4f {
  var uv = i.uv;
  var dark = 0.0;
  if (u_p.dropParams.x > 0.001) {
    let dr = evalDroplets(vec2f(i.uv.x, 1.0 - i.uv.y), i.streak0, i.streak1);
    uv = clamp(uv + dr.xy, vec2f(0.0), vec2f(1.0));
    dark = dr.z;
  }

  var c = (textureSampleLevel(hdrTex, linSmp, uv, 0.0).rgb + textureSampleLevel(bloomTex, linSmp, uv, 0.0).rgb * u_p.expoParams.w) * (i.exposure * (1.0 - dark));
  let d = (i.uv - 0.5) * 1.41421356;
  c = agxUltraWater(c, u_p.expoClamp.z, u_p.expoClamp.w) * (1.0 - 0.08 * dot(d, d));
  let srgb = select(pow(max(c, vec3f(1e-6)), vec3f(1.0 / 2.4)) * 1.055 - 0.055, c * 12.92, c <= vec3f(0.0031308));
  let fc = vec2f(i.clip.x, u_p.dropParams.w - i.clip.y);
  let n = hash33(vec3f(fc, u_p.framePad.x)) + hash33(vec3f(fc, u_p.framePad.x + 17.0));
  return vec4f(clamp(srgb + (n - 1.0) * (1.0 / 255.0), vec3f(0.0), vec3f(1.0)), 1.0);
}
