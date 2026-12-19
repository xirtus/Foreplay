// Generated from Ultra Water (MIT, (c) 2026 Humpalumps) src/scene/pebbles.js PEBBLE_AO_WGSL
// by tools/extract-shaders.mjs. Do not edit by hand: change the generator or port the change.
fn closeContact(p: vec2f, px: f32) -> f32 {
  if (px >= .042 || p.x < -38. || p.x >= 7. || p.y < 127.45 || p.y > 135.80) { return 0.; }
  let middle = 131.16 + 2.91 * smoothstep(-29., -12., p.x) - 4.83 * smoothstep(-13., -3., p.x);
  let dz = p.y - middle;
  if (abs(dz) >= 1.72) { return 0.; }
  let grid = vec2f((p.x + 38.) / 2.25, 1. + dz / 1.72);
  let tile = min(39u,u32(grid.x) + 20u * u32(grid.y));
  let uv = (fract(grid) * 254. + 1.) / 256.;
  let ao = textureSampleLevel(rockField, linClampSmp, uv, 6 + i32(tile >> 2u), 0.);
  return ao[tile & 3u] * (1. - smoothstep(.014,.042,px)) * (1. - smoothstep(1.52,1.72,abs(dz)));
}
fn pebbleAO(p: vec2f, px: f32) -> f32 {
  let lagoon = p.y >= 138.25;
  let strip = select(vec4f(-37, 126.25, 26, 12), vec4f(-35, 138.25, 18.5, 26), lagoon);
  // At walking distance the sand contact extends a little beyond the
  // shaded shoulder. Follow the sun without moving the submerged bars.
  let offset = select(0.016, 0.0, lagoon) * u_w.sunDirBias.xz;
  let q = (p + offset - strip.xy) / strip.zw;
  if (all(q >= vec2f(0.0)) && q.x < 2.0 && q.y < 1.0) {
    let footprint = px / select(0.08, 0.17, lagoon);
    if (footprint >= 2.6) { return 1.0; }
    // One shared texel on both sides of the seam keeps linear filtering
    // continuous while reading a single channel in a single texture tap.
    let uv = vec2f((1.0 + fract(q.x) * 254.0) / 256.0, q.y);
    let mask = textureSampleLevel(rockField, linClampSmp, uv, 4, 0.0);
    let shade = select(mask.rg, mask.ba, lagoon);
    let fade = 1.0 - smoothstep(0.6, 2.6, footprint);
    let occlusion = select(shade.x, shade.y, q.x >= 1.0);
    // Keep the shadow dense against the foot of the stone. Let the outer
    // part of the filtered kernel disappear into the surrounding sand.
    let contact = occlusion * (0.73 + 0.48 * smoothstep(0.035, 0.43, occlusion));
    let footShade = closeContact(p + .005 * u_w.sunDirBias.xz, px);
    return 1.0 - max(footShade, select(contact, occlusion, lagoon) * fade);
  }
  let reef = p.y > 200.0;
  let centre = select(vec2f(18, 165), vec2f(0, 243), reef);
  // Underwater illumination enters obliquely. Shift the centre of the soft
  // contact slightly away from the sun, by less than half a texel.
  let uv = (p + 0.022 * u_w.sunDirBias.xz - centre) / 12.0 + 0.5;
  if (any(uv <= vec2f(0.0)) || any(uv >= vec2f(1.0))) { return 1.0; }
  return 1.0 - textureSampleLevel(rockField, linClampSmp, uv, select(2, 3, reef), 0.0).a;
}
