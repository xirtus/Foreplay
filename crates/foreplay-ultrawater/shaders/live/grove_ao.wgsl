// Generated from Ultra Water (MIT, (c) 2026 Humpalumps) src/scene/groves.js GROVE_AO_WGSL
// by tools/extract-shaders.mjs. Do not edit by hand: change the generator or port the change.
fn rootShade(bits: vec4u, sub: vec2u) -> f32 {
  let lane = sub.x/3u + 2u*(sub.y/3u);
  let bit = sub.x%3u + 3u*(sub.y%3u);
  return f32((bits[lane] >> bit) & 1u);
}
fn groveAO(p: vec2f, bank: bool) -> f32 {
  let strip = select(vec4f(-50.8, 112, 25.4, 19), vec4f(-19, 4, 38, 19), bank);
  let q = (p - strip.xy) / strip.zw;
  let along = select(q, q.yx, bank);
  if (any(along < vec2f(0.0)) || any(along >= vec2f(4.0, 1.0))) { return 1.0; }
  let origin = vec2f(1.0, select(1.0, 129.0, bank));
  let uv = (origin + fract(q) * vec2f(254.0, 126.0)) / 256.0;
  let layer = u32(along.x);
  if(bank) { return 1.0 - textureSampleLevel(rockField,linClampSmp,uv,5,0.)[layer]; }
  let pixel = uv*256.-.5;
  let ij = vec2i(pixel);
  let packed = bitcast<vec4u>(vec4f(
    textureLoad(rockField,ij,5,0)[layer],
    textureLoad(rockField,ij+vec2i(1,0),5,0)[layer],
    textureLoad(rockField,ij+vec2i(0,1),5,0)[layer],
    textureLoad(rockField,ij+vec2i(1,1),5,0)[layer]));
  let ao = (vec4f(packed >> vec4u(23u))-115.)*(1./32.);
  let uvf = fract(pixel);
  let broad = 1.-mix(mix(ao.x,ao.y,uvf.x),mix(ao.z,ao.w,uvf.x),uvf.y);
  let bits = (packed >> vec4u(13u)) & vec4u(511u);
  if (all(bits==vec4u(0u))) { return broad; }
  let sub = vec2u(uvf*3.+1.);
  let f = fract(uvf*3.);
  let a = mix(rootShade(bits,sub),rootShade(bits,sub+vec2u(1,0)),f.x);
  let b = mix(rootShade(bits,sub+vec2u(0,1)),rootShade(bits,sub+vec2u(1,1)),f.x);
  return broad*(1.-.63*mix(a,b,f.y));
}
