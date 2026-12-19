// Generated from Ultra Water (MIT, (c) 2026 Humpalumps) src/engine/mipgen.js
// by tools/extract-shaders.mjs. Do not edit by hand: change the generator or port the change.
struct MipInfo {
  srcW: u32,
  srcH: u32,
  mipCount: u32,
  layerCount: u32,
};

@group(0) @binding(0) var<uniform> u_mip: MipInfo;
@group(0) @binding(1) var srcTex: texture_2d_array<f32>;
@group(0) @binding(2) var dst1: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(3) var dst2: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(4) var dst3: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(5) var dst4: texture_storage_2d_array<rgba16float, write>;

var<workgroup> tile: array<vec4f, 256>;

fn loadSrc(p: vec2u, layer: u32) -> vec4f {
  let c = min(p, vec2u(u_mip.srcW - 1u, u_mip.srcH - 1u));
  return textureLoad(srcTex, vec2i(c), i32(layer), 0);
}

@compute @workgroup_size(16, 16, 1)
fn cs_mip_pow2(
  @builtin(workgroup_id) wid: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
  @builtin(local_invocation_index) lidx: u32
) {
  let layer = wid.z;
  if (layer >= u_mip.layerCount) { return; }
  let w1 = max(u_mip.srcW >> 1u, 1u);
  let h1 = max(u_mip.srcH >> 1u, 1u);
  let p1 = wid.xy * 16u + lid.xy;
  let b0 = p1 * 2u;
  let c1 = 0.25 * (
    loadSrc(b0, layer) +
    loadSrc(b0 + vec2u(1u, 0u), layer) +
    loadSrc(b0 + vec2u(0u, 1u), layer) +
    loadSrc(b0 + vec2u(1u, 1u), layer)
  );
  if (p1.x < w1 && p1.y < h1) {
    textureStore(dst1, vec2i(p1), i32(layer), c1);
  }
  tile[lidx] = c1;
  workgroupBarrier();

  if (u_mip.mipCount >= 2u && (lid.x & 1u) == 0u && (lid.y & 1u) == 0u) {
    let i0 = lid.y * 16u + lid.x;
    let c2 = 0.25 * (tile[i0] + tile[i0 + 1u] + tile[i0 + 16u] + tile[i0 + 17u]);
    let p2 = wid.xy * 8u + (lid.xy >> vec2u(1u));
    let w2 = max(w1 >> 1u, 1u);
    let h2 = max(h1 >> 1u, 1u);
    if (p2.x < w2 && p2.y < h2) {
      textureStore(dst2, vec2i(p2), i32(layer), c2);
    }
    tile[i0] = c2;
  }
  workgroupBarrier();

  if (u_mip.mipCount >= 3u && (lid.x & 3u) == 0u && (lid.y & 3u) == 0u) {
    let i0 = lid.y * 16u + lid.x;
    let c3 = 0.25 * (tile[i0] + tile[i0 + 2u] + tile[i0 + 32u] + tile[i0 + 34u]);
    let p3 = wid.xy * 4u + (lid.xy >> vec2u(2u));
    let w3 = max(w2_calc(w1), 1u);
    let h3 = max(w2_calc(h1), 1u);
    if (p3.x < w3 && p3.y < h3) {
      textureStore(dst3, vec2i(p3), i32(layer), c3);
    }
    tile[i0] = c3;
  }
  workgroupBarrier();

  if (u_mip.mipCount >= 4u && (lid.x & 7u) == 0u && (lid.y & 7u) == 0u) {
    let i0 = lid.y * 16u + lid.x;
    let c4 = 0.25 * (tile[i0] + tile[i0 + 4u] + tile[i0 + 64u] + tile[i0 + 68u]);
    let p4 = wid.xy * 2u + (lid.xy >> vec2u(3u));
    let w4 = max(u_mip.srcW >> 4u, 1u);
    let h4 = max(u_mip.srcH >> 4u, 1u);
    if (p4.x < w4 && p4.y < h4) {
      textureStore(dst4, vec2i(p4), i32(layer), c4);
    }
  }
}

fn w2_calc(w1: u32) -> u32 { return max(w1 >> 2u, 1u); }
