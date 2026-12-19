// Generated from Ultra Water (MIT, (c) 2026 Humpalumps) src/engine/PostFX.js
// by tools/extract-shaders.mjs. Do not edit by hand: change the generator or port the change.
struct ExpUniforms {
  jitter: vec2f,
  kUpDown: vec2f,  // x = adaptUp, y = adaptDown (>= 1.0 snaps)
  range: vec2f,    // x = minLog2Lum, y = maxLog2Lum
  pad: vec2f,
};

@group(0) @binding(0) var<uniform> u_exp: ExpUniforms;
@group(0) @binding(1) var hdrTex: texture_2d<f32>;
@group(0) @binding(2) var linSmp: sampler;
struct ExpState {
  current: vec4f, // The composite reads only these first 16 bytes.
  blocks: array<f32, 256>,
};
@group(0) @binding(3) var<storage, read_write> expState: ExpState;

var<workgroup> sums: array<f32, 256>;

@compute @workgroup_size(8, 8, 1)
fn cs_meter(
  @builtin(workgroup_id) block: vec3u,
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_index) lidx: u32
) {
  let cell = vec2f(gid.xy);
  let uv = vec2f((cell.x + u_exp.jitter.x) * (1.0 / 128.0), 1.0 - (cell.y + u_exp.jitter.y) * (1.0 / 128.0));
  let c = max(textureSampleLevel(hdrTex, linSmp, uv, 0.0).rgb, vec3f(0.0));
  let l = clamp(dot(c, vec3f(0.2126, 0.7152, 0.0722)), 1e-4, 64.0);
  sums[lidx] = log2(l);
  workgroupBarrier();
  // Preserve the original row-major f32 addition order in each block.
  if (lidx == 0u) {
    var acc = 0.0;
    for (var j = 0u; j < 64u; j++) { acc += sums[j]; }
    expState.blocks[block.x + 16u * block.y] = acc * (1.0 / 64.0);
  }
}

@compute @workgroup_size(16, 16, 1)
fn cs_auto_exposure(@builtin(local_invocation_index) lidx: u32) {
  sums[lidx] = expState.blocks[lidx];
  workgroupBarrier();

  for (var stride = 128u; stride > 0u; stride >>= 1u) {
    if (lidx < stride) { sums[lidx] += sums[lidx + stride]; }
    workgroupBarrier();
  }

  if (lidx == 0u) {
    let tgtLog = clamp(sums[0] * (1.0 / 256.0), u_exp.range.x, u_exp.range.y);
    let prev = expState.current.x;
    let k = select(u_exp.kUpDown.y, u_exp.kUpDown.x, tgtLog > prev);
    var nextVal = select(prev + (tgtLog - prev) * k, tgtLog, k >= 1.0);
    if (!(nextVal >= -30.0 && nextVal <= 30.0)) { nextVal = tgtLog; }
    expState.current = vec4f(nextVal, 0.0, 0.0, 0.0);
  }
}
