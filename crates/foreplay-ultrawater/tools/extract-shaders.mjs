// Writes the exact WGSL that Ultra Water builds at run time into ../shaders.
// Usage: node tools/extract-shaders.mjs <path to gelatin-ultra-water-native>
// The modules only build strings at import time, so no GPU is needed.
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const src = path.resolve(process.argv[2] ?? '../../../ext/gelatin-ultra-water-native');
const out = path.resolve(path.dirname(new URL(import.meta.url).pathname), '../shaders');
const load = rel => import(pathToFileURL(path.join(src, rel)).href);
const header = (from) => `// Generated from Ultra Water (MIT, (c) 2026 Humpalumps) ${from}\n// by tools/extract-shaders.mjs. Do not edit by hand: change the generator or port the change.\n`;
const write = (name, from, code) => { fs.writeFileSync(path.join(out, name), header(from) + code.trimStart()); console.log(name, code.length); };

const ocean = await load('src/water/OceanSim.js');
write('ocean_init.wgsl', 'src/water/OceanSim.js', ocean.OCEAN_INIT_WGSL);
write('ocean_fft_h.wgsl', 'src/water/OceanSim.js', ocean.OCEAN_FFT_H_WGSL);
write('ocean_fft_v.wgsl', 'src/water/OceanSim.js', ocean.OCEAN_FFT_V_ASSEMBLE_WGSL);
write('ocean_slope_var.wgsl', 'src/water/OceanSim.js', ocean.OCEAN_SLOPE_VAR_WGSL);
const mip = await load('src/engine/mipgen.js');
write('mip_pow2_f16.wgsl', 'src/engine/mipgen.js', mip.MIP_POW2_F16_WGSL);
write('mip_pow2_u8.wgsl', 'src/engine/mipgen.js', mip.MIP_POW2_U8_WGSL);
write('mip_npot_f16.wgsl', 'src/engine/mipgen.js', mip.MIP_NPOT_F16_WGSL);
// ---- uw-post begin
const post = await load('src/engine/PostFX.js');
write('post_uw_apply.wgsl', 'src/engine/PostFX.js', post.POST_UW_APPLY_WGSL);
write('post_auto_exposure.wgsl', 'src/engine/PostFX.js', post.POST_AUTO_EXPOSURE_WGSL);
write('post_bloom.wgsl', 'src/engine/PostFX.js', post.POST_BLOOM_WGSL);
write('post_bloom_down.wgsl', 'src/engine/PostFX.js', post.POST_BLOOM_DOWN_WGSL);
write('post_bloom_up.wgsl', 'src/engine/PostFX.js', post.POST_BLOOM_UP_WGSL);
write('post_composite.wgsl', 'src/engine/PostFX.js', post.POST_COMPOSITE_WGSL);
const uw = await load('src/water/UnderwaterPass.js');
write('uw_lens.wgsl', 'src/water/UnderwaterPass.js', uw.UW_LENS_WGSL);
write('uw_shafts.wgsl', 'src/water/UnderwaterPass.js', uw.UW_SHAFTS_WGSL);
// ---- uw-post end
