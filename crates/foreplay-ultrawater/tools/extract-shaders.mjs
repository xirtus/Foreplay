// Writes the exact WGSL that Ultra Water builds at run time into ../shaders.
// Usage: node tools/extract-shaders.mjs <path to gelatin-ultra-water-native>
// The modules only build strings at import time, so no GPU is needed.
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const src = path.resolve(process.argv[2] ?? '../../../ext/gelatin-ultra-water-native');
// uw4-live: ULTRA_WATER_SHADERS_OUT redirects the output (tools/live/extract-live.mjs writes shaders/live).
const out = process.env.ULTRA_WATER_SHADERS_OUT ?? path.resolve(path.dirname(new URL(import.meta.url).pathname), '../shaders');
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
// ---- uw-sky begin
const atmo = await load('src/scene/atmosphere.js');
write('atmo_trans.wgsl', 'src/scene/atmosphere.js', atmo.ATMO_TRANS_WGSL);
write('atmo_ms.wgsl', 'src/scene/atmosphere.js', atmo.ATMO_MS_WGSL);
write('atmo_skyview.wgsl', 'src/scene/atmosphere.js', atmo.ATMO_SKYVIEW_WGSL);
const sky = await load('src/scene/sky.js');
write('sky_cloud_noise.wgsl', 'src/scene/sky.js', sky.CLOUD_NOISE_WGSL);
write('sky_cube_bake.wgsl', 'src/scene/sky.js', sky.SKY_CUBE_BAKE_WGSL);
write('sky_irr_bake.wgsl', 'src/scene/sky.js', sky.SKY_IRR_BAKE_WGSL);
write('sky_pref_bake.wgsl', 'src/scene/sky.js', sky.SKY_PREF_BAKE_WGSL);
write('sky_bg.wgsl', 'src/scene/sky.js', sky.SKY_BG_WGSL);
// ---- uw-sky end
// ---- uw-shore begin
const foam = await load('src/water/bakeTextures.js');
write('foam_bake.wgsl', 'src/water/bakeTextures.js', foam.FOAM_BAKE_WGSL);
const coastal = await load('src/water/CoastalMemory.js');
write('coastal_memory.wgsl', 'src/water/CoastalMemory.js', coastal.COASTAL_MEMORY_WGSL);
// coastalSampleWGSL(binding) is a template: keep `${binding}` as the token `__BINDING__`
// (substituted by water::coastal_memory::coastal_sample_wgsl).
write('coastal_sample.wgsl', 'src/water/CoastalMemory.js coastalSampleWGSL()', coastal.coastalSampleWGSL('__BINDING__'));
// ---- uw-shore end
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
// ---- uw-surface begin
// Shared water library (src/water/waterWgsl.js): include strings, each a fragment
// that other shaders concatenate. ocean_surface.wgsl is the full composed module
// (it embeds coastalSampleWGSL(14) from src/water/CoastalMemory.js).
const water = await load('src/water/waterWgsl.js');
write('water_lit.wgsl', 'src/water/waterWgsl.js LIT_WATER_WGSL', water.LIT_WATER_WGSL);
write('water_uniforms.wgsl', 'src/water/waterWgsl.js WATER_UNIFORMS_WGSL', water.WATER_UNIFORMS_WGSL);
write('water_shore_funcs.wgsl', 'src/water/waterWgsl.js SHORE_FUNCS_WGSL', water.SHORE_FUNCS_WGSL);
write('water_swash_funcs.wgsl', 'src/water/waterWgsl.js SWASH_FUNCS_WGSL', water.SWASH_FUNCS_WGSL);
write('water_shore_waves.wgsl', 'src/water/waterWgsl.js SHORE_WAVES_WGSL', water.SHORE_WAVES_WGSL);
write('water_rock_paths.wgsl', 'src/water/waterWgsl.js ROCK_PATHS_WGSL', water.ROCK_PATHS_WGSL);
write('water_funcs.wgsl', 'src/water/waterWgsl.js WATER_FUNCS_WGSL', water.WATER_FUNCS_WGSL);
write('water_caustics_sample.wgsl', 'src/water/waterWgsl.js CAUSTICS_SAMPLE_WGSL', water.CAUSTICS_SAMPLE_WGSL);
write('water_shadow_sampling.wgsl', 'src/water/waterWgsl.js SHADOW_SAMPLING_WGSL', water.SHADOW_SAMPLING_WGSL);
const surface = await load('src/water/OceanSurface.js');
write('ocean_surface.wgsl', 'src/water/OceanSurface.js OCEAN_SURFACE_WGSL', surface.OCEAN_SURFACE_WGSL);
// ---- uw-surface end
// ---- uw2-host begin
// Gelatin's MSAA depth resolve (the viewer's 'dRes' pipeline): reversed-Z min over the samples.
const gelatinPost = await import(pathToFileURL(path.join(src, 'node_modules/@gelatin/engine/src/gpu/post-shaders.mjs')).href);
fs.writeFileSync(path.join(out, 'gelatin_depth_resolve.wgsl'), '// Generated from Gelatin (MIT, (c) 2026 Ian Cadle) src/gpu/post-shaders.mjs DEPTH_RESOLVE_WGSL\n// by tools/extract-shaders.mjs. Do not edit by hand: change the generator or port the change.\n' + gelatinPost.DEPTH_RESOLVE_WGSL.trimStart());
console.log('gelatin_depth_resolve.wgsl', gelatinPost.DEPTH_RESOLVE_WGSL.length);
// ---- uw2-host end
// ---- uw2-terrain begin
// TERRAIN_WGSL embeds WATER_UNIFORMS_WGSL, RIDER_POSE_WGSL (with the jet ski's
// helmet vertex index from floaterMeshes.js), the shore/swash/rock-path/caustic/
// shadow libraries, coastalSampleWGSL and GROVE_AO/PEBBLE_AO/JET_SKI_FINISH.
const terrain = await load('src/scene/terrain.js');
write('terrain.wgsl', 'src/scene/terrain.js TERRAIN_WGSL', terrain.TERRAIN_WGSL);
write('terrain_shadow_depth.wgsl', 'src/scene/terrain.js SHADOW_DEPTH_WGSL', terrain.SHADOW_DEPTH_WGSL);
// ---- uw2-terrain end
// ---- uw2-props begin
const groves = await load('src/scene/groves.js');
write('grove_ao.wgsl', 'src/scene/groves.js GROVE_AO_WGSL', groves.GROVE_AO_WGSL);
const pebbles = await load('src/scene/pebbles.js');
write('pebble_ao.wgsl', 'src/scene/pebbles.js PEBBLE_AO_WGSL', pebbles.PEBBLE_AO_WGSL);
const shoal = await load('src/scene/shoal.js');
write('shoal.wgsl', 'src/scene/shoal.js SHOAL_WGSL', shoal.SHOAL_WGSL);
// The live build's gulls (scripts/island/gulls.mjs, injected into main.js by the
// web stage 'gulls'): gullShader(LIT_WATER_WGSL, gullWingWGSL, gullLightWGSL, gullCount).
const gulls = await load('scripts/island/gulls.mjs');
const gullWing = await load('scripts/island/gull-wing.mjs');
const gullLight = await load('scripts/island/gull-light.mjs');
const gullFlight = await load('scripts/island/gull-flight.mjs');
write('gull.wgsl', 'scripts/island/gulls.mjs gullShader()', gulls.gullShader(water.LIT_WATER_WGSL, gullWing.gullWingWGSL, gullLight.gullLightWGSL, gullFlight.gullCount));
// ---- uw2-props end
// ---- uw2-jetski begin
// Fully composed modules (each embeds the waterWgsl.js pieces it imports;
// spray.wgsl also embeds coastalSampleWGSL(11)). jet_ski_finish.wgsl is a
// fragment the terrain shader includes (needs TerOut, sandTex, linRepSmp, TWO_PI).
const query = await load('src/water/WaterQuery.js');
write('water_query.wgsl', 'src/water/WaterQuery.js WATER_QUERY_WGSL', query.WATER_QUERY_WGSL);
const spray = await load('src/water/Spray.js');
write('spray.wgsl', 'src/water/Spray.js SPRAY_WGSL', spray.SPRAY_WGSL);
const snow = await load('src/water/MarineSnow.js');
write('marine_snow.wgsl', 'src/water/MarineSnow.js MARINE_SNOW_WGSL', snow.MARINE_SNOW_WGSL);
const caustics = await load('src/water/Caustics.js');
write('caustics.wgsl', 'src/water/Caustics.js CAUSTICS_WGSL', caustics.CAUSTICS_WGSL);
const finish = await load('src/scene/jetSkiFinish.js');
write('jet_ski_finish.wgsl', 'src/scene/jetSkiFinish.js JET_SKI_FINISH_WGSL', finish.JET_SKI_FINISH_WGSL);
// ---- uw2-jetski end
// ---- uw4-river begin
// Fully composed modules: RIVER_WGSL embeds LIT_WATER_WGSL, SHADOW_SAMPLING_WGSL,
// FALL_LIP_WGSL and POOL_WAVE_WGSL; FALLS_WGSL embeds LIT_WATER_WGSL and the
// pool/lip pieces with the plunge-pool positions baked from headwaters.js channel().
const river = await load('src/water/RiverSurface.js');
write('river.wgsl', 'src/water/RiverSurface.js RIVER_WGSL', river.RIVER_WGSL);
const falls = await load('src/water/Falls.js');
write('falls.wgsl', 'src/water/Falls.js FALLS_WGSL', falls.FALLS_WGSL);
// ---- uw4-river end
// ---- uw4-live begin
// Live-build-only shaders (present only when run on the transformed tree of
// tools/live/transform.mjs): the reef squid (web stage reef-squid).
if (shoal.SQUID_WGSL) write('squid.wgsl', 'src/scene/shoal.js SQUID_WGSL (live build)', shoal.SQUID_WGSL);
// ---- uw4-live end
