// Records everything SkySystem (src/scene/sky.js + atmosphere.js) creates and encodes.
// Usage: node tools/rec/sky.mjs <out dir>
import { createRecorder } from './recorder.mjs';
const UW = (process.env.ULTRA_WATER_SRC ?? '../../../../ext/gelatin-ultra-water-native') + '/src/';
const r = createRecorder();
const { MipGenerator } = await import(UW + 'engine/mipgen.js');
const { SkySystem } = await import(UW + 'scene/sky.js');
const { WATER_SHARED_BYTES } = await import(UW + 'water/waterWgsl.js');
const d = r.device;
const samplers = {
  linRep: d.createSampler({ addressModeU: 'repeat', addressModeV: 'repeat', magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', maxAnisotropy: 16 }),
  linClamp: d.createSampler({ addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge', magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear' }),
  cmp: d.createSampler({ addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge', magFilter: 'linear', minFilter: 'linear', compare: 'less-equal' }),
};
const sharedBuf = d.createBuffer({ size: WATER_SHARED_BYTES, usage: 64 | 8, label: 'uw-water-shared' });
const mip = new MipGenerator(d);
const sky = new SkySystem(d, mip, sharedBuf, samplers, 4, true);
r.mark('update (default params)');
sky.update(d.createCommandEncoder());
console.error('sunDir', sky.sunDir, 'sunColor', sky.sunColor, 'maxLod', sky.maxLod);
r.mark('prepareTour Jet ski chase x2');
sky.prepareTour(d.createCommandEncoder(), [24, 116, .32]);
sky.prepareTour(d.createCommandEncoder(), [24, 116, .32]);
r.mark('drawBackground');
const enc = d.createCommandEncoder();
sky.drawBackground(enc.beginRenderPass({}), 4);
console.log(r.dump(process.argv[2]), 'WATER_SHARED_BYTES', WATER_SHARED_BYTES);
