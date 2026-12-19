// Records what OceanSurface creates and draws (layouts, pipelines, grid uploads, sector draws).
// Usage: node tools/rec/surface.mjs <out dir>
import { createRecorder } from './recorder.mjs';
const UW = (process.env.ULTRA_WATER_SRC ?? '../../../../ext/gelatin-ultra-water-native') + '/src/';
const r = createRecorder();
const { OceanSurface } = await import(UW + 'water/OceanSurface.js');
const d = r.device;
const view = label => d.createTexture({ label, size: [1, 1, 1], format: 'rgba16float' }).createView();
const ocean = { dispViews: [view('disp0'), view('disp1')], currentSlopeView: view('slope'), slopeVarBuf: d.createBuffer({ label: 'slopeVar', size: 16 }), parity: 0 };
const shore = { texture: view('shore'), travel: view('travel'), surf: view('surf'), history: view('history'), rockField: view('rockField') };
const sky = { cube: view('skyCube') };
const shadows = { sunDepthView: view('sunDepth'), floatDepthView: view('floatDepth') };
const samplers = { linRep: d.createSampler({ label: 'linRep' }), linClamp: d.createSampler({ label: 'linClamp' }), cmp: d.createSampler({ label: 'cmp' }) };
const shared = d.createBuffer({ label: 'shared', size: 2128 });
const s = new OceanSurface(d, shared, ocean, shore, sky, view('foam'), shadows, samplers);
r.mark('getGridParams(9) ' + JSON.stringify(s.getGridParams(9)));
const enc = d.createCommandEncoder();
const pass = enc.beginRenderPass({});
// Open ocean, sun azimuth 205: camera looks along +x/+z roughly.
r.mark('draw fwd=[0.8,-0.01,0.6]');
s.draw(pass, view('color'), view('depth'), view('refl'), [0.8, -0.01, 0.6], 50 * Math.PI / 180, 16 / 9);
pass.end();
console.log(r.dump(process.argv[2]));
