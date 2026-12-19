// Records RiverSurface + Falls (worker uw4-river) as main.js builds them on
// the first inland view, and dumps the CPU-generated inputs as parity
// fixtures for tests/river.rs: the baked current field (f32 before f16, and
// the uploaded f16 bytes), the pool grid indices, the headwater uploads.
// Usage: ULTRA_WATER_SRC=/abs/path/gelatin-ultra-water-native node tools/rec/river.mjs <fixture dir> [trace dir]
import fs from 'node:fs';
import path from 'node:path';
import { createRecorder } from './recorder.mjs';

const UW = (process.env.ULTRA_WATER_SRC ?? '../../../../ext/gelatin-ultra-water-native') + '/src/';
const out = path.resolve(process.argv[2] ?? 'tests/fixtures/uw4-river');
fs.mkdirSync(out, { recursive: true });
const manifest = [];
const note = (k, v) => manifest.push(`${k} = ${v}`);
const fnv = (arr) => {
  const b = new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength);
  let h = 0xcbf29ce484222325n;
  for (let i = 0; i < b.length; i++) { h ^= BigInt(b[i]); h = (h * 0x100000001b3n) & 0xffffffffffffffffn; }
  return h.toString(16).padStart(16, '0');
};
const big = (name, arr, stride = 1) => {
  const s = new Float64Array(Math.ceil(arr.length / stride));
  for (let i = 0, k = 0; i < arr.length; i += stride, k++) s[k] = arr[i];
  fs.writeFileSync(path.join(out, name + '.f64'), Buffer.from(s.buffer));
  note(name + '.len', arr.length); note(name + '.stride', stride); note(name + '.fnv', fnv(arr));
};

const r = createRecorder();
const d = r.device;
const view = label => d.createTexture({ label, size: [1, 1, 1], format: 'rgba16float' }).createView();
const T = await import(UW + 'scene/terrain.js');
const { riverCenter, riverHalfWidth } = await import(UW + 'scene/valley.js');
const { bakeRiverField } = await import(UW + 'water/riverField.js');
const { RiverSurface } = await import(UW + 'water/RiverSurface.js');
const { Falls } = await import(UW + 'water/Falls.js');

const samplers = { linRep: d.createSampler({ label: 'linRep' }), linClamp: d.createSampler({ label: 'linClamp' }), cmp: d.createSampler({ label: 'cmp' }) };
const shore = { extent: 1800, texture: view('shore'), travel: view('travel'), surf: view('surf'), history: view('history') };
const sky = { cube: view('cube'), irrCube: view('irr'), prefCube: view('pref') };
const caustics = { nearView: view('near'), deepView: view('deep') };
const shadows = { sunDepthView: view('sun'), floatDepthView: view('float'), sunCamBuf: d.createBuffer({ size: 64 }), floatCamBuf: d.createBuffer({ size: 64 }) };
const shared = d.createBuffer({ label: 'shared', size: 2128 });
const sys = new T.TerrainSystem(d, shared, shore, sky, caustics, shadows, samplers, 4, view('sand'), view('strata'), view('shingle'));
const valley = sys.setInland(true);
const ocean = { currentSlopeView: view('slope') };
const mark = r.log.length;
const river = new RiverSurface(d, shared, ocean, sky, view('foam'), shadows, samplers, valley);
const falls = new Falls(d, shared, view('foam'), samplers, sky, shadows, river);

const field = bakeRiverField(valley.heightAt, riverCenter, riverHalfWidth, valley.rocks);
big('field', field, 523);
const upload = (o, kind) => r.uploads.find(u => u.id === `#${kind}${o.__id}`).bytes;
const f16 = upload(river.field, 'Texture');
big('field_f16', new Uint16Array(f16.buffer.slice(f16.byteOffset, f16.byteOffset + f16.byteLength)), 523);
const idx = upload(river.index, 'Buffer');
big('grid', new Uint32Array(idx.buffer.slice(idx.byteOffset, idx.byteOffset + idx.byteLength)), 1009);
const ub = upload(river.upperVB, 'Buffer');
big('upper_vb', new Float32Array(ub.buffer.slice(ub.byteOffset, ub.byteOffset + ub.byteLength)), 97);
const ui = upload(river.upperIB, 'Buffer');
big('upper_ib', new Uint16Array(ui.buffer.slice(ui.byteOffset, ui.byteOffset + ui.byteLength)), 97);
note('count', river.count);
note('upper_count', river.upperCount);
big('rocks', new Float64Array(valley.rocks.flatMap(q => [q.x, q.z, q.r])));
fs.writeFileSync(path.join(out, 'manifest.txt'), manifest.join('\n') + '\n');
if (process.argv[3]) {
  fs.mkdirSync(process.argv[3], { recursive: true });
  fs.writeFileSync(path.join(process.argv[3], 'river_trace.json'), JSON.stringify(r.log.slice(mark), null, 1));
}
console.log(manifest.join('\n'));
