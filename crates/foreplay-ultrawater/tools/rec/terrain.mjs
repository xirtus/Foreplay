// Dumps upstream CPU outputs of the terrain builders (worker uw2-terrain) as
// parity fixtures for tests/terrain.rs: the island mesh, its vertex/index
// buffers as TerrainSystem uploads them, the rock meshes, placement and
// shelter maps, the pier, the valley + crags + headwaters.
// Usage: ULTRA_WATER_SRC=/abs/path/gelatin-ultra-water-native node tools/rec/terrain.mjs <fixture dir>
// Each array is kept as length + FNV-1a 64 of its bytes + every STRIDE-th
// element (f64 for JS-number arrays), listed in manifest.txt.
import fs from 'node:fs';
import path from 'node:path';
import { createRecorder } from './recorder.mjs';

const UW = (process.env.ULTRA_WATER_SRC ?? '../../../../ext/gelatin-ultra-water-native') + '/src/';
const out = path.resolve(process.argv[2] ?? 'tests/fixtures/uw2-terrain');
fs.mkdirSync(out, { recursive: true });
const manifest = [];
const note = (k, v) => manifest.push(`${k} = ${v}`);
const fnv = (arr) => {
  const b = new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength);
  let h = 0xcbf29ce484222325n;
  for (let i = 0; i < b.length; i++) { h ^= BigInt(b[i]); h = (h * 0x100000001b3n) & 0xffffffffffffffffn; }
  return h.toString(16).padStart(16, '0');
};
// Hash + strided samples (stored as f64) of any typed array.
const big = (name, arr, stride = 1) => {
  const s = new Float64Array(Math.ceil(arr.length / stride));
  for (let i = 0, k = 0; i < arr.length; i += stride, k++) s[k] = arr[i];
  fs.writeFileSync(path.join(out, name + '.f64'), Buffer.from(s.buffer));
  note(name + '.len', arr.length); note(name + '.stride', stride); note(name + '.fnv', fnv(arr));
};

const r = createRecorder();
const d = r.device;
const view = label => d.createTexture({ label, size: [1, 1, 1], format: 'rgba16float' }).createView();
const geom = await import(UW + 'scene/terrainGeometry.js');
const T = await import(UW + 'scene/terrain.js');
const { buildPier } = await import(UW + 'scene/pier.js');
const { buildValley } = await import(UW + 'scene/valley.js');
const { buildCrags } = await import(UW + 'scene/crags.js');
const { applyValleyVisibility } = await import(UW + 'scene/valleyVisibility.js');
const { buildHeadwaters } = await import(UW + 'scene/headwaters.js');

// 1. Island mesh.
const ter = geom.buildTerrain();
big('ter.positions', ter.positions, 211);
big('ter.normals', ter.normals, 211);
big('ter.indices', ter.indices, 307);
note('ter.tiles', ter.tiles.length);
big('ter.tiles', new Float64Array(ter.tiles.flatMap(t => [t.firstIndex, t.indexCount, ...t.aabb])));
big('ter.aabb', new Float64Array([...ter.aabb, ...ter.aboveAabb]));
{
  const rows = [];
  for (let j = 0; j < 80; j++) for (let i = 0; i < 80; i++) {
    const x = -1300 + i * 32.9 + 0.31 * Math.sin(i * 3.1 + j), z = -1300 + j * 32.9 + 0.27 * Math.cos(j * 1.7 + i);
    rows.push(x, z, ter.heightAt(x, z), ter.heightAt.upperBound(x, z, 3));
  }
  for (let j = 0; j < 40; j++) for (let i = 0; i < 60; i++) {   // the refined cove beach and the western wall
    const x = -46 + i * 0.93, z = 121 + j * 0.51;
    rows.push(x, z, ter.heightAt(x, z), ter.heightAt.upperBound(x, z, 0.7));
    const wx = -196 + i * 0.41, wz = 100 + j * 1.9;
    rows.push(wx, wz, ter.heightAt(wx, wz), ter.heightAt.upperBound(wx, wz, 1.3));
  }
  big('ter.height', new Float64Array(rows));
}
{
  const c = T.coastIndices(ter);
  big('coast.packed', c.packed, 401);
  note('coast.main', c.main.length); note('coast.mirror', c.mirror.length);
  big('coast.ranges', new Float64Array(c.main.flatMap(t => t.ranges.flatMap(q => [q.first, q.end, ...q.bounds]))), 7);
  big('coast.mirror_ranges', new Float64Array(c.mirror.flatMap(t => [t.firstIndex, t.indexCount, ...t.ranges.flatMap(q => [q.first, q.end])])), 3);
}

// 2. Rock meshes.
for (const [name, m] of [['rock', T.buildRockGeometry()], ['fore', T.buildForegroundRock()]]) {
  big(name + '.positions', m.positions, 17);
  big(name + '.normals', m.normals, 17);
  big(name + '.colors', m.colors, 17);
  big(name + '.indices', m.indices, 31);
}
{
  let seed = 7;
  const rand = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296);
  big('place_rocks', new Float64Array(T.placeRocks(90, rand).flatMap(p => [p.x, p.z, p.y, p.s])));
}

// 3. Pier.
big('pier.positions', buildPier(ter.heightAt).positions, 13);
for (const [name, m] of [['pier', buildPier(ter.heightAt)], ['pier_proxy', buildPier(ter.heightAt, true)]]) {
  big(name + '.normals', m.normals, 13);
  big(name + '.colors', m.colors, 13);
  big(name + '.indices', m.indices, 29);
  if (name === 'pier_proxy') big(name + '.positions', m.positions, 13);
}

// 4. TerrainSystem as main.js builds it, recorded.
const samplers = { linRep: d.createSampler({}), linClamp: d.createSampler({}), cmp: d.createSampler({}) };
const shore = { extent: 1800, texture: view('shore'), travel: view('travel'), surf: view('surf'), history: view('history') };
const sky = { cube: view('cube'), irrCube: view('irr'), prefCube: view('pref') };
const caustics = { nearView: view('near'), deepView: view('deep') };
const shadows = { sunDepthView: view('sun'), floatDepthView: view('float'), sunCamBuf: d.createBuffer({ size: 64 }), floatCamBuf: d.createBuffer({ size: 64 }) };
const shared = d.createBuffer({ label: 'shared', size: 2128 });
const sys = new T.TerrainSystem(d, shared, shore, sky, caustics, shadows, samplers, 4, view('sand'), view('strata'), view('shingle'));
const upload = (buf) => r.uploads.find(u => u.id === `#Buffer${buf.__id}`).bytes;
const asF32 = b => new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4);
big('sys.ter_vb', asF32(upload(sys.terVb)), 211);
note('sys.rock_count', sys.rockCount);
note('sys.floater_base_slot', sys.floaterBaseSlot);
const models = asF32(upload(sys.modelBuf));
big('sys.rock_models', models.subarray(0, (1 + sys.rockCount) * 16));
big('sys.rock_data', asF32(upload(sys.rockDataBuf)));
const idx = r.uploads.find(u => u.id === `#Texture${sys.rockIdxTex.__id}`).bytes;
big('sys.rock_idx', new Int16Array(idx.buffer, idx.byteOffset, idx.byteLength / 2), 97);
big('sys.shore_rocks', new Float64Array(sys.shoreRocks.flatMap(s => [s.x, s.z, s.r])));
big('sys.patches', new Float64Array(sys.rockPatches.flatMap(p => [p.first, p.count, p.scale, +p.fixedSurface, ...p.bounds,
  p.mirrorRange?.count ?? -1, p.views ? p.views.main.reduce((n, q) => n + q.count, 0) : -1, p.views ? p.views.mirror.reduce((n, q) => n + q.count, 0) : -1])));
big('sys.aabbs', new Float64Array([...sys.worldAabb, ...sys.aboveAabb, ...sys.rocksAabb]));
note('sys.rock_backend', sys.rockBackend);
note('sys.rock_lods', sys.rockLevels.length);

// 5. Valley (setInland(true)).
const v = sys.setInland(true);
big('valley.vb', asF32(upload(v.vb)), 97);
big('valley.ib', new Uint32Array(upload(v.ib).buffer.slice(0)), 211);
big('valley.tiles', new Float64Array(v.tiles.flatMap(t => [t.firstIndex, t.indexCount, ...t.bounds])), 3);
big('valley.headwaters', v.headwaters.vertices, 37);
big('valley.rocks', new Float64Array(v.rocks.flatMap(q => [q.x, q.z, q.r])));
note('valley.patches', v.patches.length);
big('valley.models', asF32(upload(v.models)).subarray(0, (1 + v.patches.length) * 16));
{
  const t = buildValley();
  const c = buildCrags(t.heightAt);
  big('crags.positions', c.positions, 7);
  big('crags.normals', c.normals, 7);
  big('crags.indices', c.indices, 11);
  big('crags.tiles', new Float64Array(c.tiles.flatMap(q => [q.firstIndex, q.indexCount, ...q.bounds])));
  big('crags.anchors', new Float64Array(c.anchors.flatMap(a => [a.x, a.y, a.z, a.yaw, a.size, a.height])));
  applyValleyVisibility(t, c);
  big('crags.colors', c.colors, 7);
  big('valley.colors', t.colors, 13);
  big('valley.heights', new Float64Array([...Array(400).keys()].flatMap(i => { const x = -250 + 1.27 * i, z = -220 + 1.1 * i; return [x, z, t.heightAt(x, z), t.heightAt(x * .1, z * .3)]; })));
  big('headwaters.raw', buildHeadwaters(new Float32Array([-224, -100, 0])).vertices);
}
fs.writeFileSync(path.join(out, 'manifest.txt'), manifest.join('\n') + '\n');
console.log(manifest.length, 'entries');
