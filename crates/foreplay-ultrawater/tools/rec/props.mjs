// Dumps upstream CPU outputs of the prop builders (worker uw2-props: groves,
// pebbles, wrack, intertidal, reef, shoal, gulls) as parity fixtures for
// tests/props.rs. Same format as shore.mjs: little-endian raw arrays plus
// manifest.txt; big arrays as FNV-1a 64 of all bytes + every STRIDE-th element.
// Usage: ULTRA_WATER_SRC=/abs/path/gelatin-ultra-water-native node tools/rec/props.mjs <fixture dir>
import fs from 'node:fs';
import path from 'node:path';

const ROOT = process.env.ULTRA_WATER_SRC ?? '../../../../ext/gelatin-ultra-water-native';
const UW = ROOT + '/src/';
const out = path.resolve(process.argv[2] ?? 'tests/fixtures/uw2-props');
fs.mkdirSync(out, { recursive: true });
const manifest = [];
const put = (name, arr) => fs.writeFileSync(path.join(out, name), Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength));
const note = (k, v) => manifest.push(`${k} = ${v}`);
const fnv = (arr) => {
  const b = new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength);
  let h = 0xcbf29ce484222325n;
  for (let i = 0; i < b.length; i++) { h ^= BigInt(b[i]); h = (h * 0x100000001b3n) & 0xffffffffffffffffn; }
  return h.toString(16).padStart(16, '0');
};
// Hash + strided samples of a Float32Array (or anything convertible).
const big = (name, arr, stride) => {
  arr = arr instanceof Float32Array ? arr : Float32Array.from(arr);
  const s = new Float32Array(Math.ceil(arr.length / stride));
  for (let i = 0, k = 0; i < arr.length; i += stride, k++) s[k] = arr[i];
  put(name + '.f32', s);
  note(name + '.len', arr.length); note(name + '.stride', stride); note(name + '.fnv', fnv(arr));
  let sum = 0; for (const v of arr) sum += v; note(name + '.sum', sum);
};
// Index arrays: exact hash + length.
const ints = (name, arr) => { const a = Uint32Array.from(arr); note(name + '.len', a.length); note(name + '.fnv', fnv(a)); };
const mesh = (name, m, stride = 7) => {
  big(name + '.positions', m.positions, stride);
  if (m.normals) big(name + '.normals', m.normals, stride);
  if (m.colors) big(name + '.colors', m.colors, stride);
  ints(name + '.indices', m.indices);
  if (m.tiles) {
    note(name + '.tiles', m.tiles.length);
    put(name + '.tiles.f64', new Float64Array(m.tiles.flatMap(t => [t.firstIndex, t.indexCount, ...t.bounds])));
  }
};
// Plant lists in full: x, y, z, yaw, size, height, bracken (-1 undefined, 0, 1).
const plants = (name, list) => put(name + '.f64', new Float64Array(list.flatMap(p =>
  [p.x, p.y, p.z, p.yaw, p.size, p.height, p.bracken === undefined ? -1 : p.bracken ? 1 : 0])));

const { islandHeight } = await import(UW + 'scene/islandHeight.js');
const { valueNoise } = await import(UW + 'scene/noise.js');
const { riverCenter, riverHalfWidth } = await import(UW + 'scene/valley.js');
const { channel } = await import(UW + 'scene/headwaters.js');
const { covePiles, coveRocks } = await import(UW + 'scene/cove.js');

// A synthetic valley (the real one belongs to the terrain port): banks rise
// away from the river below the falls and from the upper channel above them.
// tests/props.rs has the same function.
export function valleyTestHeight(x, z) {
  if (z >= 0) {
    const d = Math.abs(x - riverCenter(z)) - riverHalfWidth(z);
    if (d < 0) return -0.6 + 0.1 * valueNoise(x * .5, z * .5, 3);
    return 0.12 * d + 0.018 * d * d + 1.7 * valueNoise(x * .21, z * .17, 11) * Math.min(1, d * .3);
  }
  const c = channel(-z);
  const d = Math.abs(x - c.center) - c.width;
  if (d < 0) return c.level - 0.5;
  return c.level + 0.3 * d + 0.05 * d * d + 0.9 * valueNoise(x * .4, z * .4, 12) * Math.min(1, d * .5);
}

// 1. Coastal groves on the real island height.
const G = await import(UW + 'scene/groves.js');
const rocks = covePiles.concat(coveRocks);
{
  const g = G.buildGroves(islandHeight, rocks);
  plants('groves.palms', g.palms); plants('groves.scrub', g.scrub); plants('groves.grass', g.grass);
  for (const k of ['close', 'distant', 'thicket', 'lowThicket', 'marram', 'bracken', 'lowBracken']) mesh('groves.' + k, g[k]);
  // A unit cube "rock" on the first palms and some scrub forces relocation.
  const cube = new Float32Array([-1,0,-1, 1,0,-1, 1,0,1, -1,0,1, -1,1,-1, 1,1,-1, 1,1,1, -1,1,1]);
  const spots = [...g.palms.slice(0, 12), ...g.scrub.slice(0, 20), ...g.grass.slice(0, 10)];
  const models = new Float32Array(spots.length * 16);
  spots.forEach((p, i) => { const m = i * 16; models[m] = 1.3; models[m + 5] = 3; models[m + 10] = 1.1; models[m + 15] = 1;
    models[m + 12] = p.x + .4; models[m + 13] = p.y - 1; models[m + 14] = p.z - .3; });
  put('settle.cube.f32', cube); put('settle.models.f32', models);
  G.settleGroves(g, islandHeight, cube, models, false);
  plants('settled.palms', g.palms); plants('settled.scrub', g.scrub); plants('settled.grass', g.grass);
  big('groves.contact', G.groveContact(g, false), 37);
}
// 2. River groves on the synthetic valley.
{
  const g = G.buildRiverGroves(valleyTestHeight, riverCenter, riverHalfWidth);
  plants('river.palms', g.palms); plants('river.scrub', g.scrub); plants('river.grass', g.grass);
  for (const k of ['thicket', 'lowThicket', 'marram', 'bracken', 'lowBracken']) mesh('river.' + k, g[k]);
  const cube = new Float32Array([-1,0,-1, 1,0,-1, 1,0,1, -1,0,1, -1,1,-1, 1,1,-1, 1,1,1, -1,1,1]);
  const models = new Float32Array(8 * 16);
  g.palms.slice(0, 8).forEach((p, i) => { const m = i * 16; models[m] = 1; models[m + 5] = 2; models[m + 10] = 1; models[m + 15] = 1;
    models[m + 12] = p.x + .5; models[m + 13] = p.y - .5; models[m + 14] = p.z; });
  put('river.models.f32', models);
  G.settleGroves(g, valleyTestHeight, cube, models, true);
  plants('river.settled.palms', g.palms); plants('river.settled.scrub', g.scrub); plants('river.settled.grass', g.grass);
  big('river.contact', G.groveContact(g, true), 37);
}
// 3. Pebbles: coast with a 5-layer rock field (contact + shore layer), and inland.
const P = await import(UW + 'scene/pebbles.js');
{
  const field = new Float32Array(5 * 256 * 256 * 4);
  mesh('pebbles', P.buildPebbles(islandHeight, false, field), 101);
  big('pebbles.field', field, 97);
  mesh('pebbles.inland', P.buildPebbles(valleyTestHeight, true, null), 101);
  // Wrack shares the shore layer.
  const W = await import(UW + 'scene/wrack.js');
  const wfield = new Float32Array(5 * 256 * 256 * 4);
  mesh('wrack', W.buildWrack(islandHeight, wfield), 31);
  big('wrack.field', wfield, 97);
}
globalThis.__props = { big, ints, mesh, plants, put, note, out, manifest, UW, ROOT };
if (!process.env.PROPS_PARTIAL) {
  const extra = path.join(path.dirname(new URL(import.meta.url).pathname), 'props2.mjs');
  if (fs.existsSync(extra)) await import(extra);
}
fs.writeFileSync(path.join(out, 'manifest.txt'), manifest.join('\n') + '\n');
console.log(manifest.length, 'manifest lines');
