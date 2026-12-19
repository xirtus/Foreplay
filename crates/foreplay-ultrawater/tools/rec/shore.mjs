// Dumps upstream CPU outputs of the shore systems (worker uw-shore) as parity
// fixtures for tests/shore.rs, and records the GPU calls of the shore upload,
// the foam bake and CoastalMemory.
// Usage: ULTRA_WATER_SRC=/abs/path/gelatin-ultra-water-native node tools/rec/shore.mjs <fixture dir> [trace dir]
// Fixtures are little-endian raw arrays (.f64 / .f32 / .u32) plus manifest.txt
// (`name = value` lines). Big arrays are kept as an FNV-1a 64 hash of their f32
// bytes plus every STRIDE-th element, so the whole set stays well under 1 MB.
import fs from 'node:fs';
import path from 'node:path';
import { createRecorder } from './recorder.mjs';

const UW = (process.env.ULTRA_WATER_SRC ?? '../../../../ext/gelatin-ultra-water-native') + '/src/';
const out = path.resolve(process.argv[2] ?? 'tests/fixtures/shore');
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
// Hash + strided samples of a Float32Array.
const big = (name, arr, stride) => {
  const s = new Float32Array(Math.ceil(arr.length / stride));
  for (let i = 0, k = 0; i < arr.length; i += stride, k++) s[k] = arr[i];
  put(name + '.f32', s);
  note(name + '.len', arr.length); note(name + '.stride', stride); note(name + '.fnv', fnv(arr));
  let sum = 0; for (const v of arr) sum += v; note(name + '.sum', sum);
};

const { fbm, ridged, valueNoise } = await import(UW + 'scene/noise.js');
const { islandHeight } = await import(UW + 'scene/islandHeight.js');
const { heroRock, buildRockGeometry, composeTRS } = await import(UW + 'scene/terrain.js');
const { coveRocks, covePiles } = await import(UW + 'scene/cove.js');
const shoreMap = await import(UW + 'water/shoreMap.js');
const coastal = await import(UW + 'water/CoastalMemory.js');
const { bakeRockField, bakeWavePaths } = await import(UW + 'water/rockField.js');

// 1. Noise + island height on a jittered grid (x, z, valueNoise, fbm, ridged, islandHeight).
{
  const rows = [];
  for (let j = 0; j < 96; j++) for (let i = 0; i < 96; i++) {
    const x = -1250 + i * 26.3 + 0.37 * Math.sin(i * 7.1 + j), z = -1250 + j * 26.3 + 0.41 * Math.cos(j * 3.3 + i);
    rows.push(x, z, valueNoise(x * 0.071, z * 0.071, 9), fbm(x * 0.009, z * 0.009, 3, 8), ridged(x * 0.013, z * 0.013, 4, 1), islandHeight(x, z));
  }
  // Points on the bluffs and coast, where weatherBluff and its flank cuts run.
  for (let j = 0; j < 64; j++) for (let i = 0; i < 64; i++) {
    const x = -260 + i * 8.13, z = -40 + j * 5.07;
    rows.push(x, z, valueNoise(x, z, 311), fbm(x * .018, z * .021, 2, 911), ridged(x * .044, z * .013, 2, 614), islandHeight(x, z));
  }
  put('height.f64', new Float64Array(rows));
  note('hero_rock.x', heroRock.x); note('hero_rock.z', heroRock.z);
}

// 2. Shore map exactly as main.js bakes it (worker path): extent 1800, 512², hero rock dome.
const t0 = performance.now();
const map = shoreMap.bakeShoreMapCpu(islandHeight, 1800, 512, shoreMap.rockDome(heroRock));
note('shore.bake_ms', (performance.now() - t0).toFixed(0));
big('shore.data', map.data, 97);
big('shore.travel', map.travelData, 97);
big('shore.surf', map.surfData, 23);

// 3. Contact tile, as the worker bakes it.
const contact = coastal.bakeContactTile(islandHeight, [...coveRocks, ...covePiles], map);
big('contact.data', contact.data, 13);
put('contact.obstacles.f32', contact.obstacles);
note('coastal_decay', coastal.coastalDecay(1 / 60).join(','));
fs.writeFileSync(path.join(out, 'coastal_sample_7.wgsl'), coastal.coastalSampleWGSL(7));

// 4. Rock field + wave paths with the real procedural rock mesh: the hero rock
// and the cove rocks, placed like TerrainSystem places local rocks.
{
  const mesh = buildRockGeometry();
  const spots = [{ x: heroRock.x, z: heroRock.z, y: -2, s: [9, 6, 7.5], e: [.36, 1.19, .42] }];
  coveRocks.forEach((r, i) => spots.push({ x: r.x, z: r.z, y: -0.3 * r.r, s: [r.r * 1.12, r.r * 0.95, r.r * .98], e: [.1 * (i % 3), i * 0.7, .05 * (i % 4)] }));
  const models = new Float32Array((spots.length + 1) * 16);
  spots.forEach((s, i) => composeTRS([s.x, s.y, s.z], s.e, s.s, models, (i + 1) * 16));
  put('rock.positions.f32', mesh.positions);
  put('rock.indices.u32', new Uint32Array(mesh.indices));
  put('rock.models.f32', models);
  put('rock.spots.f64', new Float64Array(spots.flatMap(s => [s.x, s.z])));
  const raw = bakeRockField({ ...mesh, models, spots, heroRock, size: 256 });
  big('rock.raw', raw, 7);
  const paths = bakeWavePaths(raw, 256, 5);
  big('rock.paths', paths, 11);
}
fs.writeFileSync(path.join(out, 'manifest.txt'), manifest.join('\n') + '\n');
console.log(manifest.join('\n'));

// 5. Optional GPU trace of uploadShoreMap + bakeWaterTextures + CoastalMemory.
if (process.argv[3]) {
  const r = createRecorder();
  const { MipGenerator } = await import(UW + 'engine/mipgen.js');
  const { bakeWaterTextures } = await import(UW + 'water/bakeTextures.js');
  const mip = new MipGenerator(r.device);
  r.mark('bakeWaterTextures');
  bakeWaterTextures(r.device, mip, 512);
  r.mark('uploadShoreMap (bakeShoreMapAsync fallback path)');
  const shore = shoreMap.bakeShoreMap(r.device, islandHeight, 1800, 64, shoreMap.rockDome(heroRock));
  shore.rockField = r.device.createTexture({ size: [256, 256, 6], format: 'rgba16float' }).createView({ dimension: '2d-array' });
  r.mark('CoastalMemory');
  const shared = r.device.createBuffer({ size: 1024, usage: 64 });
  const cm = new coastal.CoastalMemory(r.device, shared, shore, { linClamp: r.device.createSampler({}) }, islandHeight, [...coveRocks, ...covePiles]);
  r.mark('CoastalMemory.encode t=10');
  const enc = r.device.createCommandEncoder(); const cp = enc.beginComputePass();
  cm.visible = () => true;
  cm.encode(cp, 10, null); cm.encode(cp, 10.05, null); cp.end();
  console.log(r.dump(process.argv[3]));
}
