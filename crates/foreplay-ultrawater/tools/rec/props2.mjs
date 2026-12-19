// Second half of tools/rec/props.mjs (imported by it): intertidal, reef, shoal, gulls.
import fs from 'node:fs';
import path from 'node:path';
const { big, ints, mesh, put, note, UW, ROOT } = globalThis.__props;
const { islandHeight } = await import(UW + 'scene/islandHeight.js');

// 4. Intertidal colonies on the shore fixture's rock (hero slot 1, cove slot 7).
{
  const shore = path.join(path.dirname(new URL(import.meta.url).pathname), '../../tests/fixtures/shore/');
  const f32 = n => { const b = fs.readFileSync(shore + n); return new Float32Array(b.buffer, b.byteOffset, b.length / 4); };
  const u32 = n => { const b = fs.readFileSync(shore + n); return new Uint32Array(b.buffer, b.byteOffset, b.length / 4); };
  const high = { positions: f32('rock.positions.f32'), indices: u32('rock.indices.u32') };
  const models = f32('rock.models.f32');
  const { buildIntertidal } = await import(UW + 'scene/intertidal.js');
  mesh('intertidal', buildIntertidal(high, models, [1, 7]), 13);
}
// 5. Reef on the island height, and reef visibility on a synthetic colour array.
{
  const { buildReef } = await import(UW + 'scene/reef.js');
  const reef = buildReef(islandHeight);
  mesh('reef', reef, 53);
  mesh('reef.coarse', buildReef(islandHeight, { fine: false }), 53);
  const { applyReefVisibility } = await import(UW + 'scene/reefVisibility.js');
  const { coral } = await import(UW + 'scene/reefVisibilityData.js');
  const n = atob(coral).length * 2 - 1;
  const colors = new Float32Array(n * 3);
  for (let i = 0; i < colors.length; i++) colors[i] = (i % 7 === 0 ? -1 : 1) * (0.1 + 0.8 * ((i * 0.618034) % 1));
  applyReefVisibility({ colors });
  big('reefvis.out', colors, 13);
}
// 6. Shoal: the fish mesh and both schools at a few times (instance encoding).
{
  const S = await import(UW + 'scene/shoal.js');
  const fish = S.buildFish();
  big('fish.vertices', fish.vertices, 1);
  ints('fish.indices', fish.indices);
  const data = new Float32Array(15 * 8);
  for (const [k, school] of S.schools.entries()) for (const t of [0, 3.7, 123.45, 5000.25]) {
    S.sampleShoal(school, t, data, true);
    put(`shoal.${k}.${t}.f32`, data.slice());
  }
}
// 7. Gulls (live build only): quantised mesh, corners and flight records.
{
  const G = await import(ROOT + '/scripts/island/gulls.mjs');
  const { buildGullBody } = await import(ROOT + '/scripts/island/gull-body.mjs');
  const { buildGullWings } = await import(ROOT + '/scripts/island/gull-wing.mjs');
  const F = await import(ROOT + '/scripts/island/gull-flight.mjs');
  const m = G.gullMesh(buildGullBody, buildGullWings);
  const words = new Uint16Array(m.vertices.buffer, m.vertices.byteOffset, m.vertices.byteLength / 2);
  note('gull.vertex_bytes', m.vertices.byteLength); note('gull.indices', m.indices);
  note('gull.words.fnv', (() => { const b = m.vertices; let h = 0xcbf29ce484222325n;
    for (let i = 0; i < b.length; i++) { h ^= BigInt(b[i]); h = (h * 0x100000001b3n) & 0xffffffffffffffffn; } return h.toString(16).padStart(16, '0'); })());
  const sample = new Uint16Array(Math.ceil(words.length / 7));
  for (let i = 0, k = 0; i < words.length; i += 7, k++) sample[k] = words[i];
  put('gull.words.u16', sample);
  ints('gull.corners', m.corners);
  const out = new Float32Array(16 * F.gullCount);
  for (const t of [0, 1.5, 77.7, 4321.25]) { F.writeGulls(t, out); put(`gulls.${t}.f32`, out.slice()); }
}
