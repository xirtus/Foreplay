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
