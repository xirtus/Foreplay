// Decodes the baked base64 tables of ridgeRunoffData.js and valleyVisibilityData.js
// into src/scene/terrain/data/*.bin (run from the crate root).
import fs from 'node:fs';
const src = '/home/user/ext/gelatin-ultra-water-native/src/scene/';
const r = await import(src + 'ridgeRunoffData.js');
const v = await import(src + 'valleyVisibilityData.js');
const out = 'src/scene/terrain/data/';
fs.writeFileSync(out + 'ridge_runoff.bin', Buffer.from(r.runoff, 'latin1'));
fs.writeFileSync(out + 'valley_ground.bin', Buffer.from(atob(v.ground), 'latin1'));
fs.writeFileSync(out + 'valley_walls.bin', Buffer.from(atob(v.walls), 'latin1'));
console.log(r.side, r.cellSize, r.runoff.length, atob(v.ground).length, atob(v.walls).length);
