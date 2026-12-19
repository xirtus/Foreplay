// Writes the live build's photo material package (native/photo/bake.mjs
// compileMaterials(): 'UWPHOTO1' header, the 2172x724 sky plate, the 1024^2
// foam plate with no mips, then 21 layers of 512^2 rgba8 for the sand array)
// to OUT (default data/live/materials.bin, git-ignored: 32 MB, rebuilt from
// the upstream PNG sources in native/photo/sources).
//   ULTRA_WATER_SRC=/abs/upstream node tools/live/materials.mjs [OUT]
import {writeFileSync,mkdirSync} from 'node:fs';
import {dirname,join,resolve} from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
const here=dirname(fileURLToPath(import.meta.url));
const out=resolve(process.argv[2]??join(here,'../../data/live/materials.bin'));
const {compileMaterials}=await import(pathToFileURL(join(process.env.ULTRA_WATER_SRC,'native/photo/bake.mjs')).href);
const bytes=compileMaterials();
mkdirSync(dirname(out),{recursive:true});
writeFileSync(out,bytes);
console.log(out,bytes.length);
