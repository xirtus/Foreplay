// Reproduce the live Ultra Water web build's source transforms (MIT, (c) 2026
// Humpalumps / Ian Cadle): native/realism + native/photo stages (loadStages in
// scripts/photo-scene.mjs) followed by scripts/island-web.mjs islandWeb, exactly
// as scripts/photo-web.mjs photoWebPlugin.transform applies them to src/**/*.js.
//
//   ULTRA_WATER_SRC=/abs/upstream node tools/live/transform.mjs OUTDIR [--tree TREE]
//
// --tree TREE also assembles a loadable copy of the upstream checkout whose
// src/ holds the transformed modules (node_modules, scripts, native linked),
// so tools/extract-shaders.mjs and tools/rec/* can run on the live build.
//
// Writes OUTDIR/<key> for every transformed module (key relative to src/) and
// OUTDIR/manifest.json { key: { src, live } } byte sizes. main.js keeps the
// __CAVE_MESH__ / atlas hook placeholders (the bundle-only edits photoWebPlugin
// makes after islandWeb do not change scene modules).
import {readFileSync,writeFileSync,mkdirSync,readdirSync,statSync,cpSync,symlinkSync} from 'node:fs';
import {join,dirname,resolve} from 'node:path';
import {pathToFileURL} from 'node:url';

const root=resolve(process.env.ULTRA_WATER_SRC??'');
const out=resolve(process.argv[2]??'live-src');
process.chdir(root);
const {loadStages}=await import(pathToFileURL(join(root,'scripts/photo-scene.mjs')).href);
const {islandWeb}=await import(pathToFileURL(join(root,'scripts/island-web.mjs')).href);
const apply=await loadStages();
const src=join(root,'src');
const files=[];
(function walk(d){for(const n of readdirSync(d)){const p=join(d,n);
  if(statSync(p).isDirectory())walk(p);else if(n.endsWith('.js'))files.push(p);}})(src);
const manifest={};
for(const f of files.sort()){
  const key=f.slice(src.length+1).replaceAll('\\','/');
  const source=readFileSync(f,'utf8');
  const code=islandWeb(apply(source,key),key);
  if(code===source)continue;
  const dst=join(out,key);mkdirSync(dirname(dst),{recursive:true});writeFileSync(dst,code);
  manifest[key]={src:source.length,live:code.length};
}
writeFileSync(join(out,'manifest.json'),JSON.stringify(manifest,null,1));
const t=process.argv.indexOf('--tree');
if(t>0){
  const tree=resolve(process.argv[t+1]);
  mkdirSync(tree,{recursive:true});
  cpSync(src,join(tree,'src'),{recursive:true});
  cpSync(join(root,'package.json'),join(tree,'package.json'));
  for(const n of ['node_modules','scripts','native'])symlinkSync(join(root,n),join(tree,n));
  for(const key of Object.keys(manifest))cpSync(join(out,key),join(tree,'src',key));
}
console.log(Object.keys(manifest).length,'modules transformed');
