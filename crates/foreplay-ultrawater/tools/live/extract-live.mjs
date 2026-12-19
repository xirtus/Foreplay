// Extract the live build's WGSL into shaders/live (only files that differ
// from shaders/ or exist only live are kept).
//   ULTRA_WATER_SRC=/abs/upstream node tools/live/extract-live.mjs
import {execFileSync} from 'node:child_process';
import {mkdtempSync,readdirSync,readFileSync,rmSync,mkdirSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join,dirname} from 'node:path';
import {fileURLToPath} from 'node:url';
const here=dirname(fileURLToPath(import.meta.url));
const tree=mkdtempSync(join(tmpdir(),'uw-live-'));
execFileSync('node',[join(here,'transform.mjs'),join(tree,'live-src'),'--tree',join(tree,'tree')],{stdio:'inherit'});
const out=join(here,'../../shaders/live');
rmSync(out,{recursive:true,force:true});mkdirSync(out,{recursive:true});
execFileSync('node',[join(here,'../extract-shaders.mjs'),join(tree,'tree')],{stdio:'inherit',env:{...process.env,ULTRA_WATER_SHADERS_OUT:out}});
const body=t=>t.split('\n').slice(2).join('\n');
for(const n of readdirSync(out)){
  let base=null;try{base=readFileSync(join(here,'../../shaders',n),'utf8');}catch{}
  if(base!==null&&body(base)===body(readFileSync(join(out,n),'utf8')))rmSync(join(out,n));
}
console.log('live shaders:',readdirSync(out).join(' '));
