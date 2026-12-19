// Parity fixtures for the live build's CPU builders (worker uw4-live):
// shoal fish + squid meshes, sampleShoal, squidPose, reef.garden.
// Same format as tools/rec/props.mjs (manifest.txt + strided samples + FNV-1a 64).
//   ULTRA_WATER_SRC=/abs/upstream node tools/live/fixtures.mjs tests/fixtures/uw4-live
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import {execFileSync} from 'node:child_process';
import {fileURLToPath,pathToFileURL} from 'node:url';

const here=path.dirname(fileURLToPath(import.meta.url));
const ROOT=process.env.ULTRA_WATER_SRC;
const tmp=fs.mkdtempSync(path.join(os.tmpdir(),'uw-live-fx-'));
execFileSync('node',[path.join(here,'transform.mjs'),path.join(tmp,'live-src'),'--tree',path.join(tmp,'tree')],{stdio:'inherit'});
const LIVE=pathToFileURL(path.join(tmp,'tree/src/')).href;
const out=path.resolve(process.argv[2]??'tests/fixtures/uw4-live');
fs.mkdirSync(out,{recursive:true});
const manifest=[];
const put=(name,arr)=>fs.writeFileSync(path.join(out,name),Buffer.from(arr.buffer,arr.byteOffset,arr.byteLength));
const note=(k,v)=>manifest.push(`${k} = ${v}`);
const fnv=(arr)=>{const b=new Uint8Array(arr.buffer,arr.byteOffset,arr.byteLength);let h=0xcbf29ce484222325n;
  for(let i=0;i<b.length;i++){h^=BigInt(b[i]);h=(h*0x100000001b3n)&0xffffffffffffffffn;}return h.toString(16).padStart(16,'0');};
const big=(name,arr,stride)=>{arr=arr instanceof Float32Array?arr:Float32Array.from(arr);
  const s=new Float32Array(Math.ceil(arr.length/stride));for(let i=0,k=0;i<arr.length;i+=stride,k++)s[k]=arr[i];
  put(name+'.f32',s);note(name+'.len',arr.length);note(name+'.stride',stride);note(name+'.fnv',fnv(arr));
  let sum=0;for(const v of arr)sum+=v;note(name+'.sum',sum);};
const ints=(name,arr)=>{const a=Uint32Array.from(arr);note(name+'.len',a.length);note(name+'.fnv',fnv(a));};

const shoal=await import(LIVE+'scene/shoal.js');
const fish=shoal.buildFish();
big('fish.vertices',fish.vertices,13);ints('fish.indices',fish.indices);
// buildSquid / squidPose are module-private: evaluate their source text.
const text=fs.readFileSync(path.join(tmp,'tree/src/scene/shoal.js'),'utf8');
const grab=(name)=>{const i=text.indexOf('function '+name+'(');let d=0,j=text.indexOf('{',i);
  for(;;j++){if(text[j]==='{')d++;else if(text[j]==='}'&&--d===0)break;}return text.slice(i,j+1);};
const squidMod=new Function(grab('buildSquid')+'\n'+grab('squidPose')+'\nreturn {buildSquid,squidPose};')();
const squid=squidMod.buildSquid();
big('squid.vertices',squid.vertices,17);ints('squid.indices',squid.indices);
const poses=[];for(const t of [0,1.65,3.7,123.45,5000.25])poses.push(...squidMod.squidPose(t,new Float32Array(8)));
put('squid.poses.f32',new Float32Array(poses));
shoal.schools.forEach((school,s)=>{for(const t of [0,3.7,123.45,5000.25]){const d=new Float32Array(15*8);
  shoal.sampleShoal(school,t,d,true);put(`shoal.${s}.${t}.f32`,d);}});
const {islandHeight}=await import(pathToFileURL(path.join(ROOT,'src/scene/islandHeight.js')).href);
const reef=await import(LIVE+'scene/reef.js');
const r=reef.buildReef(islandHeight);
const g=r.garden;
for(const k of ['positions','normals','colors'])big('garden.'+k,g[k],7);ints('garden.indices',g.indices);
big('reef.positions',r.positions,97);ints('reef.indices',r.indices);
fs.writeFileSync(path.join(out,'manifest.txt'),manifest.join('\n')+'\n');
console.log('fixtures',out,manifest.length);
