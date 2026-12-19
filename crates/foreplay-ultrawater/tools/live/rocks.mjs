// Parity fixtures and data for the live build's rocks (worker uw5-rocks):
// native/realism/rocks.mjs (weatherBasalt / basaltNormals rock meshes,
// continentalHeight, rounded crags), web stage `outcrop` (crags and their
// visibility bake), web stage `grotto` (cave-scene.mjs inletHeight) and
// native/realism/contact.mjs (bakeContactStrip).
// Same format as tools/live/fixtures.mjs (manifest.txt + strided samples + FNV-1a 64).
//   ULTRA_WATER_SRC=/abs/upstream node tools/live/rocks.mjs tests/fixtures/uw5-rocks
// Also writes src/scene/terrain/data/valley_walls_live.bin (the decoded
// `walls` half of the live valleyVisibilityData.js).
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import {execFileSync} from 'node:child_process';
import {fileURLToPath,pathToFileURL} from 'node:url';

const here=path.dirname(fileURLToPath(import.meta.url));
const ROOT=process.env.ULTRA_WATER_SRC;
const tmp=fs.mkdtempSync(path.join(os.tmpdir(),'uw-rocks-fx-'));
execFileSync('node',[path.join(here,'transform.mjs'),path.join(tmp,'live-src'),'--tree',path.join(tmp,'tree')],{stdio:'inherit'});
const LIVE=pathToFileURL(path.join(tmp,'tree/src/')).href;
const SRC=pathToFileURL(path.join(ROOT,'src/')).href;
const out=path.resolve(process.argv[2]??'tests/fixtures/uw5-rocks');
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

// Live islandHeight on a grid over the tidal inlet plus a coarse grid over the island.
const live=await import(LIVE+'scene/islandHeight.js');
const pts=[];
for(let i=0;i<64;i++)for(let j=0;j<64;j++)pts.push(-185+2.5*i,105+2.3*j);
for(let i=0;i<48;i++)for(let j=0;j<48;j++)pts.push(-700+30.1*i,-650+29.7*j);
const heights=new Float64Array(pts.length/2*3);
for(let k=0;k<pts.length/2;k++){const x=pts[2*k],z=pts[2*k+1];heights.set([x,z,live.islandHeight(x,z)],3*k);}
put('island.heights.f64',heights);note('island.heights.count',pts.length/2);

// Rock meshes.
const terrain=await import(LIVE+'scene/terrain.js');
for(const [name,m] of [['rock',terrain.buildRockGeometry(19,false,false)],['fore',terrain.buildForegroundRock()]]){
  big(name+'.positions',m.positions,7);big(name+'.normals',m.normals,7);big(name+'.colors',m.colors,7);ints(name+'.indices',m.indices);
}

// Live crags on the src valley (the Rust port keeps the src valley mesh).
const {buildValley}=await import(SRC+'scene/valley.js');
const {buildCrags}=await import(LIVE+'scene/crags.js');
const v=buildValley();
const c=buildCrags(v.heightAt);
big('crags.positions',c.positions,7);big('crags.normals',c.normals,7);big('crags.colors',c.colors,7);ints('crags.indices',c.indices);
big('crags.tiles',new Float64Array(c.tiles.flatMap(q=>[q.firstIndex,q.indexCount,...q.bounds])),1);
big('crags.anchors',new Float64Array(c.anchors.flatMap(a=>[a.x,a.y,a.z,a.yaw,a.size,a.height])),1);
note('crags.vertices',c.positions.length/3);

// The live crag visibility bake: web stage `outcrop` replaces
// valleyVisibilityData.js with scripts/island/bake-outcrop.mjs output (ray cast
// against the outcrop crags). Keep its `walls` half.
const vis=await import(LIVE+'scene/valleyVisibilityData.js');
const walls=Buffer.from(vis.walls,'base64');
if(walls.length!==Math.ceil(c.positions.length/6))throw new Error('live wall bake does not match the live crags');
fs.writeFileSync(path.join(here,'../../src/scene/terrain/data/valley_walls_live.bin'),walls);
note('visibility.walls',walls.length);

// bakeContactStrip over the src pebbles + wrack (what the Rust terrain draws),
// projected on src islandHeight. Live terrain.js holds it as a generator.
const text=fs.readFileSync(path.join(tmp,'tree/src/scene/terrain.js'),'utf8');
const i0=text.indexOf('function* bakeContactStrip(');let d=0,j=text.indexOf('{',i0);
for(;;j++){if(text[j]==='{')d++;else if(text[j]==='}'&&--d===0)break;}
const gen=new Function(text.slice(i0,j+1)+'\nreturn bakeContactStrip;')();
const {islandHeight}=await import(SRC+'scene/islandHeight.js');
const P=await import(SRC+'scene/pebbles.js'),W=await import(SRC+'scene/wrack.js');
const pebbles=P.buildPebbles(islandHeight,false,new Float32Array(5*256*256*4));
const wrack=W.buildWrack(islandHeight,new Float32Array(5*256*256*4));
const steps=gen([pebbles,wrack],islandHeight);let st=steps.next();while(!st.done)st=steps.next();
big('contact',st.value,97);
fs.writeFileSync(path.join(out,'manifest.txt'),manifest.join('\n')+'\n');
console.log('fixtures',out,manifest.length,'crag vertices',c.positions.length/3);
