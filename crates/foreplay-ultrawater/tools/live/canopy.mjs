// Parity fixtures for the live rainforest canopy (worker uw5-canopy): the
// live build's groves.js (palms with photo bark UVs, littoral leaves, dune
// grass, cloud forest, upland brush, coastal trees, leaf litter, fitLeaves,
// settleGrovesSteps) and the grove helpers of the live terrain.js
// (headlandGroves, forestContact, packLeaves, packRootShade, groveBands).
// Upstream: Ultra Water (MIT, (c) 2026 Humpalumps / Ian Cadle).
//
//   ULTRA_WATER_SRC=/abs/upstream node tools/live/canopy.mjs [OUT]
//
// OUT defaults to tests/fixtures/uw5-canopy. Height field: the src
// islandHeight (the live ground belongs to other workers), so the fixtures
// test the vegetation logic alone. Also writes
// src/scene/terrain/data/headland_roof.bin (the gallery anchors passed to
// headlandGroves by the live TerrainSystem, i32 LE).
import {execFileSync} from 'node:child_process';
import fs from 'node:fs';
import {tmpdir} from 'node:os';
import path from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';

const here=path.dirname(fileURLToPath(import.meta.url));
const crate=path.join(here,'../..');
const root=path.resolve(process.env.ULTRA_WATER_SRC??'');
const out=path.resolve(process.argv[2]??path.join(crate,'tests/fixtures/uw5-canopy'));
const tmp=fs.mkdtempSync(path.join(tmpdir(),'uw-canopy-'));
execFileSync('node',[path.join(here,'transform.mjs'),path.join(tmp,'live-src'),'--tree',path.join(tmp,'tree')],{stdio:'inherit'});
const LIVE=path.join(tmp,'tree/src/'), SRC=path.join(root,'src/');
fs.mkdirSync(out,{recursive:true});
for(const f of fs.readdirSync(out))fs.rmSync(path.join(out,f));
const manifest=[];
const put=(name,arr)=>fs.writeFileSync(path.join(out,name),Buffer.from(arr.buffer,arr.byteOffset,arr.byteLength));
const note=(k,v)=>manifest.push(`${k} = ${v}`);
const fnv=(arr)=>{
  const b=new Uint8Array(arr.buffer,arr.byteOffset,arr.byteLength);
  let h=0xcbf29ce484222325n;
  for(let i=0;i<b.length;i++){h^=BigInt(b[i]);h=(h*0x100000001b3n)&0xffffffffffffffffn;}
  return h.toString(16).padStart(16,'0');
};
const big=(name,arr,stride)=>{
  arr=arr instanceof Float32Array?arr:Float32Array.from(arr);
  const s=new Float32Array(Math.ceil(arr.length/stride));
  for(let i=0,k=0;i<arr.length;i+=stride,k++)s[k]=arr[i];
  put(name+'.f32',s);
  note(name+'.len',arr.length);note(name+'.stride',stride);note(name+'.fnv',fnv(arr));
  let sum=0;for(const v of arr)sum+=v;note(name+'.sum',sum);
};
// f64 arrays (leafUV, shade lists): hash of the f64 bytes + strided samples.
const big64=(name,arr,stride)=>{
  arr=Float64Array.from(arr);
  const s=new Float64Array(Math.ceil(arr.length/stride));
  for(let i=0,k=0;i<arr.length;i+=stride,k++)s[k]=arr[i];
  put(name+'.f64',s);
  note(name+'.len',arr.length);note(name+'.stride',stride);note(name+'.fnv',fnv(arr));
};
const ints=(name,arr)=>{const a=Uint32Array.from(arr);note(name+'.len',a.length);note(name+'.fnv',fnv(a));};
const mesh=(name,m,stride=7)=>{
  big(name+'.positions',m.positions,stride);
  big(name+'.normals',m.normals,stride);
  big(name+'.colors',m.colors,stride);
  ints(name+'.indices',m.indices);
  big64(name+'.leafUV',m.leafUV??[],stride);
  if(m.barkUV)big(name+'.barkUV',m.barkUV,stride);
  if(m.ribs)ints(name+'.ribs',m.ribs);
  if(m.roots)ints(name+'.roots',m.roots);
};
// Plants: x y z yaw size height bracken(-1/0/1) forest upland canopy.
// FNV of the whole list, every 5th plant in full.
const plants=(name,list)=>{
  const all=new Float64Array(list.flatMap(p=>
    [p.x,p.y,p.z,p.yaw,p.size,p.height,p.bracken===undefined?-1:p.bracken?1:0,+!!p.forest,+!!p.upland,+!!p.canopy]));
  note(name+'.count',list.length);note(name+'.fnv',fnv(all));
  put(name+'.f64',Float64Array.from(list.filter((_,i)=>i%5===0).flatMap((_,k)=>Array.from(all.subarray(50*k,50*k+10)))));
};

// Grove helpers that the live terrain.js does not export: exact text.
const terrainText=fs.readFileSync(path.join(LIVE,'scene/terrain.js'),'utf8');
function fnText(name){
  const at=terrainText.search(new RegExp(`\\n(export )?function\\*? ${name}\\b`));
  if(at<0)throw new Error(name);
  const start=terrainText.indexOf('function',at)-1;
  let i=terrainText.indexOf('{',start),depth=0;
  for(;;i++){const c=terrainText[i];if(c==='{')depth++;else if(c==='}'&&--depth===0)break;}
  return terrainText.slice(start+1,i+1);
}
const helpers=new Function('groveContact',
  ['forestContact','groveBands','packLeaves','packRootShade','headlandGroves','interleavePNCA'].map(fnText).join('\n')+
  '\nreturn {forestContact,groveBands,packLeaves,packRootShade,headlandGroves,interleavePNCA};');
const call=terrainText.indexOf('headlandGroves(groves,ter.heightAt,-104,186,[');
const roof=JSON.parse(terrainText.slice(terrainText.indexOf('[',call),terrainText.indexOf(']',call)+1));
fs.writeFileSync(path.join(crate,'src/scene/terrain/data/headland_roof.bin'),Buffer.from(Int32Array.from(roof).buffer));
note('roof.len',roof.length);

const {islandHeight}=await import(pathToFileURL(SRC+'scene/islandHeight.js').href);
const {covePiles,coveRocks}=await import(pathToFileURL(SRC+'scene/cove.js').href);
const G=await import(pathToFileURL(LIVE+'scene/groves.js').href);
const H=helpers(G.groveContact);
const heightAt=islandHeight;

const g=G.buildGroves(heightAt,covePiles.concat(coveRocks));
plants('built.palms',g.palms);plants('built.scrub',g.scrub);plants('built.grass',g.grass);
const templates={close:g.close,closeLeaves:g.close.closeLeaves,distant:g.distant,thicket:g.thicket,
  thicketLeaves:g.thicket.closeLeaves,lowThicket:g.lowThicket,marram:g.marram,marramLeaves:g.marram.closeLeaves,
  bracken:g.bracken,brackenLeaves:g.bracken.closeLeaves,lowBracken:g.lowBracken,forest:g.forest,
  forestLeaves:g.forest.closeLeaves,lowForest:g.lowForest,brush:g.brush,lowBrush:g.lowBrush,
  canopy:g.canopy,lowCanopy:g.lowCanopy};
for(const [k,m] of Object.entries(templates)){
  mesh('tpl.'+k,m);
  // interleavePNCA + packLeaves + the barkUV branch of uploadScenery's pack().
  const v=H.interleavePNCA(m.positions,m.normals,m.colors);
  H.packLeaves(m,v,0);
  if(m.barkUV)for(let i=0;i<m.barkUV.length/2;i++){
    const at=9*i+6;v[at]=1+m.barkUV[2*i];v[at+1]=m.barkUV[2*i+1];v[at+2]=-m.colors[3*i]/.243;
  }
  big('packed.'+k,v,13);
}
H.headlandGroves(g,heightAt,-104,186,roof);
plants('headland.palms',g.palms);plants('headland.scrub',g.scrub);
// settleGroves with a few unit-cube "rocks" on palms and scrub.
const cube=new Float32Array([-1,0,-1,1,0,-1,1,0,1,-1,0,1,-1,1,-1,1,1,-1,1,1,1,-1,1,1]);
const spots=[...g.palms.slice(0,12),...g.scrub.slice(0,20),...g.grass.slice(0,10)];
const models=new Float32Array(spots.length*16);
spots.forEach((p,i)=>{const m=i*16;models[m]=1.3;models[m+5]=3;models[m+10]=1.1;models[m+15]=1;
  models[m+12]=p.x+.4;models[m+13]=p.y-1;models[m+14]=p.z-.3;});
put('settle.models.f32',models);
G.settleGroves(g,heightAt,cube,models,false);
plants('settled.palms',g.palms);plants('settled.scrub',g.scrub);plants('settled.grass',g.grass);
const litter=G.fallLeaves(g,heightAt);
mesh('litter',litter);
big64('litter.shade',litter.shade,5);
put('litter.bounds.f64',Float64Array.from(litter.bounds));
g.fallen=litter.shade;
const contact=G.groveContact(g,false);
big('contact',contact,37);
big('rootShade',H.packRootShade(contact.slice(),g,heightAt),37);
// forestContact on a 1 m grid around the forest's southern edge.
{
  const pos=[],n=200;
  for(let j=0;j<n;j++)for(let i=0;i<n;i++){const x=-120+1.3*i,z=-20+1.1*j;pos.push(x,heightAt(x,z),z);}
  const p=Float32Array.from(pos),packed=H.interleavePNCA(p,new Float32Array(p.length),null);
  for(let i=0;i<p.length/3;i++)packed[9*i+6]=1;
  H.forestContact(p,packed,g.scrub);
  big('forestContact',packed,41);
}
// groveBands for a few patches and eyes.
{
  const res=[];
  for(const [leafRange,closeLeaves,proxy] of [[0,0,0],[0,1,0],[0,1,1],[1,1,1],[0,0,1]])
    for(const d of [0,10,20,30,60,80,100,120,160,300]){
      const tpl={leafRange:leafRange?22:undefined,closeLeaves:closeLeaves?{}:undefined};
      const patch={cx:d,cy:1,cz:0,r:4,template:tpl,proxy:proxy?{}:null};
      res.push(H.groveBands([0,1,0],patch));
    }
  note('bands',res.join(','));
}
fs.writeFileSync(path.join(out,'manifest.txt'),manifest.join('\n')+'\n');
fs.rmSync(tmp,{recursive:true,force:true});
console.log(manifest.length,'manifest lines ->',out);
