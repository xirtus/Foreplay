// Parity fixtures for the live surf (worker uw5-surf): JetWake with the hull
// water fit, OceanSurface curlTiles / selectCurlRange / foldIndices, Spray
// sampleEmitters (fine pier buckets).
//   ULTRA_WATER_SRC=/abs/upstream node tools/live/surf-fixtures.mjs tests/fixtures/uw5-surf
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import {execFileSync} from 'node:child_process';
import {fileURLToPath,pathToFileURL} from 'node:url';

const here=path.dirname(fileURLToPath(import.meta.url));
const ROOT=process.env.ULTRA_WATER_SRC;
const tmp=fs.mkdtempSync(path.join(os.tmpdir(),'uw-surf-fx-'));
execFileSync('node',[path.join(here,'transform.mjs'),path.join(tmp,'live-src'),'--tree',path.join(tmp,'tree')],{stdio:'inherit'});
const LIVE=pathToFileURL(path.join(tmp,'tree/src/')).href;
const out=path.resolve(process.argv[2]??'tests/fixtures/uw5-surf');
fs.mkdirSync(out,{recursive:true});
const manifest=[];
const put=(name,arr)=>fs.writeFileSync(path.join(out,name),Buffer.from(arr.buffer,arr.byteOffset,arr.byteLength));
const note=(k,v)=>manifest.push(`${k} = ${v}`);
const fnv=(arr)=>{const b=new Uint8Array(arr.buffer,arr.byteOffset,arr.byteLength);let h=0xcbf29ce484222325n;
  for(let i=0;i<b.length;i++){h^=BigInt(b[i]);h=(h*0x100000001b3n)&0xffffffffffffffffn;}return h.toString(16).padStart(16,'0');};
const grab=(text,head)=>{const i=text.indexOf(head);if(i<0)throw Error(head);let d=0,j=text.indexOf('(',i+1);
  for(;;j++){if(text[j]==='(')d++;else if(text[j]===')'&&--d===0)break;}j=text.indexOf('{',j);
  for(;;j++){if(text[j]==='{')d++;else if(text[j]==='}'&&--d===0)break;}return text.slice(i,j+1);};

// 1. JetWake.update with a hull (live main.js passes pilot.body).
const {JetWake,WAKE_OFFSET,WAKE_FLOATS}=await import(LIVE+'water/JetWake.js');
const samples=[[-.3,0,-1.2],[.3,0,-1.2],[-.35,0,0],[.35,0,0],[-.25,0,1.1],[.25,0,1.1]];
const wake=new JetWake();
const f=new Float32Array(WAKE_OFFSET+WAKE_FLOATS);
const rows=[];
for(let s=0;s<40;s++){
  const t=1+s*0.037, yaw=.3*Math.sin(t*.7), c=Math.cos(yaw), sn=Math.sin(yaw);
  const m=new Float32Array(16);m[0]=c;m[2]=-sn;m[5]=1;m[8]=sn;m[10]=c;m[15]=1;
  m[9]=.08*Math.sin(t*3);m[1]=.05*Math.cos(t*2);
  const speed=s<30?9+3*Math.sin(t):.5;
  const pos=[3*t*sn,.1*Math.sin(t*4),3*t*c];
  const water=new Float32Array(4*samples.length);
  samples.forEach((p,i)=>{water[4*i]=.05*Math.sin(t*5+p[2])+.03*p[0];water[4*i+2]=.4*Math.cos(t*3+p[2]);});
  const hull={desc:{samples},water,vel:[0,.2*Math.sin(t*6),0]};
  wake.update(t,pos,m,speed,s%9===4?.3:1,s>20?.2:1,hull);
  wake.pack(f);
  rows.push(...f.subarray(WAKE_OFFSET,WAKE_OFFSET+WAKE_FLOATS),wake.spraying?1:0,wake.active?1:0);
}
put('wake.f32',new Float32Array(rows));note('wake.floats',WAKE_FLOATS);note('wake.steps',40);

// 2. curlTiles (on the src shore bake the port uses), selectCurlRange, foldIndices.
const {islandHeight}=await import(pathToFileURL(path.join(ROOT,'src/scene/islandHeight.js')).href);
const {heroRock}=await import(pathToFileURL(path.join(ROOT,'src/scene/terrain.js')).href);
const shoreMap=await import(pathToFileURL(path.join(ROOT,'src/water/shoreMap.js')).href);
const map=shoreMap.bakeShoreMapCpu(islandHeight,1800,512,shoreMap.rockDome(heroRock));
const shore={size:512,extent:1800,data:map.data,travelData:map.travelData};
const text=fs.readFileSync(path.join(tmp,'tree/src/water/OceanSurface.js'),'utf8');
const curlTiles=new Function('return '+grab(text,'(function curlTiles(').slice(1))();
const foldIndices=new Function('return '+grab(text,'(function foldIndices(').slice(1))();
const selectCurlRange=new Function('return '+grab(text,'function curlRange('))();
const tiles=curlTiles(shore);
put('curl.tiles.f32',tiles.bounds);note('curl.tiles.len',tiles.bounds.length);note('curl.tiles.radius',tiles.radius);
note('curl.tiles.fnv',fnv(tiles.bounds));
const idx=foldIndices(384,10);note('curl.fold.len',idx.length);note('curl.fold.fnv',fnv(idx));
const ranges=[];
for(const [eye,fwd,time] of [[[16,2,150],[0,0,1],12.3],[[0,4,190],[0,-.2,-.98],100.7],[[-30,1.5,140],[.6,0,.8],3333.3],
  [[40,8,120],[-.7,-.1,.7],77.7],[[0,30,260],[0,-.5,-.86],5],[[16,2,150],[0,0,-1],2000.05]]){
  for(const amp of [.55,.88]){
    const sheet={};selectCurlRange(sheet,tiles,eye,fwd,time,[amp,30,1,1],8);
    ranges.push(sheet.first,sheet.end);
  }
}
put('curl.ranges.f64',new Float64Array(ranges));

// 3. Spray sampleEmitters (live), on the same shore.
const spray=fs.readFileSync(path.join(tmp,'tree/src/water/Spray.js'),'utf8');
const sampleEmitters=new Function('BREAKER_GRID','return '+grab(spray,'function sampleEmitters('))(32);
const em=sampleEmitters(shore,150000);
note('emit.count',em.count);note('emit.fnv',fnv(em.data));note('emit.sectors',em.sectors.length);
put('emit.sectors.f64',new Float64Array(em.sectors.flatMap(s=>[s.firstInstance,s.count,...s.aabb])));
fs.writeFileSync(path.join(out,'manifest.txt'),manifest.join('\n')+'\n');
console.log('fixtures',out,manifest.length);
