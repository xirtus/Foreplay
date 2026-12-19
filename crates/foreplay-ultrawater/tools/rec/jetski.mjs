// Dumps upstream CPU outputs of the jet ski / floater systems (worker uw2-jetski) as
// parity fixtures for tests/jetski.rs: floater meshes, JetPilot / Floaters
// trajectories (with a scripted fake WaterQuery), camera tracks, navigation
// input mapping, spray emitters, caustic grids and marine snow seeds.
// Usage: ULTRA_WATER_SRC=/abs/path/gelatin-ultra-water-native node tools/rec/jetski.mjs <fixture dir>
// Little-endian raw arrays + manifest.txt (`name = value`), as tools/rec/shore.mjs.
import fs from 'node:fs';
import path from 'node:path';
import { createRecorder } from './recorder.mjs';

const UW = (process.env.ULTRA_WATER_SRC ?? '../../../../ext/gelatin-ultra-water-native') + '/src/';
const out = path.resolve(process.argv[2] ?? 'tests/fixtures/uw2-jetski');
fs.mkdirSync(out, { recursive: true });
const manifest = [];
const put = (name, arr) => fs.writeFileSync(path.join(out, name), Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength));
const note = (k, v) => manifest.push(`${k} = ${v}`);
const fnv = (arr) => {
  const b = new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength);
  let h = 0xcbf29ce484222325n;
  for (let i = 0; i < b.length; i++) { h ^= BigInt(b[i]); h = (h * 0x100000001b3n) & 0xffffffffffffffffn; }
  return h.toString(16).padStart(16, '0');
};
const big = (name, arr, stride) => {
  const s = new Float32Array(Math.ceil(arr.length / stride));
  for (let i = 0, k = 0; i < arr.length; i += stride, k++) s[k] = arr[i];
  put(name + '.f32', s);
  note(name + '.len', arr.length); note(name + '.stride', stride); note(name + '.fnv', fnv(arr));
};

const { FLOATER_KINDS, getFloaterTemplate } = await import(UW + 'scene/floaterMeshes.js');
const { jetSkiGeometry } = await import(UW + 'scene/jetSkiMesh.js');
const { Floaters } = await import(UW + 'scene/floaters.js');
const routes = await import(UW + 'scene/routes.js');
const { mountNavigation } = await import(UW + 'scene/navigation.js');
const { islandHeight, heroRock } = await import(UW + 'scene/islandHeight.js').then(async m => ({ ...m, heroRock: (await import(UW + 'scene/terrain.js')).heroRock }));
const { coveRocks, covePiles } = await import(UW + 'scene/cove.js');

// 1. Meshes.
for (const kind of FLOATER_KINDS) {
  const t = getFloaterTemplate(kind);
  big(`mesh.${kind}.positions`, t.mesh.positions, 97);
  big(`mesh.${kind}.normals`, t.mesh.normals, 97);
  big(`mesh.${kind}.colors`, t.mesh.colors, 97);
  note(`mesh.${kind}.volume`, t.volume); note(`mesh.${kind}.density`, t.density);
  note(`mesh.${kind}.rough`, t.rough); note(`mesh.${kind}.metal`, t.metal); note(`mesh.${kind}.cellHeight`, t.cellHeight);
  note(`mesh.${kind}.size`, t.size.join(' ')); note(`mesh.${kind}.center`, t.center.join(' '));
  note(`mesh.${kind}.samples`, t.samples.flat().join(' '));
  if (kind === 'jetski') { note('mesh.jetski.riderVertex', t.mesh.riderVertex); note('mesh.jetski.helmetVertex', t.mesh.helmetVertex); }
}
{
  const g = jetSkiGeometry();
  note('jetski.raw.colors.fnv', fnv(g.colors)); note('jetski.raw.positions.fnv', fnv(g.positions));
}

// 2. Physics with a scripted water probe. One frame of latency, as the
// readback ring delivers at best: results computed from the points staged
// on the previous frame, at that frame's time.
const wave = (x, z, t) => [
  0.35 * Math.sin(0.21 * x + 1.3 * t) + 0.2 * Math.cos(0.17 * z - 0.9 * t),
  0.08 * Math.sin(0.13 * z + 0.7 * t),
  0.06 * Math.cos(0.11 * x - 0.5 * t),
];
function fakeQuery() {
  return { result: new Float32Array(2048), resultCount: 0, resultTag: -1, resultTime: 0, staged: null };
}
function poll(q) {
  const s = q.staged;
  if (!s) return;
  for (let k = 0; k < s.count; k++) {
    const [h, dx, dz] = wave(s.pts[2 * k], s.pts[2 * k + 1], s.time);
    q.result[4 * k] = h; q.result[4 * k + 1] = dx; q.result[4 * k + 2] = dz; q.result[4 * k + 3] = 1;
  }
  q.resultCount = s.count; q.resultTag = s.tag; q.resultTime = s.time;
}
function run(name, frames, setup, script, dtOf = () => 1 / 60) {
  const floaters = new Floaters({ heightAt: islandHeight });
  floaters.clear();
  const ctx = setup(floaters);
  const q = fakeQuery();
  const rows = [];
  const poses = [];
  let elapsed = 0;
  for (let f = 0; f < frames; f++) {
    const dt = dtOf(f);
    elapsed += dt;
    script?.(f, ctx);
    poll(q);
    floaters.ingest(q, 1);
    floaters.step(dt);
    const pts = floaters.collectPoints([[0, 9, 0]]);
    q.staged = { pts: Float32Array.from(pts.subarray(0, floaters.count * 2)), count: floaters.count, tag: floaters.layout, time: elapsed };
    if (f % 2) continue; // every other frame, f32: keeps the fixture small
    for (const b of floaters.bodies) rows.push(...b.pos, ...b.quat, ...b.vel, ...b.angVel);
    const p = ctx?.pilot;
    if (p) {
      rows.push(p.speed, p.yaw, p.pitch, p.roll, p.heave, p.vy, p.contact, p.waterSpeed, p.throttle, p.angle);
      for (const track of ['Jet ski chase', 'Surf run']) {
        const pose = routes.trackPose(track, elapsed, p, 16 / 9);
        poses.push(...pose.eye, ...pose.target);
        const pose2 = routes.trackPose(track, elapsed, p, 0.5);
        poses.push(...pose2.eye, ...pose2.target);
        const bounds = routes.trackBounds(track, p, 0.6);
        poses.push(...(bounds ?? [NaN, NaN, NaN, NaN]));
      }
    }
    if (f === frames - 2) note(`run.${name}.impacts`, floaters.impacts.map(e => [e.x, e.z, e.t, e.amp, e.size].join(' ')).join(' ; '));
  }
  put(`run.${name}.f32`, new Float32Array(rows));
  if (poses.length) put(`run.${name}.poses.f32`, new Float32Array(poses));
  note(`run.${name}.frames`, frames);
}
run('chase', 1200, fl => ({ pilot: new routes.JetPilot(fl) }));
run('surf', 900, fl => {
  const pilot = new routes.JetPilot(fl, true);
  routes.coveProps(fl);
  return { pilot };
}, (f, { pilot }) => {
  const ev = { 60: ['KeyW', 1], 120: ['KeyA', 1], 200: ['KeyA', 0], 260: ['KeyD', 1], 330: ['KeyD', 0],
    400: ['KeyS', 1], 500: ['KeyS', 0], 520: ['KeyA', 1], 700: ['KeyA', 0], 720: ['KeyW', 0] }[f];
  if (ev) pilot.steer(ev[0], !!ev[1]);
}, f => (f % 7 === 0 ? 1 / 30 : 1 / 60));
run('flotsam', 600, fl => { fl.spawn([0, 9, 300], [1, -0.2, 0.3]); return {}; });

// 3. Fixed-time tracks, waterline, surf rock eye.
{
  const rows = [];
  for (const name of ['Falls sweep', 'Beach walk', 'Pier dive']) {
    for (let t = 0; t < 80; t += 0.37) {
      const p = routes.trackPose(name, t, null);
      rows.push(...p.eye, ...p.target);
    }
    const b = routes.trackBounds(name, null);
    rows.push(...(b ?? [NaN, NaN, NaN, NaN]));
  }
  put('tracks.f64', new Float64Array(rows));
  const wl = [];
  let s = { submerged: false, droplets: 0 };
  for (let i = 0; i < 400; i++) {
    const delta = 0.9 * Math.sin(i * 0.05) - 0.1;
    s = routes.waterlineState(s, delta, 1 / 60, {});
    wl.push(s.submerged ? 1 : 0, s.droplets);
  }
  put('waterline.f64', new Float64Array(wl));
  note('surfRockEye', routes.surfRockEye(heroRock).join(' '));
}

// 4. Navigation: key and stick input mapping onto a pilot, and free-camera travel.
{
  const listeners = new Map();
  const target = () => ({ addEventListener(type, h) { listeners.set(type, h); } });
  const win = target(), doc = target();
  doc.defaultView = win;
  doc.createElement = () => ({ style: {}, setAttribute() {}, append() {}, addEventListener() {} });
  const canvas = { ownerDocument: doc };
  const controls = { target: [1, 2, 3], desiredTarget: [1, 2, 3], yaw: 0.7, pitch: 0.4, distance: 20, reducedMotion: false };
  const floaters = new Floaters({ heightAt: islandHeight });
  const pilot = new routes.JetPilot(floaters);
  let tracking = true, log = [];
  const nav = mountNavigation({ controls, canvas, mobile: false, freeCamera: () => log.push('free'), disabled: () => false,
    getPilot: () => (tracking ? pilot : null), stopTour: () => log.push('stop') });
  const key = (type, code, shift = false) => listeners.get(type)({ code, shiftKey: shift, preventDefault() {}, repeat: false, target: null });
  const rows = [];
  const snap = () => {
    rows.push(...['KeyW', 'KeyA', 'KeyS', 'KeyD'].map(k => Number(pilot.keys.has(k))), Number(pilot.manual),
      ...controls.target, ...controls.desiredTarget, log.length);
  };
  const script = [
    ['keydown', 'KeyW'], ['keydown', 'KeyA'], ['step', 1 / 60], ['keyup', 'KeyW'], ['step', 1 / 60],
    ['keyup', 'KeyA'], ['untrack'], ['keydown', 'KeyD', true], ['step', 1 / 60], ['step', 1 / 30], ['keydown', 'KeyW', true],
    ['step', 1 / 60], ['keyup', 'KeyD'], ['step', 0.1], ['keyup', 'KeyW'], ['step', 1 / 60], ['step', 0.5], ['track'],
    ['keydown', 'KeyS'], ['step', 1 / 60], ['keyup', 'KeyS'], ['step', 1 / 60],
  ];
  for (const [op, a, b] of script) {
    if (op === 'step') nav.step(a);
    else if (op === 'untrack') tracking = false;
    else if (op === 'track') tracking = true;
    else key(op, a, b);
    snap();
  }
  put('nav.f64', new Float64Array(rows));
  note('nav.log', log.join(' '));
}

// 5. Spray emitters (breaker sectors + rock emitters) through the recorder.
{
  const shoreMap = await import(UW + 'water/shoreMap.js');
  const map = shoreMap.bakeShoreMapCpu(islandHeight, 1800, 512, shoreMap.rockDome(heroRock));
  const r = createRecorder();
  const d = r.device;
  const view = label => d.createTexture({ label, size: [1, 1, 1], format: 'rgba16float' }).createView();
  const ocean = { dispViews: [view('disp0'), view('disp1')], parity: 0 };
  const shore = { ...map, texture: view('shore'), travel: view('travel'), surf: view('surf'), history: view('history'), rockField: view('rockField') };
  const samplers = { linRep: d.createSampler({}), linClamp: d.createSampler({}) };
  const rocks = [...coveRocks, ...covePiles, { x: heroRock.x, z: heroRock.z, r: 8.5, hero: true }];
  const { Spray } = await import(UW + 'water/Spray.js');
  const spray = new Spray(d, d.createBuffer({ size: 2128 }), ocean, shore, { cube: view('sky') }, null, samplers, rocks);
  const [em, rock] = r.uploads;
  note('spray.emit.fnv', fnv(em.bytes)); note('spray.emit.bytes', em.bytes.length);
  note('spray.rock.fnv', fnv(rock.bytes)); note('spray.rock.bytes', rock.bytes.length);
  note('spray.breakerCount', spray.breakerCount); note('spray.rockCount', spray.rockCount);
  note('spray.breakerSectors', spray.breakerSectors.map(s => [s.firstInstance, s.count, ...s.aabb].join(' ')).join(' ; '));
  note('spray.rockSectors', spray.rockSectors.map(s => [s.firstInstance, s.count, ...s.aabb].join(' ')).join(' ; '));
  put('spray.emit.head.f32', new Float32Array(em.bytes.buffer, em.bytes.byteOffset, 256));
}

// 6. Caustic grids and marine snow seeds.
{
  const { buildCausticGrid, CAUSTIC_SLICES } = await import(UW + 'water/Caustics.js');
  for (const s of CAUSTIC_SLICES) {
    const g = buildCausticGrid(s);
    note(`caustics.${s.cells}.verts.fnv`, fnv(g.verts)); note(`caustics.${s.cells}.indices.fnv`, fnv(g.indices));
    note(`caustics.${s.cells}.lod`, g.lod); note(`caustics.${s.cells}.count`, g.indices.length);
  }
  const r = createRecorder();
  const { MarineSnow } = await import(UW + 'water/MarineSnow.js');
  new MarineSnow(r.device, r.device.createBuffer({ size: 2128 }));
  note('snow.seeds.fnv', fnv(r.uploads[0].bytes));
}

// 7. sRGB decode as floaterMeshes.js / jetSkiMesh.js compute it.
{
  const t = new Float64Array(256);
  for (let i = 0; i < 256; i++) { const c = i / 255; t[i] = c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; }
  put('srgb.f64', t);
}
fs.writeFileSync(path.join(out, 'manifest.txt'), manifest.join('\n') + '\n');
console.log('wrote', out, manifest.length, 'entries');
