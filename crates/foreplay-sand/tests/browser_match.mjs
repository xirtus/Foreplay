// Records what the page's own WebAssembly computes, for browser_match.rs to compare with.
//   node browser_match.mjs PATH/TO/core_wasm.js > browser_match.txt
import { pathToFileURL } from 'node:url';
const b64 = (await import(pathToFileURL(process.argv[2]))).default;
const { instance } = await WebAssembly.instantiate(Uint8Array.from(atob(b64), c => c.charCodeAt(0)), {});
const S = instance.exports;
let h;
const put = (p, n) => { const a = new Uint32Array(S.memory.buffer, p, n); for (let i = 0; i < n; i++) h = Math.imul(h ^ a[i], 16777619) >>> 0; };
const say = name => {
  const all = []; const part = f => { h = 2166136261; f(); all.push(h.toString(16).padStart(8, '0')); };
  part(() => { for (let t = 0; t < 4096; t++) put(S.pack_tile(t), 4096); });
  part(() => { put(S.sea_a(), 256 * 280 * 4); put(S.sea_b(), 256 * 280 * 4); });
  part(() => { put(S.grains_ptr(), S.grains_len() * 8); put(S.drops_ptr(), S.drops_len() * 8); put(S.mist_ptr(), S.mist_len() * 8); for (let k = 0; k < 10; k++) put(S.lumps_ptr(k), S.lumps_len(k) * 12); });
  part(() => { put(S.mpm_ptr(), S.mpm_len() * 8); for (let k = 0; k < 2; k++) { const n = S.mpm_skin(k); if (n) { put(S.mpm_skin_v(k), S.mpm_skin_vn(k) * 8); put(S.mpm_skin_i(k), n); } } });
  part(() => { for (let k = 0; k < 2; k++) { let id; while ((id = S.world_mesh(k)) >= 0) { put(S.world_v(k), S.world_vn(k) * 8); put(S.world_i(k), S.world_in(k)); } } });
  part(() => { const n = S.ball_mesh(0, 0); put(S.ball_v(0), S.ball_vn(0) * 8); put(S.ball_i(0), n); });
  console.log(name, ...all); };
const go = n => { for (let i = 0; i < n; i++) S.sand_step(1 / 60, 4); };
S.sand_reset(); say('fresh');
S.sea_run(3); go(60); say('waves');
for (let i = 0; i < 8; i++) { S.stamp_foot(-1 + i * .3, 1.5 - i * .3, .7, .26, i & 1 ? 1 : -1, 80, i); S.load_foot(-1 + i * .3, 1.5 - i * .3, .7, .26, 1); go(6); } say('steps');
{ const x = 1, z = 1.5, y = S.surf(x, z), b = S.mpm_wake(x, y, z, .024); S.cap(x - .05, y - .03, z, x + .05, y - .03, z, .02, 0, .5, .5, .02);
  S.mpm_scoop(b, x, y - .02, z, .064, .056, .054, .3, .2, .6, .3); go(12); say('dig'); S.caps_clear(); const kg = S.mpm_take(x, y, z, .08, .3);
  S.ball_clear(0, .0042); S.blob(0, 0, 0, .04, .036, .038, 0, 0, 0, 1, .4, .1, 3); S.ball_add(0, .01, kg); S.ball_pat(0, 0, 1, 0, .5, .35); S.ball_grip(0, -.03, .02, .02, .03, .02, .02, .008); S.ball_scale(0, 1.1); go(30); } say('hand');
S.solid(0, -1, S.surf(-1, 2) - .02, 2, .4, .085, .068, .19, 6, .0022, 11); S.world_solid(.010, -1, .45);
S.solid(1, -.6, S.surf(-.6, 2) - .09, 2, 0, .3, .032, .2, 0, .003, 5); S.world_solid(.010, -1, .45);
S.solid(2, -.6, S.surf(-.6, 2) - .005, 2, 0, .038, .1, .088, 0, 0, 1); S.world_cut(.004); S.world_ball(0, -1, S.surf(-1, 2) + .2, 2, 0, 0, 0, 1, .03, .5); say('walls');
S.ledger_source(.3); for (let i = 0; i < 70; i++) S.splat(-2 + (i % 3) * .003, S.surf(-2, 2.2) + .5, 2.2, .004); say('drips');
S.burst(-2.6, S.surf(-2.6, 1) + .4, 1, 1, .5, 0, .4, .05, .8, .5, 0, 1, 0); S.splash(-2.6, .4, -1, .3, 1, 0, .05, .8, 60, 6); S.sea_pour(0, 2.6, .004); S.carve_quad(.4, 1.9, .2, .1, .06, S.surf(.4, 1.9) - .1, .006); go(40); say('spade');
S.sea_set(.34, 1, 1, 1); go(200); say('tide'); go(400); say('ruin');
