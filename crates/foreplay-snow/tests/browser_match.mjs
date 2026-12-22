// Plays a fixed two-second session on the browser version's snow core and prints what it holds after
// each act. `node browser_match.mjs path/to/core_wasm.js > browser_match.txt`; browser_match.rs plays the
// same session natively and must land on the same bits.
const { default: b64 } = await import(process.argv[2]);
const S = (await WebAssembly.instantiate(Uint8Array.from(atob(b64), c => c.charCodeAt(0)), {})).instance.exports;
const u32 = (p, n) => new Uint32Array(S.memory.buffer, p, n), f32 = (p, n) => new Float32Array(S.memory.buffer, p, n);
const fold = (h, a) => { for (const x of a) h = Math.imul(h ^ x, 16777619) >>> 0; return h; };
const state = act => {
  let h = 2166136261;
  for (let t = 0; t < 4096; t++) h = fold(h, u32(S.pack_tile(t), 32 * 32 * 4));
  let m = fold(2166136261, u32(S.mpm_ptr(), S.mpm_len() * 8));
  S.snow_ledger();
  const kg = [...u32(S.out_ptr(), 8)].map(x => x.toString(16)).join(' ');
  let l = 0; for (let k = 0; k < 10; k++) l += S.lumps_len(k);
  console.log(`${act} ground ${h.toString(16)} flow ${S.mpm_len()} ${m.toString(16)} loose ${l} ${S.grains_len()} ${S.mist_len()} kg ${kg}`);
};
const run = n => { for (let i = 0; i < n; i++) S.snow_step(1 / 60, 4); };
S.snow_reset(-3); state('fresh');
for (let i = 0; i < 12; i++) S.stamp_foot(-3 + i * 0.35, 6 + (i % 2) * 0.2, 1.4, 0.31, 0.115, 45, i);
run(10); state('walk');
const y = S.surf(2, 5), b = S.mpm_wake(2, y, 5, 0.028);
S.mpm_scoop(b, 2, y, 5, 0.16, 0.12, 0.14, 0.3, 0.4, 2.2, -0.3); run(12); state('scoop');
S.caps_clear(); S.cap(1.9, y + 0.05, 5, 2.1, y + 0.05, 5, 0.05, 0.2, 0.9, 0, 0.6); run(6); S.caps_clear();
const kg = S.mpm_take(2, y + 0.1, 5, 0.14, 0.5); S.ball_clear(0, 0.006);
S.blob(0, 0, 0, 0.042, 0.036, 0.04, 0, 0, 0, 1, 0.8, 0.3, 3); S.ball_add(0, 0.014, kg);
S.blob(0.02, 0.012, 0, 0.034, 0.028, 0.03, 0.1, 0.2, 0, 0.97, 0.7, 0.3, 5); S.ball_add(0, 0.014, 0.05);
for (let k = 0; k < 8; k++) S.ball_pat(0, Math.fround(1 - k * 0.25), 0.3, Math.fround(k * 0.2 - 0.7), 0.6, 0.2);
S.ball_mesh(0, 0);
console.log(`ball ${fold(2166136261, u32(S.ball_v(0), S.ball_vn(0) * 8)).toString(16)} ${S.ball_vn(0)}`); run(1); state('pack');
S.burst(0, y + 1.4, 5, 6, -2, 1, S.ball_take(0), 0.05, 1.5, 380, -1, 0, 0); run(8); state('burst');
for (let j = 0; j < 4; j++) for (let i = 0; i < 5; i++) { S.blob(i * 0.24 - 2, S.surf(-1.5, 2) + j * 0.2, 2, 0.2, 0.17, 0.17, 0, 0, 0, 1, 0.3, 0, i + j * 7); S.world_add(0.08, -1); }
S.world_blast(-1.5, S.surf(-1.5, 2) + 0.4, 2.1, 0.16, 0, 0, -9, 0, 0, 1); run(30); state('wall');
S.plough(1, 3, 1.1, 3.05, 0.2, S.surf(1, 3) - 0.1, 0.5, 0.3, 1, 1 / 60); S.press(0, 3, 0.2, 60, 0.7);
S.deposit(-1, 7, 5, 0.1, 0.1, 0, 200, 1, 0.5); run(60); state('settle');
