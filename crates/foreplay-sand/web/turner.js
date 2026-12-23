// The dunes turn here, so that the picture never waits for them.
import init, { Turner } from './sandways.js';
let mill;
onmessage = async ({ data }) => {
  try {
    if (data.file) { await init(); mill = new Turner(new Uint8Array(data.file)); }
    const from = performance.now();
    mill.turn(data.x, data.z, data.near, data.wall?.[0] ?? 0, new Float32Array(data.wall?.slice(1) ?? []), new Float32Array(data.digs ?? []), new Float32Array(data.spring ?? []));
    const out = { sand: mill.sand(), still: mill.still(), slid: mill.slid(), state: mill.state(), flow: mill.flow(), took: performance.now() - from };
    postMessage(out, [out.sand.buffer, out.still.buffer, out.slid.buffer, out.state.buffer, out.flow.buffer]);
  } catch (e) { postMessage({ error: String(e?.message ?? e) }); }
};
