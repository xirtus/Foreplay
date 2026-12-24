// The sand is worked out here, so that the picture never waits for it.
import init, { Keeper } from './giza.js';
let keeper;
onmessage = async ({ data }) => {
  try {
    if (data.file) { await init(); keeper = new Keeper(new Uint8Array(data.file)); }
    const from = performance.now();
    if (data.year !== undefined) keeper.go(data.year);
    for (let k = 0; k < (data.steps ?? 0); k++) keeper.storm(data.more);
    const surface = keeper.show(...data.light);
    const out = { round: data.round, surface, state: keeper.state(), flow: keeper.flow(), under: keeper.under(), took: performance.now() - from };
    postMessage(out, [out.surface.buffer, out.state.buffer, out.flow.buffer]);
  } catch (e) { postMessage({ error: String(e?.message ?? e) }); }
};
