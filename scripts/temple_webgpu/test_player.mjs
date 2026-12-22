// Run with node scripts/temple_webgpu/test_player.mjs CAPTURE
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {join} from "node:path";
import {newWalker, stepWalk} from "./play.mjs";

const load = name => new Int32Array(Uint8Array.from(readFileSync(join(process.argv[2], name))).buffer);
const course = load("walk.bin"), expected = load("walk.expected");
assert.equal(expected.length, 8000);
const state = newWalker(course);
for (let tick = 0; tick < 1000; tick++) {
    stepWalk(course, state, course[1048 + tick]);
    assert.deepEqual(state, expected.subarray(tick * 8, tick * 8 + 8), "tick " + (tick + 1));
}
assert(state.subarray(4).every(n => n > 0));
console.log("1,000 movement ticks match. Final state", Array.from(state));
