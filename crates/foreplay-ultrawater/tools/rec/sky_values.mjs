// Prints the CPU sky values the Rust unit tests hardcode (atmosphere.rs, sky.rs).
// Usage: ULTRA_WATER_SRC=<checkout> node tools/rec/sky_values.mjs
const UW = (process.env.ULTRA_WATER_SRC ?? '../../../../ext/gelatin-ultra-water-native') + '/src/';
const a = await import(UW + 'scene/atmosphere.js');
const p = { elevation: 3.5, azimuth: 205, turbidity: 1.8, rayleigh: 1, cloudCoverage: 0.38, sunIntensity: 9 };
const c = a.atmosphereCoefficients(p);
console.log(JSON.stringify(c));
for (const [h, mu] of [[0.01, 1], [0.01, 0.06104853953485691], [0.01, 0], [1.3 + 1.85*0.5, 0.3], [5, -0.2]]) console.log(h, mu, JSON.stringify(a.transmittance(c, h, mu)));
// _writeSun via a fake device
globalThis.GPUBufferUsage = { UNIFORM: 64, COPY_DST: 8 };
const { SkySystem } = await import(UW + 'scene/sky.js');
for (const q of [[70, 150, 0.38, 1.8, 1, 9], [3.5, 205, 0.38, 1.8, 1, 9], [-1, 90, 0.2, 3, 1.2, 12], [24, 116, 0.32, 1.8, 1, 9]]) {
  let f;
  const self = { _atmoF32: new Float32Array(20), device: { queue: { writeBuffer: (b, o, d) => { f = Array.from(d); } } } };
  const sd = [], sc = [];
  const pp = { elevation: q[0], azimuth: q[1], cloudCoverage: q[2], turbidity: q[3], rayleigh: q[4], sunIntensity: q[5] };
  SkySystem.prototype._writeSun.call(self, pp, sd, sc);
  console.log(JSON.stringify(q), JSON.stringify(sd), JSON.stringify(sc), JSON.stringify(f));
}
