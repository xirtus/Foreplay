// Camera oracle for app::views (uw2-host): composeView (composition.js),
// trackPose (routes.js) at t = 0 and the island coast search main.js uses.
// Usage: ULTRA_WATER_SRC=<checkout> node tools/rec/host_views.mjs > tests/fixtures/uw2-host/views.txt
// One record per line: kind, name, numbers (JS number repr).
const UW = (process.env.ULTRA_WATER_SRC ?? '../../../../ext/gelatin-ultra-water-native') + '/src/';
const { composeView } = await import(UW + 'scene/composition.js');
const routes = await import(UW + 'scene/routes.js');
const { islandHeight } = await import(UW + 'scene/islandHeight.js');
const out = { compose: [], tracks: [], coast: [], surfRockEye: null };
for (const name of ['River', 'Waterfall', 'Headwaters']) {
  for (const aspect of [16 / 9, 1, 9 / 16]) {
    for (const progress of [0, .5, 1]) out.compose.push({ name, aspect, progress, ...composeView(name, aspect, progress) });
  }
}
// main.js coast(bearingDeg)
function coast(bearingDeg) {
  const a = (bearingDeg * Math.PI) / 180;
  let r = 100;
  while (r < 800 && islandHeight(Math.cos(a) * r, Math.sin(a) * r) > 0) r += 2;
  return [Math.cos(a) * r, Math.sin(a) * r];
}
for (const b of [-205, -120, -40, 0, 37, 90, 151, 270]) out.coast.push({ bearing: b, xz: coast(b) });
// A pilot as JetPilot's constructor leaves it (time 0, no heave).
function pilot(surf) {
  const radius = surf ? 27 : 49, angle = surf ? -1.1 : -.13, centerZ = surf ? 197 : 440;
  return { surf, radius, centerZ, manual: false, time: 0, heave: 0, yaw: Math.PI / 2 - angle,
    body: { pos: [radius * Math.sin(angle), 0, centerZ - radius * Math.cos(angle)] } };
}
for (const name of ['Beach walk', 'Pier dive', 'Jet ski chase', 'Surf run', 'Falls sweep']) {
  const p = name === 'Jet ski chase' ? pilot(false) : name === 'Surf run' ? pilot(true) : null;
  out.tracks.push({ name, aspect: 16 / 9, ...routes.trackPose(name, 0, p, 16 / 9) });
}
// terrain.js heroRock (same search as island_height::hero_rock)
const a = (-15 * Math.PI) / 180;
let r = 100;
while (r < 900 && islandHeight(Math.cos(a) * r, Math.sin(a) * r) > -2.5) r += 1;
const hero = { x: Math.cos(a) * r, z: Math.sin(a) * r };
out.surfRockEye = { rock: hero, eye: routes.surfRockEye(hero) };
out.waterline = [];
let s = { submerged: false, droplets: 0 };
for (const d of [1, -.3, -.1, .1, .2, .5, .5]) { s = routes.waterlineState(s, d, 1 / 60, {}); out.waterline.push({ delta: d, ...s }); }
const lines = [];
for (const c of out.compose) lines.push(['compose', c.name, c.aspect, c.progress, ...c.eye, ...c.target].join(' '));
for (const c of out.tracks) lines.push(['track', c.name.replace(/ /g, '_'), c.aspect, ...c.eye, ...c.target].join(' '));
for (const c of out.coast) lines.push(['coast', c.bearing, ...c.xz].join(' '));
lines.push(['surfrock', out.surfRockEye.rock.x, out.surfRockEye.rock.z, ...out.surfRockEye.eye].join(' '));
for (const w of out.waterline) lines.push(['waterline', w.delta, w.submerged ? 1 : 0, w.droplets].join(' '));
console.log(lines.join('\n'));
