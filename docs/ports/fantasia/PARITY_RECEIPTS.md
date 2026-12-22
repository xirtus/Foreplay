# Boughward source scale and visual parity receipts

The browser reference here is the standalone Fantasia checkout at `j3games` base `ba25512cb7a25211ab4edc12ba1f55d36122c7bc`. This is the Boughward district’s local plan. Larger Elderwood regions use separate vertical scales. Use the archived street and porch views as framing references and the source numbers below as constraints on a faithful native district. [Boughward planner](../../../../../j3games/fantasia/src/boughward-plan.js) · [Browser street](../../../../../j3games/fantasia/docs/runtime-proof/boughward-oss.png) · [Browser porch](../../../../../j3games/fantasia/docs/evidence/2026-10-15-branch-homes/redwood-home-porch.png)

A live Chromium 160 capture verified both the first-person arrival and the original overview with Apple Metal WebGPU, meadow lighting at 11.5 hours, and zero page, console or asset errors. The arrival eye was `(35.390906, 705.460907, -623.951267)` with forward `(-0.015157, 0, -0.999885)` and vertical FOV `68.425405°`. The 1280 × 800 screenshot contains a 1050 × 656 internal render at the original high setting. `oracle.json` records this distinction together with both poses and the source seed. Use the capture helper with the running original URL and the original project containing Playwright. [Original browser capture helper](../../../scripts/verify_fantasia_oracle.mjs)

| Source feature | Seed 0 | Seed 1337 |
| --- | --- | --- |
| Trees, streets and homes | 8 trees, 40 streets, 79 homes | 8 trees, 40 streets, 79 homes |
| Bridge centerlines and total branch routes | 44 bridges, 38 intertree, 203 total routes | 44 bridges, 36 intertree, 202 total routes |
| Tree height and finished floor altitude | 1,066.89–1,157.06 m trees, 559.24–785.94 m home floors | 1,066.52–1,154.59 m trees, 564.67–783.50 m home floors |
| Street length | 68.40–104.91 m, median 87.20 m | 72.82–100.84 m, median 86.76 m |
| Arrival crossing | `boughward:bridge:3:12`, 125.68 m, radius 3.80–4.49 m | `boughward:bridge:3:33`, 96.43 m, radius 3.80–4.49 m |
| Arrival centerline bend and player altitude | 11.26 m maximum deviation from the same normalized arc-progress point on the endpoint chord, 703.72 m spawn altitude | 11.11 m deviation, 722.62 m spawn altitude |

## Match the shapes and their contacts together

- **Redwood structure and foliage.** Each tree leans with height and extends five heavy outward streets plus secondary leafy spurs. Primary street radii taper through 8, 6.2, 4.9, 4.2, 2.8 and 0.09 m samples. Grafted crossings use a 3.8→4.5→3.8 m radius profile, continuous curves, and fitted endpoints. Match the visible tip taper, fork attachment, bark relief, foliage spray direction and density at a contact-level camera. Reserve the open view and reach around the streets before growing neighboring crowns. [Boughward planner](../../../../../j3games/fantasia/src/boughward-plan.js) · [Render and plant attachment](../../../../../j3games/fantasia/src/boughward.js)
- **A walkable cross-section.** The browser samples its Catmull–Rom centerline by arc length, transports a cross-section frame, and renders and projects contacts from the same radii. Nearby branch contacts blend to the union surface with a 0.6 m seam band and 0.045 m contact lift. Start by serving one shared axis, taper and frame from the native Flora route cook. Measure shell-to-support separation at the top, side, underside and a fork. Decorative bark relief should stay bounded around the support. [Branch surfaces and projected contacts](../../../../../j3games/fantasia/src/branch-surfaces.js)
- **Vines follow the bark.** Two 0.24 m edge strands follow the branch frame, with three thinner strands around the sides and underside at 0.085–0.175 m radius. Leaves attach along the same lines. Individual trunks also carry seven distinct loose ivy helices at 0.55 m tube radius. Preserve the separation between rooted climbing ivy and traversable vine lines. Sweep the character against the sampled rail face at its visible radius. [Boughward vine dress and rails](../../../../../j3games/fantasia/src/boughward.js) · [Rail contact construction](../../../../../j3games/fantasia/src/vine-grind.js)
- **Repeat the village from one recognizable family.** Houses attach to side forks and leave the through-branch open. The settlement uses kits with 6.5, 10 and 19 m radii and 6, 12 and 14 m wall heights, 12 bowed wall panels, flush door thresholds, and layered foliage roofs. Boughward home decks use a 10.8 m radius pad, 1.05 m edge rails, and a braided cradle under each house. Compare simple-size houses first. Match the camera’s view from a curving approach to the amber windows, covered threshold and inhabited room. [Hut geometry](../../../../../j3games/fantasia/src/canopy-cities.js#L40) · [Layered roofs](../../../../../j3games/fantasia/src/redwood-roofs.js) · [Architecture study](../../design/fantasia-procedural-architecture-report.md)

The native pilot has two furnished houses, one windway and one freestanding helical rideable vine. Its playable bough runs **18.21 m** through 26 shared render/contact samples, with a 17.87 m endpoint chord, **1.59 m** sideways bend and 1.6 m nominal radius. The bend scales from the seed-0 arrival ratio of 11.26 m to 125.68 m. The original arrival is still **6.9 times as long** and more than twice as thick. The vine renderer and swept grind share the sampled centerline and radius, with the feet offset by 0.04 m above that surface. The ellipse-based floor support and doorway shims follow the native house geometry. Source-scale crossings, joining limbs, attached vine transfers, spanning foliage, multiple altitude layers, and matched native/browser camera pairs remain parity work. [Native traversal](../../../crates/foreplay-player/src/bin/fantasia/traversal.rs) · [Native geometry](../../../crates/foreplay-player/src/bin/fantasia/environment.rs) · [Port plan](README.md)

## Reproduce the source measurements

This reads the source planners in a temporary directory with Three.js 0.186.1. It leaves the game checkout alone. Replace the two paths if using a different workspace.

```sh
fantasia_source=/Users/xmacbookm5/Projects/j3games/fantasia
fantasia_three=/Users/xmacbookm5/Projects/j3games/planecrash2/node_modules/three
fantasia_receipt=$(mktemp -d -t fantasia-parity)
mkdir "$fantasia_receipt/src" "$fantasia_receipt/node_modules"
cp "$fantasia_source"/src/{boughward-plan,branch-surfaces,forest-seed,skyweave-plan}.js "$fantasia_receipt/src/"
ln -s "$fantasia_three" "$fantasia_receipt/node_modules/three"
printf '{"type":"module"}\n' > "$fantasia_receipt/package.json"
cd "$fantasia_receipt"
node --input-type=module - <<'JS'
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { planBoughward } from './src/boughward-plan.js';

assert.equal(JSON.parse(readFileSync('node_modules/three/package.json')).version, '0.186.1');
const round = value => Number(value.toFixed(2));
const extent = values => [Math.min(...values), Math.max(...values)].map(round);
for (const seed of [0, 1337]) {
  const plan = planBoughward({ seed });
  const lengths = plan.streets.map(route => route.length).sort((a, b) => a - b);
  const { frames, id, length } = plan.arrival;
  const first = frames[0].center;
  const last = frames.at(-1).center;
  const bend = Math.max(...frames.map(({ center }, index) =>
    center.distanceTo(first.clone().lerp(last, index / (frames.length - 1)))));
  console.log(JSON.stringify({
    seed, trees: plan.trees.length, streets: lengths.length, homes: plan.homes.length,
    bridges: plan.bridges.length, intertree: plan.bridges.filter(bridge => bridge.intertree).length,
    routes: plan.routes.length, treeHeight: extent(plan.trees.map(tree => tree.height)),
    homeElevation: extent(plan.homes.map(home => home.y)), streetLength: extent(lengths),
    streetMedian: round((lengths[19] + lengths[20]) / 2),
    arrival: { id, length: round(length), radius: extent(frames.map(frame => frame.radius)), bend: round(bend) },
    spawnElevation: round(plan.spawn.y),
  }));
}
JS
```

The SHA-256 of the measured `boughward-plan.js` is `76b4029f35f41d7a035aa5d62c39c1e8c88979d9fe9cb74e854f6e2ab9536c4e`. The SHA-256 of `branch-surfaces.js` is `cab3a9211387f2ec7043a48902c8a475b84ee013c703421256e7803f99c82a79`.
