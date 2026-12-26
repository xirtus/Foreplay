# foreplay-sand

A wet sand shoreline. Live shallow-water waves run up a beach that soaks, drains,
takes prints, can be dug, squeezed, dripped and built with, and is washed away again.
One mass ledger covers the ground, the flowing and loose sand, what is built and what
the waves carry off.

```sh
cargo run --release -p foreplay-sand --features app --bin shoreline
```

It opens on eight filmed scenes, each a script that works the live beach, so no two
runs are alike. "Play on the beach" (or `--play`) puts you on it with seven tools, and
"Hold the tide" (`--game`) gives you two and a half minutes to build before the sea
comes for your flag.

| Key | Does |
| --- | --- |
| WASD, Shift, Space, Q | walk, run, jump, crouch |
| 1 to 7 | hands, spade, bucket, drip, big ball, shovel, fort |
| Right mouse or R | scoop, fill the bucket, start a big ball, lay a spade's or shovel's load down |
| Left mouse or E | throw, cut and toss, turn the bucket out, drip, set the ball down, mark out and lay the fort |
| F, N, G, B | pack the handful, set it down, smooth, cut an arch |
| Enter | let the tide in |
| V, C, I | camera, moisture and flow views, frame times |
| M, T, P | sound, half speed, pause |
| Tab, Esc | settings, menu |

More options:

```sh
shoreline --scene drip           # walk swash hands hole three castle drip tide
shoreline --look sharp           # fastest light balanced sharp best finest; otherwise timed at the start
shoreline --shots out            # no window: pictures of the scenes, --frames 60,300 picks the moments
shoreline --play --shots out     # no window: pictures of every tool at work, --panels adds the menus
shoreline --bench --scene castle # no window: times sand and picture apart
shoreline --size 1280x720 --quiet
```

The picture is timed while the beach loads and one of six looks is chosen. After that it
steps down only when the graphics card has been late for several seconds, and up only
between scenes. No look changes the size of a grain or a piece, only how well it is
resolved.

## Small grains

The solver moves pieces of sand about a centimetre wide. The picture never shows them:
`iguazu::Grist` puts up to a thousand grains of half a millimetre in place of each, on the
graphics card, lit as the same sand the ground is made of. Falling sand and thrown sand now
cast shadows too. How many grains there may be at once depends on the look (60,000 to two
million); when there is not room for all, or they are far away, they get fewer and larger.

```sh
cargo run --release -p foreplay-sand --features app --example pour -- target/pour 45,120,170
```

![The same pour before and after](../../docs/design/foreplay-sand-evidence/small-grains.jpg)

## Clods that break and pile up

Clods lean on each other, grip, roll and go to sleep (`foreplay_lattice::pile`), and one blow
breaks them into big pieces, crumbs and grains at once, by size laws measured on real rubble
(`foreplay_lattice::shatter`, which names its sources). Barely damp sand crumbles, damp sand
breaks into clods, soaked sand slumps. Drip castles have their own slurry and are not touched by
this. The browser version keeps its own rules (`Debris::as_in_browser`).

```sh
cargo run --release -p foreplay-sand --features app --example pour -- target/clods 30,120 1280 720 clods
```

![Before; the moment after they land; at rest](../../docs/design/foreplay-sand-evidence/clods.jpg)

## Layers

| Feature | Adds | Needs |
| --- | --- | --- |
| none | `Field` (ground and moisture), `Water` (waves and water table), `Bubble` (MLS-MPM), `Debris`, `World` (walls and drips), `Shore` over all of them | `libm` |
| `render` | `Renderer` and the `Scene` it draws | wgpu |
| `play` | hands, a body, tools, the tide game, the filmed scenes; runs without a graphics card | render |
| `app` | the `shoreline` window, its panels and its synthesised sound | winit, egui, cpal |

Without features nothing here knows about an engine or a graphics card.

## Checked

- `tests/browser_match.rs`: waves, steps, a scoop, packing, walls, drips, a spade and a
  tide against numbers recorded from the browser version's own WebAssembly, bit for bit
  (`browser_match.mjs` records them). `Field::as_in_browser` keeps its one known flaw
  for this: square edges in the pale ring round a foot.
  Walls and the lump in hand use the lumps and balls shared with the snow
  (`foreplay-lattice`), which round differently in the last bits: for them, and for the
  ground after walls fall, every stage's cells, volume and mass stay within 0.1 % of the
  browser's (`browser_amounts.txt`).
- Unit tests: mass books, angle of repose, cohesion, prints, holes that fill, notches and
  falls, spires, and columns of dry, damp and drowned sand.
- Every scene to its end, every tool, and the game, without a picture. In play no sand
  goes missing. The scenes conjure whole castles between two cuts, which leaves up to
  1.3 % of such a castle unbooked.
- Every shader translates to Apple's shading language.
- The window was driven with keys and mouse on a virtual display.
- [Pictures beside the browser version](../../docs/design/foreplay-sand-evidence/browser-vs-native.jpg),
  from a software renderer. Not yet run on a real graphics card.
