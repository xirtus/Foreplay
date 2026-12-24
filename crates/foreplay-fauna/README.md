# Fauna

Animals for Foreplay, grown from measurements. No models and no animation clips.

- **`Plan`** is an animal on paper: joints, flesh on the bones, coat. `Plan::deer(seed)` and `Plan::buck(seed)` are white-tailed deer, `Plan::horse(seed)` is a riding horse. No two seeds are the same. A horse is bay, chestnut, black, dapple grey or palomino, with its own socks and blaze; `Plan::horse_in(seed, Paint)` takes the colour you choose. `Plan::bear`, `raccoon`, `mouse`, `wolf` and `lynx` walk on paws, the bear and the raccoon flat on their soles.
- **`Plan::grow(cell)`** makes one closed, skinned mesh with colour, hair length and hair direction in every vertex. `cell` is the smallest detail: 0.005 for a close look, 0.02 for a deer across a meadow.
- **`Body::furred(locks)`** puts real fur on it: small pointed locks, long where the coat is long, as plain triangles that move with the bones. 40,000 are plenty for a wolf seen from three metres. Draw both sides.
- **Bones and muscles** are under every skin, laid out from the same plan: `Plan::skeleton(cell)` is the skull, spine, ribs, shoulder blades, hips and legs, and `Body::muscles` are 44 named muscles on each side. They follow Genny's rules: a muscle keeps its volume, so it thickens as it shortens, and it tenses when the leg pushes or swings. `Body::posed` moves the skin over them. The front legs hang in their muscles, as they do in real animals, without a collarbone.
- **`Plan::innards(cell)`** are the organs, great vessels and nerves, each where that kind of animal has them and with its share of the body's weight: a deer has four stomachs, a horse a huge caecum.
- **`condor::grow()`** and **`condor::flight`** are the California condor for a game: some two thousand feathers in their real shape and colour on eleven bones, about 80,000 triangles, drawn from both sides. `wing::Flight::step` lets it circle on rising air, lean into its turn, steer with its tail and beat its wings when it sinks. Its portrait grows from the same plan. Prefer it to `Creature::condor`. Rainline has two (`rainline --capture-wildlife OUT`).
- **`macaw::grow()`** and **`macaw::flight`** are the scarlet macaw in the air: every feather in its shape and colour, red with a golden sheen from below, blue, yellow and scarlet from above, about 51,000 triangles. It rows along with quick, shallow beats, its wings half folding on the way up. Its portraits (`macaw`, `macaw-fly`, `macaw-under`) grow from the same plan; `macaw-muscles` and `macaw-inside` show the muscles, bones, crop, gizzard, vessels and nerves under it.
- **`toucan::grow()`** and **`toucan::flight`** are the keel-billed toucan in the air, about 74,000 triangles: short round wings with open fingers, a burst of quick beats that lifts it, then a glide that lets it sink (`Manner::waves`). Its portraits (`toucan`, `toucan-fly`, `toucan-under`) grow from the same plan; `toucan-muscles` and `toucan-inside` show what is under it, with the bill cut open on its foam of bony struts.
- **`wing`** is the open wing that both share. For another flying bird write its `Arm` (where the joints lie, how deep the wing is), its feathers as `Laid`, and a `Manner` (speed, beats, sweep, fold); the bones, the bending quills, the folding on the upstroke and the steering come with it.
- **`Creature`** is what does not walk on four legs. `condor`, `flamingo`, `hummingbird`, `macaw` and `toucan` carry real feathers: every flight feather has its own bone to hang on, and the wing folds. `sea_lion`, `sea_otter`, `garibaldi`, `leopard_shark`, `bat_ray`, `honey_bee`, `monarch`, `blue_morpho` and `moon_jelly` each have their own anatomy: gills, an oil-filled liver, a shell instead of bones, or no bones at all. They grow, show skeleton, muscles and innards with the same calls, and `Creature::pose(Act, time)` moves them: `Rest`, `Go`, `Rush`, `Glide` or `Hover`.
- **Eyes** are ours, from `foreplay-eyes` (`EyeRecipe::animal`), with the wide pupil of a grazer, lids and lashes. `Body::eyes` says where they are and where they look; a renderer without that crate draws the plain dark balls.
- **`Plan::hollows`** are cut out of the flesh: a horse's nostrils and the line of its mouth, bare and wet inside. Its head has the measures of [twelve real skulls](https://pmc.ncbi.nlm.nih.gov/articles/PMC7341236/table/animals-10-01002-t001).
- **`Walker`** moves it over any ground. Speed and size choose the walk, trot or gallop, and a horse canters between the last two. A hoof on the ground never slides. The leg above it bends through the shoulder blade, elbow, knee and fetlock, or hip, stifle and hock. How the leg shares its swing was learned from real horses with [Rehearsal](../../docs/REHEARSAL.md#four-legged-animals): shoulder and thigh take about half of it in every gait, and a standing knee stays locked.
- **`Intent`** is what it wants: a speed, a turn, what the head does (easy, up, look at something, lips to the ground) and how alarmed it is. Ears and tail show it. Mane and tail stream in the wind of a run.

See one without a graphics card:

```sh
cargo run --release -p foreplay-fauna --example fauna_stills -- deer.png buck walk 8
```

The animal can be `deer`, `buck`, `horse`, `bear`, `raccoon`, `mouse`, `wolf` or `lynx`, then `stand`, `walk`, `trot`, `canter` (horse), `gallop`, `graze` or `alert`, the number of pictures in one stride, and `side`, `front`, `back`, `head`, `eye`, `face`, `profile`, `legs` or `hill`, a seed, and the layer: `skin`, `muscles`, `bones` or `organs`.

For a creature (`condor`, `flamingo`, `hummingbird`, `macaw`, `toucan`, `sealion`, `otter`, `garibaldi`, `shark`, `ray`, `bee`, `monarch`, `morpho`, `jelly`) the act is `rest`, `walk`, `swim`, `fly`, `rush`, `glide` or `hover`.

Not here yet: see-through bee wings and jelly bells (they are drawn milky), paths for flying and swimming (the game moves the creature, `pose` moves its body). Reproductive organs are left out.
