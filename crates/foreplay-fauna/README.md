# Fauna

Animals for Foreplay, grown from measurements. No models and no animation clips.

- **`Plan`** is an animal on paper: joints, flesh on the bones, coat. `Plan::deer(seed)` and `Plan::buck(seed)` are white-tailed deer, `Plan::horse(seed)` is a riding horse. No two seeds are the same. A horse is bay, chestnut, black, dapple grey or palomino, with its own socks and blaze; `Plan::horse_in(seed, Paint)` takes the colour you choose.
- **`Plan::grow(cell)`** makes one closed, skinned mesh with colour, hair length and hair direction in every vertex. `cell` is the smallest detail: 0.005 for a close look, 0.02 for a deer across a meadow.
- **Bones and muscles** are under every skin, laid out from the same plan: `Plan::skeleton(cell)` is the skull, spine, ribs, shoulder blades, hips and legs, and `Body::muscles` are 41 named muscles on each side. They follow Genny's rules: a muscle keeps its volume, so it thickens as it shortens, and it tenses when the leg pushes or swings. `Body::posed` moves the skin over them. The front legs hang in their muscles, as they do in real animals, without a collarbone.
- **Eyes** are ours, from `foreplay-eyes` (`EyeRecipe::animal`), with the wide pupil of a grazer, lids and lashes. `Body::eyes` says where they are and where they look; a renderer without that crate draws the plain dark balls.
- **`Plan::hollows`** are cut out of the flesh: a horse's nostrils and the line of its mouth, bare and wet inside. Its head has the measures of [twelve real skulls](https://pmc.ncbi.nlm.nih.gov/articles/PMC7341236/table/animals-10-01002-t001).
- **`Walker`** moves it over any ground. Speed and size choose the walk, trot or gallop, and a horse canters between the last two. A hoof on the ground never slides. The leg above it bends through the shoulder blade, elbow, knee and fetlock, or hip, stifle and hock. How the leg shares its swing was learned from real horses with [Rehearsal](../../docs/REHEARSAL.md#four-legged-animals): shoulder and thigh take about half of it in every gait, and a standing knee stays locked.
- **`Intent`** is what it wants: a speed, a turn, what the head does (easy, up, look at something, lips to the ground) and how alarmed it is. Ears and tail show it. Mane and tail stream in the wind of a run.

See one without a graphics card:

```sh
cargo run --release -p foreplay-fauna --example fauna_stills -- deer.png buck walk 8
```

The last words can be `deer`, `buck` or `horse`, then `stand`, `walk`, `trot`, `canter` (horse), `gallop`, `graze` or `alert`, the number of pictures in one stride, and `side`, `front`, `back`, `head`, `eye`, `face`, `profile`, `legs` or `hill`, a seed, and the layer: `skin`, `muscles` or `bones`.

Not here yet: a coat for the graphics card, lying down, organs and vessels, other animals.
