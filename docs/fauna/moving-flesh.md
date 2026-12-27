# Fat and muscle that move

An animal moved by its bones alone looks like a stiff costume. `foreplay_fauna::Soft`
remembers the last moment and adds what the bones leave out. It is one file for
every animal; the pig, the cow, the bull, the five big cats (tiger, lion,
lioness, leopard, mountain lion) and the grey wolves, full and lean, use it so far.

| What you see | What makes it |
| --- | --- |
| Jowls, brisket, belly, dewlap, ham and udder come after the body | each pad is a damped weight on a spring, hung on its bones |
| The folds at shoulder and flank swell and flatten | the skin there gathers or stretches, and the bulge follows its area |
| A cat's belly pouch, chest and throat sway | pads that are mostly loose skin and hang like a bag |
| Mane, cheek ruff and belly fringe follow late | every hair longer than 2.5 cm is a thin beam held in the skin (`sway.rs`) |
| A wolf's ruff, cape, breeches and throat come along with its coat | loose skin at the side of the neck, over the shoulder, behind the thigh and at the throat |
| A wolf's tail swings behind the hips | it hangs like a rope, two and a half times stiffer |
| Shoulder and thigh tense in turn | the weight on each leg, from which feet stand and how the trunk speeds up |

```rust
let mut soft = Soft::new(&plan, &body);
// every frame, after walker.step(..):
let skin = soft.posed(&body, &walker.pose(), walker.standing(), dt);
```

`soft.amount` turns the fat up or down (0 is off). Call `soft.reset()` after
moving an animal somewhere else at once.

## Long hair

It needs nothing: hair swings on any animal `Soft` moves, wherever `Vertex::hair`
is longer than 2.5 cm. How fast follows from the length alone. 5 cm nods about
seven times a second, a mane of 20 cm hangs and swings once or twice, and 1 cm
stays stiff.

Under the long hair of a wolf, a coyote or a red fox stands wool that holds it
up: only the 43 % that sticks out is free. So a wolf's coat moves mostly with
the skin it grows on, and only the ends of its longest hair nod.

- A furred body (`body.furred(locks)`) comes back with its locks bent.
- Whoever draws hair by hair asks `soft.tips(&body)` how far the end of the hair at
  each vertex is away, and bends each hair by the square of the way along it, as
  `examples/portrait` does.

## Give it to another animal

1. The muscles already work, if the plan has `Plan::muscles()`.
2. Return pads from `Plan::soft_parts()`: a name, the bones it hangs on, its
   centre, half sizes and depth, all measured on the bare body.
3. Run `cargo run --release -p foreplay-fauna --example soft_walk -- DIR cow` with
   that animal added to it and look for skin that tears, pumps or trembles.

Skin made of many small linked pieces works too: the pads move finished skin by
bone and distance, not by piece.

The pads of the cats and the wolves (`loose_skin.rs`) are not written down in numbers: they are found on
the skin from the bones, so they follow when a body is reshaped.

## What is measured

- Pig fat at 37 °C has a shear stiffness of 7.5 kPa in tiny movements
  (Geerligs 2008, [doi](https://doi.org/10.3233/BIR-2008-0517)).
- The forelegs of a walking pig take 56 % of the peak load
  (Thorup 2007, [doi](https://doi.org/10.1017/S1751731107736753)).
- Muscles switch on in 15 ms and let go in 50 ms. These are the values of young
  people (Thelen 2003, [doi](https://doi.org/10.1115/1.1531112)).

- On the neck of a blue fox the wool is 28 mm long and the hair over it 49 mm
  (Korhonen and Harri 1986, in [this copy](https://archive.org/details/biostor-183167)).
- A hair 80 µm thick, as in people and bears, with 4 GPa and 1300 kg/m³
  (Yang 2020; Goldstein 2012, [arXiv](https://arxiv.org/abs/1204.0371)).

## What is guessed

Marked `GUESS` in `soft.rs`: how much softer fat gets in a large swing, how much
the swing is damped, how far a pad can go, how much a fold swells, and that an
animal's muscles are as quick as a person's. The depths of the pig's pads are
estimates too. For the cats and the wolves: how deep and how loose every pad is,
how stiff a wolf's tail is held, that a wolf's wool is as long for its hair as a
fox's, that long hair is as thick as a bear's, how much air and rubbing slow it, and how much wind
gets into a coat (`loose_skin.rs`, `sway.rs`). No film of a pig with marks on its skin was found to check them by.

## What they do at a walk

The most in a walk from the first step on, at 0.8 m/s and 60 frames a second, in
millimetres:

| | Pig | Cow | Bull |
| --- | --- | --- | --- |
| Belly | 12 | 12 | 13 |
| Brisket | 13 | 19 | 22 |
| Dewlap | 12 | 14 | 16 |
| Jowls | 7 | | |
| Udder, fore and hind | | 21 and 30 | |
| Flank fold swells and flattens | 5 and 5 | 3 and 4 | 3 and 3 |
| Skin moves from where the bones put it | 13 | 30 | 22 |

The big cats once they walk steadily, from one end of the swing to the other, in
millimetres:

| | Tiger, 0.8 m/s | Tiger, trot at 3 m/s | Lion, 0.8 m/s | Leopard, 0.8 m/s |
| --- | --- | --- | --- | --- |
| Belly pouch | 19 | 45 | 20 | 13 |
| Chest | 16 | 33 | 17 | 10 |
| Throat | 15 | 29 | 15 | 9 |
| Ends of the hair on neck and nape | 6 | 36 | 16 | 1 |

A wolf's ruff, chest and throat move by 13 to 20 mm from the first step on at
0.8 m/s, the skin over its shoulders by about 10, and its tail by 34 to 44.

## Not there yet

- Muscles do not press on each other, and skin does not slide over the shoulder blade.
- Flesh does not flatten when the animal lies down.
- Games that skin animals on the GPU (Rainline) still move them by bones alone.
