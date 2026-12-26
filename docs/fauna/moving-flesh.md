# Fat and muscle that move

An animal moved by its bones alone looks like a stiff costume. `foreplay_fauna::Soft`
remembers the last moment and adds what the bones leave out. It is one file for
every animal; the pig, the cow and the bull use it so far.

| What you see | What makes it |
| --- | --- |
| Jowls, brisket, belly, dewlap, ham and udder come after the body | each pad is a damped weight on a spring, hung on its bones |
| The folds at shoulder and flank swell and flatten | the skin there gathers or stretches, and the bulge follows its area |
| Shoulder and thigh tense in turn | the weight on each leg, from which feet stand and how the trunk speeds up |

```rust
let mut soft = Soft::new(&plan, &body);
// every frame, after walker.step(..):
let skin = soft.posed(&body, &walker.pose(), walker.standing(), dt);
```

`soft.amount` turns the fat up or down (0 is off). Call `soft.reset()` after
moving an animal somewhere else at once.

## Give it to another animal

1. The muscles already work, if the plan has `Plan::muscles()`.
2. Return pads from `Plan::soft_parts()`: a name, the bones it hangs on, its
   centre, half sizes and depth, all measured on the bare body.
3. Run `cargo run --release -p foreplay-fauna --example soft_walk -- DIR cow` with
   that animal added to it and look for skin that tears, pumps or trembles.

Skin made of many small linked pieces works too: the pads move finished skin by
bone and distance, not by piece.

## What is measured

- Pig fat at 37 °C has a shear stiffness of 7.5 kPa in tiny movements
  (Geerligs 2008, [doi](https://doi.org/10.3233/BIR-2008-0517)).
- The forelegs of a walking pig take 56 % of the peak load
  (Thorup 2007, [doi](https://doi.org/10.1017/S1751731107736753)).
- Muscles switch on in 15 ms and let go in 50 ms. These are the values of young
  people (Thelen 2003, [doi](https://doi.org/10.1115/1.1531112)).

## What is guessed

Marked `GUESS` in `soft.rs`: how much softer fat gets in a large swing, how much
the swing is damped, how far a pad can go, how much a fold swells, and that an
animal's muscles are as quick as a person's. The depths of the pig's pads are
estimates too. No film of a pig with marks on its skin was found to check them by.

## What they do at a walk

At 60 frames a second, 0.8 m/s, in millimetres:

| | Pig | Cow | Bull |
| --- | --- | --- | --- |
| Belly | 5 | 4 | 4 |
| Brisket | 7 | 6 | 6 |
| Dewlap | 7 | 5 | 8 |
| Jowls | 4 | | |
| Udder, fore and hind | | 9 and 17 | |
| Flank fold swells and flattens | 5 and 5 | 5 and 6 | 3 and 4 |
| Skin moves from where the bones put it, at most | 8 | 17 | 14 |
## Not there yet

- Muscles do not press on each other, and skin does not slide over the shoulder blade.
- Flesh does not flatten when the animal lies down.
- Games that skin animals on the GPU (Rainline) still move them by bones alone.
- When a cow starts to walk her body sinks by 7 cm in the first stride and comes
  up again at once. That is the walker's fault, not the flesh's, but her belly and
  udder swing hard after it.
