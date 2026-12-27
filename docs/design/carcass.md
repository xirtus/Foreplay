# Carcasses: animals opened, eaten and gone to bones

Module `foreplay_fauna::unlace` (to unlace was the hunters' word for cutting up a
boar). One system for every scene in which something is eaten or rots.

```rust
let how = Opening {
    bites: vec![Bite { at: Place::Trunk([18.6, 1.0, 0.4]), half: [0.26, 0.27, 0.30], deep: 0.14 }],
    gone: vec!["liver"],   // eaten organs, or "everything"
    dragged: vec![],       // guts pulled out, and where to
    down,                  // which way is down for the animal as it lies
    scraps: 0.012,         // meat left on bones, metres
    ribs: 0.0,             // share of each rib that is chewed off
    age: 0.0,              // 0 fresh, about 0.4 wet rot, 1 dry leather and bone
    just: false,           // true: opened only now, the guts have not moved yet
    cell: 0.004,           // smallest detail, metres
};
let carcass = plan.unlaced(&how, &height_over_ground);
```

`carcass.hide` is a `Body`: it wears the animal's coat and moves with a `Pose`.
`carcass.layers` hold meat, fat, lining, bone, gristle, teeth, organs, gut and the
inside of the skin; `Layer::posed` puts them in the same pose. `Carcass::tug` pulls
a flap of skin and meat towards a point: give it `Walker::bite_at` of a cat that
[`tears`](instinct-animals.md), as the puma in the example does.

Making one takes from 20 seconds to a minute on four cores, so a game makes its
stages beforehand and swaps them as the animal is eaten.

## Where the numbers come from

| What | Source |
| --- | --- |
| Weight of organs, skin, filled gut of plains zebras | Hoffman and others 2023, [PMC9818002](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9818002/) |
| Skull and teeth | places read off a scanned horse skull, matousekfoto, CC BY 4.0, [Zenodo 10302350](https://zenodo.org/records/10302350) |
| Shape of the other bones | Sisson 1914; dug-up skeletons [10269932](https://zenodo.org/records/10269932) and [10331917](https://zenodo.org/records/10331917), looked at, not copied |
| Order and look of decay | Probst and others 2020 on wild boar, [PMC7157510](https://pmc.ncbi.nlm.nih.gov/articles/PMC7157510/) |
| Look of living and fresh gut | photographs of horses in surgery, [PMC10812404](https://pmc.ncbi.nlm.nih.gov/articles/PMC10812404/) and [PMC9405230](https://pmc.ncbi.nlm.nih.gov/articles/PMC9405230/), looked at, not copied |
| Maggots, flies, slipping skin | pig carcasses in [PMC13299472](https://pmc.ncbi.nlm.nih.gov/articles/PMC13299472/) and [PMC10525113](https://pmc.ncbi.nlm.nih.gov/articles/PMC10525113/), looked at, not copied |
| How a puma opens a deer | [Mountain Lion Foundation](https://mountainlion.org/2020/11/03/mountain-lion-kill-site-forensics-identifying-predation-scavenging-and-kleptoparasitism/) |

## What is still a guess

- How a horse's gut is shared out between small gut, caecum and colons (the total is
  measured), and how much of a deer is rumen (80 kg to the ton).
- How long and how full the gut of a deer is: 15 m of small gut and 7 m of colon in a
  doe. No measurement that is free to read was found.
- How far skin draws back from a tear, and how fast ribs give way.
- Decay of a horse: the stages are those of boars; no study of horses was found.
- How many flies, maggots and beetles there are, and how far a rotten gut falls in.
- Colours of rotten and dried tissue, made by eye.

Hoofed bones have a horse's single cannon bone and skull, so deer and cattle can be
opened at the trunk, but not yet shown as bare skeletons.

## Pictures

`cargo run --release -p foreplay-fauna --example carcass -- OUT.png VIEW WIDTH RAYS HEIGHT`
with the views `bones-zebra`, `meal-zebra`, `puma-deer`, `last-zebra`, `trench-horse`.
View `clip-zebra` is a film: `OUT` is then a folder, `SHOTS=from,to,step` says which
of its 120 pictures (24 a second) to draw, and those already there are kept. Hairs are
grown once and go with the skin (`examples/carcass/moving.rs`).

`CATS=lioness,lioness` puts eaters at it, `LOOK=out,up,along,height` moves the camera,
`CELL`, `HAIRS` and `DRAFT=1` trade detail for time.

Guts that move are `Plan::guts` (`src/unlace/guts.rs`): they lie still in the closed belly, and
every picture `Guts::step` takes the time that went by, what holds them, where skin and wall are
gone, and the ground. `Guts::grip` finds what teeth can take hold of; `Guts::layers` draws them.
They have weight, no stiffness, and squeeze through a hole half as wide as themselves; a step of
1/24 s takes about 60 to 250 ms. How well they stick to each other was set by eye. The view
`hauls` of the example shows a lioness that pulls a loop out and lets it go.

View `hunt` is a film of what comes before: a lioness runs a zebra down, and where her fangs go
in, a patch of skin that follows the moving neck bleeds (`examples/carcass/hunt.rs`, `Wound`).
`TRY=1` only prints the movement in numbers, `ROUGH=1` leaves the coats out. How hard a fang's
hole bleeds is a guess. The ground is blurred by the camera's own movement (`Scene::passes`).

How whole skin is bitten open, bite by bite and bleeding, is in
[breaking-skin.md](breaking-skin.md): view `first`. View `haunch` tears the meat off a thigh.
How to make the films is in the same place.

`Plan::under()` answers what lies at any place under the skin of a hoofed animal: how deep it is,
how far from bone, which muscle, which way its fibres run and what colour it is. After
`Under::lying(&plan, &pose, middle, reach)` places are given in the world as the animal lies.
That takes about 10 seconds: ask once, before the scene starts.

The flies, eggs, maggots and beetles are in `examples/carcass/bugs.rs`: `bugs::lay`
puts them on any triangles, by how wet a place is.
