# Making clothes

Every garment is numbers. There are three kinds, and an outfit mixes them.

| Kind | Where | Moves by | Use it for |
|---|---|---|---|
| Sewn: shirts, trousers, dresses, jackets | `foreplay_people::closet::CLOSET` | cloth solver (slow, for pictures and films) | anything that hangs and folds |
| Close: swimwear, underwear, leggings, sports tops | `closet::CLOSE`, `foreplay_people::fitted` | the skin itself, no solver | anything that sits on the skin, also in games |
| Shoes | `closet::SHOES`, `foreplay_drape::shoe` | made on the posed foot | feet |

See them all: `cargo run --release -p foreplay-persona --example dressed -- out.png who=Luca wear=everyday list=1`.

## A new sewn garment

Add a line to `CLOSET`. `Design` says how it is cut:

- `top`: a neck (round, V, square, heart), a tube, a waistband or a bib.
- `arms`: a sleeve (0 the shoulder, 1 the wrist, and how wide) or a strap.
- `fit` 0 hangs straight, 1 follows the body; `ease` is spare cloth all round, metres.
- `lower`: a hem or legs. Heights are the same on everybody: -1 chest, 0 waist, 1 crotch, 2 knee, 3 ankle.
- `flare`: extra width at the hem. A full skirt is cut as part of a ring by itself.
- `elastic`: ribs and gathers at waist, hem, cuffs and neck.
- `open`: a front that stands open.

Then a `Fabric` (how it hangs), the name of a Matsynth cloth (how it looks), dyes, a `Print` and
`Trim`s: collars, lapels, hoods, buttons, zips, pockets, belts, ties, straps, armour plates. Trims are
laid on the cloth after it has fallen, so they follow every fold. `dressy` runs from 0 (the sofa) to 1 (a night out).

`closet::dress_up(dressy, seed)` picks an outfit and varies its dyes and cut; `Garment::vary` does one garment.

## Something close to the skin

```rust
use foreplay_people::fitted::{Fitted, fit};
let suit = Fitted::cut(&person, &fit("one-piece").unwrap())?; // once
let at = suit.on(&posed_skin);                                // every frame: a place for each point
suit.tuck(&mut posed_skin, 0.0045);                           // skin never shows through
// triangles: suit.tris, place on the flat cloth: suit.flat, metres to the hem: suit.edge
```

A new cut is one line in `FITS`: neck depth in front and behind, its shape, strap, sleeve, how far
under the chest it ends, rise at the waist, how high the leg is cut, how much of the leg is covered.
These are ordinary, well cut beach, sport and underwear shapes for adults.

## A shoe

`Shoe` has a toe (room, shape, height), a sole (cup, taped rubber, foam, welted leather), a way to close
(laces, slip, elastic), the collar, padding and the panels laid over it. It is built on a last after
the wearer's own foot, so it fits every body.

## Order

Inner clothes first. A shirt that is on before trousers is tucked in; one that comes after hangs out.
