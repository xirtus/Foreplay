# Making clothes

Every garment is numbers. There are three kinds, and an outfit mixes them.

| Kind | Where | Moves by | Use it for |
|---|---|---|---|
| Sewn: shirts, trousers, dresses, jackets | `foreplay_people::closet::CLOSET` | cloth solver once, then `Ready` in a game | anything that hangs and folds |
| Close: swimwear, underwear, leggings, sports tops | `closet::CLOSE`, `foreplay_people::fitted` | the skin itself, no solver | anything that sits on the skin, also in games |
| Shoes | `closet::SHOES`, `foreplay_drape::shoe` | made on the posed foot | feet |

See them all: `cargo run --release -p foreplay-persona --example dressed -- out.png who=Luca wear=everyday list=1`.

Cutting, sewing and cloth are [Savile](https://github.com/xirtus/savile), our own clothing tool; the code calls it `foreplay_drape`.

## A new sewn garment

Add a line to `CLOSET`. `Design` says how it is cut:

- `top`: a neck (round, V, square, heart), a tube, a waistband or a bib.
- `arms`: a sleeve (0 the shoulder, 1 the wrist, and how wide) or a strap.
- `fit` 0 hangs straight, 1 follows the body; `ease` is spare cloth all round, metres.
- `lower`: a hem or legs. Heights are the same on everybody: -1 chest, 0 waist, 1 crotch, 2 knee, 3 ankle.
- `flare`: extra width at the hem. A full skirt is cut as part of a ring by itself.
- `elastic`: ribs and gathers at waist, hem, cuffs and neck.
- `open`: a front that stands open.

For clothes that fit like real ones, cut from real pieces:

- `block: Some(Block::TEE)` or `Block::STRETCH`: a shirt with set-in sleeves. The numbers are how much more cloth than body, as a share.
- `block: Some(Block::SHIRT)` or `Block::BLOUSE`: a dress shirt with darts, cuffs and a shirt tail, close at the waist.
- `trousers: Some(Trousers::SKINNY)` or `Trousers::BOOTCUT`: jeans of four pieces, in `Fabric::STRETCH_DENIM`.
  `Trousers::STRAIGHT`, `SLIM` and `LOOSE` are for denim that does not stretch, and for dress pants.

Men wear no trousers higher than a few centimetres under the navel, whatever the design says (`WAISTBAND` in `wardrobe.rs`).
In a game `Garment::stitching` lays hem lines and seams on the cloth as thin strips; pictures have them in the texture.

In `CLOSET` use `cut(..)` and `slacks(..)` for them. The loose cuts stay beside them.

Then a `Fabric` (how it hangs), the name of a Matsynth cloth (how it looks), dyes, a `Print` and
`Trim`s: collars, lapels, hoods, buttons, zips, pockets, belts, ties, straps, armour plates. Trims are
laid on the cloth after it has fallen, so they follow every fold. `dressy` runs from 0 (the sofa) to 1 (a night out).

`closet::dress_up(dressy, seed)` picks an outfit and varies its dyes and cut; `Garment::vary` does one garment.

Cloths with holes (`loose knit`, `fishnet`) always go over another garment; silver net is lined with a slip.

`closet::neon(&outfit, seed)` dyes an outfit in the bright colours of `NEON`; `Garment::dyed(rgb)` does one piece.

## Somebody's own version of a piece

`tailored::Outfit` is what a person wears with everything they changed: colour, second colour, cloth, print and cut
(`Own::dials()`, each from -1 to 1). It saves as one line of text and `layers(man)` turns it into garments to hang, with a
plain layer under whatever would show. `hanger::Hanger` hangs them step by step, shows each step, can be called off, and
keeps what was on already. Both are what the Persona window's Clothes pages use.

## Sewn clothes in a game

The short way is `foreplay_people::Attire`: a whole outfit, with trims, shoes, what sits close to the skin and all colours.

```rust
let outfit = tailored::Outfit::parse("jeans, black t-shirt, skate shoes")?;
let mut wears = Attire::new(&person, &outfit, 0.028, false, &|| true)?.unwrap(); // some ten seconds, on a worker thread
std::fs::write(file, wears.to_bytes())?;       // 2 to 4 MB; the name holds Attire::key(..), Attire::from_bytes in the game
wears.step(&bone_matrices, &mut skin, dt);     // every frame; skin gives way under the cloth
for piece in wears.draws() { /* points, normals, colours, which points shine, triangles */ }
```

Give the person bare skin (`Outfit::base_body`) and leave out skin triangles whose points are all in `wears.hidden()`.
About 0.6 ms a frame for a dress and 1.6 ms for jeans, shirt and sneakers, and up to twice that at a run. The island dresses its people like this:
`foreplay-showcase` `play/wardrobe.rs` says who wears what, and
`cargo run --release -p foreplay-showcase --example clothes_stills -- out.ppm sit Mateo,Selene` shows them.
There are two sets, bright colours (what everyone wears) and a dark one: **Clothes** in the settings (P), `--set clothes=dark`, or `dark` as the last argument of the example.
`dash` instead of `sit` runs them at 7 m/s as the game does, and says how much skin comes out of the clothes on the way.

Underneath is `Ready`, for one's own way of drawing. Hanging an outfit takes a minute or two on a processor. Do it once, keep the result, and wear it:

```rust
let mut clothes = Ready::new(&person, &pose_when_settled, &dressed)?;
clothes.sew_on(0, &garment.finish(&dressed, 0));   // collar, buttons, pockets
std::fs::write("suit.wear", clothes.to_bytes())?;  // 3 to 7 MB; Ready::from_bytes in the game
clothes.step(&bone_matrices, &skin, dt);           // every frame
let (points, normals) = clothes.cloths[0].mesh();  // or moves() and holds for the graphics card
```

A step costs about 0.5 ms for a dress and under 2 ms for a three-piece suit on one processor core.
Shoes and other stiff things ride on the bones with `Rider`. In the example: `walk=SECONDS motion=run|idle`,
and `exact=1` to compare with the slow solver.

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
`cups` makes separate triangles held by thin cords, `ties` a bottom tied at the sides.
These are ordinary, well cut beach, sport and underwear shapes. People here are adults only, and these cuts
are for them alone. `every_top_covers_the_breast` checks every top on several figures: keep it passing.

## A shoe

`Shoe` has a toe (room, shape, height), a sole (cup, taped rubber, foam, welted leather), a way to close
(laces, slip, elastic), the collar, padding and the panels laid over it. It is built on a last after
the wearer's own foot, so it fits every body.

## Who wears what

`foreplay_people::choices` dresses the people of a game. `Wearing` holds one person's clothes by slot
(a dress takes the place of top and skirt, a jacket goes over both, `always` keeps a signature piece on).
`Choices` remembers what everybody chose for home, day, work, sport, beach, cold and night, picks to their
own taste where they chose nothing, and saves as plain text.

```rust
let mut choices = Choices::from_text(&saved);
let mut out = choices.wears("naomi", false, Occasion::Night);
out.put_on("leather jacket")?;
choices.choose("naomi", Occasion::Night, out);
```

Draw what `Wearing::layers` returns: it adds a plain layer under open knits and nets and wherever a piece
is missing. In the example: `who=Naomi to=night`, and `id=NAME` for somebody else's taste.

## Order

Inner clothes first. A shirt that is on before trousers is tucked in; one that comes after hangs out.
