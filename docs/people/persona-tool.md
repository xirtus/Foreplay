# Persona: the window to make a person

`cargo run --release -p foreplay-face-studio` opens it. It is also in the editor's Persona Studio, on the Face tab.
Get the fine head once with `scripts/persona/fetch_mhr.sh lod0`; without it the game mesh is drawn.

![Picking someone](persona-tool-people.jpg)

The person stands in the middle. Down the left are the parts of a person. On the right, for the part that is open,
are pictures to pick from and dials for every number behind it, with words for what both ends look like.

| Area | What is there |
|---|---|
| People | Pick someone (words narrow the shelf; it opens on the 82 regular faces, and **Characters** has 82 more with stronger features and builds of their own), **Mix** up to five others on a ring by dragging a dot, **Surprise me**: nine new people like the one you have |
| Face | Head, brows, nose, cheeks, jaw and chin, ears, neck. Each can be taken from someone else, by as much as you like |
| Eyes | Outline, shape, 18 colours (one eye or both), pattern of the iris, whites, lids, lashes |
| Mouth | Lips, 12 sets of teeth, every tooth dial, bite and gaps, shade of teeth and gums |
| Skin | Tone, freckles, flush, stubble, a grown beard and moustache (10 dials), twenty [make-up](makeup.md) styles |
| Hair | 28 cuts, 20 colours or any other, 19 dials (length, fringe, sides, layers, parting, fade, hairline, volume, curl, frizz, lighter ends…), and scissors, a comb and dye to use on the head |
| Body | 33 builds and mixes of two, height, weight, 19 sizes, 17 muscles, 13 places for fat, 15 bones, details |
| Clothes | 48 outfits by occasion, or 98 single pieces: tops, bottoms, dresses, jackets, swimwear, sport, shoes. Each piece in any colour, of 22 cloths and 7 prints, with dials for its own cut: room, length, sleeves, neckline, legs, waistband, sole… |
| Age | Years, eight ways to age (sheltered, outdoor worker, a life of laughter…), estrogen, testosterone, 12 dials for lines, sagging and skin, 6 for habits. What nobody turned follows the age |
| Feelings | 16 expressions, every muscle of the face, blinking, speech, mood |

- **Clothes hang for real.** They are cut to this person, go on inner first while you watch, and fall into folds. A new
  colour or cloth pattern shows at once; another jacket does not take the shirt off again; a new body stretches the
  clothes at once and then hangs them anew. An everyday outfit takes about 10 seconds on four cores, a suit half a minute.
- **Hair by hand.** Draw a line through the hair and it is cut off right there. Other brushes grow it, trim it, comb it
  or dye it: whole strands, a stripe or just the ends. Turn the head all the way round to do the back. The work is kept
  as places on the mean head, so it stays when the cut, the curl or the face changes, and fits anyone else.
- **Points.** The open part of the face shows its points. Drag one to move it, with Shift to pull it out or push it
  in; Alt-click pins it and double-click lets it go. Click any other part of the face to open that part.
- **Keep.** *Keep this nose…* leaves an area alone when you pick someone else, mix or shuffle. A green dot marks it.
- **Find.** Type *canines* or *waist* and turn the dial right there.
- **Compare** shows them as they came, while held. Undo and redo: the buttons or Ctrl/Cmd+Z and Shift+Z.
- Double-click a dial to put it back. Arrow keys move it by a hundredth.
- **Save** writes a small text file that `PersonDraft::parse` reads in a game; **Photo** writes the finished picture.

![Mixing](persona-tool-mix.jpg)
![Teeth](persona-tool-teeth.jpg)
![Body](persona-tool-body.jpg)
![Hair by hand](persona-tool-by-hand.jpg)
![Outfits](persona-tool-outfits.jpg)
![Colour and cut](persona-tool-tailor.jpg)

## Against MetaHuman and humanoit.dev

MetaHuman Creator blends at most three presets at once, and a new blend overwrites sculpting done before it. Here five
others go on the ring, single features come from anyone, and the dials stay on top of all of it. Teeth, irises and
bodies are grown from numbers, so each has dials rather than a list of meshes. Clothes
are sewn from patterns and hung on the person, so every length and width is a dial. Hair grows from the scalp
and is cut, combed and dyed with the mouse, as in humanoit.dev, on top of dials that change the whole cut.

## In a game

```rust
use foreplay_persona::person_draft::PersonDraft;
let person = PersonDraft::parse(&std::fs::read_to_string("my-person.persona")?)?.person()?; // rigged, ready to pose
```

Their clothes are in `PersonDraft::wear`. `wear.layers(man)` gives the finished pieces, `foreplay_people::hanger::Hanger`
hangs the sewn ones, and `Ready` wears them in a game: see [Making clothes](../MAKING_CLOTHES.md).

`person_looks::LOOK_DIALS`, `face_control::controls()` and `person_draft::body_dials()` list every dial for tools of
your own. `face_studio::StudioWorker` draws faces without a window.

## Working on it

- `knobs.rs` puts every number on one page. A new control in `controls()`, `LOOK_DIALS`, `AGE_CONTROLS` or `body_dials()` shows up by
  itself, and `tests/clicks.rs` turns each of them with a mouse.
- `salon.rs` has the tools for hair by hand. `hair_edit` in foreplay-persona keeps what they did, and `Picture::brush` finds
  the hair under the mouse.
- `clothes.rs` has the Clothes pages. Something new in `CLOSET`, `CLOSE`, `SHOES` or `OUTFITS` is on them by itself; a test
  asks for its picture (`cards -- DIR outfit piece`).
- `cargo run --release -p foreplay-face-studio --example cards -- DIR` draws the pictures in `assets`. People who have no
  picture yet are drawn while the window is open.
- `cargo run --release -p foreplay-face-studio --example tour -- DIR` clicks through the window and keeps pictures of it.
