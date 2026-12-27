# Drape 2: clothes cut like real ones

Status: study done 2026-12-27, no code yet. The clothes we have (`closet.rs`, `Design`) all stay as they are;
Drape 2 adds fitted clothes and a pattern screen beside them. Step 1 below is the place to start.

## What makes today's clothes look like sacks

We already cut flat panels and sew them. The chest is already right. The waist is not.
Garment girth minus body girth, taken from `Design` on two of our own people:

| | Man 178 cm, 76 kg: chest | waist | Woman 165 cm, 60 kg: chest | waist |
|---|---|---|---|---|
| t-shirt | +11 % | **+44 % (35 cm)** | +12 % | **+52 % (35 cm)** |
| black tee | +9 % | +36 % | +10 % | +42 % |
| boxy tee | +24 % | +72 % | +26 % | +84 % |
| baby tee | +5 % | +18 % | +5 % | +21 % |
| dress shirt | +13 % | +39 % (31 cm) | +14 % | +46 % (31 cm) |
| tank | -3 % | +4 % | -3 % | +5 % |

Causes, in `crates/foreplay-drape`:

- `Design::cut` starts from the wider of chest and hips and follows the body in between by only a quarter to a half.
- A garment is one front and one back, mirrored, sewn where both outlines lie on the same spots. The sleeve is
  part of the body panel, so there is no armhole and no sleeve cap, and cloth bunches under the arm.
- Front and back share one side line. There are no darts, no yoke, no cuff or collar stand of their own.
- One fabric for the whole garment, so a collar or button band can't be stiffer than the body.

Check first: `Measures` takes the chest with the arms out and keeps the largest of 12 heights. It looks 8 to 10 cm
too big (a guess, not proven). Compare with arms down against ANSUR II before trusting any chest number here.

## The three cuts

Ease is what the garment has more than the body, all the way round.

| | Stretchy cotton shirt | Normal T-shirt | Fitted dress shirt |
|---|---|---|---|
| Cloth | thin knit | knit | woven |
| Chest | 0 to -3 % | +4 cm to +12 % | +10 to +15 cm |
| Waist | 0 to -3 % | up to +25 % | +10 to +15 cm |
| Hips | 0 to -3 % | +4 cm to +18 % | about +15 % |
| Upper arm | 0 to +4 cm | +4 cm to +15 % | +7 cm |
| Sleeve cap longer than armhole | 0 | 0 to 0.3 cm | 0 to 1.5 cm |
| Pieces | front, back, 2 sleeves, neck band | the same | 2 fronts, back, yoke, 2 sleeves, 2 cuffs, collar, collar stand, button bands |
| Shaping | side seams | side seams, little | side seams and 2 back darts |
| Rest | | | cuff +20 %, cuff 6 cm deep, collar stand 8 % of the neck, 7 buttons |

Rules for all of them:

- The sleeve cap is solved, not guessed: change its height until its edge is as long as the armhole plus the ease.
- Shoulder slope is 13 to 22 degrees, downwards from the neck. Use the person's own.
- The front armhole is cut a little deeper than the back one.
- A knit gets no darts, it stretches over the bust. A woven front gets a bust dart where the bust stands out.
- Seams that are sewn plain match within 3 mm. Eased ones differ by 12 mm at most.
- Very stretchy cloth (half as long again and more) may be cut 5 to 10 % smaller than the body. Thin cotton may not.

These come from several drafting systems that don't agree to the centimetre. They are starting values for sliders.

## Body measures to add to `Measures`

- Girth: chest with arms down, above the bust, under the bust, waist, hips, neck at its base, upper arm, wrist.
- **Front and back share** of chest, waist and hips. Without them front and back can't differ.
- Shoulder: neck point, tip, length, slope. Width across back and across chest between the armholes.
- Length: neck to waist in front and behind (over the bust), armpit depth, waist to hips, shoulder to elbow and wrist.
- Bust point: height and distance between the two.

All can be read off our person's skin and joints. Test them on ten people against ANSUR II.

## The pattern as data

```text
Pattern { pieces, seams, measures used, sliders }
Piece   { name, outline of named edges (line or curve), cloth, grain angle, layers, cut on fold or twice }
Seam    { edge a from..to, edge b from..to, reversed, ease allowed }
```

- A seam names a stretch of an edge by its share of the length, 0 to 1. Both sides are sewn evenly along their length,
  so a long edge sewn to a short one gives ease or gathers with no special case.
- A dart is a seam between two edges of the same piece.
- Points are formulas of the measures and the sliders. One block then fits everybody, and a preset is a set of sliders.
- Written as plain text, so a preset can be saved, shared and read by any agent.

## How the pieces get into our cloth

Laying separate pieces round a body and pulling them together is where such tools break. We can skip it:

1. Cut and close the garment as today, with today's outline. It dresses people well and is one closed mesh.
2. Draw the armhole on it as an inner line, so that every triangle belongs to body or sleeve.
3. Map each part onto its real flat piece (harmonic map, edges matched by length) and write that shape into
   `Sewn::rest`. The solver already takes a rest shape for every triangle, so it pulls the cloth into the real cut.

Tried outside the engine on the stretchy shirt, 1.2 cm and 0.6 cm triangles: no triangle flipped in body or sleeve.
At the start the body is stretched by a middle value of 1.00 and the sleeve by 1.12; the worst spots, at the corners of
the armhole, are at about 0.3 and 2.0. **Not tried in Rust or with the solver.** Darts and yokes are not tried at all.

Go on only if, on six people from thin to heavy: no flipped triangle, `Sewn::holes() == 0`, no crossing after settling,
waist within 2 cm of the pattern. If it fails, place the pieces round the body and sew them there.

Missing in the solver: cloth by region (yoke, button band, collar in two layers), and a knit that gets stiff near the end
of its stretch. The first shirt needs neither.

## The pattern screen

Andreas wants this most: "the ui sticks out especially". It belongs in Face Studio beside the Clothes pages
(`crates/foreplay-face-studio/src/clothes.rs`, egui).

- Left the flat pieces on a grid, right the person wearing them. A change on the left shows on the right.
- Three modes, always in view: **Draw** (points and curves), **Edit** (move points and handles), **Sew** (click an edge, then
  the edge it joins).
- Every seam has its own colour and number, the same on the flat pieces and on the person, with notches.
- Presets with small pictures: stretchy shirt, T-shirt, dress shirt. Sliders for ease at chest, waist and hips, length, neck,
  sleeve. Moving a point by hand keeps the sliders working.
- The person's measures as a list. Touch one and its line shows on the body.
- A check that says in words what is wrong: "Sleeve is 2.1 cm longer than the armhole". One click solves it.
- Colours on the person for where it is tight and where it is loose. Undo for everything. A photo behind the grid to trace.

## Order

1. **Stretchy cotton shirt.** `Pattern`, `Piece`, `Seam`, the new measures, the cap solver, and the mapping above. It has the fewest
   pieces, needs nothing new in the solver, and shows the difference best.
2. T-shirt from the same block with other sliders. Show both beside today's T-shirt on the same people.
3. Pattern screen: look and Sew first, then sliders, then Draw and Edit.
4. Darts and cloth by region, then the dress shirt.
5. Skirt and trouser blocks.

In a game the result has to pass through `ready.rs`, which finds sleeves and hems from the shape with knots about 4 cm apart.
After every change in cutting raise `MADE` in `crates/foreplay-people/src/attire.rs`, or people keep their old cut.

## Sources

Read the ideas, write our own. Code may be taken only from the ones marked MIT or Apache, with their notice.
`foreplay-drape` is MPL-2.0, so nothing from the GPL ones goes in.

| Source | Licence | Good for |
|---|---|---|
| [FashionCraft](https://github.com/opopina/fashioncraft) | MIT | **Best find.** Rust and egui like us: pattern board beside a 3D person, numbered seams. Read `docs/garment-spec.md` |
| [FreeSewing](https://github.com/freesewing/freesewing) | MIT | Drafts of a tee, a fitted knit top, a dress shirt; ease defaults; solving the sleeve cap |
| [GarmentCode](https://github.com/maria-korosteleva/GarmentCode) | MIT | Pieces and seams as programs, list of body measures. Its set of 115,000 garments is CC BY 4.0; we don't need the files |
| [PatternSoft](https://github.com/drytrix/patternsoft) | MIT | Live checks of seams and fit, how to take each measure |
| [FormFabric](https://github.com/nodemode-dev/formfabric) | Apache-2.0 | A cloth solver on the graphics card, experimental |
| [Seamly2D](https://github.com/FashionFreedom/Seamly2D), [Rustle3D](https://github.com/jbm-home/rustle3d) | GPL-3.0 | Ideas only |
| [ClothDesignUnrealPlugin](https://github.com/marisalieb/ClothDesignUnrealPlugin) | none | Ideas only: Draw, Edit, Sew. Nobody has to install it. It has straight seams only, no darts, no fit to a body |
| Sewformer, DressCode, CLOTH3D, ClothData, TailorNet's data | none or unclear | Not used |

Slim dress shirt: [Proper Cloth](https://propercloth.com). Knit cut smaller than the body: [Dress Patternmaking](https://www.dresspatternmaking.com).

Corrected from the advice this began with: our clothes are flat panels already; thin cotton cut 5 to 15 % smaller is too tight;
"angle the shoulder seam 15 to 20 degrees backwards" is the shoulder's slope downwards.
