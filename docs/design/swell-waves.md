# Swell: how to make a wave that really curls

The goal was a barrel that holds up from inside it. A water surface kept as heights over a plane
(Neptune's sea, the `surf` plugin's sets) cannot do that: one place has one height, and a lip hangs over.

## What was weighed

"Run" means it was built and looked at or measured here. "Judged" means it was decided from what is known, without a build.

| # | Way | Run or judged | Go if | Outcome |
| --- | --- | --- | --- | --- |
| 1 | Neptune's shorebreak as it is | run: pictures from the same places as the videos | the tube reads as hollow from the shoulder | no go for the tube; its chop, swash and queries stay the engine's sea |
| 2 | Boundary element tank, then a table | run | energy kept within 1 %, a lip that throws and lands by itself | **go**: 0.4 % energy, 0.002 volume |
| 3 | Same tank, steep reef ramps | run | lip throws from the crest | no go: the skin folds near the bed; gentler ramps throw better |
| 4 | Hand-drawn spline section | judged | could pass for a photograph | no go: every section needs an artist, and the water's speed is unknown |
| 5 | Trochoid (Gerstner) waves pushed past breaking | judged | no crossing skin | no go: loops cross themselves, no landing |
| 6 | Live 3D particles (FLIP, MPM) | judged | 60 frames a second at 5 cm | no go: tens of millions of particles for one wave |
| 7 | Live 2D slices of particles, joined along the crest | judged | smooth from slice to slice | no go now: noise between slices shows in the mirror of the face |
| 8 | Learned wave from solver runs | judged | beats the table in size or variety | later: the table is 0.5 MB, so there is little to win for one reef |
| 9 | Several solved reefs, mixed by hand controls | judged | mixtures keep volume | next: same tool, more tables |
| 10 | Light: one colour by thickness | judged | the lip and the base differ as in photographs | no go: misses the shade of the lip on the face |
| 11 | Light: baked volume of metres of water to the sun | run | lit back wall, dark base, bright lip | **go** |
| 12 | Foam as a flat picture on the surface | judged | stretches up the face by itself | no go |
| 13 | Foam and wake held by where the water lay when calm | run, with a test that the number stays put | a drop of water keeps its number to 1 m over 1.5 s | **go** |
| 14 | Spray remembered drop by drop | judged | cheaper than working it out | no go: every drop's place follows from its throw and the time |

## The wave

`Tank` keeps a line of points on the skin and one on the bed. Each step it solves for the flow that moves
them (Laplace's equation as an integral along the edge), lets the skin go with the water, and the pressure
law changes its speed. A solitary wave runs onto a reef, stands up, throws, and the run ends when the lip lands.
After the landing no smooth solution exists. From there the sheet is a made transition: the air pinches off and
broken water rolls on. That part is shaped, not solved.

Along the reef each section is the same wave at another age (`age = distance from the curl / peel speed`),
with slow lumps so that no two sections are alike. That is a good likeness for a long wave on an even reef;
flow along the crest is left out.

## The board

Forces come from the water's own speed at the hull: grip across the board, drag along it, the push of the face,
suction low on the face. The water runs up the face, so a board pointed level climbs; `Controls::line` turns
what the player wants into where the nose has to point. Two helps for the player are not physics: with no key
held the board looks for a line low on the face, and a launch is steered to come down on the open face.

## Left to do

- Frame times on a real graphics card: everything here was drawn by a processor.
- More reefs (approach 9): slab, point, beach.
- The open sea of Swell itself is still its own.

## Laid on Neptune's sea

Fernbank's surf beach has this wave (`foreplay-showcase/src/breaker.rs`, `shaders/breaker.wgsl`). The surf
set of `foreplay-gameplay` says where each crest is and how high; the table gives its cross-section there, as
old as its distance past the break line makes it. The sheet is a mesh of its own; the height field under it is
let down 3 m, and at its edges the sheet lies on the sea and looks like it. The processor has the same wave:

- `SeaSurface::sample` and `height_fast` return the lowest skin, the floor of the tube. The wall counts as no
  steeper than 1.4, because a float would otherwise be thrown up 1.8 m in one step (now at most 0.23 m).
- `SeaSurface::eye` keeps the wave's skin out of the lens, and says how much water is over an eye inside the wave.
