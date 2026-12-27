# Heads from photographs

Judging a head by eye failed four times on the wolf ("weasel", "mouse"). Each
picture alone looked plausible. What worked is measuring:

1. **Pick 10 to 14 photographs** of grown animals with calm faces: front, three
   quarters and side. Look at them only. They never go into the repository.
2. **Mark them.** `photo_points.py grid PICTURE OUT.png` lays a grid over one.
   Read the points of `marks/wolf.json` off it (`names` says what they are) and
   write your own `marks/ANIMAL.json`. Your `guess` can come from a skull
   collection's measurements.
3. **Solve.** `photo_points.py solve marks/ANIMAL.json` finds the one shape and
   the camera of every photograph. A mean miss of about 6 pixels at 880 is
   good; one photograph far worse than the rest has a mark on the wrong side.
4. **Build** the head as a `Skull` (`src/paws.rs`, `src/wolf.rs`): rows of bone,
   muscle and fur in skull millimetres (out, ahead, up).
5. **Look at it bare**: `--example clay -- OUT.png ANIMAL`.
6. **Measure the finished picture.** Mark our own render the same way under
   `ours`; `photo_points.py miss` gives the error of every point in mm.
7. **Cut it** beside a head we may measure: `--example net`, then `slices.py`.
8. **Lay it over a photograph.** `CAMERA=$(photo_points.py camera marks/wolf.json
   I 584 880 NOSE,LEAN,BIG,TIP)` and the example's view `wolf-like` draw ours
   from exactly where photograph `I` was taken. Blend the two half and half: the
   nose, lids, lips, ears and markings must fall on each other. This showed in
   minutes what four rounds by eye had not.
   For the whole animal use the view `NAME-whole`; `TURN=yaw,nod,left,right`
   stands it still with head and ears turned as in the photograph (a fifth
   number is the share the neck takes, 0.65 if left out; the next two turn each
   ear on its own root, the last two swing each ear towards the face).
   `FEET=a,b,c,d` swings each leg back by so many degrees (fore left, fore
   right, hind left, hind right). An eleventh number in `CAMERA` is how far away
   the photographer stood. `CLOUDY=1` is the soft light most photographs have,
   `PLAIN=1` a pale studio, `SUN=x,y,z` says where the sun stood. Trace the
   outline of the photograph
   first and count what differs: the pig went from 23 to 8 percent that way.
   An outline can agree while the head looks the wrong way: check the turn on
   the nose and both eyes before changing any bone.
   For any other animal of the portraits, birds too, use `overlay.py`: write
   every triangle once with `DUMP=ours.f32 portrait x.png NAME-side 500 1`,
   read a few places off `overlay.py views`, mark the same places on the
   photograph, then `overlay.py lay` draws photograph with our outline, ours,
   and half of each. `overlay.py from` prints `FROM=`, the photograph's camera
   for `portrait`, so the finished picture can be cut beside the photograph.
   `BARE=1` draws colours without light, quickly. Trace the outline of a whole
   side view, not only the head: necks, bellies and legs were off by more than
   faces.
9. **Ask somebody who was not told** what animal it is, before it is shown.

What the wolf taught:

- Fur makes the head: 200 to 240 mm wide on a skull of 135 mm. Add rows for it.
- The front of the muzzle is a deep, blunt box with lips that hang; a cone reads
  as a weasel. Check the slices 20 to 60 mm behind the nose first.
- Small eyes set close read as a mouse. Measure the slit, not only the ball.
- The head is carried above the back with the nose tipped down 15 to 30 degrees.
- A box of a face came from fur hanging under the cheeks and jaw. The face is
  a wedge: widest beside the eyes, falling in to a slim muzzle.
- No block of one colour with an edge: pale and dark hairs stand among each other.
- Eyes: the opening nearly as high as the iris, a small pupil, and the black of
  the inner corner running down towards the nose. A low, wide opening stares.
- Markings carry as much as shape: the edge of the bridge, the pale brow spots,
  the grey under the eye with its dark line, the white cheek behind it.

`DRAFT=1` makes the `portrait` example quick enough to look at every change.

# Fish over photographs

`lay_over.py` does the same for any fish of `src/bony`, with one side
photograph (iNaturalist, viewed only: no photograph goes into the repository).

1. `lay_over.py grid PHOTO OUT [mirror]` draws a grid to read places from. The
   fish must look left; `mirror` turns it.
2. Write `marks/fish/NAME.json`: where snout, eye, gill cover and the roots of
   the fins lie. `portrait - NAME-marks 0 0` lists the names.
3. `lay_over.py show marks/fish/NAME.json PHOTO PROGRAM OUT` finds the camera,
   prints every miss in hundredths of the length, and draws the photograph,
   both half and half, and ours. A piece `X Y W H` of the face shows the most.
4. Correct the plan and go again, until there is nothing left to see. Read
   outlines from the photograph in the plan's own measure: snout (0, 0), root of
   the tail (1, 0).

`"day": true` in the marks lights ours as on land. Silver takes its colour from
what is round it, so compare a fish in the hand in daylight.

Crabs, lobsters and prawns work the same way (`marks/shell/`). Theirs are close
photographs from any side, so the marks also say about how the animal is turned
to the lens, `"start": [way, tip, lean]` in degrees: `[0, 0, 0]` looks at the
lens, `[0, 90, 0]` shows its back. `"hide": "limbs"` leaves out claws and legs
that are held otherwise in the photograph.

## Any animal of the `portrait` example over a photograph

1. `PROBE="397,346;643,381" portrait OUT.png seal-head 1000 1` prints which place
   on the animal lies at these pixels: eye, nostril, corner of the mouth, fins.
2. Write them and where the same places are on the photograph into a `lay.json`
   (its form is at the head of `photo_lay.py`), with a guess how far the camera was.
3. `SHOT=... portrait OUT.png seal-head 1000 4` draws ours from the photograph's
   own camera; `photo_lay.py camera lay.json` prints that line and how far every
   place misses.
4. `photo_lay.py blend lay.json OUT.png OVER.png`: photograph, ours, both half and
   half, and our outline on the photograph. Correct, and do it again.

What the sea animals taught: a mouth that climbs at its corner smiles, so follow
the line on a true side view; the white of an eye hardly ever shows; an iris is
darker than it seems; lids lie on the ball; whiskers are dark at the root and
half of them are short.

## A body without lumps: one chain, read off a side photograph

Where two parts of the flesh lie equally near, the blend between them pushes the
skin out by about a quarter of its softness. A few big parts with a softness of
0.05 to 0.09 make a bump of one or two centimetres at every joint, which looks
like a wavy back and like balls for knees. So:

1. `chain.py grid PHOTO X0 Y0 X1 Y1 STEP OUT` cuts out an animal that stands,
   seen from the side. Compare its length with its height before anything else.
2. Write `marks/body/NAME.py` like the lynx's: at a dozen places along the trunk
   the top and the bottom of the outline, less the hair. The middle is a ball's
   centre, half the height its radius, and neighbours are joined with a softness
   of 0.02. Along a limb 0.004 to 0.02 is enough; 0.05 to 0.07 only where it
   grows into the trunk, and there it has to be thinner, since the blend adds.
3. `chain.py write marks/body/NAME.py ../src/NAME.rs 20`. The walker carries the
   head as it likes, so draw the neck about where it will hold it.
4. `fauna_stills OURS.png NAME drawn 1 flat | tee LOG` draws the body as it was
   built, from so far away that nothing is foreshortened, and `chain.py lay` puts
   it over the photograph (write with 0 degrees for that). Correct, and again:
   the lynx took three passes.

## Layers in their order: skull, muscle, fur

A head is built around the bone. Lay a scanned skull (the scans stay outside the
repository) into the side view of the reference and into ours, scaled and turned
so that the middle of the eye and the tip of the nose lie on the same places.
Bone that shows outside our outline is a fault: the male wolf's lower jaw was
12 mm too thin and his forehead lay behind his eyes, which is why they seemed to
stick out. Then the muscles over it, then the fur, as thick as the gap between
the outline with and without a coat. On a wolf's throat that is about 50 mm.

- `bird_head_fit.py`: the head and neck of a bird from points clicked on one
  side photograph, without folds in the throat. The sandhill crane's was made
  with it.

# A new animal, quickly

- `free_photos.py "Cyprinus carpio" 30 FOLDER` fetches free photographs to look
  at and measure, with whom to credit. They never go into the repository.
- A bird: `bird_head_fit.py`. A fish: `fish_grid.py` lays a side photograph on
  the grid of a `bony::Plan`, so outline and fins can be read off; take the
  mean of two or three, then check depth, head and eye against published
  percentages of the length.
- `views.sh FOLDER koi-side koi-head` builds and draws several views at once.
- `suite.sh FOLDER` runs all tests of the crate side by side before a merge.
