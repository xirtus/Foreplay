# Vulva surface pass 5 — cleft-wrapped anus attempt: gates passed, look rejected

**Mode:** ENGINE R&D, procedural only. Base `00de1b13` (pass 4, merged).

**Nothing from this pass is committed except this record.** The apron code,
the `anal_open` state field and the anal helper additions were reverted in
full after the renders failed the visual bar.

## What was tried (and the exact reason it failed)

A second anus attempt following the pass-4 suggestion — a **cleft-wrapped
polar height sheet in x/y** rather than an annulus in the tet ring plane:

- 40 angles around the tet anal centre `(0, y_pubis−0.055h, z_pubis−0.030h)`.
- inner hole = front projection of the tet anal first-ring circle
  (`x = r cos θ`, `y = cy + e2.y r sin θ`), with all 3-D ring points taken
  from `female_anal_inner_at` (h-scaled, inner radius 0.0065h);
- 8 radial rings from the hole out to a tall perineal apron:
  x_out = 0.0095h, y_top = y_pubis−0.0275h (vulva grid bottom),
  y_bot = y_pubis−0.062h;
- height from front rays where they exist; where the +Z rays miss at the
  midline cleft, explicit linear interpolation between the nearest left and
  right wall hits (measured 0.3–10.4 mm wall distance; centre ray miss);
- 0.0003h lift, radial pucker `sin²(πt) sin(8θ)` in the closed state,
  new `PelvicState.anal_open` (1 flattens the pucker, same hole/topology);
- 3 shared inner canal rings as throat depth; body triangles inside the
  projected hole added to `aperture_triangles` so the actual skin is cut;
- 40-vertex outer apron boundary and 40-vertex deepest throat ring.

Geometric gates all passed: boundary loops = `[40, 40, 66, 560]`
(apron, deepest throat, introitus throat, outer grid rim); 0 near-plane
faces in the central hole; tet first-ring centre == visible ring centre;
ring radius == `FEMALE_ANAL_INNER_INTRO*h`; finite positions, positive
areas; `anal_open` changed positions but preserved boundary count/topology.

**Visual failure (measured):** the neutral anus close-up and the full front
view showed a long flat pink "tongue" (about 4.5 cm tall, 1.6 cm wide)
stretching from the vulva bottom to below the anus, occluding the cleft; it
did not read as perineal skin or as a puckered anus. The polar sheet spans a
much longer vertical extent than is visible in any single depth plane, and
a linear left/right height interpolation does not reconstruct the two
lateral folds / their meeting line (raphe).  At the same zoom the top of the
apron fills the frame; at natural scale it hides the anatomy around it.
This is worse than leaving the anus absent, so it was reverted.

## Things learned for the next attempt

- Front rays at the anus centre miss across x≈−0.004..+0.006; z on the walls
  at y=an0 is about 9 mm at |x|=6 mm, 20 mm at 8 mm, 29 mm at 10 mm,
  47 mm at 20 mm — a steep V-shaped perineal cleft.
- The tet anal axis is (0, .868, .496) (almost vertical); its first-ring
  plane is near-horizontal.  Any flat annulus in that plane looks like a
  plate (pass 4).  A front x/y sheet bridges the right gap but needs a
  *shape model* of the two folds, not a linear interpolation.
- A plausible next route: build two lateral fold sheets from the actual
  left/right wall hit strips (following each wall inward), and join them at
  a central raphe polyline; make the anus a ring in the V at the bottom,
  not an oval on a flat apron.
- Body has no detectable boundary edges (closed mesh) even though +Z rays
  miss the cleft; the cut is a visibility cut, not a topological boundary.

## Introitus-size evaluation (requested)

After the pass-4 `*h` radius fix, the 12.5 × 7.9 mm neutral opening reads
clearly open in the close-up (a smooth oval hole with visible throat).  The
reference plates' neutral state is more of a closed slit; it may be worth
shrinking the aperture/ring by ~15–20 % (keeping the shared radius and the
h-scaled gate) or closing the labia minora slightly more in the neutral
state.  This was **not tuned** in pass 5 — deferred rather than guess.

## Status

- external anus/perineum/raphe: still absent (two failed attempts recorded)
- undercuts, throat smoothing: not done
- pass-4 ring-radius fix and gates remain the last accepted state (`00de1b13`)
