# Vulva surface pass 1 — audit and fix on the integrated body

**Mode:** ENGINE R&D, procedural geometry only. Base: `origin/codex/genny-anatomy-integrated`
at `4b67bbd9` in a separate worktree. No reference data imported.

## What was rendered and compared

`cargo run --release -p foreplay-people --example pelvic_study -- OUT_DIR` renders the
real `Person` welded skin plus the external `foreplay_people::pelvic` layer
at 1200×1400 px, 2× supersampling, depth-based contact darkening. The
close-up views were re-rendered on the integrated body; the new renders are
in [figures/vulva](figures/vulva/):

- `neutral-closeup.png` — front close-up, neutral
- `open-closeup.png` — front close-up with `PelvicState { labial_spread: 1, vestibule_open: 1 }`
- `neutral-under.png` — ~24° azimuth, −32° elevation, from below the cleft
- `open-three-quarter.png` — opened, 32° azimuth

The study now also writes `woman_vulva_under.png` and the `_open_` views
(`foreplay-people/examples/pelvic_study.rs`).

## Ranked defects seen in the rendered layer (before this pass)

1. **No urethral meatus.** The visible midline had the clitoral glans, then
   the vestibule; there was no distinct meatal opening between them.
2. **Clitoral hood read as a thick horseshoe band** around a featureless ball.
   The arc was 0.0052 h radius / 0.0016 h half-width; the glans was a large
   plain ellipse (0.0022 × 0.0027 h) with no cleft or frenulum.
3. **Labia minora read as two straight parallel bars.** Their centre line
   was constant (0.0035 h) for the full length, so they did not converge
   into the clitoris at the top.
4. **Labia majora were thin and too medial**; the interlabial sulcus was
   almost invisible (0.00055 h dip at 0.0065 h).
5. **Mucosal tint was weak** on the inner folds and had no dedicated meatus
   shading.
6. **Body wrap stale layer.** `BodyFit::person()` applies the saved wrap
   through `Person::add_rest_offsets`, but the external pelvic layer was
   grown before those offsets and never rebuilt — it kept anchoring its
   folds to pre-wrap skin, so a wrapped body could bury or float it.
7. **Still absent:** a true cut introitus linking the surface to the tet
   canal, external anus/perineum rosette, perineal raphe, sculpted undercuts
   (the layer is a +Z height-field), and direct visible coupling of the
   static layer to the solved tet lumen.

## Changes made this pass (all original procedural numbers)

`crates/foreplay-people/src/pelvic.rs` (female height field):

- **Urethral meatus**: vertical oval pit at t = −0.0158 h, half-axes
  0.00072 h × 0.00124 h, depth 0.00062 h (1.05 mm at 1.66 m), soft lip
  +0.00022 h around it; opens ×1.55 with `vestibule_open`.
- **Clitoral hood**: band radius 0.0052 → 0.0044 h, half-width 0.0016 →
  0.00115 h, amplitude 0.0023 → 0.00185 h, angle cut 1.45→1.35 rad,
  a 7-lobe preputial pleat (±18 %), and a median frenulum fold
  (+0.00055 h) from glans to the minora.
- **Glans**: 0.0022×0.0027 → 0.00185×0.00245 h, amplitude 0.0017 →
  0.00135 h, with a median cleft (−0.00042 h).
- **Labia minora**: converge toward the clitoris at the top
  (centre `c2` −0.00125 h × smoothstep over t −0.013…0), width varies
  with level, amplitude 0.0011+0.0016 → 0.0013+0.0018 h.
- **Labia majora**: centre 0.0092 → 0.0100 h, half-width 0.0050 → 0.0055 h,
  amplitude −4 % baseline/+10 % body-fat component, interlabial sulcus
  moved to 0.0070 h and deepened 0.00055 → 0.00070 h.
- **Tint**: inner-fold mucosa 0.22/0.20 → 0.25/0.235 (green/blue reduction),
  meatus included with a smooth falloff; vestibule and introitus keep their
  previous tinting.
- `Person::rebuild_pelvic()` added (state-preserving re-grow) and
  `BodyFit::person()` now calls it after applying wrap offsets.
  This is the wrap-induced distortion guard: wrapped body stays the
  scaffold, but the folds are regrown on the new surface.

## Quantitative gates (new, in `foreplay-people/tests/people.rs`)

`vulva_surface_has_meatus_and_reading_labia`:

- at t = −0.0158 h the midline is a local pit: residual against a linear
  interpolation between rows 4 steps above/below = **−0.000827 m**
  (gate < −0.00025 m);
- at t = −0.017 h the outer fold (majora) z peak is at grid i=88 (x≈0.0167 h),
  the inner fold (minora) peak at i=69 (x≈0.0048 h), with a visible sulcus
  between them (z 0.0600 at i=74 vs peaks 0.06498 / 0.06365).  Gate:
  majora peak index > minora peak index + 6 (it is +19).

`pelvic_layer_rebuilds_after_wrap_like_rest_offsets`: pushes the pubic skin
by 1.5 mm in z, calls `add_rest_offsets` + `rebuild_pelvic`, asserts the
layer changed, stays finite, keeps its boundary count, triangle areas stay
positive, and mean z increases by > 0.4 mm.

All 22 `foreplay-people` integration tests pass (including the two new
tests), as do the pelvic-system gates from prior passes.

## What still remains (ranked)

1. **A real surface opening.** The introitus is still a dimple in a closed
   height field; no cut hole, no collar to the tet canal (`pelvic_system`).
   Next: cut a shaped aperture in the female grid at the introitus, add a
   short collar mesh, align it with the `pelvic_canal_wall` first ring
   (currently tet introitus y = y_pubis − 0.031 h vs visible dimple −0.0205 h,
   ~1.7 cm apart), then bind the collar to the canal tets. This is the
   biggest functional gap.
2. **External anus and perineum.** The tet system has an anal canal; the
   visible layer ends at y_pubis − 0.028 h and has no perineal/anal rosette.
   Next: a separate perineal patch (anal radial folds, raphe) reaching the
   perineal tet ring.
3. **Height-field limits:** no undercut / asymmetric overhang (hood over
   glans, minora under majora). A thin shell with actual tucked edges, or a
   second layer patch, would be the next beauty step.
4. Surface colour/shading still relies on multiplicative tints; no separate
   seam-free material; the seam with the body skin is acceptable but not
   colour-matched beyond the anchor.
5. Body-wrap distortion of the *tet* path and full `Person::mesh` coupling
   are unchanged from earlier passes (the wrapped body now regrows the
   static layer only).
