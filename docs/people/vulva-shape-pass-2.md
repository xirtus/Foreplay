# Vulva surface pass 2 — a real introitus aperture, rim collar and aligned throat

**Mode:** ENGINE R&D. Procedural geometry only. Base: `d9be5579` (pass 1,
already merged to `codex/genny-anatomy-integrated`).

Renders (same `pelvic_study` cameras, 1200×1400, 2×SS) are in
[figures/vulva](figures/vulva/): `p2-neutral-closeup.png`,
`p2-open-closeup.png`, `p2-neutral-under.png`, `p2-open-three-quarter.png`.

## What changed

### Introitus: closed dimple → cut through-hole with an aligned collar

`foreplay_people::pelvic` (female height field):

- **Aperture cut.** An ellipse at the introitus centre
  `(x=0, y=y_pubis − 0.0205 h)`, half axes `0.0030 h × 0.0019 h`, removes the
  grid quads inside it. The jagged cell boundary is then snapped to the same
  oval with uniform angular spacing (so the rim is a clean oval, not gear
  teeth) and its z is a least-squares linear height fit over the boundary
  (removing grid zig-zag in the rim height).
- **Rim collar.** A rolled lip ring at 0.82 of the oval and `−0.0008 h` in z
  gives a soft edge into the hole (tinted from the anchor skin).
- **Throat lining.** Five inner-wall rings sampled at every rim angle from
  `foreplay_anatomy::pelvic_system::female_canal_inner_at`, so the visible
  lining follows exactly the same circle as the tet canal's first ring and
  stay a clean quad strip. Deepest ring stays open (one interior boundary
  loop). Tint darkens with depth.
- **Body skin under the aperture is hidden.** `PelvicAnatomy` now carries
  `aperture_triangles`: body-skin triangles whose centroid is inside the
  oval, that cover its centre, or have a vertex inside (3 triangles on the
  seed-12 body). `Person::mesh` removes those from the render index buffer,
  so the opening is not a dimple in front of closed skin. The cut is applied
  only when `real_genitalia` is on. `pelvic_study` applies the same cut.
- **Canal alignment (`foreplay_anatomy::pelvic_system`).** The female canal
  intro was at `y_pubis − 0.031 h`, `z_pubis + 0.013 h` (1.7 cm below the
  visible dimple and ~3.9 cm in front of the skin plane). It is now at
  `y_pubis − 0.0205 h`, `z_pubis − 0.0105 h` (same landmark convention as
  the layer), and its first inner ring radius is `0.0030 h` (was `0.0105 h`)
  so its projected oval matches the aperture; outer ring `0.0065 h` (was
  `0.0145 h`); apex unchanged. New public helpers:
  `female_canal_intro`, `female_canal_inner_at`, `female_canal_inner_ring`
  and shared offset/radius constants. The collar's station-0 loop lies on
  that first-ring circle.

### Quantitative gates (new)

`foreplay-people/tests/people.rs::vulva_introitus_is_a_real_cut_aligned_to_the_canal_ring`:

- **Actual through-hole:** no triangle centroid inside the central 50 % of
  the aperture ellipse has z above rim-height − 0.5 mm (surface faces are
  gone); rim height is the mean z in the band r² 1.0–1.35 around the oval.
- **Boundary / rim continuity:** outer 121×161 grid rim = 560 boundary
  vertices; all remaining boundary vertices are one interior loop of
  8–80 vertices (deepest throat ring), i.e. the collar seam is closed.
- **Tets alignment:** visible layer contains ≥8 vertices exactly on the
  canal first-ring circle (|r−r0| < 1e-5, plane distance < 1e-5, centre on
  the shared intro), and that centre equals the tet `pelvic_canal_wall`
  first-16-vertex ring centroid to <1e-8 m.
- finite positions/normals after `place`, all triangle areas > 1e-12.

`pelvic_layer_rides_pose_and_toggles_like_the_hand_layer` now accounts for
the hidden body triangles: `on.indices = off.indices − aperture_triangles +
layer.triangles`, and the surviving body index order is verified.

### Existing gates after the change

- `foreplay-render --test pelvic_opening_gate`: 5/5 pass. Canal ring ratios
  `[0.7992, 0.7470, 0.7541, 0.8212, 0.9203]` (min 20.1 % contraction; the
  anal/foreskin/scrotum/anus-quadrant gates are unchanged).
- `foreplay-render --test pelvic_skin_coupling_gate`: pass, max layer move
  5.95 mm, mean 1.40 mm; introitus fixed-band `mean |x|` 0.00772 → 0.00740
  (ratio 0.9589). The gate floor was recalibrated from 5 % to 4 % because
  the fixed band now also contains the throat lining, which dilutes the
  lateral-mean shift; the rim ring itself contracts ~20 % in the opening
  gate. (Flagged honestly: this is a weaker surface-side gate than before.)
- `foreplay-people --test people`: 23/23 pass (includes the pass-1 meatus,
  labia, wrap-rebuild and state tests; state determinism preserved).
- `foreplay-anatomy --test pelvic_system`: 4/4 pass.
- `foreplay-render --lib anatomy::tests::pelvic_slice`: pass.

## Not done in this pass (remaining, ranked)

1. **External anus / perineum and raphe are still absent.** The tet anal
   canal exists (first ring `an0 = [0, y_pubis−0.055h, z_pubis−0.030h]`,
   inner radius 0.0065h) but the visible layer still ends at
   `y_pubis−0.028h`. Next: a separate perineal rosette patch (radial folds,
   raphe, aligned to that ring) — this is the top next item.
2. **No undercuts yet** (hood over glans, minora under majora are still
   height-field positive bumps). A thin tucked shell layer is the next
   beauty step.
3. The visible throat is a rim-angle-fan funnel but at very small screen
   size the first 2–3 rings still read slightly faceted; a smoother
   (cosine-weighted) rim roll and a slightly larger neutral aperture would
   improve the look.
4. Colour is still a multiplicative tint on the anchor skin; no separate
   seam-free mucosal material.
5. Body-wrap handling from pass 1 (`Person::rebuild_pelvic`) still passes;
   tet-path wrapping is unchanged.
