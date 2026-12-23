# Vulva surface pass 4 — ring-radius alignment bug fixed; local-frame anus attempt rejected

**Mode:** ENGINE R&D, procedural only. Base `d3f6d11a` (pass 3, merged).

## Fixed: the shared canal ring helper was missing `* h`

While starting the pass-4 anus work, a review of the shared anal ring helper
showed the same bug in the pass-2/3 female canal helper:

`female_canal_inner_at` computed the inner radius as
`FEMALE_CANAL_INNER_INTRO + (...) * t` **without multiplying by `h`**.
The tet tube uses `* h`, so after pass 3 the visible throat ring had radius
0.00375 m while the tet first ring had 0.00375 h = 0.00624 m.  The pass-2
alignment gate only checked the *centre* and computed `r0` from the same
helper, so it passed while the radius was wrong.  That was a false
alignment claim.

Fix: multiply the radial term by `h` in `female_canal_inner_at` (same line
as the tet tube).  The visible first-ring circle is now geometrically the
tet first-ring circle: same centre, same normal, same radius.  The pass-2
gate still passes (and is now genuinely correct); all other gates follow:

- `foreplay-people --test people`: 23/23 pass
- `foreplay-anatomy --test pelvic_system`: 4/4 pass
- `pelvic_skin_coupling_gate`: pass — rim/skin band ratio 0.8623
  (`<0.95` restored), full band incl. throat 0.9517 reported separately
- `pelvic_opening_gate`: unchanged 5/5 pass

New renders of the same cameras after the radius fix:
`docs/people/figures/vulva/p4-*.png`.  With the throat ring now matching
the 12.5 × 7.9 mm aperture the opening reads as a smooth oval hole; the
rim is no longer a gear-tooth funnel, though a few collar facets remain.

## Attempted and rejected: local-frame external anus / perineum patch

I built a temporary local-frame anal patch (not committed):

- frame: centre = `female_anal_intro` (0, y_pubis−0.055h, z_pubis−0.030h),
  plane normal = tet anal-canal axis, e1 = x, e2 = cross(axis, e1);
- 40-angle first ring from `female_anal_inner_at` (inner radius 0.0065 h),
  shared-ring alignment; four-radius raised annulus with a midline ridge;
  one throat ring; 40-vertex outer apron and deepest-ring boundary loops.

It passed geometric checks (through-hole centre, boundary loops, tet ring
centre/radius, finite/positive areas), **but the renders were not acceptable**
— from front/under the annulus read as a large flat trapezoid plate floating
in the perineal cleft, not a puckered anus.  Causes measured on the body:
the perineum is a near-vertical midline cleft (front +Z rays miss at the
centre; body is a closed mesh with 0 boundary edges; closest body point to
an0 is ~8 mm to the side; ring-plane points are 0.3–10.4 mm from the skin),
and the anal-canal axis is mostly vertical (0, .868, .496), so a flat ring
plane is nearly horizontal and intersects the cleft walls.
The patch was therefore reverted in full — no anus code, no gates and no
claims are included in this commit.  This is the top open item.

Suggested next shape: a **cleft-wrapped two-fold perineal surface** (two
lateral sheets meeting at a central raphe, driven by the actual body side
walls), rather than an annulus in the canal-ring plane, with the tet first
ring placed at the bottom of the fold.

## Still open

- External anus / perineum / raphe (attempt above rejected)
- Undercuts (hood over glans, minora under majora)
- A few residual collar facets; separable mucosal material
