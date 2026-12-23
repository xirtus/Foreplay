# Vulva surface pass 8 — throat shadow trim (rim facets still not solved)

**Mode:** ENGINE R&D, procedural only. Base `b9944955` (doc; code state
`1c7cdb6c` pass 6).

## What changed

- **Diagnosed the bright ellipse**: it is the throat lining, not the body.
  A diagnostic with a near-black throat tint (0.25) turned the oval dark,
  proving the tint path works; with the pass-6 tint (0.96) the throat read
  like a bright flat disc.
- **Truncated the visible throat** from all 5 stations to 2 (`0..2`): the
  first ring + one shared inner ring (station 1, ~14 mm behind the rim)
  still gives real depth / the boundary loop, but the full 5-station funnel
  no longer fills the aperture.
- **Shadowed the throat**: tint shade 0.96→**0.55** at ring 0, then ×0.85
  (was 0.92); the rolled collar tint was also desaturated slightly from
  `[1.0,.82,.80]` to `[0.94,.84,.82]`.
- No geometry topology change: aperture cut, shared h-scaled first ring,
  body-triangle hidden list, and boundary loop count are unchanged.

## Effect / honest limitations

The oval is now a muted brown-pink shadowed depth instead of a bright pink
disc; at natural open state this reads more like a lumen.  **Not solved:**
the small bright "cap" polygon above the oval and the few jagged collar
facets remain (the normal/triangulation cause was not found); the throat
still reads flat-ish at extreme zoom.  Undercut / tucked thin shell for the
hood or minora was NOT attempted in this pass; perineal contour not added;
anus remains paused per prior agreement.

## Gates

- `foreplay-people --test people`: 23/23 pass (through-hole, rim continuity,
  h-scaled first-ring radius gate, wrap-rebuild, state determinism).
- `pelvic_skin_coupling_gate`: pass — rim/skin band (506 verts) ratio
  **0.8678** (<0.95); full band incl. throat reported separately.
- `pelvic_opening_gate`: unchanged (tet geometry untouched) 5/5 pass.
- `foreplay-anatomy --test pelvic_system`: 4/4 pass.

Renders: `docs/people/figures/vulva/p8-{neutral-closeup,open-closeup,neutral-under,open-three_quarter}.png`
(same camera set as pass 6).
