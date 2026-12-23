# Crotch resurfacing pass 2 — anterior recess (on the WIP PCHIP Y registration)

**Date:** 2026-12-23. **Mode:** ENGINE R&D, numeric only.
**Branch:** `codex/genny-vulva-registration` on top of `1dc54ea6`.
**Status:** layer-level proof on the WIP Y map; not wired into `Person::new`.

## What landed

- `crotch::resurface_front(pos, y_pubis, z_pubis, height, sex)` in
  `crates/foreplay-people/src/crotch.rs` — recedes anterior skin in **z only**:
  cosine falloff in x (half-width `.01803 h`), linear (two-row) depth profile
  in y, smooth tapers below/above the anterior block, `(1−sex)` blend.
- `Person::resurface_crotch_front(&mut self) -> usize` — the public opt-in.
- Fixed the WIP rebuild clamp: `ap_ry0` in the `y_pubis` drift clamp was the
  retired `0.001995 h` while the WIP aperture is `VULVA_APERTURE_RY_H*h`
  (`.00110 h`). With the old radius, `rebuild_pelvic` shifted `y_pubis`
  by `+0.00049 m`, moving every registered landmark up 0.5 mm. After the fix
  `y_pubis` stays `.84178`; y landmarks land within 0.2 mm of target.
- Gate `crates/foreplay-people/tests/crotch_front_resurface_gate.rs`
  (build woman 12 → `resurface_crotch_front()` → `rebuild_pelvic()`).
- Probe `examples/vulva_front_probe.rs`; renders `examples/crotch_front_view.rs`.

## Measured (woman 12, after Y map, after `rebuild_pelvic`)

| landmark | y target | y after | z before | z after | z target | error |
|---|---:|---:|---:|---:|---:|---:|
| glans | .84066 | .84045 | .08071 | **.07204** | .07038 | +1.66 mm |
| introitus seam | .83874 | .83875 | .07669 | **.06711** | .06889 | −1.78 mm |
| fourchette | .83622 | .83625 | .07542 | **.06646** | .06476 | +1.70 mm |

- 10 vertices moved (z only). Topology untouched (same 36874 tris, same vertex
  count); closed-manifold edge check passes; 0 degenerate tris.
- Crotch-zone self-intersections: **0 before, 0 after** (strict
  triangle-triangle test shared verts excluded).
- Silhouette IoU before→after (2 mm cells): **front 1.00000**, **side
  0.99904** (the front pubis profile recedes ~10 mm; a real side-profile
  change from the recess).
- Layer coupling: `pelvic.place(rest_skin)` equals stored rest_positions
  (≤1e-4). Rest pose and Walk 0.4 s finite.
- Man unchanged (`resurface_crotch_front()` returns 0; skin byte-identical).
- `crotch_front_resurface_gate` 2/2 pass.

Why ±1.7 mm and not exact: the anterior vulva block of the MHR mesh is only
**two vertex rows** tall (y_pubis − .00281 h and + .00963 h). With the global
`Basis` topology shared (vertex count/connectivity fixed), the only z profile
available between them is linear → 2 degrees of freedom for 3 anchor depths;
the pair above is the minimax fit (max |error| 1.78 mm). Exact landing needs
a third anterior row (local subdivision) — a topology change, out of this
slice.

## Is the pass-1 `resurface_crotch` also needed?

**No for this slice; do not stack it with the Y registration as-is.** Front
recess alone lands all three registered depths. Applying pass-1
`resurface_crotch()` then `rebuild_pelvic()` on this branch moves `y_pubis`
from .84178 to **.84478** (+3.0 mm; the bottom sample rows stop hitting after
the lift, so the clamp re-registers the landmark) and the registered y
anchors leave their targets (glans y .84378, z .08616). So the pass-1 lift is
not part of the anterior path; it stays the separate perineal/anal-arc
enabler. (After the clamp-radius fix here, `resurface_crotch` alone still
shifts the landmark because the bottom rows miss — that is its old
integration blocker.)

## Risks / next

- The recess is a 2-row linear approximation: glans/fourchette are ~1.7 mm
  in front of target, introitus ~1.8 mm behind. Passing a ±2 mm gate.
- Rebuild depends on the WIP Y registration (not gate-green at `1dc54ea6`);
  `crotch_front_resurface_gate` measures only the recess + rebuilt layer
  landmarks, not the whole vulva gate set.
- The clamp fix (aperture radius in the drift check) is part of this commit;
  if the registration agent reworks `rebuild_pelvic`, keep that substitution.
- Side silhouette IoU .99904 is the real cost of receding the pubic front
  skin; the six-reference body gate was not run (not on this branch).
- Renders: `docs/people/figures/crotch/front_after.png`,
  `front_after_three_quarter.png`, `side_after.png`,
  `front_before_skin.png`, `front_after_skin.png`.

## Reproduce

```
cargo test --release -p foreplay-people --test crotch_front_resurface_gate -- --nocapture
cargo run --release -p foreplay-people --example crotch_front_view -- OUT_DIR
cargo run --release -p foreplay-people --example vulva_front_probe
```
