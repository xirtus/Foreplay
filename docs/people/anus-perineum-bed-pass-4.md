# Posterior perineum bed pass 4 — rest seam crossings 0 (shaped front window)

**Date:** 2026-12-23. **Mode:** ENGINE R&D. **Branch:** `codex/genny-vulva-final-tune`
on `f4930bb9` (round-9 composed candidate = perineum pass 3 + visibility fix).
**Status:** rest bed-vs-kept-body seam crossings **0** (new active gate), all six
`perineum_anus_gate` tests pass and every other active gate stays green.
Walk 0.3 s seam crossings 2→1 (not gated). Tet contract documented/API only;
pucker unchanged; no fresh render this pass. Visual acceptance NOT claimed.

## 1. Baseline was 2 rest / 3 Walk — pass 3's number had drifted

After the round-9 composition (minora + visibility work moved the anterior
bed's hidden set), `anus_seam_probe` on `f4930bb9` reports **2** rest crossings
and **3** at Walk 0.3 s, not the 1 quoted in the pass-3 doc (that count was on
the pre-minora anterior block). Both rest crossings are at the **front lateral**
block boundary, not the rear/low one pass 3 chased:

| bed tri | centre (m) | kept body tri | centre (m) |
|---|---|---|---|
| 2694 | (0.0196, 0.8007, 0.0493) | 15871 | (0.0204, 0.8000, 0.0504) |
| 7946 | (0.0169, 0.7837, 0.0472) | 15874 | (0.0254, 0.7868, 0.0560) |

All four bed tris have two vertices on the block boundary; the kept triangles
are the big partial-window neighbours (one vertex at x 0.0414, outside the
0.02395 m half-width). The lift leaves the welded edge on the concave side of
that neighbour, so *any* nonzero lift crosses (tapering the lift to ~20 % at
z 0.047 still crosses).

## 2. Fix: shaped front window (midline keeps 78 mm, lateral front stops at 40 mm)

`PerineumBed::build`'s vertex window now uses the front limit

```
zmax(x) = 0.078  if |x| < 0.008 m (the midline strip the arc gate samples)
          0.040  otherwise
```

(the rest of the window is unchanged: half-width 0.0144 h, y 0.65..0.875,
zmin −0.050). The midline strip keeps the full front window so the arc/raphe
gate (samples z ≤ 37.8 mm) is untouched; the lateral front is cut below the
concave kept triangles. This is the only change to geometry.

| metric | pass 3 doc | round-9 baseline | pass 4 |
|---|---|---|---|
| robust rest seam crossings | 1 (stale) | **2** | **0** |
| robust Walk 0.3 s seam crossings | 1 (stale) | 3 | 1 |
| boundary-edge contacts rest / Walk | 792 | 752 / 826 | 737 / 774 |
| kept body tris in bbox | 120 | 120 | 134 |
| bed self-intersections rest / Walk | 0 / 0 | 0 / 0 | 0 / 0 |
| pucker same-radius span | 2.698 mm | 2.741 mm | 2.741 mm |

New active test `perineum_bed_has_no_rest_seam_crossings_with_kept_body`
(`perineum_anus_gate` now 6 tests) scans every kept body triangle in the bed
bbox with the robust f64 test. The counter is now a library function,
`foreplay_people::perineum_bed::count_seam_crossings`, so probe and gate use the
same code.

## 3. Probes tried this pass (robust counter, ~95 runs)

| approach | result |
|---|---|
| half-width sweep 0.010–0.030 h (15 values) | best 2 @ 0.0144 h (current); all others 4–24 |
| flat zmax sweep 0.040–0.100 (12) | **0 rest @ zmax 0.040** but midline arc gate fails (53 mm) and Walk 1 |
| zmin sweep −0.030..−0.090 (11) | 2–3, none 0 |
| ymax sweep 0.84–0.91 (12) | unchanged 2 |
| ymin sweep 0.60–0.84 (14) | 2–18; below 0.78 the block drops under 16 tris/panics; none 0 |
| front lift taper (z) 8 combos incl. hard holds 0.042–0.046 | 1–7 rest (moves the crossing to the taper wall) |
| lateral lift taper (x) 12 combos | 2–5 rest |
| adaptive absorb of crossing kept tris (rest only, 26 tris, 8 rebuilds) | rest 0, Walk 6; **breaks** disjoint gate (touches anterior vertex) + SI |
| adaptive absorb rest+Walk (14 tris, 5 rebuilds) | rest 0, **Walk 0**; **SI 4579 rest / 86 Walk**, disjoint gate fails (anterior vertex 5933) → rejected |
| absorb one-ring of crossing tris | 540 tris, blow-up (61 crossings at sweep 15) |
| absorb edge-neighbour ring | blows up similarly |
| local seam relief (halve lift of crossing tris, 16 sweeps) | rest 1, Walk 2, **SI 18 rest & Walk** → rejected |
| flat zmax 0.040 alone | rest 0, but arc gate fails 53 mm (why the window is shaped, not cut) |
| **shaped midline window (chosen)** | **rest 0, Walk 1, SI 0, all 6 perineum gates pass** |

Conclusion: a geometry-side closure (absorb / relief / taper) always moves the
fracture and breaks SI or disjointness; only moving the *boundary* where the
concave neighbours live — the shaped window — resolves it cleanly.

## 4. Tet anchor contract — decision (documented + API, not moved)

`foreplay_anatomy::pelvic_system::anal_intro_center(h, y_pubis, z_pubis)` now
exposes the corrected external anus centre (same as
`crotch::targets(..)[2]` / `PerineumBed::anus_center`). Contract decision:
the pending move is `an0 → anal_intro_center` and `an1` re-aimed along the
canal axis (from the external ring inward/up), with the four
`pelvic_anus_quadrant_*` pull groups following the same two anchors. This
pass does **not** change the tet tube or quadrant tets (that is an anatomy
`with_pelvic_system` change with its own gates: rim count, 4 open rims, tet
groups), so the funnel stays closed and no anatomy gate is disturbed. The old
legacy anchor (`y − 0.055 h, z − 0.030 h`) is still what the tets use.

## 5. Pucker / visuals

No change: `ANUS_PUCKER_AMPLITUDE = 0.55 mm`, 10 folds, gate span **2.741 mm**
(threshold 0.5–4.0 mm), pore depth unchanged. No fresh render this pass (the
timebox hit); the pass-2 figures `docs/people/figures/anus/pb2-*` remain the
latest, and the pucker is still visually faint at natural scale — **not
visually accepted**. A stronger pucker / open pore into the canal needs the
tet-anchor move above plus new under/rear renders.

## Gates (release, active, all run at this HEAD)

| suite | result |
|---|---|
| `perineum_anus_gate` | **6 passed** (new rest seam gate) |
| `people` | 30 passed |
| `vulva_mesh_measure` | 16 passed, 5 ignored |
| `pelvic_pose_coupling_gate` | 2 passed |
| `skin_bed_seam_gate` | 1 passed |
| `vulva_layer_occlusion_gate` | 2 passed |
| `crotch_front_resurface_gate` | 2 passed |
| `crotch_resurface_gate` | 2 passed |
| `grip` | 1 passed |

## Reproduce

```
cargo run --release -p foreplay-people --example anus_seam_probe
cargo run --release -p foreplay-people --example anus_si_probe
cargo test --release -p foreplay-people --test perineum_anus_gate
```

## Still open

1. Walk 0.3 s seam crossings **1** (rest is 0; only rest is gated). The one
   Walk crossing is a posed mismatch, not a rest seam.
2. Tet anchor: `anal_intro_center` API exists, the tet tube/quadrants are not
   moved yet (funnel closed).
3. Pucker faint at natural scale; no fresh renders; not visually accepted.
4. The seam count is sensitive to the anterior bed's hidden set: the new rest
   gate is the regression guard (it caught the 1→2 drift).
