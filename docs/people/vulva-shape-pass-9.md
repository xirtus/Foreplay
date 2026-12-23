# Vulva surface pass 9 — clitoral-hood undercut attempt: "cat ears", reverted

**Mode:** ENGINE R&D, procedural only. Base `f99995a5` (pass 8, merged).

All code was reverted after the render failed. Only this record is committed.
Accepted code state remains `f99995a5`.

## What was tried

A thin overhanging hood-shell ribbon attached to real grid vertices:

- 18 angles along the upper glans arc, θ 0.35–π−0.35.
- Outer arc at R=0.0044h sampled from existing hood-crest grid vertices
  (`grid_at` index lookup: x = R cosθ, y = y_pubis−0.0108h + R sinθ).
- Three new inward rings, lathed around the glans centre:
  - R 0.0038h, lift +0.0007h
  - R 0.0030h, lift +0.0009h
  - R 0.0021h, lift +0.0002h (tip curls down over the top cap of the glans)
  with a `sin(πk/(n−1))^0.45` fade at the arc ends to join the skin.
- Quads outer→ring→…→tip; all triangles oriented toward +Z.

Measured: rest vertices 19709; glans-top strip (|x|<0.0006h around
yc+0.0021h) z max went 0.07074 → 0.07802 (+7.28 mm) — the shell really covers
the glans top. Boundary components after adding it:
`[2, 2, 2, 4, 30, 58, 560]` (several small extra loops appeared where the
18 outer arc vertices did not share edges with the grid triangulation).

## Result: visually rejected

The zoomed hood crop showed two **large bright cat-ear flaps** arching above
the glans (the shell's high lifts and wide angle range projected as loose
plates), far worse than the pass-6 height-field hood. Per lead's rule I
reverted the whole attempt (geometry and its temporary boundary-gate edits).

## Bright cap / diagnostic note (pass 8 follow-up)

The pass-8 near-black throat tint turned both the throat oval and the small
"cap" above it dark, so the cap is part of the throat/collar lining range,
not skin. Its exact ring is still not isolated; no new code this pass.

## Open

- undercut hood / minora: failed once, reverted (this doc)
- residual collar facets/cap still unresolved
- anus paused
