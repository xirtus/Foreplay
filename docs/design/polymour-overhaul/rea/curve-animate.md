# REA study card: Curve Animate (register T31)

**Reference (public release notes, read 2026-12-22):**
<https://www.sidefx.com/products/whats-new-in-h22/>
**Implementation:** `crates/foreplay-polyamour/src/curve_animate.rs` (`SopOp::CurveAnimate`,
`CurveTrack`)
**Provenance:** clean-room. Only the public release-notes page was read. No SideFX text, code
or assets are in the repo.

## What the Houdini feature does (our summary)

It animates a curve's positions, tangents and even its point count, with smooth
interpolation between states. A related morph mode blends curve profiles without
self-intersection, which helps animate revolved models.

## What Polymour does (real-time angle)

- **Arc-length correspondence.** Every key is resampled to one count by normalised arc
  length, so keys with different counts animate together.
- **Alignment before interpolation.** Each key is aligned to the previous one (cyclic shift
  and direction for closed curves, direction for open), so the correspondence never jumps
  around the loop.
- **Stored as time-indexed deltas** from the first key (`CurveTrack`, serialisable).
  Sampling interpolates deltas linearly or with Catmull-Rom, so keyed times reproduce the keys
  exactly. The operator writes `curveu` and `anim_velocity` for motion blur and for driving
  SectionLoom.

## Acceptance tests (`curve_animate::tests`)

| Gate | Test |
|---|---|
| Keys exact at keyed times; shifted and reversed keys keep every point's angle (no correspondence jump) | `keys_are_exact_and_correspondence_is_stable` |
| 6- and 10-point keys resampled to one count; bit-identical; track JSON round trip | `operator_resamples_different_counts_and_round_trips` |

## Not yet done

- No shape matching beyond shift/reversal (no feature-based correspondence).
- No self-intersection check or guard on the in-between curves.
- Not yet wired to the editor timeline; time is a parameter.
