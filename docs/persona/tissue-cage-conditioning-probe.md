# Tissue cage rest conditioning probe

The canonical 12-tet cage was already centered. Moving its single interior point 0.10 mm from the pinned face produced a deliberate sliver. Relocating that point to the boundary centroid repaired the sliver without changing the eight boundary vertices, pin IDs, ordered tet indices or total rest volume. This experiment reads the canonical fixture generator and writes its own metrics to stdout. [Matched calibration fixture](secondary-motion-capture.md)

## Measured results

The minimum scaled volume is the smallest `6V / L³` across the cage, where `V` is signed rest tet volume and `L` is the longest edge of that tet. The maximum condition is the largest `||Dm||F × ||Dm⁻¹||F / 3` across all tet corners, with `Dm` built from the three edges leaving a corner. Higher scaled volume and lower condition are preferable.

| Cage or candidate | Minimum scaled volume | Maximum normalized condition |
| --- | ---: | ---: |
| Canonical starting cage | 0.117851130 | 2.391149 |
| Sliver starting cage | 0.000196419 | 1,735.690735 |
| Boundary centroid | 0.117851130 | 2.391149 |
| Deterministic worst-volume search | 0.117850723 | 2.694371 |
| Search with condition as a tie-break | 0.117850723 | 2.391159 |

The centroid gave a 600-fold increase in the minimum scaled volume and a 99.862% reduction in worst condition for this sliver. All variants kept total rest volume at 0.003888 m³ to float64 precision. Both searches left the canonical point in place. The volume-only search tried 676 candidates on the sliver, rejected 19 for invalid signed volumes and 643 for lack of improvement, and accepted ten moves. The tie-break search tried 806 candidates and converged within 0.60 µm of the original interior point.

The first verifier expected the volume-only search to return within 5 µm of the canonical point. It failed because the minimum-volume objective was nearly flat tangentially once the limiting face volumes matched. The candidate remained about 43 mm away while reaching the target scaled volume. A condition tie-break distinguished the offsets. The final gate checks improvement in both reported measures and preservation of volume, allowing different points when the primary objective is equivalent.

## Authoring status

The centroid is the best result for this rectangular cage, and the search is an independent probe for the general objective. A production cook would need multiple editable points, an explicit boundary and layer interface contract, embedding remap and recook, and a check that smaller slivers still produce correct dynamic measurements at the same stiffness. Moving an interior point redistributes per-tet masses and changes strain response even when the outer shape and total volume match. Existing barycentric bindings to tets touched by the move need to be reconstructed from their rest samples. Treat these numbers as rest conditioning evidence. The contact press, garment interactions, and Houdini comparisons do not follow from this measurement.

```sh
python3 -B scripts/persona_tissue_cage_conditioning.py
```
