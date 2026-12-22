# Persona tissue cage contact check

The local calibration uses a nine-point, 12-tetrahedron cage with four hard pins, an animated anchor, and a 20% moving-plane compression at 120 Hz. The capture runs the tetrahedral solver and kinematic plane projector used by Player's close-up tier. It writes the input and solver-source digests, every solved point, the solver parameters, and each rollback tick.

## Before contact-local volume compliance

The first stock replay rolled back 48 times, starting on tick 284. Because a rollback restores the skinned cage, the emitted points penetrated the moving plane by 24 mm at p99 during contact. The independently measured signed volumes remained positive and hard pins stayed exact in world space.

| Capture | Rollbacks | p95 volume drift | p99 penetration | Peak contact bulge |
| --- | ---: | ---: | ---: | ---: |
| Analytical frustum, canonical plane | — | ≈0% | 0 mm | 20.88 mm |
| Stock cage, canonical plane | 48 | 5.716% | 24.00 mm | 29.97 mm |
| Initial diagnostic, canonical plane | 0 | 2.341% | 0 mm | 70.32 mm |
| Initial diagnostic, oblique plane | 99 | 0.00022% | 41.57 mm | 69.41 mm |
| Coarse sweep selection, canonical plane | 0 | 2.737% | 0 mm | 50.02 mm |
| Coarse sweep selection, oblique plane | 0 | 1.084% | 0 mm | 45.03 mm |

The initial diagnostic uses 24 iterations and four substeps, zero volume compliance, edge compliance of `2e-4`, and a 100 mm displacement cap. Its rotated and translated canonical replay preserved contact and matched the untransformed cage to 0.00385 mm p95 point error. Its 70.32 mm canonical bulge was 49.44 mm above the analytical comparator. The oblique case tilts the plane 8.2° relative to the cage. Its near-zero volume drift includes the repeated resets, so the native gate also checks zero rollback and independent clearance.

The coarse sweep varied edge compliance from `3e-5` to `4e-3`, damping from 11 to 64 s⁻¹, two or four substeps, and 60 or 100 mm displacement caps. Fifteen of 48 configurations passed the canonical geometric checks. Six of the eight canonical finalists passed the oblique checks. The lowest canonical point-error selection had 19.72 mm p95 error against the analytical frustum. It used edge compliance `2e-4`, damping 64 s⁻¹, two substeps, and otherwise the initial diagnostic settings. The 60 mm cap variant passed the canonical geometry gate and then failed the oblique gate with 103 rollbacks.

The refined sweep tested 216 configurations. Edge compliance ranged from `5e-6` to `2e-4`, volume compliance from zero to `5e-13`, damping from 32 to 64 s⁻¹, and the iteration count from 12 to 24. The sweep used two or four substeps and a 100 mm displacement cap. Of the 174 configurations that passed the canonical geometry checks, 153 also passed the oblique checks. The top canonical-only fit reached 23.92 mm bulge and 13.17 mm p95 point error, but its 3.866% oblique volume drift exceeded the 3% threshold.

## With contact-local volume compliance

The stock replay rolled back 73 times, starting on tick 287. It again penetrated the moving plane by 24 mm at p99. Stock settings still failed the contact and rollback gates.

| Capture | Rollbacks | p95 volume drift | p99 penetration | Peak contact bulge |
| --- | ---: | ---: | ---: | ---: |
| Stock cage, canonical plane | 73 displacement | 0.000526% | 24.00 mm | 27.24 mm |
| 24-iteration, four-substep diagnostic, canonical plane | 0 | 0.0000065% | 0 mm | 35.70 mm |
| 24-iteration, four-substep diagnostic, oblique plane | 1 inversion | 0.0000254% | 0 mm | 43.79 mm |
| Refined exploratory selection, canonical plane | 0 | 0.602% | 0 mm | 26.09 mm |
| Refined exploratory selection, oblique plane | 0 | 0.608% | 0 mm | 28.92 mm |
| Refined exploratory selection, held-out counter-oblique plane | 0 | 0.585% | 0 mm | 23.07 mm |

The selected exploratory configuration uses edge compliance `1.2e-4`, zero global volume compliance, damping 64 s⁻¹, 18 iterations, two substeps, and a 100 mm displacement cap. The earlier straight run had 14.77 mm p95 point error and 5.21 mm extra bulge against the analytical comparator. A second plane tilted 9.65° was held out from selection. Its dwell gap stayed within 0.0011 mm, and the three exploratory captures had exact hard pins in world space. The configuration is a geometry candidate pending independent appearance and material calibration.

The separately implemented Chaos Flesh solver in `foreplay-physics/src/neural_deform.rs` passed its 18 native tests, including all five tetrahedral equilibrium, recovery and floor-interaction cases. Player’s close-up cage uses the Persona implementation. The standalone physics tests measure a different solver and fixture.

## Reproduce

[Native capture source](../../scripts/persona_tissue_foreplay.rs) can be compiled with `rustc --edition 2024 -O -L dependency=target/debug/deps` against the workspace `bevy_math`, `serde`, `serde_json` and `sha2` libraries by passing each as `--extern <name>=<path to rlib>`. The [local study](../../port_mounts/persona-tissue-calibration/) carries the input, captures, comparisons, and sweep procedure. Use a new directory for each run.

```sh
python3 -B scripts/persona_tissue_reference.py fixture "$study/fixture.json"
python3 -B scripts/persona_tissue_reference.py analytic "$study/fixture.json" "$study/analytic.json"
"$capture" "$study/fixture.json" "$study/stock.json" identity stock
"$capture" "$study/fixture.json" "$study/oblique.json" oblique iterated
"$capture" "$study/fixture.json" "$study/held-out.json" counter-oblique "$config"
python3 -B scripts/persona_tissue_foreplay_check.py "$study/fixture.json" "$study/stock.json" "$study/stock-check.json"
python3 -B scripts/persona_tissue_foreplay_check.py "$study/fixture.json" "$study/oblique.json" "$study/oblique-check.json"
python3 -B scripts/persona_tissue_foreplay_check.py "$study/fixture.json" "$study/held-out.json" "$study/held-out-check.json"
jq -e '.passed == false and .capture.provenance.displacement_rollbacks > 0 and .capture.contact_penetration_p99_mm > 2' "$study/stock-check.json"
jq -e '.passed' "$study/held-out-check.json"
```

Use the [exploratory configuration from the study](../../port_mounts/persona-tissue-calibration/exploratory-config.json) for `$config`.

```json
{
  "density_kg_m3": 1000.0,
  "edge_compliance": 0.00012,
  "volume_compliance": 0.0,
  "contact_local_volume_compliance": 1e-8,
  "damping_per_second": 64.0,
  "max_displacement_m": 0.1,
  "iterations": 18,
  "substeps": 2
}
```

The local search found no `hython`, `hbatch`, or `hconfig` and no matching Vellum or Otis project in the checked Persona and Foreplay fixture paths. Calibration against material appearance, layered sliding, and clothing requires native captures from a licensed Houdini host with the same cage, driver, pin IDs, and frame rate. [Matched capture protocol](secondary-motion-research.md)
