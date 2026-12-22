# Matched soft-tissue calibration capture

The shared cage fixture and its analytical control ran locally. The licensed Vellum and Otis waves are pending. The workspace has no `hython`, `hbatch` or `hconfig` on PATH, `HFS` is unset, and the searched application and package directories contained no Houdini installation. The Houdini references in Foreplay describe OSC or generic sessions. The relevant comments on Foreplay #4 provide no licensed host, HIP or capture. [Foreplay #4 handoff](https://github.com/xirtus/Foreplay/pull/4#issuecomment-7897078862)

## Run the shared control

```sh
study_dir=$(mktemp -d)
python3 -B scripts/persona_tissue_reference.py fixture "$study_dir/fixture.json"
python3 -B scripts/persona_tissue_reference.py analytic "$study_dir/fixture.json" "$study_dir/analytic.json"
python3 -B scripts/persona_tissue_reference.py compare "$study_dir/fixture.json" \
  "$study_dir/analytic.json" "$study_dir/analytic-metrics.json" --reference "$study_dir/analytic.json"
python3 -B -m unittest -v scripts.test_persona_tissue_reference scripts.test_persona_houdini_live
```

The fixture is a 120 × 180 × 180 mm cuboid divided into 12 positive-volume tetrahedra around an interior point. Point IDs 0–3 form the pinned base and IDs 4–7 form the free rim. +X is the compression axis, +Y is vertical and +Z is lateral. The driver includes both endpoints at 120 Hz. The anchor moves +80 mm during ticks 30–96 and returns at ticks 120–180. The indenter starts at X = 150 mm, reaches 96 mm at tick 300, dwells through tick 360, and withdraws by tick 420. The fixture has zero gravity and no initial strain or velocity.

The analytic control applies a 6 Hz, damping ratio 0.24 spring driven by negative anchor acceleration. It uses a separate volume-preserving frustum map for the imposed contact shape. The local result was 1.68851 mm vertical peak at tick 135, 175 ms vertical settling after the anchor stopped, and 20.88457 mm lateral bulge at full indentation. The whole-cage volume drift was 2.22 × 10⁻¹⁴ percent at p95, with no inversions, pin drift or penetration. These are checks of the controlled geometry, analytic spring and scoring pipeline. The imposed contact map provides a volume and sign check for the physical captures rather than a calibrated material response.

## Prepare the licensed runs

1. Use the same generated `fixture.json` across both solvers. Configure frame 1 as tick 0 at 120 FPS. Load the nine rest points and 12 tets with their existing indices. Append the scalar integer point attribute `source_id` in order and the string detail attribute `fixture_sha256` with the SHA-256 of the exact JSON bytes. In a Python SOP, `geo.createPoints` and `geo.createTetrahedronInPlace` can build the tetrahedra directly. Compare frame 1 with the fixture rest before solving. [Houdini Geometry API](https://www.sidefx.com/docs/houdini/hom/hou/Geometry.html)
2. Use the driver as animated Y translation of the target pins and as the moving X position of the plate. Use a large flat collision face oriented toward −X with enough height and width to avoid edge contact. Start at X = 150 mm. Keep the collision thickness and solver shape offset in the settings receipt. Freeze gravity to zero. Cook a rest control and the full driver. Bake geometry into fixture world coordinates before sampling.
3. In Vellum, use tet stretch and preservation of volume, hard Pin to Target for base IDs 0–3, and separate pinned target and plate geometry. The coarse solve gives a matched topology baseline. Record device, mode, actual substeps and iterations, constraint stiffness and damping, collision settings, and capture elapsed time. Fit the attachment and damping on the anchor pulse before comparing compression. [Vellum Constraints](https://www.sidefx.com/docs/houdini/nodes/sop/vellumconstraints.html) · [Vellum ARAP](https://www.sidefx.com/docs/houdini/vellum/arap.html)
4. For Otis, use the same driver with dynamic solving, matching physical settings and pinned simulated plate geometry. Compare fused and sliding shell/core in Houdini 22. Start with 8 substeps at 120 FPS and 10 iterations, which has the same substeps per second as SideFX's 40 at 24 FPS starting point. Record collision groups, material and fiber settings, core masks, attachment and shell/core stiffness, friction, damping and velocity blending. Use the generic Otis setup for independent muscle/bone geometry. A separated shell and core introduces additional topology. Sample the nine common probes onto a dedicated output via fixed rest bindings and keep native solver volume and topology checks in the host receipt. [Otis Solver](https://www.sidefx.com/docs/houdini/nodes/sop/otissolver.html) · [H22 sliding support](https://www.sidefx.com/docs/houdini/news/22/muscles.html) · [Otis configuration](https://www.sidefx.com/docs/houdini/muscles/otissimulation.html)
5. Expose a cooked SOP downstream of the solver that contains exactly the nine `source_id` probes. Preserve the fixture digest attribute. Set the settings JSON for each solve to the actual parameters, backend, driver digest, point binding method and redistribution terms. Keep solver geometry and pin/collider captures separately for debugging. The exporter samples the prepared network and checks the solver type, direct ancestry, frame rate, digest, IDs, positions and recorded host version. It was checked against published HOM API signatures. The first licensed run must verify the exporter and all prepared Houdini networks. [Houdini HOM](https://www.sidefx.com/docs/houdini/hom/intro.html) · [Houdini licenses](https://www.sidefx.com/products/compare/)

```sh
hython scripts/persona_tissue_reference.py houdini "$study_dir/fixture.json" \
  "$study_dir/vellum.json" "$study_dir/vellum.hip" \
  /obj/tissue/vellumsolver1 /obj/tissue/OUT_PROBES "$study_dir/vellum-settings.json" \
  --method vellum
hython scripts/persona_tissue_reference.py houdini "$study_dir/fixture.json" \
  "$study_dir/otis-sliding.json" "$study_dir/otis-sliding.hip" \
  /obj/tissue/otissolver1 /obj/tissue/OUT_PROBES "$study_dir/otis-sliding-settings.json" \
  --method otis-sliding
python3 -B scripts/persona_tissue_reference.py compare "$study_dir/fixture.json" \
  "$study_dir/otis-sliding.json" "$study_dir/otis-vellum-metrics.json" --reference "$study_dir/vellum.json"
```

The node paths in these commands are examples for the prepared project. Repeat the Otis command on the fused network with `--method otis-fused`. Additional captures should use distinct filenames. Capture cost measures the exporter's sequential wall time including Houdini cooking. Runtime p95 cost needs a dedicated engine benchmark.

## Interchange and comparison

The capture schema is `foreplay.persona.tissue-capture/1`. It stores `fixture_sha256`, `method`, `sample_hz` (120), `space` (`anchor-local XYZ metres`), a nonempty `provenance` object, and `samples`. Each sample has its ordered integer `tick` and `points_m` in source-ID order. Foreplay can emit `method: "foreplay"` with the same driver during native runtime replay. The comparison rejects incompatible sources, damaged tracks and incomplete Houdini provenance before writing a report. Treat the Houdini metadata as a capture receipt and retain the HIP and logs for independent replay.

The comparison reports per-capture peak, timing, decay-to-threshold, lateral bulge, whole-cage p95 volume drift, minimum signed relative tet volume, inversion samples, maximum pin error, p99 contact penetration, maximum rim-to-plane clearance during the dwell and final residual. A paired capture also yields p95 and maximum point distance, free-rim errors scored separately during locomotion and contact, and peak-time delta. The first cage gates are zero inverted samples, p95 whole-cage volume drift under 3%, pin error under 0.5 mm, p99 penetration under 2 mm, contact-interval bulge over 1 mm, and maximum rim-to-plane clearance under 2 mm during the dwell. The clearance gate detects a cage that retracts entirely away from the moving plate. Report volume and inversions on the common cage and on each solver's own topology. The tool writes metrics for a well-formed input and reports physics criteria as separate booleans.

Read `pulse_peak_vertical_time_delta_ms` as a signed difference in response timing across matched simulation ticks. It measures the anchor-driven segment before contact. The full-clip peak time can also include contact-induced cross-axis motion. Settling is measured from anchor stop to the first sample after the final 0.1 mm threshold crossing before contact, with no settling value if the signal is still above the threshold at tick 239. Measure processing latency separately from waveform timing. An observed 120 Hz tick difference corresponds to 8.33 ms of simulated time. The imposed frustum does not calibrate near-field material dynamics.

## Calibration matrix

Run these comparisons on the same timeline before transferring values to the clothed character. Report which gates were attempted and passed. The analytical control ran locally. The DCC rows await a licensed host. [Approach selection and production gate details](secondary-motion-research.md)

| Comparison | Measure and gate |
| --- | --- |
| 1. Analytical spring control | Reproduce the first local peak and settling within 0.05 mm and one tick. |
| 2. Foreplay analytical fallback | Match the shared anchor pulse within 0.1 mm at each common rendered tick. |
| 3. Vellum hard pins with edge + volume | Pass fixture gate booleans and retain positive signed tet volumes across the contact interval. |
| 4. Vellum ARAP plus volume | Improve held-out shear or boundary error against edge + volume by 25% when repeating at the same tet count. |
| 5. Vellum soft attachment sweep | Match fixed-base pin tolerance and record free-rim peak change for two attachment falloffs. |
| 6. Constraint damping sweep | Keep peak within 10% while varying settling time in the intended direction. |
| 7. Vellum temporal convergence | Double substeps and check p95 point change under 0.5 mm and p95 volume drift change under 0.5 percentage points. |
| 8. Vellum spatial convergence | Refine the cage at fixed physical settings. Compare the same probe IDs with the same gate as temporal convergence. |
| 9. Otis fused | Pass fixture gates and retain the host's native-tet volume/inversion logs. |
| 10. Otis shell/core sliding | Add a matched tangential plate pass to discriminate sliding from fused behavior. Target slip within 2 mm on held-out motion. |
| 11. Otis damping model A/B | Compare constraints-only and inertia damping with equal pin error and record rise time, peak and settling separately. |
| 12. Otis velocity blending sweep | Confirm chosen blend reduces high-speed lag by 25% and preserves at least 80% of unblended rebound on a held-out pulse. |
| 13. Foreplay close-up CPU cage | Pass the fixture gates, then target p95 paired probe error under 2 mm and close-up solve and application under 0.30 ms p95 on the M5 reference. |
| 14. Clothes and asymmetric contact | Use the original clothed Persona source plus the shared driver. Verify cloth/body penetration under 2 mm p99 before accepting support, slipping and return to rest. |
