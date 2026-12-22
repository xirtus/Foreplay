# Persona cage resolution benchmark

The canonical 12-tet fan, 384-tet grid and 1,296-tet grid share the same 0.12 × 0.18 × 0.18 m rest envelope, pinned base and 481 exact 120 Hz samples. Every grid uses a conforming six-tet split per cell. The body and plate go through the normal portable GLB preview with the authored close-up extension. The same GLB is played in spring and tetrahedral modes. [Matched driver](secondary-motion-capture.md) · [Independent FEM reference](tissue-fem-reference.md)

The canonical nine probes retain their identity on each grid and travel in the standard capture. The timing receipt scores every actual cage tet and point separately. This avoids attributing the nine-probe proxy's volume to the dense mesh. Body draw vertices include the internal cage probes for the benchmark. A production mesh can bind its visible surface to a separate cage.

## Reproduce

```sh
study_dir=$(mktemp -d)
python3 -B scripts/persona_tissue_reference.py fixture "$study_dir/fixture.json"
cargo build --release -p foreplay-polyamour --bin persona-sculpt
cargo build --release -p foreplay-player --bin persona_tissue_benchmark

python3 -B scripts/cook_persona_tissue_benchmark.py "$study_dir/fixture.json" "$study_dir/fan"
python3 -B scripts/cook_persona_tissue_benchmark.py "$study_dir/fixture.json" "$study_dir/grid4" --cells-per-axis 4
python3 -B scripts/cook_persona_tissue_benchmark.py "$study_dir/fixture.json" "$study_dir/grid6" --cells-per-axis 6

for density in fan grid4 grid6; do
  target/release/persona-sculpt tissue-attach \
    "$study_dir/$density/matched-source.glb" "$study_dir/$density/close-up.json" "$study_dir/$density/profiled.glb"
  for actors in 1 16 64; do
    target/release/persona_tissue_benchmark "$study_dir/fixture.json" \
      "$study_dir/$density/profiled.glb" "$study_dir/$density-$actors" "$actors"
  done
done
```

The optional actor count instantiates independent previews and times their aggregate serial updates. It exercises native CPU clip/state advancement and CPU draw-data assembly. GPU upload, presentation, full character art and parallel scene scheduling require their own measurements. Each capture contains actor 0's nine-probe trace. Each timing JSON contains aggregate CPU p50/p95, dense per-tet geometry measurements and the summed solver counters from every actor.

## Measured native Player results

These are optimized arm64 Player CPU measurements from an Apple M5 running macOS 27.0.1. The local verifier built the live Persona and portable Player modules with `rustc --edition 2024 -O` against the workspace's cached dependency archives. The command above is the normal workspace build route. Exact SHA-256 of the shared fixture is `b4956b9bc6dc33169cea4ff0345ff5a258a14e69c7f45cefa117910ab9c13c05`. The workload ran 480 timed advances per mode and emitted 481 probe samples, including the initial pose.

### Common settings, default contact compliance

All rows use the same authored edge and volume compliance, material density, 1 substep and 4 iterations. The default local volume compliance during contact is 10⁻⁸ m⁵/N. Spring matched the same nine-probe pulse exactly at every density. The spring control penetrated the plate during compression.

| Tets | Actors | Spring advance / draw p95 | Tetrahedral advance / draw p95 | Whole-cage volume drift p95 | Penetration p99 | Rollbacks / unsatisfied contact ticks |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12 | 1 | 0.001 / 0.010 ms | 0.006 / 0.004 ms | 1.493% | 0 mm | 0 / 0 |
| 12 | 16 | 0.034 / 0.088 ms | 0.077 / 0.047 ms | 1.493% | 0 mm | 0 / 0 |
| 12 | 64 | 0.119 / 0.352 ms | 0.335 / 0.230 ms | 1.493% | 0 mm | 0 / 0 |
| 384 | 1 | 0.002 / 0.033 ms | 0.128 / 0.038 ms | 2.233% | 0 mm | 0 / 0 |
| 384 | 16 | 0.019 / 0.297 ms | 1.770 / 0.386 ms | 2.233% | 0 mm | 0 / 0 |
| 384 | 64 | 0.135 / 2.276 ms | 8.207 / 2.521 ms | 2.233% | 0 mm | 0 / 0 |
| 1,296 | 1 | 0.002 / 0.050 ms | 0.492 / 0.099 ms | 0.495% | 24 mm | 81 / 81 |
| 1,296 | 16 | 0.021 / 0.747 ms | 7.858 / 1.540 ms | 0.495% | 24 mm | 1,296 / 1,296 |
| 1,296 | 64 | 0.150 / 4.076 ms | 27.316 / 5.589 ms | 0.495% | 24 mm | 5,184 / 5,184 |

The default 1,296-tet run failed. Its high-volume-restored rollback frames produce a low apparent drift while letting the plate penetrate. At 384 tets the worst-element relative volume error was 57.41% p95 despite the valid whole-cage volume and zero penetration. The one-actor 384-tet rim differed by 24.01 mm p95 from the 12-tet run during contact.

### Common settings, tested contact compliance

Recook with `--contact-volume-compliance 1e-12` on each variant. The cage points, topology, anchor pins, source animation and 1×4 solve settings stay fixed for each comparison.

| Tets | Actors | Tetrahedral advance / draw p95 | Whole-cage volume drift p95 | Minimum signed tet volume ratio | Penetration p99 | Rollbacks / unsatisfied contact ticks |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12 | 1 | 0.005 / 0.003 ms | 1.574% | 0.902 | 0 mm | 0 / 0 |
| 384 | 1 | 0.154 / 0.040 ms | 1.182% | 0.871 | 0 mm | 0 / 0 |
| 1,296 | 1 | 0.473 / 0.096 ms | 2.172% | 0.665 | 0 mm | 0 / 0 |
| 1,296 | 16 | 9.182 / 1.930 ms | 2.172% | 0.665 | 0 mm | 0 / 0 |
| 1,296 | 64 | 57.246 / 11.060 ms | 2.172% | 0.665 | 0 mm | 0 / 0 |

At 1,296 tets, local compliance floors from 10⁻¹⁰ to 10⁻¹⁵ m⁵/N passed the whole-cage drift, contact and rollback checks at one actor. At the 10⁻¹² floor, peak lateral bulge was 33.54, 14.18 and 15.05 mm for 12, 384 and 1,296 tets. The latter pair differed from the tuned 12-tet rim by 45.74 and 51.72 mm p95 through contact. Greater density and better stability leave mesh-resolution sensitivity in the deformation. The 1,296-tet tier needs more work on shape fidelity and cost before broad use. The nine-probe proxy volume drift was 10.93% and 10.73% for the tuned 384/1,296 cases. Use these sample positions for comparing landmarks and use the actual dense metrics for volume acceptance.

Increasing the 384-tet default from 1×4 to 1×12 dropped whole-cage p95 drift from 2.233% to 0.382% with zero penetration and no rollbacks. Its contact probe difference from the default 12-tet run grew from 24.01 to 29.34 mm p95. Changing to 2×6 yielded 43 rollbacks and 24 mm p99 penetration. At 1,296 tets, 1×12 and 2×6 both retained the penetration failure. A thicker outer plate layer on the uniform 1,296-tet grid and a 1,200-tet 2×10×10 grid also failed at the default compliance. These are separate topology controls using the same plate motion and pinned boundary.

### Exact source receipts

| Resolution | Default profile GLB SHA-256 | 10⁻¹² contact compliance GLB SHA-256 |
| --- | --- | --- |
| 12 tets | `d984b423571e4ead2a9e5bd357b57967abd7afebea9187f8b726bede70c30388` | `9f96c54c5bfa7e2692571503d3a68134803bca0968671bab20f18ca53e463519` |
| 384 tets | `03d0ca60f7aaa4982b7067665956e9b84fa439665ba1937754c965f88d0c62f6` | `5de903bdd78e0852eb362b4ce14d07dd1ee847b23c7f05d94894af9ba0ea63a6` |
| 1,296 tets | `883e76feb730cfcec034323e2e04a1e5a6c6ae43888491985f13483f40fec91b` | `d7b27d2cd9fb67540fbc1626f93c75ecf5a9f6692959c3fb3ac388eba9f28d41` |

Build executable SHA-256 was `b4c6e99cc5ccc42d7822207c35a1bfb221e1cffdfc24b794b425be6e4ceb239e`. Each `timings.json` records CPU percentiles, the bound material, asset and fixture digests and all actor counters. Each GLB held all 481 X and Y animation keys byte-identically to the canonical cook. The default 12-tet source cooker still produced byte-identical input GLB output. The run used the portable Player's XPBD branch. The static FEM reference measures material response on the original coarse mesh and is an independent research input.

### Separate implicit-material kernel check

An optimized one-cage run of `scripts/persona_tissue_foreplay.rs` exercised the production implicit material directly, with the Player draw path excluded. It used the exact 481 driver records and the 384/1,296-tet regular grid geometry above. The input `rest_points_m` and `tetrahedra` came from each generated `close-up.json` region. Its `pinned_points` became the dense fixture's `pinned_ids`. The config used `elastic_material: {"shear_pa":1000.0,"bulk_pa":100000.0}`. It retained 1 substep and 4 iterations and set `damping_per_second` to 24. The tested tetrahedral source SHA-256 was `6b53fe34fd9a5697430b027e1ddbbd9ca4a67cc3056b75b9071d0a0c5d42acd7`.

| Tets | Dense input SHA-256 | Whole-cage drift p95 | Minimum signed tet ratio | Penetration p99 | Rollbacks | Kernel p95 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 384 | `9f6f8d8fb907f5c4baf295305f4b633b780c5905a5d962780077222f2258f0c0` | 0.925% | 0.919 | 0 mm | 0 | 1.983 ms |
| 1,296 | `978dc9e4f1b06cb0b493e917eb3aa391d3c446daec28ebf9d1643a43fa422835` | 0.660% | 0.870 | 0 mm | 0 | 9.130 ms |

Both cages held the dwell plate within 0.001 mm. These scalar timings cover one cage and its plane projection. They do not estimate draw-time or actor throughput. Spatial FEM convergence remains a separate check.

### Same implicit material in native Player

Add `--elastic-material 1000 100000 --damping-per-second 24` to the grid cooker and repeat the same attach, advance and draw commands. This uses the matched material and the same 1×4 solve. The 384-tet source digest is `9013248eb9b473143584c542f29a4caed3f32d561be0c221492431d394bbd256` and the 1,296-tet digest is `d0814bb1602eec13a909e12804869761a23af4564267150d53289f77020e7573`.

| Tets | Actors | Spring advance / combined p95 | Implicit advance / combined p95 | Implicit volume drift p95 |
| ---: | ---: | ---: | ---: | ---: |
| 384 | 1 | 0.002 / 0.037 ms | 0.356 / 0.397 ms | 0.925% |
| 1,296 | 1 | 0.002 / 0.064 ms | 1.264 / 1.359 ms | 0.662% |
| 1,296 | 16 | 0.051 / 1.314 ms | 19.714 / 21.282 ms | 0.662% |
| 1,296 | 64 | 0.355 / 8.787 ms | 115.416 / 127.747 ms | 0.662% |

Every implicit replay had zero p99 plate penetration, zero inversions and zero rollbacks. Springs registered 24.000 mm p99 penetration on the same plate. With 64 actors and four static implicit close-ups, `--close-up-actors 4` measured 10.764–11.244 ms combined p95 across two runs and preserved the close-up counters and volume drift. Its separately launched all-spring comparison measured 9.881 ms. These are CPU preview timings on Apple M5. The mixed-tier result leaves GPU and full-character cost outside the measurement. [HTML project review](tissue-project-review.html)

Using `--substeps 2 --iterations 8` on the 1,296-tet implicit profile improved its [matched surface error](tissue-fem-reference.md). It used 4.530 ms combined p95 for one actor and 22.494 ms for four close-ups plus 60 spring actors. Both kept 0.643% p95 whole-cage volume drift and zero penetration or rollback counters. The 2×8 GLB digest was `b4abac7beeb2f1329afe29fe96810526f86ac9e758662d9ed17cb0985ebf06c7`.

## Resolution wave comparisons

The pass criteria below are experiment objectives unless a result is reported with source and command receipts. A dense run with an inversion rollback, unresolved plane contact, or incorrect driver cannot stand in for a measured production tier.

| Order | Comparison | Measure and gate |
| --- | --- | --- |
| 1 | Driver and asset identity | All animation input and output bytes match across density variants. The fixture digest, bind shape and mode-specific GLB digests remain recorded. |
| 2 | Conforming positive rests | Assert 12, 384 and 1,296 positive tets, 9/125/343 vertices, 4/25/49 pins, identical overall rest volume and only one or two incident tets per triangular face. |
| 3 | Controlled density sweep | Use one material and update schedule. Report both whole-cage and worst-element errors, and all rollback/contact counters at every density. |
| 4 | Opt-in spring control | The spring mode should have the same nine-probe pulse across densities within 0.1 mm. Keep the compression-phase penetration as the expected no-contact control. |
| 5 | Topology-direction bias | Recut cuboid cell diagonals using a mirrored conforming grid and compare rim positions after undoing the mirror. Target under 1 mm p95 on the held dwell. |
| 6 | Independent material check | Embed the common probes in at least two refined static FEM grids. Require under 0.5 mm p95 displacement change between refinements before using them as spatial calibration. |
| 7 | Compliance/volume scaling | Compare fixed and rest-measure-scaled compliance under the same driver. Favor under 3% whole-cage p95 drift without excess per-tet collapse or higher penetration. |
| 8 | Substep and iteration budget | With unchanged material and source, compare 1×4, 1×12 and 2×6. Require no rollbacks, under 2 mm p99 penetration, and improvement at matched CPU p95 where possible. |
| 9 | Contact candidate filtering | Compare all forward-side vertices with a bounded broad phase that includes every point that can reach the plate. Require equal clearance, under 0.2 mm p95 probe change and at least 20% less contact work. |
| 10 | Draw topology separation | Run the same solver with interior probes removed from the visible mesh and exported as diagnostics. Verify equal cage positions and measure CPU draw benefit independently. |
| 11 | Actor throughput | Measure aggregate p50/p95 for 1, 16 and 64 serialized preview instances. Report advance and draw separately, with actor count, topology and build mode per receipt. |
| 12 | Hybrid scene scheduling | Combine one hero cage, several intermediate cages and springs for the remaining actors. Compare the same camera and contact coverage at a fixed frame budget, with unchanged hero geometry gates. |
| 13 | Contact-depth spacing | Make the outermost depth layer thicker, or fix the depth to two cells while increasing lateral density past 1,000 tets. Measure whether reducing the number of layers swept by the plate eliminates rollbacks. Both attempted variants failed at the default compliance. |

## Static mixed-quality allocation

Use the tuned 1,296-tet GLB for every actor and select a fixed number of close-ups before playback. The first actors use tetrahedral quality and the remainder use spring. The pose and CPU draw loops measure 64 independent native preview instances. The output `geometry_actors` gives the close-up subset used for true tet-volume and contact metrics. With zero close-ups the report omits dense geometry and keeps the spring trace. `combined_cpu` is the percentile of the per-tick sum of advance and draw assembly time.

```sh
python3 -B scripts/cook_persona_tissue_benchmark.py "$study_dir/fixture.json" "$study_dir/grid6-tuned" \
  --cells-per-axis 6 --contact-volume-compliance 1e-12
target/release/persona-sculpt tissue-attach "$study_dir/grid6-tuned/matched-source.glb" \
  "$study_dir/grid6-tuned/close-up.json" "$study_dir/grid6-tuned/profiled.glb"
for close_ups in 0 1 4; do
  target/release/persona_tissue_benchmark "$study_dir/fixture.json" "$study_dir/grid6-tuned/profiled.glb" \
    "$study_dir/mixed-$close_ups" 64 --close-up-actors "$close_ups"
done
```

Measured with the exact tuned GLB and the same optimized XPBD Player library as the density benchmark. At both 1 and 4 close-ups, the full 1,296-tet mesh retained 2.172% whole-cage p95 volume drift, 0.665 minimum signed volume ratio, 0 mm contact penetration and zero rollback or failed-contact counters. The sampled close-up geometry matched all ordered point values from the previous single-actor replay. Each capture held the same 481 driver samples.

| Close-up / spring | Player advance p95 | CPU draw assembly p95 | Combined p50 / p95 | Headroom against 16.667 ms at p95 |
| ---: | ---: | ---: | ---: | ---: |
| 0 / 64 | 0.557 ms | 26.199 ms | 6.324 / 26.374 ms | −9.707 ms |
| 1 / 63 | 14.457 ms | 77.281 ms | 11.441 / 89.709 ms | −73.042 ms |
| 4 / 60 | 12.491 ms | 29.807 ms | 7.935 / 45.048 ms | −28.381 ms |

These are elapsed CPU-side times under concurrent desktop renders and builds. Host load averaged roughly 36–38 on the 10-logical-CPU system during the final pass. The all-spring draw assembly already exceeded the frame target, and repeat passes varied enough to change the ordering of the mixed cases. The run establishes the static quality allocation and geometry behavior. It leaves a reliable standalone timing budget open. The executable SHA-256 was `5f2542140ff0fee24a8da4a1f23073692bad53578e2c8c15c59ace7380bbb68c`. The verified Player library SHA-256 was `e8e86341cf5a76e0cab21437fdce01888c6a6cb2fdf0bab8ea8bd35cbef6b9f2`.

This test fixes the quality assignment for the whole clip. Camera-driven hysteresis, state handoff, shared scene scheduling, GPU upload and rendering are separate checks.
