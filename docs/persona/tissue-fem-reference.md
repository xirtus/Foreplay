# Independent soft-tissue compression reference

The local reference solves elastic equilibrium for the same nine points, 12 tetrahedra, four pins and moving plate used by Foreplay. It needs Python with NumPy. Houdini remains an optional tool comparison for layered tissue and authoring workflows. The matched analytical spring check, this static material comparison and the native runtime benchmark run without Houdini. [Matched calibration](secondary-motion-capture.md)

## Method

Each linear tetrahedron uses a deformation gradient assembled from its signed rest edges and the current positions. With $J = \det F$ and $I_1 = \lVert F \rVert_F^2$, the model has the energy density

$$
\frac{\mu}{2}\left(J^{-2/3} I_1 - 3\right) + \frac{K}{2}(J-1)^2 .
$$

The solver minimizes the sum of these energies weighted by rest tetrahedron volume. It uses an exact first derivative, a symmetric finite-difference Hessian, and projected Newton steps with line search. Constraints fix the four pins and bound every mobile X coordinate to the prescribed plate. A candidate with nonpositive signed volume is rejected. The plate is frictionless, gravity is zero, and the material is homogeneous, isotropic and elastic. The model uses 1 kPa shear modulus with 20, 100 and 500 kPa bulk moduli as a sensitivity sweep. These are model parameters for a synthetic fixture. [Altair finite-strain material formulation](https://2021.help.altair.com/2021/hwdesktop/hwx/topics/motionview/materials_r.htm)

The four reported poses use the neutral frame, the 10% plate position interpolated between ticks 279 and 280, the exact 20% plate position at tick 300, and the release pose at tick 480. The optional full-path run solves a static equilibrium at all 481 exact driver samples using the middle material. Prescribed anchor translation drops out of this static, zero-gravity, anchor-relative calculation. Time labels identify the corresponding driver geometry. Peak timing, damping, spring lag and response to a changing collider velocity require dynamic measurements.

## Measured results

| Bulk/shear ratio | 10% lateral bulge | 10% plate reaction | 20% lateral bulge | 20% plate reaction | 20% total volume loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| 20 | 8.509 mm | 22.558 N | 18.342 mm | 50.813 N | 5.000% |
| 100 | 9.570 mm | 59.532 N | 25.146 mm | 129.485 N | 3.305% |
| 500 | 24.914 mm | 172.093 N | 31.054 mm | 167.233 N | 0.774% |

The middle material held the plane bound over all 481 samples with zero penetration and a minimum signed tet volume ratio of 0.89682. The largest projected residual was 7.93 × 10⁻⁷ N and the final displacement component was within 0.000002 mm of rest. Across the three materials, checking the exact derivative against a centered energy difference gave a maximum discrepancy of 2.33 × 10⁻⁸ N. Tightening equilibrium tolerance from 10⁻⁶ N to 10⁻⁸ N moved a point by at most 0.000004 mm. A direct 20% solve from the neutral cage replicated each continued result within 5 × 10⁻¹¹ mm.

The 500:1 case bulged much more at 10% and had a smaller reaction at 20% despite greater stored energy. High bulk penalties on a cage with only 12 displacement-based tetrahedra can change how the mesh accommodates volume and shear. This sensitivity and the force change rule out choosing the stiffest parameter by volume alone. Numerical convergence on this topology leaves mesh convergence open. [FEBio formulation and locking discussion](https://febiosoftware.github.io/febio-docs/theory/chapter5/5.2-compressible-materials/)

On the matched native tetrahedral replay with asset digest `d984b423571e4ead2a9e5bd357b57967abd7afebea9187f8b726bede70c30388`, the runtime bulged 24.270 mm versus 25.146 mm for the middle reference material. The four rim landmarks differed by 20.605 mm p95 and 21.408 mm maximum during the shared dwell at ticks 300–360. The similar width still accompanied substantial shape differences. The native no-penetration, no-rollback and volume checks exercise runtime robustness. Local strain distribution and cloth loads still need a converged mesh and held-out material evidence before claiming close-up calibration.

The opt-in implicit material uses the same shear and bulk constants as the 100:1 reference. Native Player reduced the shared 20% dwell error to **1.202 mm p95** and **2.487 mm maximum**, with 25.430 mm lateral bulge and no penetration or rollbacks. Its 3.307% p95 volume loss is within 0.002 percentage points of the reference material's held 20% result. In the held-out 10% compression kernel check, the error was 0.568 mm aligned and 0.612 mm when rigidly transformed. This closes the coarse matched material gate. Dense cage shape convergence remains open. [Foreplay settings](secondary-motion.md#shape-matched-elastic-material)

## Reproduce

```sh
study_dir=$(mktemp -d)
python3 -B scripts/persona_tissue_reference.py fixture "$study_dir/fixture.json"
python3.13 -B scripts/persona_tissue_fem_reference.py "$study_dir/fixture.json" \
  "$study_dir/fem.json" --full-path
```

The verified environment used Python 3.13 and NumPy 2.4.6. Pass `--foreplay-capture /path/to/tetrahedral.json` with the native matched fixture output to reproduce the static dwell comparison. The script checks pose and full-path convergence and records the fixture digest, material parameters, energies, plate reactions and per-point positions in a distinct quasi-static schema. The dense test below measures sensitivity to mesh resolution using landmarks across the full free face.

## Dense spatial refinement

The dense check solves the same homogeneous elastic model at 20% plate travel on 384, 1,296, 3,072 and 6,000 linear tetrahedra. It retains the same rest envelope, pinned face and material of 1 kPa shear and 100 kPa bulk modulus. Each equilibrium uses a bound-constrained SciPy L-BFGS-B optimizer and the independent exact material gradient. It approaches the loaded pose in four steps with feasible affine seeds and verifies the projected force residual. The first grid uses four cells per axis.

The comparison binds the same 81 evenly spaced rest landmarks into the actual triangles on the exposed +X surface at each resolution. Their evaluated positions therefore measure the deformed surface directly. The optimizer refinement column is the maximum point movement after tightening the force tolerance from 10⁻⁵ to 2 × 10⁻⁶ N. The spatial column compares successive meshes at the tighter equilibrium.

| Tets | Points | Minimum signed tet ratio | Optimizer refinement max | Spatial surface delta p95 | Spatial surface delta max |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 384 | 125 | 0.9214 | 0.000107 mm | — | — |
| 1,296 | 343 | 0.9353 | 0.000280 mm | 3.714 mm | 3.936 mm |
| 3,072 | 729 | 0.9442 | 0.000477 mm | 1.872 mm | 1.914 mm |
| 6,000 | 1,331 | 0.9498 | 0.000661 mm | 1.151 mm | 1.184 mm |

The static surface differences decrease with refinement. The finest pair still exceeds the 0.5 mm target, so the independent result supplies a matched-mesh equilibrium and a quantified spatial error. The initial unscaled optimizer reported success at 20% when the projected residual was still as high as 7.15 N. Rescaling energy and gradient together repaired that line search. The independent residual gate rejected the false convergence and the final solutions met their 2 × 10⁻⁶ N tolerance.

### Same-mesh Foreplay comparison

The optimized scalar harness ran the production Foreplay implicit kernel on the actual 384 and 1,296 tets with the same material, hard pins and driver. The full dwell comparison scores 81 common landmarks at each of the 61 ticks during the static plate hold. The last-dwell column uses only tick 360. It separates the transient settling error from the remaining shape difference at the end of the hold. The runtime ran the moving driver before the dwell and continued through release. The independent FEM shape solves the stationary loaded pose.

| Tets | Substeps × iterations | Full-dwell surface error p95 | Last-dwell surface error p95 | Last-dwell projected residual |
| ---: | ---: | ---: | ---: | ---: |
| 384 | 1 × 4 | 4.431 mm | 2.190 mm | 0.03168 N |
| 1,296 | 1 × 4 | 5.429 mm | 3.485 mm | 0.01742 N |
| 1,296 | 1 × 12 | 3.604 mm | 1.844 mm | 0.00988 N |
| 1,296 | 2 × 4 | 3.027 mm | 1.176 mm | 0.01616 N |
| 1,296 | 2 × 8 | 2.661 mm | 0.499 mm | 0.00310 N |

All of these Foreplay runs had zero rollbacks, positive tet volumes and no penetration throughout the driver. The 2 × 8 run kept a minimum signed volume ratio of 0.935. At 1,296 tets, 2 × 8 reduced the last-dwell surface error by 86% and the full-dwell error by 51% relative to 1 × 4. The 0.499 mm endpoint passes the 0.5 mm p95 shape threshold on that matched mesh. The full dwell and independent mesh refinement still exceed it. This is a configuration experiment in the production solver harness. Native CPU performance and rendering timing are measured separately. [Native density benchmark](tissue-dense-benchmark.md)

### Reproduce the dense receipt

```sh
uv venv --python python3.13 "$study_dir/dense-fem-venv"
uv pip install --python "$study_dir/dense-fem-venv/bin/python" numpy==2.5.5 scipy==1.18.1
OPENBLAS_NUM_THREADS=1 "$study_dir/dense-fem-venv/bin/python" -B \
  scripts/persona_tissue_dense_fem.py "$study_dir/fixture.json" "$study_dir/dense-fem.json" \
  --cells 4 6 8 10
```

To score runtime traces, add `--runtime-dir` pointing to a directory with `grid-4.json`, `grid-4-capture.json`, `grid-6.json` and `grid-6-capture.json` from the optimized `scripts/persona_tissue_foreplay.rs` harness. Its inputs use the `grid_fixture` function from the dense FEM tool and preserve all 481 canonical driver rows. Use `elastic_material: {"shear_pa":1000.0,"bulk_pa":100000.0}`, damping of 24 s⁻¹ and the aligned `identity` plane. Pass each additional replay through `--candidate-runtime-dir`. The output includes aligned rest, equilibrium and runtime last-dwell surface arrays, optimizer diagnostics and exact capture digests. The runtime source SHA-256 in the measured receipts is `6b53fe34fd9a5697430b027e1ddbbd9ca4a67cc3056b75b9071d0a0c5d42acd7`.
