# Squishy physics Phases 2–3 — volume pressure and material feel (lab)

Status: 2026-12-21. Implemented and measured in the isolated Phase 2–3 copy of
the Persona jiggle lab. This is a lab result: nothing here is promoted into the
authored v2/v3 close-up profiles yet. The three production kernels stay the
source of truth (`crates/foreplay-persona/src/secondary_motion/{elastic.rs,
solver.rs}`); the WebAssembly bridge and the Three.js lab only pass settings.

## What changed

| File | Change |
| --- | --- |
| `crates/foreplay-persona/src/secondary_motion/elastic.rs` | `volume_pressure_pa` whole-cage energy + gradient; `viscoelastic_relaxation_s` / `viscoelastic_equilibrium_fraction` Maxwell branch with per-tet `F_v` history; `relax()` / `reset_history()`; unit tests. Both new fields default to off, so the existing material is byte-for-byte unchanged. |
| `crates/foreplay-persona/src/secondary_motion/tetrahedral.rs` | Calls `ElasticCage::relax(sub_dt, positions)` after each substep, `reset_history()` in `seed()` (seek / rollback). Test literal carries the new material fields. |
| `crates/foreplay-persona/src/secondary_motion/solver.rs` | `sag_frequency_hz(sag_m)` = √(g/sag)/2π clamped 0.1–30 Hz, `SAG_DAMPING_RATIO = 0.25`; tests for the formula and the closed-form quarter-damped step. |
| `crates/foreplay-persona/src/secondary_motion.rs` | Re-exports the sag helpers. |
| `scripts/review/tissue_lab_wasm/src/lib.rs` | New `tet_create_ex(... , volume_pressure_pa, equilibrium_fraction, relaxation_s)` and `sag_frequency_hz` exports. `tet_create` keeps its 11-argument ABI and passes pressure 0 / no relaxation, so `verify_wasm.mjs` is untouched. |
| `scripts/review/tissue_lab_web/main.js` | Tina-only `Volume pressure` slider (0–400 kPa, default 400), `Sag → frequency` slider (0 = off), `Maxwell viscoelastic` checkbox (default off). Block always passes pressure 0 and no relaxation. |
| `scripts/review/tissue_lab_web/measure_pressure_material.mjs` | Node receipt: block squeeze sweep, Tina pressure off/default, pinch hold/release on all four regions, viscoelastic 480-tick and 30 s runs, sag export. |
| `scripts/review/tissue_lab_web/prove_material_lab.cjs` | 14-check browser proof of the new controls (volume pressure halves pinch drift, sag cadence 1.50 / 3.15 Hz, visco toggle, block keeps its canonical material). |
| `docs/persona/tissue-jiggle-lab.html` | Notes for the new controls. |

Baseline copies of every edited source file are in `/tmp/fp-agent-mat-baseline`,
and the unified diff is `/tmp/fp-agent-mat/phase2-3.diff`.

## Phase 2 — whole-cage volume pressure (implicit path)

The elastic material gains an optional energy

    E_p(V) = p · V0 · (x − 1 − ln x),   x = V / V0

where V0 is the summed rest volume of the (positively oriented) tetrahedra and
V is the current summed signed tetra volume. `dE/dV = p (1 − V0/V)`, so the
force is zero at V = V0, pushes outward when V < V0 (compressed) and inward
when V > V0; the energy is convex in V. The vertex gradient is the volume
gradient of every tetrahedron (`cofactor · Dm⁻ᵀ · rest_volume`) summed over
vertices and scaled by `dE/dV`, so internal faces cancel, the total gradient
sums to zero (momentum-conserving) and the pinned rim carries the reaction.
The term lives inside `evaluate`, so it shares the projection, line search,
contact and rollback machinery of the implicit solve. `p = 0` skips the branch
and is bit-identical to the old material (all `verify_wasm.mjs` numbers stay
exactly the same).

Exposure: Tina-only `Volume pressure` slider (0–400 kPa in 10 kPa steps,
default 400 kPa). Block passes pressure 0 regardless of the slider value.
The term is only implemented for the implicit Neo-Hookean path (the legacy
XPBD path keeps its old contact pressure).

### Measured — 6×6×6 block, canonical matched driver (120 Hz, 480 ticks)

| volume pressure | drift p95 | drift max | lateral Y peak | lateral Z peak | worst tet | rollbacks |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 (default) | 0.64696 % | 0.65580 % | 17.5228 % | 17.5414 % | 0.9323 | 0 |
| 100 kPa | 0.32690 % | 0.34952 % | 17.8030 % | 17.8221 % | 0.9335 | 0 |
| 400 kPa | 0.13218 % | 0.20161 % | 17.9771 % | 17.9945 % | 0.9337 | 0 |

Lateral Y/Z are the peak bounding extents over rest; the squeeze already
bulges the block by ~17.5 % through the anchor travel, and pressure adds a
further +0.45 % width (0.8 mm on the 180 mm side) while the volume drift
falls by ~80 %. `worst tet` is the minimum signed volume ratio over the run
and stays above the baseline's 0.9323.

### Measured — Tina pinch, all four regions (120 Hz, 360-tick cos pinch, 12 mm / 20 mm sphere)

| region | peak drift 0 Pa | peak drift 400 kPa | peak displacement 0 → 400 kPa | worst tet | rollbacks |
| --- | ---: | ---: | ---: | ---: | ---: |
| breast_left | 1.56 % | 0.47 % | 14.82 → 14.84 mm | 0.811 | 0 |
| breast_right | 1.63 % | 0.55 % | 14.82 → 14.87 mm | 0.807 | 0 |
| glute_left | 7.22 % | 1.87 % | 13.13 → 13.20 mm | 0.659 | 0 |
| glute_right | 7.22 % | 1.93 % | 13.14 → 13.20 mm | 0.660 | 0 |

### Measured — pinch to 12 mm, hold, release, wait 2 s (all four regions)

With 400 kPa the whole-cage volume drift at the pinch peak is 0.34 / 0.33 /
1.81 / 1.84 % (breast_left / breast_right / glute_left / glute_right) — all
≤ 2 % — and it is 0.000 % two seconds after the release. Without pressure the
peaks are 1.27 / 1.26 / 7.31 / 7.29 %. 0 rollbacks with and without pressure.

Bounce at the new Tina default (localized impulse level 30, 1.5 Hz, 480 ticks):

| region | peak 0 Pa | peak 400 kPa | drift max 0 Pa | drift max 400 kPa | worst tet 400 kPa | rb |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| breast_left | 14.25 mm | 20.28 mm | 2.60 % | 1.27 % | 0.652 | 0 |
| breast_right | 13.60 mm | 22.35 mm | 2.50 % | 1.74 % | 0.509 | 0 |
| glute_left | 9.83 mm | 11.33 mm | 2.68 % | 1.92 % | 0.758 | 0 |
| glute_right | 9.85 mm | 10.75 mm | 2.98 % | 1.93 % | 0.710 | 0 |

No rollbacks in 30 s runs at 400 kPa (worst tet 0.509–0.525 for the breasts,
0.68–0.71 glutes). The 4-iteration solve is close to its convergence margin
there, so 400 kPa is deliberately the top of the slider; lower pressures are
safer (100 kPa halves block drift and gets breast pinch under 1 %, glute
pinch stays ~4 %).

Acceptance status (Phase 2): F(V0) = 0, outward at 0.8 V0, inward at 1.2 V0 and
momentum conservation are unit-tested; the volume budget (≤ 2 % at peak,
≤ 0.5 % 2 s after release) is met on the four Tina hold-release tests at
400 kPa; zero rollbacks in all runs. **Not done:** the cage is still the open
front cup with a pinned rim (no cap tets were added), so this is a whole-cage
volume term, not a proof of "closed cage / no free boundary leak". No new
boundary triangles or rest materials were authored.

## Phase 3 — material feel

### (a) Sag-calibrated drive frequency

`secondary_motion::solver::sag_frequency_hz(sag_m)` and the re-exported
`SAG_DAMPING_RATIO = 0.25` implement the MallangPhysics calibration
`f = sqrt(g / sag) / 2π`, clamped to 0.1–30 Hz. The closed-form damped
oscillator is the existing `SecondaryMotionState::step` (`transition`), and a
unit test checks it against the analytic quarter-damped step response
(110 mm → 1.5027 Hz) to 1e-7 and across 60 / 120 Hz sampling.

The lab's **Sag → frequency (Tina)** slider (0–300 mm, 0 = use the Rate
slider) evaluates the production `sag_frequency_hz` export for the Tina
Bounce/Sway drive: 110 mm shows 1.50 Hz, 25 mm shows 3.15 Hz. Browser cadence
measured from signed displacement: 1.4996 Hz (110 mm) and 3.1483 Hz (25 mm),
0 rollbacks. The Rate slider is disabled while sag is active. This is a
frequency calibration of the existing sinusoidal impulse drive; the tet solver
still supplies the actual tissue oscillation, so "closed-form step" applies to
the production spring helper, not to a new closed-form tet driver.

### (b) Maxwell viscoelasticity (opt-in Tina checkbox, default off)

Each tetrahedron keeps a multiplicative internal variable `F_v` (3×3, started
at identity). The first Piola stress is the sum of

* an equilibrium Neo-Hookean branch with shear scaled by `k∞ = 0.35` and the
  full bulk modulus (the volumetric response stays elastic), and
* a Maxwell branch `(1 − k∞)` Neo-Hookean in `F_e = F · F_v⁻¹` (isochoric
  shear only).

After each substep `F_v ← F_v + (1 − e^(−dt/τ)) (F − F_v)` with `τ = 1.5 s`
(exact exponential relaxation for a held deformation, so it is frame-rate
independent); `reset_history()` runs in `seed()` so seeks / rollbacks clear
the memory. `viscoelastic_relaxation_s = 0` (the default) skips the branch.

Measured by the Rust unit test (6×6×6 cube cage, held 2 % simple shear, 120 Hz):
normalized shear force at 6 s = **0.3619** (analytic 0.35 + 0.65·e^(−4) =
0.3619), inside 0.35 ± 0.05; 60 Hz and 120 Hz agree to 1e-12; reset restores
the instantaneous state. This is the step-hold acceptance number.

Browser/node, Tina default pressure, 480-tick bounce: peak 19.5 / 20.1 /
10.8 / 12.2 mm (breast_left / breast_right / glute_left / glute_right),
drift 1.7 / 1.6 / 2.2 / 1.9 %, 0 rollbacks. 30 s runs stay finite with 0
rollbacks (peaks 40.5 / 43.8 / 10.9 / 12.3 mm). **Caveat:** the 1.5 Hz
bounce at the full 30 mm drive and 400 kPa is resonant for the softened
shear branch; peak displacement grows toward the 45 mm displacement limit
after ~60 s (no rollbacks; 43.8 / 45.0 mm at 60 s). At motion level 10
(accel 3.33 m/s²) a 60 s run stays at 4.9 mm. The checkbox is off by
default and the slider is a lab experiment; do not promote 1.5 s / 0.35
with the full default drive without re-tuning.

## Checks

* `cargo test --offline --manifest-path scripts/review/tissue_lab_wasm/Cargo.toml --target-dir /tmp/fp-agent-mat-target --release`
  → 16 passed (includes the new pressure / Maxwell / sag tests).
* `node scripts/review/tissue_lab_web/verify_wasm.mjs /tmp/fp-lab-fixture.json`
  → all checks pass; the canonical block numbers are **exactly** the old ones
  (fan drift p95 3.3070921897888184, grid4 0.9229123592376709, grid6
  0.6469607353210449, grid6 min ratio 0.9323444962501526, drift max
  0.6558001041412354).
* `TISSUE_LAB_URL=http://127.0.0.1:8883/docs/persona/tissue-jiggle-lab.html node scripts/review/tissue_lab_web/prove_live_lab.cjs`
  → **34/34** checks (with the Tina pressure default on).
* `node scripts/review/tissue_lab_web/prove_material_lab.cjs`
  → **14/14** checks (volume pressure halves pinch drift 1.55 → 0.44 %, sag
  cadence 1.4996 / 3.1483 Hz, visco toggle, 0 page errors).
* Receipts: `docs/persona/tissue-review-media/jiggle-lab-pressure-material.json`
  (wasm/node numbers), `jiggle-lab-material-proof.json` (browser proof),
  `jiggle-lab-browser-proof.json` (refreshed 34-check proof).
* Screenshot: `docs/persona/tissue-review-media/jiggle-lab-tina-pressure-material.png`.
