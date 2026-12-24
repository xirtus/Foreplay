# Squishy field — Phase 4 design and prototype

Status: 2026-12-21. Phase 4 of the [squishy physics master plan](squishy-physics-master-plan.md).
This is a **design spec plus a measured standalone prototype**. The field is
not wired into TissueLab's `main.js` yet and no Rust profile schema has been
changed; the prototype is a new dependency-free ES module and two test
harnesses. The tetrahedral solver remains the volumetric truth.

Files:

| File | Role |
| --- | --- |
| `scripts/review/tissue_lab_web/squishy-field.js` | the field math: masks, site state, kernel, plastic dent, bulge, oscillator, flex, container |
| `scripts/review/tissue_lab_web/measure-squishy-field.mjs` | Node measurement harness on a synthetic 121² belly patch + closed sphere (17 gates) |
| `scripts/review/tissue_lab_web/prove_squishy_field_live.cjs` | headless Chromium proof of the standalone live page (12 gates) |
| `docs/persona/squishy-field-lab.html` | live standalone prototype (Canvas 2D, no bundle / WASM / Three.js) |
| `docs/persona/tissue-review-media/squishy-field-proof.json` | Node receipt (all numbers below) |
| `docs/persona/tissue-review-media/squishy-field-live-proof.json` | live proof receipt |
| `docs/persona/tissue-review-media/squishy-field-live-{peak,recovered}.png` | live peak (12 mm held) and recovered (0.22 mm residual) screenshots |

Run:

```sh
cd <repository root>
node scripts/review/tissue_lab_web/measure-squishy-field.mjs \
  --out docs/persona/tissue-review-media/squishy-field-proof.json
python3 -m http.server 8884 --bind 127.0.0.1
node scripts/review/tissue_lab_web/prove_squishy_field_live.cjs
# open http://127.0.0.1:8884/docs/persona/squishy-field-lab.html
```

`prove_squishy_field_live.cjs` uses `PLAYWRIGHT_CORE` / `CHROME_PATH` env
overrides; their defaults are the local playwright-core install and
chromium-headless-shell paths.

## 1. Contract

The field is **additive, post-skinning, and read-only with respect to the
solver**. Let `p_skin,i` be the position the lab already computed by skinning
(rest + tetrahedral displacement). The field writes

```
p_final,i = p_skin,i + u_i * n_i
u_i = -d_i + b_i + q * J_i * w_i - A_flex * F_i * w_i      (metres)
```

where `n_i` is the outward unit normal at rest, `d_i` the current dent,
`b_i` the volume-transfer bulge, `q` the site's single jiggle-mode amplitude,
`A_flex` the signed flex driver, and `D/J/V/F` the four authored 0..1 masks
(`F` is signed -1..1). There is no tangential displacement in v1.

Hard rules:

- Never write the tetra state: no `tet_step` call with field output, no target
  changes, no skin-weight changes. The field reads the *skinned* positions and
  normals; the solver does not see the field.
- Apply after skinning (`applyWholeSkin`) and before the normal recompute
  (`updateWholeSkinNormals`). Call order is specified in §6.
- Every quantity is bounded: `pressDepth <= maxDentM`, `|q| <= maxJiggleM`,
  per-site and container vector norm `<= maxDisplacementM`.
- Fixed 120 Hz tick, all state preallocated; `step`/`apply`/`accumulate`
  contain no `new`, no typed-array constructors, no array literals and no
  array iterators. No `Math.random`, `Date`, DOM or Web API inside the module.
- A site only touches its compact active vertex list (mask + bulge ring). It
  does not loop the whole mesh.

The field is *not* a second live deformation of the tets. Its only state is a
few scalars per site plus one accepted-plastic value per active vertex.

## 2. Authored data

A **site** is a geodesic neighbourhood of a seed vertex with one reference
response radius `radiusM` and a per-vertex tissue thickness. Masks are painted
(0..1); the prototype derives them from geodesic distance:

```
D_i  depthMask   how much an authored press becomes a dent (soft = 1, scar = 0)
J_i  jiggleMask  how much the site's oscillator mode shows
V_i  volumeMask  per-vertex volume-preservation scalar v (0 foam, 1 incompressible)
F_i  flexMask    signed two-layer bend / cellulite tether pattern (+1 = inward)
B_i  bulgeWeights  authored 0..1 ring distribution for outward bulge
t_i  thicknessM  skin-to-core/bone distance at the vertex (m), number or array
```

Site parameters (defaults in `SQUISHY_FIELD_DEFAULTS`):

| parameter | default | meaning |
| --- | ---: | --- |
| `radiusM` | authored (`0.06` in harness) | response radius at `thicknessRefM` |
| `thicknessRefM` | `0.03` | reference thickness for the radius scale |
| `thicknessExponent` | `0.5` | `r_eff = R * clamp(t/t_ref, .25, 4)^.5` |
| `plasticYield` | `0.35` | accepted-dent fraction of the elastic dent |
| `acceptTimeS` | `0.04` | plastic acceptance time constant (0 = instant) |
| `memoryTimeS` | `1.2` | recovery time constant; **0 disables memory exactly** |
| `frequencyHz`, `dampingRatio` | `2.2`, `0.25` | jiggle mode |
| `wakeVelocityMps`, `sleepVelocityMps` | `0.08`, `0.03` | motion-jerk hysteresis band |
| `jiggleGain` | `1` | velocity-kick gain |
| `maxDentM`, `maxJiggleM`, `maxDisplacementM` | `0.02`, `0.012`, `0.05` | bounds (m) |

Thickness is an authoring input, not a simulated quantity: ray-cast from the
skin vertex inward to the nearest bone/core in rest pose, or paint it. For the
prototype the harness sets one uniform value per site and sweeps 12..60 mm.
`thicknessScaledRadius()` is exported for authoring tools.

### Geodesic mask authoring

`geodesicDistancesFrom({positions, adjacency, seed})` runs Dijkstra over mesh
edges. `buildGeodesicFieldMask({...,radiusM, fade})` returns the compact
`indices`, `distance`, and a seam-safe `weight`:

```
weight_i = smoothstep((1 - d_i / radiusM) / fade)        (default fade = 1)
```

The earlier squared-normalised variant gave `0.034` at a diagonal boundary
neighbour on the 2.5 mm grid; the linear-distance formula brings the worst
seam-adjacent authored weight to **0.00944** (<= 0.02) with the same grid.
The site then applies its own compact response kernel
`w_i = smoothstep(1 - d_i / r_eff,i)`, so the effective softness is the
product of authored mask and response kernel. On the default site:

- mask: 1,393 vertices, 87.06 cm², boundary vertices 156
- max authored geodesic weight at a boundary vertex: **0.00944**
- max effective field weight at a boundary vertex: **0.00009**
- mask triangles with any nonzero weight: **2,624 / 2,624 = 100 %** (gate >= 90 %)

`geodesicDistancesFrom` is O(E log V); it is a build-once step, not a tick cost.

## 3. Field math

### 3.1 Thickness-scaled response

```
r_eff,i = radiusM * clamp(t_i / thicknessRefM, 0.25, 4) ** thicknessExponent
w_i     = smoothstep01(clamp(1 - d_i / r_eff,i, 0, 1))
```

`w_i` is C1 at `d = 0` and at `d = r_eff` (flat centre, zero slope at the seam).
Measured equivalent footprint radius at a 10 mm press (equivalent radius =
sqrt(moved area / pi), moved = |displacement| >= 0.5 mm):

| thickness | r_eff | equivalent footprint | covered verts |
| ---: | ---: | ---: | ---: |
| 12 mm | 37.95 mm | 41.34 mm | 859 |
| 24 mm | 53.67 mm | 59.79 mm | 1,797 |
| 30 mm | 60.00 mm | 66.62 mm | 2,231 |
| 48 mm | 75.89 mm | 83.72 mm | 3,523 |
| 60 mm | 84.85 mm | 94.59 mm | 4,497 |

Monotone in thickness, as required.

### 3.2 Contact dent and press-depth monotonicity

The host sets an authored press depth `P` in metres (`setPressDepth`, clamped
to `maxDentM`). The elastic dent at vertex i is

```
e_i = P * D_i * w_i
d_i = max(e_i, a_i)                     (a_i = accepted plastic dent, §3.3)
```

At the centre `D_i = w_i = 1`, so with no memory the centre dent is exactly
`P` and every vertex is non-decreasing in `P`. Measured (2.5 mm grid, default
site, memory off):

| press | peak | covered verts >= 0.5 mm | covered area |
| ---: | ---: | ---: | ---: |
| 2 mm | 2.000 | 349 | 21.81 cm² |
| 4 mm | 4.000 | 1,415 | 88.44 cm² |
| 6 mm | 6.000 | 1,861 | 116.31 cm² |
| 8 mm | 8.000 | 2,083 | 130.19 cm² |
| 10 mm | 10.000 | 2,231 | 139.44 cm² |
| 12 mm | 12.000 | 2,291 | 143.19 cm² |
| 14 mm | 14.000 | 2,393 | 149.56 cm² |
| 16 mm | 16.000 | 2,429 | 151.81 cm² |
| 18 mm | 18.000 | 2,485 | 155.31 cm² |

At the default 12 mm press, **1,249 / 1,393 (89.66 %)** of mask vertices move
>= 0.5 mm over **79.19 cm²**; 96.57 % of mask triangles have a moving vertex.
(Gate list only requires triangle *weight* coverage; this movement figure is
reported because the request asked for coverage numbers.)

The live page uses a coarser 65² / 4 mm preview grid: 491 / 539 = 91.1 % of
mask vertices move >= 0.5 mm at 12 mm over 78.56 cm². Different tessellation,
same field.

### 3.3 Plastic accepted dent (memory foam)

While a press is active (`e_i > 0`, `memoryTimeS > 0`):

```
a_i <- a_i + (plasticYield * e_i - a_i) * (1 - exp(-dt / acceptTimeS))
```

On release (`e_i = 0`) the accepted dent recovers exponentially:

```
a_i <- a_i * exp(-dt / memoryTimeS)             RecoveryRate = 1 / memoryTimeS
```

`d_i = max(e_i, a_i)`: during a sustained press the visible dent stays at the
elastic depth `e_i` (the accepted state sits underneath it), and after release
the residual is `a_i`. `memoryTimeS = 0` disables plastic memory completely:
`a_i = 0` at every tick, so the residual at and after release is exactly 0.
`acceptTimeS = 0` means instantaneous acceptance.

Measured 10 mm hold for 0.8 s with defaults: centre dent 10.000 mm, accepted
plastic **3.500 mm** (fraction 0.35), first post-release residual **3.4758 mm**.
Residual samples (predicted by `r0 * exp(-t/1.2)`):

| t after release | residual | ratio |
| ---: | ---: | ---: |
| 0.100 s | 3.19787 mm | 0.92004 |
| 0.250 s | 2.82211 mm | 0.81194 |
| 0.500 s | 2.29137 mm | 0.65924 |
| 1.000 s | 1.51057 mm | 0.43460 |
| 2.000 s | 0.65649 mm | 0.18888 |

Fitted `RecoveryRate = 0.83333 /s` = `1 / 1.2 s` (gate: within 0.5 %);
max prediction error 0.0 mm; monotone. Live page: hold 12 mm gives 4.17 mm first
residual, fitted rate 0.83333 /s, and MemoryTime 0 gives 0 residual.

### 3.4 Volume transfer with scalar v

Let `A_i` be the lumped vertex area (1/3 of adjacent triangle areas, m²). The
authored per-vertex scalar `V_i` (volumeMask) weights the removed dent volume,
while `B_i` (bulgeWeights) only shapes the outward distribution:

```
V_dent   = sum_i A_i * d_i
V_target = sum_i A_i * d_i * V_i
bulgeDen = sum_i A_i * B_i
b_i      = V_target * B_i / bulgeDen            (0 if bulgeDen = 0)
```

Hence `sum_i A_i * b_i = V_target`: at uniform `v=1`, bulge volume equals dent
volume in the first-order area-weighted sense; at `v=0`, no bulge; at `v=0.5`,
half. This is why the volume scalar multiplies the *removed* volume and not
the bulge weights (multiplying the weights would cancel out). The prototype's
bulge ring is a raised-cosine-like band from 0.55 to 1.5 * r_eff
(`bulgeWeights`), zero at both ends; author any distribution.

Measured at 12 mm press on the synthetic patch (memory off):

| v | dent | bulge | bulge/dent | net area-weighted volume / dent |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 17.9195 cm³ | 17.9195 cm³ | 1.000000 | 0.0000000 |
| 0.5 | 17.9195 cm³ | 8.9597 cm³ | 0.500000 | -0.5000000 |
| 0 | 17.9195 cm³ | 0 | 0 | -1.0000000 |

**Closed-mesh second-order check** (closed UV sphere R=80 mm, 1,106 vertices,
2,208 triangles, exact signed tetra volumes, r_eff 30 mm, 6 mm press):

| v | dent | exact closed-volume change | % of V0 | / dent volume |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 3.1968 cm³ | +0.1050 cm³ | +0.00493 % | +3.28 % |
| 0 | 3.1968 cm³ | −3.0901 cm³ | −0.14512 % | −96.66 % |

So the first-order transfer is exact, but on a closed curved surface the
finite-displacement geometry leaves a **+3.3 % of dent volume** second-order
drift at v=1. The tetra solver's own global volume constraint (Phase 2) stays
the volumetric authority; the field's job is surface bulging. If Phase 2's
pressure is active, either author v below 1 to avoid double counting, or add a
closed-volume closure pass later. Clamping `maxDisplacementM` also breaks the
balance; the harness reports clamped vertices (0 in every gate).

### 3.5 Jiggle mode and hysteresis-gated motion jerk

One damped oscillator per site (not per vertex), exact closed-form step of
`q'' + 2 zeta omega q' + omega^2 q = 0` with `omega = 2 pi f` between kicks:

```
q(t) = exp(-a t) (A cos(wd t) + B sin(wd t)),  a = zeta omega, wd = omega sqrt(1-zeta^2)
```

`observeMotion(v_n)` is fed the skinned base's normal velocity at the front
node once per tick. It gates on hysteresis and kicks the mode on a *change* of
velocity (a jerk):

```
if not armed and |v_n| >= wakeVelocityMps: armed = true
if armed and |v_n| < sleepVelocityMps:     armed = false
if armed: qv += -(v_n - last_v_n) * jiggleGain
last_v_n = v_n
```

Constant velocity adds no energy. Defaults: wake 0.08 m/s, sleep 0.03 m/s.
Measured sequence `0.05 → 0.08 → 0.05 → 0.02 → 0.05 → 0.08 → 0.0` gives armed
`false, true, true, false, false, true, false` — the band 0.03..0.08 is the
hysteresis. A 0.08 m/s impulse at the front node gives peak **4.1171 mm** at
0.100 s; in the 2–4 cm band p95/apex = **0.4673** over **468** vertices
(gate >= 0.25), and residual after 2 s is ~0.006 mm. Live page nudge: 4.11 mm
peak at 0.117 s, late 0.147 mm, gate armed clears at the end.

Mode mass/noise: the per-vertex distribution is `q * J_i * w_i`; the single
mode cannot twist or have a spatially varying phase. That is intentional for
Phase 4 cost; Phase 5 can go to a handful of modes.

**Phase 4b extension (used by Tina · thighs).** `SquishySite` now accepts an
optional `jiggleDirection` vector. With it, the jiggle mode contributes
`q · J_i · w_i · direction` as a world-space shear/sag vector while dent,
bulge and flex stay normal offsets; without it the original normal path is
kept byte-for-byte (Phase 4 harness digest unchanged). `addJiggleAcceleration(a,
dt)` (`qv += a·dt`) is the external acceleration/impulse boundary used by the
thigh Bounce/Run driver; `observeMotion` remains the hysteresis-gated
base-motion path. See [thigh-field.md](thigh-field.md).

### 3.6 Flex / cellulite

`F_i` is a signed authored mask (`+1` = inward tether). The static two-layer
pattern is

```
u_i -= A_flex * F_i * w_i
```

which is the same compact smoothstep support and therefore seam-safe. The
harness paints a 25-tether lattice (18 mm spacing, 7 mm tether radius) over a
40 mm-thick site (r_eff 86.6 mm) as alternating inward tethers and outward
puffs (`-0.35` weight), amplitude 2 mm:

- inward peak **1.542 mm**, outward peak **0.468 mm**, contrast **3.30**
- 48 vertices moved >= 0.5 mm; 1,708 mask triangles carry flex weight
- max flex weight at a mask boundary vertex **0** (`seamFlexMax`)
- 0 non-finite outputs

This is a *display-layer* flex pattern, not a new bend solver. It reproduces
the orange-peel read (inward tethered dimples between softer spots over a taut
sheet) without touching the tetra solver. Phase 5 can drive `A_flex` from gait
or a viscoelastic state, or move the tethers into the solver if they need to
affect true volume.

### 3.7 Tick order, composition and bounds

Per fixed tick, per site:

1. closed-form oscillator update (exact for dt);
2. plastic `a_i` update from current press and `memoryTimeS`;
3. `e_i = P D_i w_i`, `d_i = max(e_i, a_i)`, dent volume + `V_target`;
4. one normal offset per vertex: `-d_i + q J_i w_i - A_flex F_i w_i + b_i`,
   clamp to `maxDisplacementM` (`clampedVertices` is counted);
5. container: sum sites into one `delta` buffer; clamp the vector norm per
   vertex to the field's `maxDisplacementM`.

`SquishyField.apply(base, out)` writes `out = base + delta` (out may alias
base). `reset()` zeros all dynamic state for a lab reset. A site exposes
`setPressDepth`, `observeMotion`, `setFlexAmplitude`, `step`, `accumulate`,
`reset`; `SquishyField` adds `add`, `step`, `apply`, `reset`. All arrays are
preallocated in the constructors. The compact active list is
`d_geodesic < 1.5 * r_eff` (mask plus bulge ring; at default 3,167 vertices
for a 14,641-vertex grid; only those loop).

## 4. Measured gates

Node receipt: 17 / 17 gates (see `squishy-field-proof.json`), live receipt:
12 / 12 gates (`squishy-field-live-proof.json`). The Phase 4 acceptance
bullets map as:

| Phase 4 bullet | Evidence | Result |
| --- | --- | --- |
| dent vs press depth monotone | §3.2 table, `press-monotone` | 2..18 mm monotone |
| bulge ≈ dent at v=1 | §3.4, `volume-v1` | 1.000000 |
| zero bulge at v=0 | §3.4, `volume-v0` | exact 0 |
| residual decays at RecoveryRate | §3.3, `plastic-recovery` | 0.83333 /s, 0 error |
| zero at MemoryTime 0 | §3.3, `memory-time-zero` | 0 mm at/after release |
| 0.08 m/s impulse: p95 ≥ 25 % apex in 2–4 cm | §3.5, `jiggle-impulse-band` | 0.4673 over 468 verts |
| ≥ 90 % mask skin triangles receive weight | §2 | 100 % nonzero (2,624 / 2,624) |
| seam weight ≤ 0.02 | §2 | authored max 0.00944; effective max 0.00009 |
| 0 NaN, bounded, deterministic, ≤ budget | below | 0 non-finite, 0 clamped, digest equal, p95 0.1535 ms |

Performance (Node v26.3.0, Apple silicon, 2,400 ticks at 120 Hz after 240
warm-up, one 60 mm belly site with **3,167 compact vertices** + full-mesh
apply on a 14,641-vertex patch):

| p50 | p95 | p99 | max | budget |
| ---: | ---: | ---: | ---: | ---: |
| 0.0893 ms | **0.1535 ms** | 0.2540 ms | 4.2252 ms | p95 <= 0.75 ms |

The max is a single JIT/GC outlier; p95 is the budget gate. Live page:
step+apply p95 0.10–0.20 ms at 1,225 compact vertices. Determinism: two
independent 360-tick scripted runs (press cycle + motion impulse + plastic
memory 0.9 s) produce the identical FNV-1a delta digest `44b14624`.
No per-tick allocations by construction (no allocation constructs in
`step`/`apply`/`accumulate`; the tick path was inspected, heap not
instrumented). The tests gate 0 non-finite outputs in every table.

## 5. Alternatives considered (go / no-go)

At least twelve routes were compared before choosing the layered field. Each
has an explicit go/no-go condition.

| # | Alternative | Go / no-go |
| ---: | --- | --- |
| 1 | Additive post-skin normal field (chosen) | **go** if it passes all Phase 4 bullets without touching tets |
| 2 | Second tetrahedral solver per squishy patch | **no-go**: doubles solve cost and creates a second live deformation to reconcile with the skin |
| 3 | Just put more/larger tet cages on stomach/cellulite | **no-go alone**: expensive and cannot represent sub-cage tether islands without a dense cage; keep tets as volumetric truth |
| 4 | Global pressure / volume in the tet solver only | **complement, not substitute**: cannot author per-vertex Depth/Jiggle/Flex heterogeneity over a taut sheet |
| 5 | PBD/XPBD surface soft body (VNyan Jell-o) | **no-go**: adds a second surface dynamics state; contacts and volume would compete with the tet solve |
| 6 | GPU contact-map atlas (MallangPhysics) | **no-go**: we have real 3D geometry and authored masks; a 2D atlas adds a pipelined/carrier stack we do not need |
| 7 | Bone/transform-chain jiggle (JigglePhysics) | **no-go for stomach/cellulite**: right for whole-organ swing, cannot produce local dents or tethers; already have tet bounce for breasts/glutes |
| 8 | Full modal decomposition / spectral modes | **defer**: nice spatially varying phase for Phase 5, not needed for v1; one scalar mode per site is 6 gates cheaper |
| 9 | Screened-Laplacian PDE on the skin for the dent footprint | **defer**: closed-form compact smoothstep kernel is the equilibrium shape, zero solve cost; reopen if authored anatomy needs irregular footprints |
| 10 | Geodesic heat-method / RBF masks per frame | **no-go**: heat/RBF only at authoring; our Dijkstra mask is build-once and seam-safe |
| 11 | Per-vertex velocity springs for Jiggle | **no-go v1**: N scalar modes per vertex too costly; single modal q bounded at 0.012 and live p95 0.19 ms |
| 12 | Plastic memory as a viscoelastic tet branch in `elastic.rs` | **complement, not substitute**: true bulk memory needs solver support; surface accepted dent is the memory-foam look and is provable today |
| 13 | Cellulite via hard tethers in the solver | **no-go v1**: adds constraints and a dense cage; signed Flex map gives the visual dimple/puff contrast without solver risk |
| 14 | Pre-skinning (pre-LBS) additive field | **no-go**: would be carried by bones/weights, not anchored to skinned contact; must be post-skinning |
| 15 | Closed-mesh volume correction (Newton on global mesh volume) | **defer**: measured +3.3 % of dent volume second-order drift on a closed sphere; acceptable for surface polish; revisit if Phase 2 is turned off or v=1 is used alone |
| 16 | Ripple / noise exciter on top of the field | **optional, no-go v1**: extra state and frequency tuning; keep the hook for a `ripple` mask after the baseline |
| 17 | Tangential bulge / in-plane stretch instead of normal ring | **defer**: needs a tangential solve to distribute area; normal ring is area-weighted and exact first-order |
| 18 | Thin-shell FEM skin | **no-go**: a new solver, heavy and overlapping with tets |

## 6. Integrating with TissueLab (suggested, not applied)

Nothing in `main.js` was changed. The merge is a new module plus these small
hooks inside `TissueLab` (all new code is behind a default-off toggle):

```js
import {
  SquishyField, SquishySite, buildGeodesicFieldMask,
} from "./squishy-field.js";

// 1) after buildWholeSkin(): author one site on the real body mesh.
//    seed = authored stomach/centre vertex; thickness = painted or ray-cast.
const dist = buildGeodesicFieldMask({
  positions: body.positions, adjacency: wholeSkinAdjacency,
  seedIndex: seedVertex, radiusM: radiusM, distances: null /* or reuse */,
});
// compact ids include d < 1.5 * r_eff (mask + bulge ring); areas and rest
// normals come from the same body mesh.  depthMask/jiggleMask/volumeMask/
// flexMask are the authored arrays described in §2.
this.squishy = new SquishyField({ vertexCount: bodyVertexCount });
this.squishy.add(new SquishySite({ /* ...fields... */ }));

// 2) in advance(), before the field step:
//    - drive P from the existing pinch sphere penetration at the site centre
//      (or an authored press schedule for the first demo);
//    - site.observeMotion((baseCentre - lastBaseCentre) · normal / DT);
this.squishy.step(DT);

// 3) in refreshPositions(), after the existing skin deformation:
this.applyWholeSkin();
this.squishy.apply(this.tinaBodyPositionAttr.array);   // additive: base + delta
this.updateWholeSkinNormals();
```

Order matters: `applyWholeSkin()` rewrites affected vertices from rest +
tetra displacement each refresh, so the field must be added *after* it and
the normal recompute after the field. The field is never written into the
tetra target or read back into the solver. `resetSimulation()` must call
`this.squishy.reset()`.

Driving notes:

- **Contact:** use `P = min(maxDentM, pinch penetration at the site)` for the
  first hook. The existing pinch sphere already deforms the cage, so start at
  a fraction (e.g. 0.35–0.5 x penetration) or only enable the field for the
  new stomach site; otherwise the local dent is double-counted. The field is
  not a collider and does not remove penetration the solver left behind.
- **Motion:** feed the skinned base normal velocity of the front node into
  `observeMotion` once per tick; do not feed field output back in. A single
  0.08 m/s jerk is the calibrated wake case.
- **Thickness:** paint per-vertex `thicknessM` from a skin-to-bone ray-cast in
  rest pose (or artist map). The 0.03 m reference and 0.5 exponent are
  starting values; the harness sweeps 12–60 mm.
- **Authoring schema (future):** region `squishy_field` object with
  `sites[] { seed, radius_m, thickness_ref_m, thickness_exponent, masks...,
  frequency_hz, damping_ratio, max_dent_m, plastic_yield, accept_time_s,
  memory_time_s, wake_velocity_mps, sleep_velocity_mps }`. Do not port to
  Rust until a real authored site exists and the native benchmark repeats the
  numbers; the JS is the reference.
- **Budget:** the field is one pass over <= ~3–4k compact vertices per site.
  Keep the mask active list compact and skip sites whose mask weight is zero.
  At 120 Hz the tested p95 is 0.19 ms (Node) / 0.2 ms (browser), before the
  skin normal pass.

## 7. Caveats and open work

- **Not wired into TissueLab.** The live prototype is a standalone synthetic
  patch; no Tina stomach vertex mask, thickness map or `main.js` hook exists
  yet. The 65² preview uses a coarse mesh; the 121² Node harness is the
  precise measurement.
- **First-order volume only.** Closed-mesh 2nd-order drift measured +3.3 % of
  dent volume (v=1) on a sphere. First-order balance is exact. Phase 2 pressure
  remains the global volumetric authority; overlapping it with v=1 double
  counts.
- **Two live deformation layers can overlap.** The field adds to the already
  skinned base. A pinch that both moves the cage and drives the field will
  visually double-dent unless the driver is a fraction of the solver contact
  or the site is disabled for that motion. This is an integration choice, not
  a prototype gate.
- **Thickness is authored, not solved.** No automatic bone distance yet; the
  default `r_eff = sqrt(t/30mm) * 60mm` is a calibration, not a constitutive
  law. `clamp` of the radius and of displacement breaks balance / alters depth.
- **Jiggle is one scalar oscillator per site.** No twist, no travelling wave,
  no per-vertex phase; `J_i` only re-shapes its amplitude. The motion input is
  one normal-velocity scalar at the front node; hysteresis is on that scalar.
- **Flex is a static authored pattern** and does not change tet volume; it is
  meant for orange-peel / cellulite surface read. Tethered islands do not
  receive a softness change in the solver.
- **Plastic acceptance is a first-order exponential filter**, not a full
  viscoelastic branch. MemoryTime 0 disables memory by definition; a non-zero
  MemoryTime on the field is surface memory, not bulk creep.
- **Clamping and caps** (maxDentM 20 mm, maxJiggle 12 mm, maxDisplacement
  50 mm) are the hard safety bounds; the harness records `clampedVertices`
  (0 in all gates) and checks finiteness across every table.
- **No collision/clip** after the field. Add the field after the existing
  contact pass; if it reintroduces penetration, clip or lower `P`.
- **Numbers are one machine/Node version** (Node v26.3.0) and one synthetic
  geometry; repeat the benchmark natively before promoting authored profiles.
- **Determinism** holds for a fixed dt and fixed driver sequence; variable
  frame dt must be accumulated into fixed 1/120 s ticks like the lab already
  does.

## 8. Prototype checklist

- [x] new `squishy-field.js`; no existing source modified for the prototype
- [x] 121² synthetic belly patch + closed-sphere diagnostic in Node
- [x] live standalone Canvas 2D page with press/release, v, thickness, memory
- [x] 17 Node gates + 12 live gates, both all pass
- [x] numbers: coverage, monotone depth, volume transfer, recovery, seam, 0 NaN,
      deterministic digest, p95 budget
- [x] live screenshots at 12 mm hold and after 0.22 mm residual recovery
- [ ] Tina authored site + `main.js` hook (next, not in this pass)
- [ ] native profile schema + native benchmark (next, not in this pass)
