# JigglePhysics-style next slice — TissueLab design and implementation plan

Status: **plan only, 2026-12-21.** No code, bundle, proof or HTML control was
changed for this document. It is written for the next agent who will edit the
live lab.

Decision in one paragraph: **add one new pure-JS module (`jiggle-chain.js`) with
a 4-point posed-Verlet chain per side, three LBS influences (Root/Breast/Tip),
an extended seam-welded chest+armpit influence map, and a small lagged
whole-area wobble layer. Add an optional low-dimensional liquid slosh state and
pressure feedback after the chain works. Keep tetra for Pinch/Press/Grip and
future cellulite; never add both solvers' skin displacement at once.**

The current tetra lab is a careful stiffness/material experiment and its 66
checks are valuable regression evidence. It is not the right starting shape
for "a liquid bag hanging off the chest". The next slice should change the
**model**, not keep looking for a damping/shear preset that makes the present
model look like JigglePhysics.

## 1. Why the current look is not jiggly enough

### 1.1 What is already measured (read this before tuning anything)

Current lab at 120 Hz, default Tina Bounce, from
[`tissue-lab-checkpoint-2026-12-21.md`](tissue-lab-checkpoint-2026-12-21.md):

| fact | current value |
| --- | ---: |
| breast cage peak / skin peak / skin mean | 31.1 mm / 13.0 mm / 6.38 mm |
| breast skin verts ≥0.5 mm | 743 / 882 |
| upper skin above cage top | 53 / 60 |
| chest above old top (y 1.2992) | 31/50 L + 31/54 R |
| worst surface bend, raw → Ragdoll | 42.47° → 23.12° |
| post-stop ring (Bounce, gravity off) | half-life 20 ticks (0.167 s), 4 rebounds, 20 % overshoot |
| default material | shear 300, bulk 100 kPa, damping 6/s; volume pressure 400 kPa |
| displacement cap | 45 mm from rest |
| gravity at the “Tina” default | **0.25 m/s²** (slider max 20; 9.81 m/s² gave 53 rollbacks and worst tet 0.12) |
| Tina drive | `tinaDriveAt`: level-scaled sinusoid, 10/3 m/s²-equivalent at level 30, converted to Δv and weighted onto free cage points |
| Run / Swing | breast Run peak 14.0 mm, DFT 3.54 @2.8 Hz + .46 @5.6 Hz, lag 13.2 ticks, L/R corr −.976; Swing 8.74/10.01 mm, z corr −.931, 8 ticks |
| mask | 120 mm geodesic from nipple, 25 mm medial window; **265 cm²/breast, 289 cm²/glute** |
| thighs (field only) | 10.66 mm peak, 792/974 verts ≥0.5 mm, ring half-life 0.281 s, 2 rebounds ≥10 % |

The four Tina cages, the whole-skin binding and the current proofs are all
healthy. The issue is the motion they can produce, not a broken test.

### 1.2 Root causes, in order of importance

1. **The skin displacement is still a translation field, not a rotating
   volume.** `applyWholeSkin()` builds four control displacements from the
   tetra cage (depth `t` from the chest-base→nipple axis) and blends them with
   C1 Catmull-Rom weights. C1 removed the mid-breast hinge, but rotation is
   still only approximated by interpolating translations. There is no chain
   position, previous position, mass, angular momentum or pose target. The only
   state is the tetra cage; the Ragdoll path only post-processes its output
   (`main.js:1412–1471`). A whole organ cannot swing about its chest
   attachment as one volume because it is never represented that way.

2. **Rest-shape elasticity plus a pinned open cup makes a large free swing
   expensive.** The implicit Neo-Hookean material pulls each tet toward its
   rest shape; the 100-tet breast cage is an open front cup with 33 hard pins.
   A large anatomical swing needs the material between the moving mass and
   the chest wall to stretch/rotate; 400 kPa global volume pressure adds more
   resistance. The measured workaround was softer shear/damping, a drive
   divided by 3 and a **45 mm displacement cap from rest**. At the reference
   gravity of 9.81 m/s² the current solver gave 53 rollbacks (worst tet .12);
   the lab default is therefore 0.25 m/s², 39× lower than the reference.
   Removing the cap or forcing gravity on this model is not the fix.

3. **The current skin weights are a falloff, not an authored whole-area
   influence.** The 120 mm geodesic mask covers ~265 cm² (already close to
   the JiggleMaker reference's ~285 cm²), and it does move upper chest skin.
   But its weight goes to zero at the mask edge, and its radius is measured
   from the nipple. A bundle recheck of
   `scripts/review/static/tissue-lab-tina.json.gz` found **432/450 breast and
   277/290 glute mask vertices** (260.5–269.2 / 287.4–291.4 cm²), matching the
   checkpoint totals.

   **Important topology finding for the next agent:** the raw body mesh has
   **14 disconnected render components** (UV/material seams). A plain Dijkstra
   from the left nipple reaches only 1,789 of 32,334 vertices, so the present
   `buildWholeSkin()` never sees the armpit at all. Bridging coincident rest
   positions (0.05 mm quantisation) joins the mesh into one component; on that
   seam-bridged graph the upper chest is ~147–203 mm geodesic from the nipple
   and representative armpit vertices are ~219–249 mm (Euclidean 167–182 mm).
   The current 120 mm radius plus unwelded adjacency both exclude it. This is
   exactly the region the user wants in the wobble.

4. **There is no liquid/volume momentum state.** The existing volume pressure
   is one scalar energy that pulls total tet volume toward V0. It stores no
   internal lag or slosh, has no directional inertia, and cannot make the
   lower pole trail the upper pole. It is a shape restoring term, not a model
   of a movable mass of fat inside a bag. “More jiggle” was therefore chased
   with softer shear and lower damping rather than added degrees of freedom.

5. **The anchor is fixed and the drive is local.** `tinaDriveAt`/`tinaRunAt`/
   `tinaSwingAt` inject an acceleration-derived velocity (`a·DT`) on the same
   free-point falloff used by old impulses. `setAnchorMotion(linearAccel,
   angularAccel, centre)` already accepts per-tick rig accelerations, but the
   lab has no chest pose/quaternion input and the body anchor never moves.
   The reference's most convincing motion includes the chest rig moving and
   the breast keeping its own momentum. A real posed chain plus a later
   `setAnchorPose(translation, rotation)` is the clean route.

6. **The current acceptance gates stop before the missing behaviour.** They
   cover the breast mask, upper pole, pinch, pressure and ring, but not armpit
   coverage, stretch across a rotating chain, chest/armpit phase lag, slosh
   energy, or a meaningful comparison with the reference cadence. 66/66 green
   is necessary and does not mean the feel problem is closed.

### 1.3 Reference numbers that set the target feel

JigglePhysics BreastDemo uses **two deform bones per breast plus a virtual
root and virtual tip (4 points)**, and LBS weights Root→Breast→Tip over 2,854
verts (886 root-dominant, 1,015 each side; mean Root .17 / Breast .41 / Tip
.42). Preset: stiffness .75, soften .85, angleLimit .65, stretch .55,
drag .033, gravity 1; the scene overrides stiffness `.623`, stretch `.757`,
drag `.014`, gravity 2 (the `.unity` override paths confirm
`jiggleTreeInputParameters.stiffness.value` and `.stretch.value`).
`angleElasticity = stiffness²`, `lengthElasticity = (1 − stretch)²`,
`elasticitySoften = soften²`, `A = angleLimit·π/2`; Verlet integration,
angle/length/limit projection, drag, gravity, rootStretch 0, ignoreRootMotion
.462, collisionRadius .08. The two values `.623` and `.757` produce
`k_angle=.388`, `k_length=.0590`; the preset gives `.5625` and `.2025`.
At `.014` per 120 Hz step, a naive velocity envelope is
`−ln(.986)·120 = 1.69/s`, i.e. about **0.41 s half-life** (≈49 ticks), versus
the current 20 ticks — the reference feel is substantially freer without
being unstable.

JiggleMaker confirms the authoring direction: painted gradients such as
`Chest_Jiggle_Jiggle_Influence_L/R` cover **breast plus chest/clavicle**;
there are separate `Leg_Jiggle`, `Arm_Jiggle`, `Butt` groups and
Inflated/Thighs/Jiggly/Firm presets. The supplied volume-tracking `.blend`
has a 333-vertex cloth proxy, a 170-vertex/0.057 m² `Phys_deform` region
(~285 cm² per breast), 109 hard pins, mass 4 kg, gravity 9.81, tension 1.86,
shear damping 50, pressure factor 10000 and corrective smoothing out to
z 1.399. Take the *shape of the setup* — low-dimensional solver, whole-area
influence, graded volume, smooth border — not its Blender units as SI
constants.

## 2. Chosen next-slice architecture

```
 chest rig pose / lab drive                 optional contact (later)
          |                                       |
          v                                       v
   JiggleChain (4 points/side)  -------- constraints / colliders
   P0 anchor -> P1 breast -> P2 tip -> P3 virtual end
          |
          +--> posed affine bone transforms T0,T1,T2
          |           |
          |           +--> LBS: Root 1-m, Breast m(1-t), Tip m*t  --> skin core
          |                                    (whole breast/glute + connected chest/armpit)
          |
          +--> WholeAreaWobble: low-pass, lagged vector follower -> wake skin
          |
          +--> SloshVolume (optional): 3-vector fluid lag s + pressure V(V0,V)
                                    -> normal dipole overlay / node feedback
```

Keep the authority boundaries explicit:

| layer | authority | is it a second deformation? |
| --- | --- | --- |
| posed chain | inertia, swing, cadence, phase lag, ring | **yes — the only motion authority in Jiggle mode** |
| LBS weights | carries that motion from 4 points to skin | no; it is the chain's skinning, weights sum to 1 |
| WholeAreaWobble | a small lagged echo for chest/armpit (and available for glute) | additive by design, fades to 0 in the chain core; no solver feedback |
| SloshVolume + pressure | internal fluid lag and volume-vs-rest correction | additive normal/force layer; no independent skin translation authority |
| tetra + squishy-field | Pinch/Press/Grip and future cellulite/flex | **replaced, not added, for motion modes** |
| existing Ragdoll path | legacy fallback / A-B control | off when chain is the active model |

The first implementation is pure JavaScript, on the lab's real body mesh. Do
not add a wasm solver, Rust schema, or a live rig dependency in this slice.
The JS module is the reference; native promotion comes only after the HTML lab
passes the gates and the numbers are copied into a receipt.

## 3. Rig, weights and state: exact data contract

New file (to be created): `scripts/review/tissue_lab_web/jiggle-chain.js`.
It exports pure functions and classes with no DOM/Three dependency so a Node
harness can test it. Suggested names:

- `buildSeamAdjacency(positions, indices, tolM = 5e-5)`
- `buildJiggleBindings({ positions, indices, adjacency, regions, body })`
- `JiggleChain` — per-side state and `step(dt, anchor)`, `reset()`,
  `transforms()`
- `WholeAreaWobble` — per-side vector filter
- `SloshVolume` — per-side internal lag and pressure helper
- `JIGGLE_CHAIN_DEFAULTS`, `JIGGLE_WEIGHT_DEFAULTS` — frozen plain objects

### 3.1 Four rest points per side

For a region, let `B` be the centroid of its `pins` (attachment rim) and `T` the
`pinch_point` (nipple/apex surface). Let `L=|T−B|`, `u=(T−B)/L`. Start with:

```
P0 = B − 0.12·L·u          # chest-side anchor, slightly behind the rim
P1 = B + 0.45·L·u          # breast mass
P2 = T                     # nipple/tip
P3 = T + 0.25·L·(T−B)/L   # virtual end (no skin weights of its own)
```

The .12/.45/.25 are initial ratios, not measured anatomy; tune them once
against screenshots. For a glute use the same construction with the glute rim
and apex, starting at `.10/.50/.20`. The virtual points are what make this a
JigglePhysics-style chain rather than a one-point spring. `P0` is fixed to
the chest anchor; P1–P3 are simulated. With `rootStretch=0` there is no extra
root-pose projection beyond the anchor.

Store per side in flat typed arrays, never object-per-tick allocations:

```js
rest       Float32Array(12)   // P0..P3 rest, anchor-local metres
pos        Float64Array(12)   // current, anchor-local
prev       Float64Array(12)   // previous Verlet position
vel        Float64Array(12)   // derived after constraints; used by slosh/reaction
mass       Float32Array(4)    // [∞, m1, m2, m3]; P1..P3 ratio .35/.40/.25
restLen    Float32Array(3)    // |r1-r0|, |r2-r1|, |r3-r2|
limits     Object             // stiffness, soften, stretch, drag, gravity, ...
wRoot/wBreast/wTip  Float32Array(maskCount) // sum to 1, see below
wWobble, wSlosh, area, restNormal  Float32Array(maskCount)
mask       Uint32Array
```

`invMass` is derived from `mass`. Keep `pos`/`prev` as Float64 because they are
only 12 numbers and avoid sub-millimetre quantisation in the constraint loop;
weights and the per-vertex buffers can stay Float32.

### 3.2 Influence maps: paint, don't cut at 120 mm

Build a **seam-bridged adjacency only for authoring**:

1. Bucket rest positions at 0.05 mm (quantised key). Add a zero-weight graph
   edge between duplicate-position vertices in a bucket.
2. Keep the render mesh, triangle indices, UVs and `updateWholeSkinNormals`
   untouched. Give every duplicate the **same** set of weights so seams do not
   crack when the skin moves.
3. Run Dijkstra from the nipple seed on the bridged graph for a range up to
   ~0.30 m. This reaches upper chest and the axilla (~203–249 mm above).

For each skin vertex define a non-root influence `m_i` and a tip blend `t_i`:

```
wRoot_i   = 1 − m_i
wBreast_i = m_i · (1 − t_i)
wTip_i    = m_i · t_i
```

This is directly the JigglePhysics three-influence LBS setup, with the rigid
remainder on Root. Do **not** use the old inverse-square free-cage-point
weights for this path; they are the source of local spikes. `t_i` is an axial
depth blend, e.g. `t_i = smoothstep(clamp((p_i−B)·u/L, 0, 1))`, painted if
possible. The tip/apex gets both Tip weights; upper chest and armpit start
with small `m_i` and mostly Breast. This is what makes the connected region
follow a rotating bone instead of the nipple translating a depth column.

Start with a procedural map, then replace it with an authored/painted map:

```
g_i   = seam-welded geodesic from the nipple
m_i   = smoothstep((Rmax − g_i)/(Rmax − Rcore))   # Rcore .12 m, Rmax .30 m
        × medial gate (x=0, 25 mm window)
        × arm gate (side*x .18 → .205 fade to 0)
        × torso gate (y ~1.10 → 1.375, z above the back fade)
```

Fade every gate to zero before the torso perimeter. A trial of this exact
fallback on the current bundle selected 1,969 verts at `m>.05` / 1,043 cm²
per breast; its left axilla box (x .13–.205, y 1.27–1.37, z −.06–.05) held 207
verts with mean weight .26. That is deliberately a **starting** mask: it is
larger than the current 265 cm² and must be inspected/painted down where it
visibly wobbles the wrong part of the torso. The old 120 mm `WHOLE_SKIN`
binding must remain byte-compatible for the legacy tetra proof; create a
separate `jiggleBinding` rather than changing `buildWholeSkin`'s data.

Smooth `m_i` and each weight row with Dirichlet zero-extension Laplacian
passes (as the current boundary fix does), then renormalise `wRoot/wBreast/
wTip` to sum exactly to 1. Report max seam weight ≤.02 at the mask boundary;
zero outside. The global `m` can be authored as a grayscale weight-paint
gradient, with `t` as a second gradient; a numeric dump per region is enough
for the prototype.

### 3.3 What is computed from the weights

For every vertex in `mask`, the LBS output is

```
local_i = wRoot_i·T0(r_i) + wBreast_i·T1(r_i) + wTip_i·T2(r_i)
world_i = anchorPose · local_i
```

`T0` is the rigid anchor frame (identity in anchor-local motion).
`T1` is the breast bone from P0 to P1; `T2` is the tip bone from P1 to P2.
Because weights sum to 1, an unweighted/remainder vertex is just rigid.
`Ww_i` and `Ws_i` are separate painted support masks for the two additive
layers, both zero at the boundary and both zero in the fully weighted core
where appropriate (see §§5–6).

## 4. Per-point update and constraints

Run at the existing fixed 120 Hz tick, with `substeps = 2` initially
(dt = 1/240 per substep; 3–4 for contact later).

### 4.1 Integration

Work in the anchor-local frame, so a moving/rotating chest rig is just an
inertial forcing rather than a second translation source:

```
a_eff = g_local
        − (a_anchor + α×r_j + ω×(ω×r_j))     # non-inertial terms, if pose supplied
        + a_drive + f_pressure/m_j
v_j   = (pos_j − prev_j)/dt                       # Verlet velocity
pos_j = pos_j + (pos_j − prev_j)·(1−d_eff) + a_eff·dt²
prev_j = old pos_j
```

`d_eff` is the per-substep equivalent of the JP drag per 120 Hz step:
`1−(1−drag)^(1/substeps)`. `g_local` is 9.81 m/s² (world down rotated into
the frame). The lab has no pose yet: pass identity for built-in motions and
let the current built-in drivers contribute `a_drive`; add
`setAnchorPose(translation, rotation)` when a real chest clip is available.
Keep `setAnchorMotion(linearAccel, angularAccel, centre)` as the forcing API
(do not call `tetImpulse` in Jiggle mode). Convert its accelerations to the
chain's forcing once, never inject the same motion into both solvers.

Mass ratios `.35/.40/.25` for P1/P2/P3 are enough; a total mass in kilograms
only matters for pressure/reaction. P0 has infinite mass and is pinned to the
anchor. `ignoreRootMotion` .462 may be implemented as a fraction of the
anchor-frame translation added to `prev` (or simply skip in the first
anchor-local implementation and document the deviation).

### 4.2 Constraint loop (default 4 iterations)

Use the given JigglePhysics-derived coefficients, not arbitrary spring
constants:

```
kA  = stiffness²
kL  = (1 − stretch)²
sm  = soften²
A   = angleLimit·π/2
```

For each bone j=1..3, with parent j−1:

1. **Pose/angle elasticity.** Rotate the rest segment `d_j = r_j−r_{j−1}` by
   the current parent-bone aim (`FromToRotation(rest d_{j−1}, current
   x_{j−1}−x_{j−2})`; identity for j=1). This gives target `t_j`. Compute
   `e = clamp(|x_j−t_j| / max(|x_j−x_{j−1}|, eps), 0, 1)`, then
   `x_j ← lerp(x_j, t_j, kA · e^sm)`. The `e^sm` term is the “soften near
   rest” behaviour: small error gets a smaller pull, large error a stiffer
   one.
2. **Root stretch**, if enabled: `x_1 ← lerp(x_1, r_1 + anchor, rootStretch²)`.
   Default 0 (off).
3. **Length constraint.** `x_j ← x_{j−1} + lerp(x_j−x_{j−1},
   normalize(d_j)·restLen_j, kL)`. `stretch=.55` gives `kL=.2025` and
   `.757` gives `.0590`: that is intentionally *not* a rigid rod; bending,
   squashing and top stretch are the point. Guard `|x_j−x_{j−1}|` to
   `[restLen/1.35, restLen·1.35]`; count guard hits.
4. **Angle-limit.** Compare the current direction with the parent-aimed rest
   direction. If the angle exceeds A, rotate the current segment back toward
   the aimed direction to exactly A (preserve length, then apply the JP
   `angleLimitSoften` correction fraction `1−.5·angleLimitSoften`). Use a
   fallback axis when `|rest aim|` or the current aim is degenerate. Count
   limited hits; these count as normal safety projections, not solver
   rollbacks.

Do the JP order (pose → length → limit), repeated. Collision projection is
after integration and before/after the constraint loop. Do **not** enable
contact in the first chain slice; the existing tetra path owns Press/Grip/
Pinch until a chain contact pass exists.

### 4.3 Posed transforms, not control-displacement averages

After constraints, for bone j=1,2 compute the minimal rotation `R_j` from the
rest direction to the current direction and `λ_j = |current|/restLen_j`.
Use the affine bone transform

```
F_j = R_j · (I + (λ_j−1)·d̂_j d̂_jᵀ)      # rotation + axial stretch
T_j(x) = x_{j−1} + F_j·(x − r_{j−1})
T0(x) = x
```

with P0 at the anchor origin in the local frame. `T1` pivots at P0 and `T2`
at P1. This is the crucial difference from the current Ragdoll field: the
same skin weights now rotate about the chest attachment and can stretch
along the bone, instead of receiving four blended translations. The virtual
P3 has no skin weight; it stabilises the tip aim/limit.

## 5. Whole-area wobble (small, slaved, no feedback)

The LBS already reaches chest/armpit through the authored `m` support. Add a
small **wake field** so skin just outside the strong LBS weights trails the
chain rather than moving rigidly with the chest. This is the “simpler
whole-area wobble field”; it is not a second chain and not an independent
oscillator competing for phase.

Per side keep a 3-vector `w` and `wv` (metres, m/s), in the anchor-local frame.
Use a damped second-order follower of the tip's local displacement
`rTip = x_2 − r_2`:

```
w¨ + 2 ζ_w ω_w w˙ + ω_w² w = ω_w² · gain_w · rTip
u_i^wobble = Ww_i · w
```

with `ω_w=2π f_w`, start `f_w=1.1 Hz`, `ζ_w=.35`, `gain_w=.35`,
`|w|≤20 mm`. Integrate with the same stable substepped damped-oscillator
helper used in [`squishy-field.js`](../../scripts/review/tissue_lab_web/squishy-field.js)
(copy the closed-form/step structure, not the whole class). Evaluate it only
for compact active vertices; zero everywhere at the painted boundary.

`Ww_i` should be a ring wake published separately from `m_i`: zero in the
fully-weighted core (e.g. multiply by `1 − clamp(m_i,0,1)`), rise to a small
value on chest/clavicle/axilla, and fade to zero by the torso perimeter. That
keeps the chain core from receiving two full-amplitude motions while making
the connected area lag and wobble by a few millimetres. Expected armpit RMS
is 15–50 % of the breast core RMS, not equal to it. Use the same wake mask for
glutes later, not the arm gate.

## 6. Liquid volume momentum (optional second layer, concrete prototype)

This is the piece that makes the volume feel like fat/liquid rather than a
rigid chain. Do **not** implement a fluid mesh, SPH, or MPM. Add three
low-dimensional ingredients, each independently switchable for A/B tests.

### 6.1 Internal slosh vector `s`

Per side keep `s∈R³` (metres, fluid centroid displacement relative to the
chain frame) and `sv`. Use the mass-weighted chain-centroid acceleration
`a_c` relative to the anchor, **excluding gravity** (so rest sag does not
create a permanent offset):

```
s¨ + 2 ζ_s ω_s s˙ + ω_s² s = −a_c
ω_s = 2π f_s,   start f_s = √(g/h)/(2π), h=.10 m → 1.58 Hz
```

This is the classic slosh frequency `√(g/h)`; make `h` a calibrated depth
parameter (range .05–.12 m), not a made-up spring. Start `ζ_s=.20`,
`|s|≤.015 m`. `s` accumulates the lag of the internal mass when the envelope
accelerates; it is reset to 0 on seed/reset. The sign is important: if the bag
accelerates +x, liquid lags to −x. Verify it against a step acceleration
before applying it to any skin.

Apply it on the surface as a **normal dipole**, using rest normals and the
non-root depth profile:

```
δ_i = Ws_i · (0.35 + 0.65·t_i) · (s · n_i)
δ̄  = Σ A_i δ_i / Σ A_i                 # remove uniform inflation
u_i^slosh = (δ_i − δ̄)·n_i
```

The extra `(s·n_i)` is positive on the trailing side and negative on the
leading side, so to first order it moves the internal volume without
inflating it. `δ̄` removes the residual normal mean of the open skin mask.
`Ws_i` is zero at the boundary and should be strongest over the breast core
(the armpit wake does not need the full dipole). This is exactly the kind of
directional lag the old single scalar volume pressure could not express.

### 6.2 Momentum feedback into the chain

Give the fluid a fraction `β_s` of the chain's moving mass (start `.18`,
range 0–.35). After the slosh solve, apply equal-and-opposite acceleration to
the free chain nodes:

```
a_j ← a_j − β_s · s¨
```

(apply to P1–P3 with mass weights, or equivalently subtract
`β_s·s¨` from every free node's a_eff). This is the internal reaction that
makes the bag recoil as the liquid moves. It must conserve total linear
momentum in a free test and must never add energy with ζ_s ≥0. Keep
`β_s=0` for the first chain-only run; turn it on only after the slosh
harness passes. Gravity/external forcing is handled outside this exchange.

### 6.3 Volume/pressure coupling from the existing cage

Use the existing 100/26-tet rest cage as a **control volume**, not as a
second visible deformation. For each cage vertex `k`:

```
c_k(t) = Σ_p w^c_{kp} T_p(r^c_k)      # same Root/Breast/Tip weights, p=0..2
V(t)   = Σ_tets signedTetVolume(c_t0,t1,t2,t3)
```

The cage only contributes a scalar volume and its gradient; it is never
rendered in Jiggle mode. (Compute `w^c` from the same depth/tip formulas at
build time.) Add the pressure energy used by the tetra work, with a chain-
calibrated gain `p`:

```
E_p(V) = p·V0·(V/V0 − 1 − ln(V/V0))
f_j^V  = −p·(1 − V0/V)·∂V/∂x_j
```

`∂V/∂x_j = Σ_k w^c_{kj} ∂V/∂c_k`, with `∂V/∂c_k` summed over the tets touching
cage point k (the usual cofactor equation). Apply `f_j^V/m_j` as an
acceleration during the next substep. At V=V0 the force is zero; V<V0 pushes
out, V>V0 pulls in; it is momentum-conserving on the pseudo-nodes because
the gradient is shared. Start with `p=0` while tuning the chain, then sweep
`p` = 100, 300, 1000, 3000 Pa (range 0–5000) and keep the lowest value that
holds peak drift within the gate. `p=0` must be exactly the chain-only path.

For the first prototype, **implement sections 6.1 and 6.3, keep 6.2 off**
until the rest works. The slosh normal overlay is deliberately the small
prototype: it tests whether a low-dimensional liquid mode adds believable
lag without any full fluid simulation. If slosh does not improve the
measured phase/rebound gates at the same volume and stretch budget, ship
the chain + wobble without it and say so in the receipt.

## 7. Defaults and ranges

Use two columns for honesty. The scene column is the starting Tina feel;
the preset column stays available as a “softer/slower” preset.

| chain parameter | JigglePhysics preset | BreastDemo scene / start | lab range |
| --- | ---: | ---: | ---: |
| stiffness | .75 | **.623** | .30–.95 |
| soften | .85 | .85 | .20–1.0 |
| angleLimit (`A` rad) | .65 (1.021) | .65 | .20–1.0 |
| angleLimitSoften | 1 | 1 | 0–1 |
| stretch | .55 | **.757** | .10–.90 |
| drag per 120 Hz step | .033 | **.014** | .005–.05 |
| airDrag | 0 | 0 | 0–.05 |
| gravity multiplier (g=9.81) | 1 | **2** (19.62 m/s²) | 0–3 |
| ignoreRootMotion | .462 | .462 | 0–1 |
| rootStretch | 0 | 0 | 0–1 |
| collisionRadius (optional) | .08 m | .08 m | 0–.15 |
| constraint iterations | — | **4** | 1–8 |
| substeps | — | **2** | 1–4 |
| mass ratios P1/P2/P3 | — | **.35/.40/.25** | non-negative, sum 1 |
| max stretch guard | — | **1.35×** | 1.2–1.5 |
| wobble `f_w/ζ_w/gain` | — | **1.1 Hz/.35/.35** | .6–2.4 / .15–.7 / .1–.6 |
| wobble cap | — | 20 mm | 5–30 mm |
| slosh `h/ζ_s/max |s|` | — | **.10 m/.20/.015 m** | .05–.12 / .1–.4 / .005–.025 |
| slosh feedback `β_s` | — | **0 first**, then .18 | 0–.35 |
| chain pressure `p` | — | **0 first**, then 100–3000 Pa | 0–5000 |

Derived: `.623²=.3881`; `(1−.757)²=.0590`; `A=.65·π/2=1.0210 rad
(58.51°)`. `.014` drag is about 1.69/s / ~0.41 s half-life at 120 Hz. Keep
these derivations in comments and tests so a later UI slider cannot
accidentally square a value twice.

Suggested lab controls (new, separate from the tetra panel):

- **Motion model**: `Tetra (current)` / `Jiggle chain (JigglePhysics-style)`
  — this is the opt-in `settings.motionModel`, default `"tetra"` until gate
  E4. The new chain UI appears only in Jiggle mode.
- **Chain points** debug checkbox (draw P0..P3 and bone aims), **Influence**
  overlay (wRoot/wBreast/wTip heatmap), optional **Slosh** and **Volume
  pressure** checkboxes (both default off).
- Minimal sliders: stiffness .30–.95, stretch .10–.90, drag .005–.05,
  gravity multiplier 0–3, wobble gain 0–.6. Leave soften/angleLimit/root
  stretch as constants in the first pass.

Motion routing: Jiggle mode owns `bounce`, `sway`, `run`, `swing` and anchor
forcing. `pinch`, `press`, `grip` stay on tetra and must never step the
chain. If the user clicks a contact motion while Jiggle is selected, switch
to the tetra model explicitly (or disable those buttons in Jiggle mode),
reset the chain, and show which model is active. A solver badge in the stats
row should make this unambiguous.

### 7.1 Transition / no double deformation

- In steady state **exactly one** skin writer runs. In Jiggle mode do not
  call `applyWholeSkin()`, `tetStepTargets()` or `tetImpulse()`; in tetra
  mode do not call `applyJiggleSkin()` or the chain step. Add counters to
  the proof (`lab.stats.skinWriter`).
- The `ragdoll` checkbox is tetra-legacy only. It must be disabled/hidden in
  Jiggle mode; otherwise two different post-processes can both move the same
  Vertex.
- When flipping the model interactively, crossfade **displacements**, not
  solvers: freeze `d_old = p_current − rest`, then for 0.20–0.30 s compute
  `p = rest + (1−α)d_old + α(p_new−rest)` with α 0→1. At α=1 stop the old
  path and clear its state. Never add `d_tetra + d_chain + d_wobble`; an
  additive overlay is allowed only for the explicitly weighted wobble/slosh
  layers after its own gate.
- On reset/seek, zero chain `pos/prev/vel`, wobble `w/wv`, slosh `s/sv`,
  pressure history and the old tetra state. The first frame after reset
  must be exactly rest.
- `setAnchorMotion` is one forcing source. Do not inject it into `tet_impulse`
  and the new chain simultaneously. `clearAnchorMotion()` must zero the
  chain forcing next tick.

## 8. Implementation checklist — files and functions

No code below is written yet; this is the edit map.

### 8.1 New module

`scripts/review/tissue_lab_web/jiggle-chain.js`

- [ ] `buildSeamAdjacency(positions, indices, tolM=5e-5)` — union/hashing of
  duplicate rest positions, adjacency arrays, component diagnostic.
- [ ] `buildJiggleBindings(...)` — per-region rest points P0..P3; seam-welded
  geodesics; `m,t` masks; Root/Breast/Tip weight rows; `wWobble,wSlosh`;
  rest normals/areas; affected vertices/triangles for normal recompute.
  Return serialisable diagnostics (counts, area, mean weights, seam max).
- [ ] `JiggleChain.reset()` / `.step(dt, anchor, drive)` — pose cache, Verlet,
  constraints, transforms; no `new`/literals in tick path; deterministic.
- [ ] `WholeAreaWobble.reset()/step(dt, rTip)`.
- [ ] `SloshVolume.reset()/step(dt, aC)` and
  `pressureForces(V,V0)` or equivalent; volume via the existing cage.
- [ ] `applySkin(baseRest, out)` or a compact method returning displacements.
  It must never read the tetra solver and never write it back.

### 8.2 `main.js` hooks

`scripts/review/tissue_lab_web/main.js`

- [ ] import new module (near other imports at top).
- [ ] settings: `motionModel: "tetra"`, `jiggle: {...defaults}`; add dataset
  controls; `allowedMotions` remains tetra's for legacy.
- [ ] `buildJiggleBodies()` after `buildWholeSkin()`: build bindings once;
  do not mutate `WHOLE_SKIN` or old `wholeSkin.weights`.
- [ ] `resetSimulation()`: reset chain/wobble/slosh when Jiggle mode;
  invalidate frozen crossfade displacements.
- [ ] split `advance()` into `advanceTetra()` (existing body) and
  `advanceJiggle(tick)`. Branch on active model **before** calling any
  `tetStep*`; keep block entirely out.
- [ ] `refreshPositions()`: call exactly one of `applyWholeSkin()` or
  `applyJiggleSkin()`, then the matching normal routine. The new normal
  pass uses the extended triangles and must weld normals across seams.
- [ ] `recordTick()` / `refreshStats()`: new Jiggle record fields
  (`skinPeak`, core/armpit RMS, tip lag, edge stretch, guard hits, slosh
  energy, volume ratio). Do not feed a null `worstTet` into the old row.
- [ ] `setAnchorMotion` route to chain forcing when Jiggle; optional
  `setAnchorPose(translation, quaternion)` for the real rig path.
- [ ] UI: model switch, chain points/influence debug, slosh/pressure toggles
  and sliders; hide tetra-only “Ragdoll depth field” in Jiggle mode.

### 8.3 Proofs / receipts / docs

- [ ] new `scripts/review/tissue_lab_web/measure_jiggle_chain.mjs` (pure Node
  harness for weights, constraints, ring and slosh).
- [ ] new `scripts/review/tissue_lab_web/prove_jiggle_chain_lab.cjs` (live
  Chromium; writes `docs/persona/tissue-review-media/jiggle-chain-proof.json`
  and screenshots/GIF).
- [ ] keep `prove_live_lab.cjs` at **66/66**; do not weaken any assertion.
  During the opt-in phase it runs with `motionModel:"tetra"` (default). When
  the default is flipped, pin the legacy tests to `"tetra"` explicitly and
  add the chain suite as the default-path gate.
- [ ] keep `verify_tissue_jiggle_lab.py`, `prove_thighs_lab.cjs` (19/19),
  `prove_material_lab.cjs` (14/14), squishy 17/17 + 12/12 green.
- [ ] run `node scripts/review/tissue_lab_web/build.mjs`; update
  `tissue-jiggle-lab.html` notes after code exists (not part of this plan
  document edit).

### 8.4 Do not touch yet

- `scripts/review/tissue_lab_wasm/src/lib.rs`, the wasm binary and its block
  path: leave the kernel byte-for-byte unchanged in this slice.
- `cages.js`, `thigh-sites.js`, `squishy-field.js` (unless a tiny shared
  oscillator helper is extracted later; then re-run all its digests).
- Any `crates/` file or production persona profile/schema. This is still a
  lab reference, not a promoted runtime field.

## 9. Acceptance gates (all must be measured from the real lab, not asserted)

Use the existing probes' definitions wherever possible (actual
`|position−rest|`, signed displacement, DFT at drive frequency, Lagrangian
edge length ratios). Gravity is turned off for ring tests, as the current
probe does; default Bounce includes the chosen gravity. Freeze the armpit
vertex list from the seam-welded mask in the proof before tuning.

### A. Geometry, weights and rest

- [ ] Rank: `wRoot+wBreast+wTip = 1 ± 1e-5` for every bound vertex; no
  weight outside `[0,1]`; max weight at the inner painted seam ≤.02; outside
  the outer support exactly 0.
- [ ] Seam transfer: every duplicate-position render vertex has identical
  weights; no gap/crease at a seam; frozen rest return max |p−rest| <1e-6.
- [ ] Bind coverage (with the chosen map): includes the full current 120 mm
  breast, upper chest band (≥ y 1.327), and the frozen axilla patch. Painted
  support must reach the axilla, not merely a non-zero weight in a debug
  array.
- [ ] `reset`+`step` a rest pose for 2 s → displacement <1 µm; no NaN, no
  new allocations (or measure 0 by construction); identical digest for two
  runs.

### B. Bounce / Sway / Run / Swing

- [ ] Bounce 1.5 Hz level 30: skin peak **15–35 mm**, core mean ≥7 mm,
  ≥90 % of core verts ≥0.5 mm (compare current 13.0 / 6.38 / 743 of 882).
  Report old vs new, not just pass/fail.
- [ ] At the Bounce peak ≥70 % of the frozen armpit patch moves ≥0.5 mm,
  ≥80 % of the chest band above y 1.327 moves, and armpit RMS is 15–60 % of
  core RMS. Also assert the far arm/torso outside the painted map is still
  (0.5 mm threshold) — coverage must not become “the whole torso wobbles”.
- [ ] Cadence/cadence shape: Bounce’s signed probe peaks at 1.50 Hz ±.08 and
  its 2nd harmonic is 5–40 % of the fundamental (not a constant sine, not a
  single huge spike). Run 20 s: dominant 2.8 Hz ±.1, 5.6 Hz harmonic 5–30 %
  of fundamental, L/R lateral correlation < −.75, phase lag 3–20 ticks.
  Swing: L/R z correlation < −.65, lag 4–30 ticks.
- [ ] Phase lag vs drive at Bounce: 4–24 ticks (33–200 ms), positive;
  armpit/chest wobble lags core by 1–12 ticks with correlation >.5.
- [ ] Ring after stopping the drive: envelope half-life **28–70 ticks**
  (0.23–0.58 s), ≥3 visible rebounds ≥10 % of the first, overshoot 15–55 %,
  no growing cycles over the 600-tick tail, tail amplitude <10 % by 2 s.
  (Current 20 ticks/4/20 % is the floor to beat; do not allow a 0-rebound
  overdamped pass.)
- [ ] Sway/Run/Swing also use the chain writer only; no tetra step is called
  and no Ragdoll field is applied.

### C. Surface quality

- [ ] Edge stretch over all affected skin edges at Bounce/Sway peaks:
  p99 ≤1.15, max ≤1.35, min ≥.70; no triangle normal flips (rest normal·
  current normal >0 after accounting for triangle winding) and no new
  detached triangles. Existing `Worst surface bend` is a starting diagnostic;
  target worst dihedral change ≤25° (current 23.12°) with a hard guard no
  greater than 30°.
- [ ] Seam continuity: no per-edge stretch step > 1.05 at a seam, no crease
  cone, no visible “poking” point; normals recomputed for the full extended
  affected triangle set and welded across duplicated seam vertices.
- [ ] Silhouette: breast depth change and lateral bulge visible; no vertices
  left at rest inside the 120 mm breast while neighbours move.

### D. Volume / slosh / pressure (when the optional layer is enabled)

- [ ] `V/V0` from the LBS-transformed control cage: peak drift ≤2 % during
  Bounce, ≤0.5 % 2 s after release; pressure force zero at V0, outward at
  .8 V0, inward at 1.2 V0.
- [ ] Slosh sign test: step acceleration +x produces initial `s_x<0`; with
  zero forcing `s` decays (`E=½|s˙|²+½ω²|s|²` monotone, fitted ζ within 10 %
  of input; no growth). With slosh on/off, phase lag increases by ≥1 tick
  and rebound energy is not smaller, but peak edge stretch stays in gate.
- [ ] Free momentum test (β_s on): no external force, total linear momentum
  drift <1 % over 2 s; turning ζ_s down must damp to rest, not blow up.
  Turning all optional terms off must reproduce the chain-only measurement
  bit-for-bit (same digest).

### E. Regressions, performance, receipt

- [ ] `prove_live_lab.cjs` still **66/66**; `verify_tissue_jiggle_lab.py`
  passes; thighs 19/19; material 14/14; squishy 17/17 + 12/12.
- [ ] Block exact: no chain import/code is reached for `body==="block"`.
  Re-run `verify_wasm.mjs` and keep the canonical numbers exactly:
  fan drift p95 `3.3070921897888184`, grid4 `0.9229123592376709`, grid6
  `0.6469607353210449`, grid6 min ratio `0.9323444962501526`, drift max
  `0.6558001041412354`. Do not regenerate/replace the old 66-check receipt
  with weaker thresholds.
- [ ] Performance on the reference 120 Hz headless Chromium: chain math
  (4 points × 4 iterations × 2 sides, wobble/slosh) p95 ≤0.20 ms; LBS+apply
  p95 ≤0.75 ms for ≤4k weighted verts; extended normal pass p95 ≤0.75 ms;
  whole `advance()+refreshPositions()` p95 ≤2.5 ms and max <4 ms **excluding
  rendering**. No per-tick allocations, no `Math.random`, fixed dt, no DOM in
  the module. Record p50/p95/p99 and the baseline machine.
- [ ] New proof receipt lists every measurement above with counts and
  screenshots (rest, Bounce peak, side profile at peak, rest→peak diff,
  armpit close-up). GPU/readback/texture updates excluded from sim timing as
  the existing proof does.

## 10. Build order and go/no-go

| order | build | evaluate quickly | go / no-go |
| ---: | --- | --- | --- |
| 0 | Node-only chain test: 4 points, no mesh. Implement §4 exactly. | rest identity; 1-pulse ring; angle limit hit; energy decay; 60 s finite; 120 Hz fixed. | **Go** only if rest is exact, ring is underdamped and bounded, no NaN; otherwise fix constraints before touching skin. |
| 1 | Wire a new `motionModel` toggle and Jiggle writer for one breast with the **current 120 mm mask** / simple axial `t`. No armpit, no wobble, no slosh. | Live Bounce/Sway; compare skin peak/core mean/ring with §9 B; existing 66/66 with default tetra; block exact. | **Go** if whole breast rotates (not just translates), ring beats 20 ticks and no seam crease/stretch gate fails. No-go → check transforms/weights before extending. |
| 2 | Seam-welded extended chest/armpit influence `m,t`; make weights linear and boundary-zero. | Influence heatmap/screenshots; coverage gates; far-arm-still gate; seam duplicates. | **Go** when armpit/chest gates pass and no torso-wide wobble; otherwise paint down, do not shrink the mask back to 120 mm. |
| 3 | WholeAreaWobble wake field (small, slaved), chest/armpit lag checks. | Chest/armpit vs core phase/RMS; edge stretch; on/off. | **Go** if area lags coherently and stretch stays in gate. If no measurable improvement, keep optional/off and continue. |
| 4 | Optional slosh `s` + volume feedback, then pressure coupling. | sign/energy/volume harness first; then full Bounce; A/B on/off. | **Go** only if §9 D passes and adds phase/rebound without volume or stability regression. Otherwise ship chain+wobble and record the no-go. |
| 5 | Reuse for glutes (same chain, no arm gate; glute weights). | Bounce/Run, coverage and skin ring; avoid hip/thigh mask overlap. | **Go** when both glutes have 8–20 mm readable motion (or agreed equivalent) and no seam defects. |
| 6 | Flip the Tina motion default, add receipts/screenshots, update HTML notes; pin legacy proof to tetra. | full proof suite, 30 s soak, perf, block exact. | **Go** only with every §9 gate green. Keep `"tetra"` one click away as the A/B/contact path. |

Stop after each order if the chain is not visibly rotating or if any seam/
stretch gate fails; do not compensate by raising the displacement cap.

## 11. Things to avoid, and hazards

- **Do not add tetra displacement + chain displacement + wobble + slosh.**
  The chain replaces the motion writer; only explicitly painted additive
  layers are allowed, and they must be A/B tested. Off mode must be exact.
- **Do not just add a spring to the Ragdoll depth controls or add more depth
  kernels.** That still contains no rotational state, no mass, no angular
  momentum. Build the chain.
- **Do not run `buildWholeSkin`'s raw Dijkstra expecting the armpit.** It
  reaches only one UV component (1,789/32,334 verts); bridge seams if you
  want geodesic influence, and copy weights to duplicates.
- **Do not turn Jiggle on for Press/Grip/Pinch before chain contact exists.**
  That would remove the whole-organ contact that already works. Contact stays
  tetra; the buttons/auto-switch must be explicit.
- **Do not tune old tetra gravity to 9.81** with soft defaults; it produced
  53 rollbacks/worst tet .12. The chain's 2×9.81 gravity is a different
  integrator.
- **Do not use the old inverse-square cage-point weights.** They produce
  spikes and are not an LBS rig. Keep Row sums 1 and gradients smooth.
- **Do not make the length constraint rigid.** `stretch=.55` implies
  `kL=.2025`; forcing kL≈1 removes the squash/top-stretch look and returns
  to a rigid hinge. Only the 1.35× guard is hard.
- **Do not forget the anchor-quaternion path** if real clips follow. The
  current `setAnchorMotion` only has accelerations; injecting its forcing
  into both solvers is double counting. A pose API plus one writer is cleaner.
- Guard angle solving at degenerate aim (zero/180°), clamp speed and stretch,
  sanitize once per tick, and report guard counts. A finite solver that can
  fold through itself at a seam is still a fail on visual gates.
- Recompute normals only after LBS+wobble+slosh; don't call the old
  `applyWholeSkin()` from the Jiggle path. If seams are not welded for
  normals, the duplicated vertices shade differently even when positions
  match.
- Watch the wide mask cost: 2 × ~2k weights is easy; a 1,000 cm² mask with
  normal updates is not free. Keep active lists compact and measure before
  painting wider. No per-tick array creation.
- Keep the reference notice: JigglePhysics is MIT Unity C#; this is a clean
  JS reimplementation of the documented behaviour, not an import of Unity
  code/assets. Record the commit/URL used for the constants.

## 12. Alternatives considered (go / no-go)

| # | approach | why not primary | go/no-go |
| ---: | --- | --- | --- |
| 1 | Retune tetra shear/damping/cap | rest-shape + open pin rim stay; 9.81 already rollbacked; cap hides the problem | **no-go** as feel fix; keep tetra for contact/material |
| 2 | Close cage + global tet pressure | improves volume and press, adds no rotational chain/slosh | **later/secondary**, not the jiggle slice |
| 3 | More Ragdoll depth kernels (C2) | pure interpolation of tet translations; no inertia state | **no-go**; use only as legacy A/B |
| 4 | 4-point posed Verlet chain + Root/Breast/Tip LBS | reference-proven, small, rotational, 4 points | **go — primary** |
| 5 | One scalar 3-axis field like the thighs | cheap but one phase/twist, no volume; good only as wake | **partial** — WholeAreaWobble layer, not whole-breast solver |
| 6 | 6-DOF lumped breast (gcnai-style) | provides depth masses/frequencies, no whole-skin skinning | **partial** — borrow mass ratios, not the mesh answer |
| 7 | Blender/JiggleMaker cloth proxy + Surface Deform | excellent authoring reference; too heavy to author/port next | **no-go next slice**; borrow mask/pressure ideas |
| 8 | Full SPH/MPM/FLIP interior fluid | physically appealing, no fit for a 120 Hz browser slice, contact/authoring explosion | **no-go**; slosh is the low-dim proxy |
| 9 | Rigid-body tilt about chest with spring | cheap sanity baseline; no top stretch/squash and no weight gradient | **optional control**, not final |
|10 | Per-vertex mass-spring skin | cheap-looking but unstable/creases; no closed volume | **no-go** |
|11 | Full affine shape-matching on the breast cage | good volume coherence, more state; chain is simpler and already directional | **fallback** if chain ring fails |
|12 | Import Unity JigglePhysics runtime | C#/Unity dependency, no web build; cannot be the lab answer | **no-go**; reimplement behaviour |
|13 | Add real deform bones to a rig format first | correct long-term runtime path, but blocks the HTML slice | **do after** JS reference passes; synthetic points first |
|14 | Duplicate chains per lobe / multiple chains | richer asymmetry but doubles tuning, overfits the first slice | **defer**; one chain per side |

The four-reference direction still stands (GN Tools closed cage + pressure,
JigglePhysics chain + weights, JiggleMaker painted influences + fluidity,
Mallang/gcnai modal lag). The difference is priority: for the next look gate,
the chain + weights wins; closed-cage pressure stays a contact/volume helper,
not the reason the breast moves.

## 13. Instructions distilled — what the user actually asked for

These are the user guidance and decisions behind the checkpoint, kept here
so the next agent does not need this chat:

1. “Still not physics accurate — boobs don't bounce or float enough like
   JigglePhysics.” Wants the whole breast moving, ragdoll-ish, with the top
   stretching; suspects the simpler JigglePhysics approach is better for
   breasts, while tetra is more valuable for cellulite/cheek fat later.
2. “A poke was extruding at the bottom of the breast — should be from nipple
   if anything, or bigger.” No local spike/cones at a mask boundary; contact
   must not detach an unrelated part of the surface.
3. The breast must not hinge mechanically at a middle point; “whole skin
   should swing into the chest.” C1 fixed the hinge slope, but real rotation
   about the attachment is still missing (that is why this plan adds bones/
   transforms, not just better kernels).
4. **Move the connected area, not only the front cup:** breast + chest skin +
   around the armpit (and glute). “JigglePhysics and the instructions are
   simpler systems but they make the whole area of the breast and its
   connected chest skin and around the armpit wobble too, which is more
   realistic like liquid bags that breasts are.”
5. JiggleMaker shows the authoring mechanism: painted gradients
   (`Chest_Jiggle_Jiggle_Influence_L/R`) cover breast **and chest/clavicle**;
   separate leg/arm/butt maps; firm/jiggly presets; corrective smooth at the
   outer border. “Paint areas to be jiggly,” not a hard geodesic cut.
6. It should also feel like a **volume of liquid inside a bag**: inertia,
   phase lag, trailing mass, rebounds; not just a local spring following a
   frame. Add fluid-like slosh/volume momentum (this plan's §6) without a
   full fluid solver.
7. Keep the existing tetra/contact work: pinch, press, grip, pressure, sag,
   Maxwell/visco and the block benchmark are valuable; preserve their proofs
   and keep tetra for future cellulite/cheek/flex layers.
8. Keep it a **lab slice**: HTML + lab JS, no wasm/native schema changes,
   deterministic 120 Hz, fixed budgets, no false “promoted” claim.

### Source map (read in this order)

- Current checkpoint and measured state: [`tissue-lab-checkpoint-2026-12-21.md`](tissue-lab-checkpoint-2026-12-21.md)
- Whole-organ and reference study: [`whole-organ-tissue-references.md`](whole-organ-tissue-references.md)
- JiggleMaker / volume tracker: [`jigglemaker-volume-tracking-study.md`](jigglemaker-volume-tracking-study.md)
- Overall phases and reference table: [`squishy-physics-master-plan.md`](squishy-physics-master-plan.md)
- Pressure/viscoelastic measurements: [`squishy-physics-phases-2-3.md`](squishy-physics-phases-2-3.md)
- Additive field contract (cellulite/contact, not a second solver): [`squishy-field.md`](squishy-field.md)
- Field-only thigh wiring and descriptor precedent: [`thigh-field.md`](thigh-field.md)
- Lab page: [`tissue-jiggle-lab.html`](tissue-jiggle-lab.html)
- Lab source: [`main.js`](../../scripts/review/tissue_lab_web/main.js), [`cages.js`](../../scripts/review/tissue_lab_web/cages.js), [`thigh-sites.js`](../../scripts/review/tissue_lab_web/thigh-sites.js), [`squishy-field.js`](../../scripts/review/tissue_lab_web/squishy-field.js)
- Wasm bridge: [`scripts/review/tissue_lab_wasm/src/lib.rs`](../../scripts/review/tissue_lab_wasm/src/lib.rs)
- Existing live proof: [`prove_live_lab.cjs`](../../scripts/review/tissue_lab_web/prove_live_lab.cjs) — 66/66 baseline

### External references and numbers

- JigglePhysics (MIT Unity, naelstrof): <https://github.com/naelstrof/JigglePhysics>; pinned study commit <https://github.com/naelstrof/JigglePhysics/tree/859d303a9646525246d8eb5ae1fab8ec89741b50>. BreastDemo armature Root→Breast.L→BreastTip.L (+virtual root/tip), 2,854-vertex Root/Breast/Tip weights; preset and scene values in §1.3. Solver source path in the checkout: `Packages/com.gator-dragon-games.jigglephysics/Scripts/JiggleJobSimulate.cs`; breast preset `Presets/JiggleBreasts.prefab`; example `Assets/JigglePhysicsExample/Prefabs/BreastDemo.prefab` and its scene override in `Assets/JigglePhysicsExample/Scenes/BreastDemo.unity`. Use it as behaviour/source study only; don't copy Unity jobs.
- JiggleMaker tutorial: <https://smutba.se/tutorials/view/4c103c44-df5b-429e-a39a-5bdd328d7943/>; video: <https://www.youtube.com/watch?v=9Bp5U5vzZg0>. Supplied Blender source: `~/Projects/persona/metahuman/Volume_tracking_Smutbase.blend` (do not modify).
- GN Tools 2.8.23: local `~/Projects/persona/anatomy/GN_Tools_2.8.23.zip`; the Flash Soft Body cage + pressure study is in [`whole-organ-tissue-references.md`](whole-organ-tissue-references.md) §“GN Tools 2.8.23”. Useful numbers: closed cage, pin `1−w`, pressure `p(V0/V−1)n`, breast pressure .86, corrective smooth .5/5.
- gcnai/jiggle-sim, VNyan SoftBody Suite, MallangPhysics details are summarised in [`squishy-physics-master-plan.md`](squishy-physics-master-plan.md) §“Three-new-repos notes”; borrow the depth mass ratios (.35/.40/.25), sag frequency, thickness scaling and field masks, not their whole solvers.

## 14. First concrete probe for the next agent

1. Write `jiggle-chain.js` + a Node harness with a 4-point chain only.
   Implement §4 constants, animate `stiffness=.623, stretch=.757, drag=.014,
   gravity=2×9.81`; stop after 2 s of drive and print the tip envelope,
   half-life, rebounds, angle-limit hits, guard hits and rest error.
2. Compare the ring to the current 20-tick baseline. If it is not bounded
   and underdamped in the synthetic test, do not touch `main.js` yet.
3. Only then add the toggle and one-breast LBS. Save a side-profile screenshot
   at peak before extending the mask. The armpit comes **after** the chain
   rotates correctly on the breast; otherwise a wide wobble field will hide a
   broken chain.

The full success condition is not “the mesh moved more”. It is: a few points
with plausible inertia rotate the whole breast; smooth weights carry that
rotation into chest and axilla without seams; the skin lags, rebounds and
looks like a heavy liquid bag; the volume stays rational; and all old contact
behaviour, 66/66 proofs and the exact block benchmark still hold.
