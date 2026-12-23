# Vulva pose & skinning coupling — 2026-12-23

Pose/coupling investigation after accepted vulva pass 12. Branch
`codex/genny-pose-coupling`, based on `bc0261e8`. Everything here is measured
on the real `Person::pose` → `PelvicAnatomy::place` → `Person::mesh` path,
no screenshots (no images were produced).

Reproduce:

```sh
cargo test -p foreplay-people --test pelvic_pose_coupling_gate      # gate (35 s debug)
cargo run --release -p foreplay-people --example pelvic_pose_probe -- vicky mandy
# fitted wrapped presets (from the genny-body-shape worktree):
cargo run --release -p foreplay-people --example pelvic_pose_probe -- \
    --presets ../genny-body-shape/docs/people/presets vicky mandy nicole halloween jason james
```

`pelvic_pose_probe` measures, per preset and pose: rim-to-host-anchor offset
(p50/p95/max), all-grid offset, layer edge stretch, layer area ratio, signed
triangle inversions against the host frame, host-skin area ratio, and the
introitus throat-ring span and area (the 58/60-vertex open boundary; the
smallest opening of the through-hole). `--lab` runs the weight experiments.

## Two real gaps (both measured)

### 1. The host skin the layer rides was 40–83 % femur-weighted

`PelvicAnatomy::place` rides each layer vertex on one host *triangle frame*
(barycentric anchor + rest-frame offset, scaled by sqrt(area)). The layer has
no weights of its own. The reference `Basis` skin blend gives the mons and
labia majora skin a large femur share:

| preset | host verts bound by layer | femur weight p50 | p95 | max | >0.2 |
|---|---:|---:|---:|---:|---:|
| Vicky | 73 | 0.404 | 0.698 | 0.780 | 63 |
| Mandy | 80 | 0.408 | 0.780 | 0.827 | 70 |

Under hip flexion neighbouring host triangles rotate 30–45° against each
other. The layer's per-triangle frames then tear the height field apart.

### 2. `add_rest_offsets` never carried the pubic landmark: wrapped rebuilds panic

The fitted wrap moves the anterior pelvic skin a lot. Mean wrap shift over the
layer's host anchors:

| preset | p50 | p95 | max |
|---|---:|---:|---:|
| Vicky | 44.55 mm | 53.68 mm | 64.55 mm |
| Mandy | 41.46 mm | 49.97 mm | 65.59 mm |

`PelvicAnatomy::build*` reads `y_pubis`/`z_pubis` from the **unwrapped**
anatomy and `add_rest_offsets` never moved it. `rebuild_pelvic()` therefore
rays a height field at the old vulva position; with the real wraps it finds
no anterior skin and panics:

```
female pelvic anatomy: no anterior pelvic skin under the vulva
```

This happens for **all six** fitted `.fpbody`+`.fpwrap` pairs on
`codex/genny-body-shape` (Vicky, Mandy, Nicole, Halloween, Jason, James),
i.e. the "rebuild the layer after a wrap" path had never worked on the fitted
wraps. NB those presets are the body-shape branch base, not this branch's
newer preset files (there is no `.fpwrap` fitted to the current presets yet);
the two branches' preset bodies differ. The fix is independent of that:
the landmark is carried by the skin the layer rides.

Skeleton rest joints and weights are still not refit after wrap (hip pivots
stay at the unwrapped positions). This is *not* fixed here — see residual
gaps.

### 2b. Walk/Run collapse is the same cause (lead gate-audit, reproduced)

On the pre-fix code Vicky's gait poses are as bad as hip flexion (layer
metrics; 8 phases each, phase 0 worst):

| pose | inverted (over phases) | area min | edge stretch max | aperture span |
|---|---:|---:|---:|---:|
| Walk | 533, 413, 4, 283, 446, 283, 4, 413 | 0.016 | up to 6.22x | up to x1.178 |
| Run | 745, 579, 3, 493, 637, 493, 3, 579 | 0.004 | up to 7.96x | up to x1.273 |

(Lead's audit numbers area 0.216/0.080 and 75 opposed triangles near the left
aperture are the same phenomenon at their sampled phases/region.) After the
sacrum pin all 16 sampled phases give stretch p95 1.000 / max 1.011, area
0.995..1.008, 0 inverted, aperture x1.000 — identical to rest. The gate now
also asserts all 8 phases of Walk and Run for both Vicky and Mandy, so a
rest-only gate cannot pass.

## Measured before → after

Poses: hip_flex45 = both femurs −45° about X, hip_flex90 = −90°, hip_abd30 =
both femurs +30° about Z, combined = flex45 + abd25 + lumbar twist25/lean15,
squat90 = femurs −90° + tibia +90° + lumbar 10°. `spine_twist30` and
`spine_lean25` leave the pelvis untouched (0 change), as expected.

Vicky, unwrapped, before the fix:

| pose | layer edge stretch p95 / max | area min..max | inverted | introitus span / area |
|---|---:|---:|---:|---:|
| rest | 1.000 / 1.010 | 0.995..1.008 | 0 | 1.000 / 1.000 |
| hip_flex45 | 1.305 / **8.424** | 0.040..13.069 | **544** | 0.922 / 0.776 |
| hip_flex90 | 1.655 / 12.833 | 0.019..61.293 | 965 | 0.825 / 0.608 |
| hip_abd30 | 1.599 / 15.990 | 0.058..33.835 | 427 | **1.538 / 1.888** |
| combined | 1.252 / 6.785 | 0.017..7.825 | 431 | 1.069 / 0.976 |
| squat90 | 1.655 / 12.833 | 0.019..61.293 | 965 | 0.825 / 0.608 |

Vicky after the fix (all poses, including rest): stretch p95 1.000 / max
1.010, area 0.995..1.008, 0 inverted, introitus span/area ×1.000, rim offset
p50/p95/max 0.213 mm, grid offset (height field) p50 1.593 p95 7.528 max
11.171 mm — i.e. the layer now moves rigidly with the pelvis and keeps its
rest-pose coupling. Rest introitus opening: span 18.60 mm, area 271.2 mm².

Mandy, unwrapped, before → after:

| pose | before stretch p95 / max | before inverted | before span / area | after stretch max | after inv |
|---|---:|---:|---:|---:|---:|
| rest | 1.000 / 1.005 | 0 | 1.000 / 1.000 | 1.005 | 0 |
| hip_flex45 | 1.263 / 6.640 | 674 | 0.986 / 0.797 | 1.005 | 0 |
| hip_flex90 | 1.527 / 10.805 | 1113 | 0.814 / 0.552 | 1.005 | 0 |
| hip_abd30 | 1.466 / 14.018 | 471 | 1.693 / 2.409 | 1.005 | 0 |
| combined | 1.176 / 4.710 | 524 | 1.083 / 1.077 | 1.005 | 0 |

(After: all poses stretch p95 1.000, area 0.998..1.003, span/area ×1.000,
rim 0.214 mm. Rest introitus span 18.64 mm, area 272.4 mm². Mandy flex90 also
had 6 host-skin triangles inverted before; 0 after.)

Wrapped fitted presets (body-shape branch `.fpbody` + `.fpwrap`), after both
fixes:

| preset | wrap shift p50/max | host verts | layer tris | rest introitus span | all poses stretch max / inv / span |
|---|---:|---:|---:|---:|---|
| Vicky | 44.55 / 64.55 mm | 90 | 38424 | 18.70 mm | 1.003 / 0 / ×1.000 |
| Mandy | 41.46 / 65.59 mm | 85 | 38424 | 18.72 mm | 1.002 / 0 / ×1.000 |

Wrapped rim offset p95/p95 0.214 mm, grid offset p50 1.628 (Vicky) / 1.650
(Mandy) mm, p95 7.629 / 7.658 mm. Before the fix all six wrapped pairs
panicked at the rebuild (above), so there are no pre-fix poses to compare.
After the fix all six build; the three male presets only build (the probe's
female-grid metrics are skipped for them).

### How many vertices are pinned (exact)

The pin set is *all host vertices of the host triangles any layer vertex
binds to* (not a spatial brush). Counts and rest bounds:

| preset | pinned / 18439 | bbox x (mm) | y (mm) | z (mm) |
|---|---:|---|---|---|
| Vicky | 73 (0.40 %) | −44.6..44.5 | 831.1..963.0 | 17.2..93.0 |
| Mandy | 80 (0.43 %) | −65.8..73.8 | 826.5..965.1 | 34.3..116.4 |
| Vicky wrapped | 90 (0.49 %) | −48.8..48.7 | 887.9..1011.5 | 5.0..110.7 |
| Mandy wrapped | 85 (0.46 %) | −52.0..53.7 | 888.6..1007.7 | 13.0..117.2 |
| Nicole wrapped | 79 (0.43 %) | −54.0..53.4 | 806.7..934.0 | 24.2..107.1 |

Only those vertices' `bones`/`weights` are written; every other body vertex
keeps its original reference weights. Adjacent host triangles do feel the
transition: the "hostnbr" probe (host triangles touching the pinned set, at
hip_flex45, Vicky) gives area ratios min 0.71 / p50 1.00 / p95 2.17 / max 3.82
where the unmodified reference weights are ≈0.5–1.2. So the pin does not
alter non-pelvic weights, but it **moves the crease stretch to the shield
border** — the residual is a real adjacent-triangle artifact, not zero (see
residual gaps; no rendered visual review yet).

## Fixes implemented

1. `Person::couple_pelvic_skin_weights()` (person.rs): every host skin vertex
   any layer vertex binds to is set to 100 % sacrum weight. Called after
   `Person::new`, after `rebuild_pelvic()` and after `set_pelvic_state()`.
   This is the layer's actual coupling contract: the skin under the vulva
   must move with the pelvis, not with the femur. (Also applied to the male
   layer's host verts; not pose-gated for males.)
2. Pubic landmark carried across wrap: `PelvicAnatomy` stores its
   `y_pubis/z_pubis`; `Person::add_rest_offsets` shifts it by the mean wrap
   displacement of the layer's host anchors; `rebuild_pelvic` /
   `set_pelvic_state` build around that shifted landmark
   (`PelvicAnatomy::build_with_state_at`). `pubic_landmark()` exposes it.
3. `PelvicAnatomy::host_bind(i)` accessor: (host triangle, barycentric
   anchor, rest-frame offset). Read-only, for diagnostics / gates.
4. Gate `crates/foreplay-people/tests/pelvic_pose_coupling_gate.rs`:
   - **`vulva_layer_rides_the_pelvis_in_hip_poses`** — Vicky + Mandy, 5 hip poses + Walk 8 phases + Run 8 phases:
     asserts 0 inversions, stretch p95 <1.02/max <1.06, area 0.96..1.04,
     aperture span/area within 1 %, rim p95 <0.6 mm, host weights all sacrum,
     and that each pose actually moves the body by >2 cm (so a rest-only /
     no-op pose cannot pass). Pre-fix Vicky flex45 (p95 1.305, 544 inverted,
     span ×0.922) fails this at the first pose.
   - **`wrapped_pubic_landmark_follows_the_skin`** — a smooth 36 mm vertical
     wrap bump on Vicky's anterior pelvis; `rebuild_pelvic` must succeed, the
     rebuilt layer must move >20 mm with it, stay flush at rest and remain
     rigid/closed in hip_flex45/abd30.
   The old `female_rim` lib test still has the known pre-existing 618-vs-560
   failure and is untouched.

Existing GPU gates after the change (release): `pelvic_opening_gate` 5/5,
`pelvic_skin_coupling_gate` 1/1. People release suite: only the three
pre-existing failures (`female_rim`, `calves_swell_high_and_taper_to_the_heel`,
`body_shape::a_slider_moves_only_its_own_measurement` — the latter two were
reproduced on the unmodified base commit too).

## Approach ledger (19 measured, plus 4 not implemented)

Measured with `--lab` on Vicky, unwrapped. "hostnbr" = area ratio of host
skin triangles touching the layer's reweighted shield at hip_flex45 (a
crease-quality probe; baseline reference weights ≈0.5–1.2). Layer metrics are
the gate metrics.

| # | approach | result | verdict |
|---|---|---|---|
| 1 | baseline host triangle-frame (no change) | p95 1.305, max 8.42, 544 inv | no-go |
| 2 | transfer pre-wrap weights to wrapped topology | topology is unchanged (same 18439 verts / triangles); `add_rest_offsets` never touched weights, so this is the identity — not a mapping problem | no-go (no-op) |
| 3 | sacrum lock on all layer-bind host verts | 0 inv, max 1.01, span ×1.000; hostnbr 0.71..3.82 (p95 2.17) | **go — shipped** |
| 4 | sacrum lock + 1-ring feather (t=.5) | layer clean; hostnbr min .15 max 1.77 | no-go (pinch) |
| 5 | feather a: rings .25/.10/.04 | layer clean; hostnbr min .35 p95 1.54 max 2.42 | no-go (no better) |
| 6 | feather b: .33/.15/.06 | layer clean; hostnbr min .19 p95 1.38 max 2.03 | no-go |
| 7 | feather c: .20/.08 | layer clean; hostnbr min .46 p95 1.65 max 2.67 | no-go |
| 8 | wide 7-ring feather | layer clean; hostnbr p95 1.08 max 1.39 min .30, but 674 verts spanning x±178 mm / y 667..1095 mm | no-go (not surgical) |
| 9 | cap femur at .05 on bind verts | flex45 4 inv/max 1.11; abd 20 inv/max 2.25 | no-go |
| 10 | cap femur .05 on all pelvis | layer still 4–20 inv | no-go |
| 11–15 | radius-limited lock 15/20/25/30/35 mm around introitus | boundary inside height field tears: e.g. r25 max 11.0, 448 inv; r35 max 4.2, 134 inv | no-go |
| 16 | 1-iteration weight Laplacian on bind | 534 inv, max 8.86 | no-go |
| 17 | 3-iteration weight Laplacian on bind | 466 inv, max 8.64 | no-go |
| 18 | layer barycentric host-weight LBS (no host reweight) | 99 inv, p95 1.25, max 1.95 (improves, not clean) | no-go alone |
| 19 | dual quaternion / geodesic bone-heat / position-based projection / full skeleton rest refit | not implemented | left as follow-ups |

Key conclusion from the ledger: any fix that leaves the layer's **host
triangle weight gradient** inside the height field keeps tearing it; only
making the whole set of host vertices the layer rides move as one rigid
pelvis unit removes the shear. Radius-limited or feathered locks move the
tear to a visible internal boundary.

## Residual gaps / honest status

- **Crease quality was traded, not solved.** With the pure sacrum lock the
  host triangles crossing the shield boundary (old weights) stretch up to
  3.82× (p95 2.17×) at hip_flex45 vs ≈1.0–1.2× with reference weights. The
  vulva itself is now rigid/clean, but the ring around it needs a proper
  local weight solve (e.g. geodesic bone-heat or a painted transition) and
  **visual review**. Feather rings made the crease better on p95 but caused
  a degree of compression (min .15–.35). This is the next real piece of work.
- **Skeleton rest / pose pivots are still stale after a wrap.** We carry the
  pubic landmark (fixes the panic and placement) but `femur`/`tibia`/spine
  pivots are the unwrapped anatomy's. The fitted wraps move the pelvic skin
  ~44 mm, so whole-body pose accuracy after wrap is still wrong away from the
  vulva. Needs a skeleton-rest refit (Claude lane).
- **Weights are not refit after any wrap** other than the vulva shield; the
  rest of the body keeps its unwrapped reference weights.
- The gate tests CPU linear-blend skinning only; the Genny VBD/tissue layer
  (`GennyCharacter`, `PelvicSkinCoupling`) still has only its pre-existing
  resting activation gates (5+1 GPU tests, all green) and no pose coupling
  gate.
- Male layer build is exercised by the wrapped probes but **not** pose
  gated. Its host verts are also pinned to sacrum by the same code.
- No render images in this pass (numbers + `pelvic_pose_probe` only).
- `spine_twist30`/`spine_lean25` do nothing to the pelvis (parent stays put),
  so the interesting poses are hip flexion / abduction / squat / combined.
- The probe's `--lab` baseline for hostnbr is approximate; the gate does not
  assert hostnbr yet (only the layer metrics), pending a visual decision.
- Need from Claude / body-wrap lane: fresh `.fpbody`+`.fpwrap` pairs for the
  **current** `docs/people/presets` base; ideally the wrap's joint/rest
  deltas (or a refit skeleton) baked as numeric data, and reference rig
  weights for the pelvic area if a better painted transition exists than the
  current MHR scan weights.

## Integration addendum — merged from `codex/genny-master-merge` @8ce9eeb7

After the vulva-Y registration + anterior crotch recess came in (and the
six current wrapped presets are committed), `pelvic_pose_coupling_gate`
failed both tests. Both were gate assumptions, not new pose regressions.

### 1. Rest "1 inverted" was a near-orthogonal collar sliver, not a flip

Vicky, layer triangle **4165** (verts 2242, 2364, 2363):
layer area **0.363 mm²** vs host triangle area 94.84 mm²; cos(layer normal,
host normal) = **7.4e-5** (89.996°). It is a steep collar/wall sliver, not a
flipped triangle. `place(rest)` differs from `rest_positions` by up to
**1.49e-5 m**; nr·hr = +1.02e-14 while np·hp = −2.15e-15, so the old
`(nr·hr)*(np·hp) < 0` sign product counted it at rest (where it must
mathematically be a square ≥ 0). Fixed the **metric**, not a threshold:
rotate the rest layer normal by the host triangle's own rest→pose
orthonormal frame rotation (R = fp·frᵀ) and test
`dot(posed_normal, R·rest_normal) < 0`. At rest this equals |n|² and cannot
flag; it only goes negative when the layer actually folds relative to its
host. With the pin disabled the new metric still reports **535 inverted at
hip_flex45** (old metric 544) and stretch p95 1.439 / max 29.55, so the
gate still fails on the real failure. No threshold was raised.

### 2. Wrap bump was centred on the pre-registration vulva

After registration Vicky's layer is y **924.4..986.8 mm** (p50 955.7), pubic
landmark **0.9332 m = 0.5227 h**, layer 38,452 tris / 19,649 verts, 61 host
verts. The old 0.49 h bump (36 mm, half-width 0.075 h) only caught the
layer's low tail: mean dy over its host anchors was **14.25 mm**, rebuilt
layer mean-y delta **+16.42 mm** — just under the 20 mm assertion, not a
shift-logic regression. The test now centres the bump at
`person.pelvic.pubic_landmark()[0]` (it follows registration instead of a
hard-coded fraction) and still fails when the landmark carry is temporarily
disabled (pose inversion assertion fires), so the wrap coverage is intact.

### Post-merge measured state (current wrapped presets)

Vicky: rest introitus throat-ring opening span **12.80 mm**, area
**121.8 mm²** (Mandy 12.81 / 122.0); rim p50/p95/max **0.2142 mm**; grid
offset p50 1.393 p95 6.139 max 9.140 mm. All hip poses, combined, squat,
8 Walk phases, 8 Run phases (release gate, `--nocapture`): Vicky stretch
p95 1.0003 / max 1.0193, area 0.9889..1.0106, **0 inverted**, aperture
12.80 mm / 121.8 mm², rim 0.2142 mm; Mandy stretch max 1.0018, area
0.9981..1.0018, 0 inverted, aperture 12.81 mm / 122.0 mm². They are
identical to rest (the layer is rigid with the pelvis). The re-centred
36 mm wrap bump also passes: wrapped/hip_flex45 stretch p95 1.0003 / max
1.0045, 0 inverted, span x1.000, rim 0.2142 mm.

Changed files in this addendum: only
`crates/foreplay-people/tests/pelvic_pose_coupling_gate.rs` (inversion
metric + bump centre) and this doc; the probe's inversion metric now uses
the same host-frame rotation so its diagnostics agree.

## Follow-up addendum — after rim feather (master-merge e63f723a / 33b0eb1e)

Branch `codex/genny-pose-coupling-merge2` from `codex/genny-master-merge`
@e63f723a. Reported after the rim feather: Mandy 1 rest-layer inverted
triangle, and the wrapped-pubis bump `mean_y` delta 16.33 mm < 20 mm.

**Reproduction:** both failures reproduce exactly at `33b0eb1e` (the
vulva-registration branch's gate source, 72 lines behind e63f723a's gate):
`assertion left == right failed: mandy: rest layer inverted 1`, and
`rebuilt layer did not follow the wrapped pubis`. They do **not** reproduce
on e63f723a here: `git merge-base --is-ancestor 8c891f98 e63f723a` is true
and e63's gate already has the host-frame inversion metric and the
`pubic_landmark()`-centred bump; release + debug + 5 repeated release runs
all pass. If the intent is to test `33b0eb1e`'s pre-fix gate, that tree
still has the old sign-product metric and the 0.49 h bump.

**Mandy's triangle is the same sliver artifact class as Vicky's.**
Old sign-product metric, current geometry: triangle ti **3285**, verts
[1702, 1824, 1823], layer area **0.2715 mm²** vs host 90.08 mm²,
cos(layer normal, host normal) **−7.4e-5 → 90.0043°**; `place(rest)`
deviates from `rest_positions` by up to 1.19e-6 m (nr·hr = −7.29e-15,
np·hp = +1.32e-14). It is a collar/wall sliver a hair past perpendicular,
not a fold. Under the host-frame-rotation metric it is not an inversion
(rest inverted = 0). Current post-feather layer: 19,607 verts / 38,560 tris
/ 42-vertex aperture loop; rest introitus throat-ring span 18.62 mm (Mandy
18.64), area 176.9 (177.2) mm²; rim 0.2142 mm; grid p50 1.456 / p95 5.968 /
max 8.568 mm (Mandy 1.463 / 5.973 / 8.575). Rest stretch 0.992..1.008,
0 inverted. All hip, combined, squat, 8 Walk + 8 Run phases stay identical
to rest (gate output).

**Wrap-follow threshold re-calibrated (footprint-independent).** The layer's
pubic landmark after registration is 964.9 mm and its grid footprint is
shorter. Instead of the absolute 20 mm bar the gate now requires the rebuilt
layer's mean-y rise to be **≥ 0.90 × the mean vertical bump applied to the
layer's host anchors** (`expected_dy`, taken over the old layer's
`anchor_vertex` set; the bump itself must move them >10 mm). Measured on
e63: with the landmark carry **31.696 mm = 1.000 × 31.696 mm** expected;
with the carry temporarily disabled **26.711 mm = 0.793 × 33.698 mm** → the
follow check itself now fails (and the wrapped hip_flex45 shear assertion
also fails: stretch max 1.0972 > 1.06). A footprint change moves numerator
and denominator together, so this is calibratable; the old 20 mm bar would
have passed the no-carry 26.7 mm case and was never the discriminator.
The gate prints both delta and ratio (`--nocapture`).

Only the gate test (relative follow bound + eprintln) and this doc changed
in this follow-up; no production code.
