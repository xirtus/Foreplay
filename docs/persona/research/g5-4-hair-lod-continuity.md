# G5-4 — bounded hair LOD silhouette continuity (round 41)

**Status:** partial, bounded fixed-pose LOD check added. **No G5-4 pass; no G5
candidate.** G5-4 still has no combined hair+cloth multi-pose stability,
intersection or full-character LOD continuity proof.

## What was measured (existing pinned captures, no new render)

Existing Studio captures from round 24 (`hero_strand_subdivisions` 2 = LOD0
default vs 1 = LOD1 compact), same 512² front camera, same neutral fixed pose,
shared groomless baseline:

- LOD0 default: `port_mounts/persona-mc-tina-hair-round24/verify-default.png`
- LOD1 compact: `port_mounts/persona-mc-tina-hair-round24/lod-subdiv1.png`
- baseline (groomless): `port_mounts/persona-mc-tina-hair-round10/pinned-face-front-0k-baseline.png`

Hair mask = per-channel RGB difference from the baseline > 2/255 (the
`persona_hair_metrics` threshold). Code:
`crates/foreplay-editor/src/hair_lod_continuity.rs`.

| metric | LOD0 (subdiv 2) | LOD1 (subdiv 1) |
| --- | ---: | ---: |
| hair mask pixels | 35,362 | 35,260 |
| mask bounding box (incl.) | [96,49,410,431] | [96,49,409,431] |
| intersection | 34,886 | |
| union | 35,736 | |
| symmetric difference | 850 | |
| **IoU** | **0.976214** | |
| area ratio LOD1/LOD0 | 0.997116 (−0.29 %) | |
| bbox shift (LOD1−LOD0) | [0, 0, −1, 0] px | |

This confirms the earlier LOD1 near-lossless front-view finding with an explicit
hair-silhouette overlap: 850 px differ out of 35,736 union px. It is **not**
a multi-pose or identity-level acceptance.

## Test

`crates/foreplay-editor/src/hair_lod_continuity.rs` →
`hair_lod_continuity::tests::mc_tina_hair_lod0_vs_lod1_fixed_pose_hair_silhouette_continuity`
is fixture-gated on the git-ignored pinned PNGs (skips with a message when
absent). It asserts the exact mask counts 35,362 / 35,260, symmetric difference
850, bounding boxes and IoU > 0.97. A tiny synthetic test locks the threshold
(>2), IoU and bbox arithmetic. Build/test run status: the targeted cargo test was
started and compiled for >20 min under shared cargo-lock contention; it had not
returned a test result at the round-41 wrap (metrics above were independently
computed from the same PNGs with an ffmpeg raw-RGBA probe).

## Missing tests enumerated (G5-4 still open)

1. **Pose sweep:** only one fixed neutral front pose. No head-turn, neck,
   shoulder, arm or combined body pose. No hair/cloth pose stability at LOD0/LOD1
   (isolated v1 root anchor moved 7.092 mm in neck pose and returned, unchanged).
2. **Combined hair + cloth + body:** these captures contain hair only (and the
   groomless baseline). No assembled-character capture, no cloth state.
3. **Hair/cloth-body intersections:** no intersection measurement, no
   predeclared tolerance; the existing synthetic cloth shoulder failure
   (45/121 etc.) is untouched. `garment_contact`/`garment_sim` tests are
   synthetic-unit only.
4. **Silhouette across views/poses:** front only; no three-quarter/profile; no
   per-view LOD continuity. Hair mask only, not the full character silhouette.
5. **LOD coverage:** only Studio LOD0 default (subdiv2) vs Studio LOD1 compact
   (subdiv1); no Player LOD continuity (Player already uses 1 subdivision), no
   other tiers.
6. **Temporal/pose stability:** no animated pose sequence, no popping
   threshold on silhouette change over pose transitions; this probe only
   compares two static masks.
7. **G5-4 acceptance:** thresholds are not predeclared as an acceptance
   tolerance; this is exploratory measurement (IoU 0.976, 1 px bbox shift).

No G5 claim; G5-4 remains FAIL pending a real combined pose/LOD sweep.

---

## Round 43 — head-turn pose (`groom:9`) LOD0/LOD1 hair silhouette

Bounded new renders with the existing `foreplay-editor --persona-source`
authored-groom preview path (TurnRig head frame 9 = head yaw/pitch turn;
36-frame cycle, frame 9 ≈ 0.56 rad yaw). Same 512² front camera and camera
setup as round 24. Outputs are git-ignored under
`port_mounts/persona-mc-tina-hair-round43/`:

- `lod0-subdiv2-pose9.png`, `lod1-subdiv1-pose9.png` (all 68,005 curves,
  `--strand-budget 68005`, `--hair-look subdiv=2|1`, mode `groom:9`)
- `baseline-pose9.png` (`groom:9 --strand-budget 0`, same pose, no hair)

Commands (from repo root; `SRC` is the local Tina persona JSON):

```sh
foreplay-editor --persona-source "$SRC" OUT/lod0-subdiv2-pose9.png front head groom:9 --hair-look subdiv=2 --strand-budget 68005
foreplay-editor --persona-source "$SRC" OUT/lod1-subdiv1-pose9.png front head groom:9 --hair-look subdiv=1 --strand-budget 68005
foreplay-editor --persona-source "$SRC" OUT/baseline-pose9.png front head groom:9 --strand-budget 0
```

All three exited 0. Logs recorded `68005 rendered curves · 68005 pinned roots`;
LOD0 segments 6,094,372 (585,059,712 B), LOD1 3,047,186 (292,529,856 B).

| metric | LOD0 (subdiv 2) | LOD1 (subdiv 1) |
| --- | ---: | ---: |
| hair mask pixels | 22,187 | 22,134 |
| bbox (incl.) | [54,43,298,347] | [54,43,298,347] |
| intersection | 21,941 | |
| union | 22,380 | |
| symmetric difference | 439 | |
| **IoU** | **0.980384** | |
| area ratio LOD1/LOD0 | 0.997611 (−0.24 %) | |
| bbox shift | [0,0,0,0] | |

**Pose actually changed:** pose9 groomless baseline differs from the pinned
neutral baseline in **116,686** RGB pixels; neutral hair mask 35,362 px vs
pose9 hair mask 22,187 px (hair-visible silhouette differs). Pose9 hair-vs-
neutral hair mask IoU 0.143888 (not an identity claim; shows the pose is not
the neutral frame).

Missing still (after round 43): only one non-neutral pose (head turn frame 9),
still no articulated neck/shoulder or arm poses; still hair-only (no cloth in
these previews, no combined hair+cloth assembled render); no hair/cloth-body
intersection or tolerance; no three-quarter/profile LOD continuity; no Player
LOD1 continuity; no temporal pop threshold; no predeclared acceptance
threshold (IoU 0.980384 is a measurement). G5-4 remains FAIL/un-audited.

**Round-43 test run status:** `hair_lod_continuity::tests::mc_tina_hair_lod0_vs_lod1_head_turn_frame9_silhouette_continuity`
was added with the exact assertions above (masks 22,187/22,134, symdiff 439,
IoU>0.98, bbox, pose baseline changed 116,686 px). `cargo test -p
foreplay-editor --lib hair_lod_continuity` was started (background
`bash-5d1ba21e0aa441a5`) but at the round-43 wrap it was still blocked
compiling on the shared cargo lock — **not recorded as passing**. The numbers
were independently computed from the same PNGs via an ffmpeg raw-RGBA probe
(and match the round-24 neutral probe).

---

## Round 44 — second head-turn pose (frame 27, opposite yaw) + cloth gap

Same existing bounded CLI path, same 512² front camera; files under
`port_mounts/persona-mc-tina-hair-round43/`:

- `lod0-subdiv2-pose27.png` sha `9db155ad…`
- `lod1-subdiv1-pose27.png` sha `aff8ac33…`
- `baseline-pose27.png` sha `a8338815…`
- pose = TurnRig head frame 27 of 36 (sin(3π/2) → yaw −0.56 rad ≈ −32.1°,
  roll −0.06 rad) — the opposite head turn from frame 9.
- all three commands exit 0, `--strand-budget 68005`, `--hair-look subdiv=2|1`,
  mode `groom:27`.

| metric | LOD0 (subdiv 2) | LOD1 (subdiv 1) |
| --- | ---: | ---: |
| hair mask pixels | 22,642 | 22,531 |
| bbox | [209,43,454,345] | [209,43,453,345] |
| intersection | 22,348 | |
| union | 22,825 | |
| symmetric difference | 477 | |
| **IoU** | **0.979102** | |
| area ratio LOD1/LOD0 | 0.995098 (−0.49 %) | |
| bbox shift | [0,0,−1,0] | |

Pose27 groomless baseline vs neutral baseline = 116,980 changed RGB px;
pose27 vs pose9 baseline = 143,209 changed px (distinct non-neutral pose).
Test added: `hair_lod_continuity::tests::mc_tina_hair_lod0_vs_lod1_head_turn_frame27_silhouette_continuity`.

**Pose sweep after round 44: three fixed poses (neutral, pose9 +yaw, pose27
−yaw), two LODs each.** Still **no neck/shoulder/arm pose**: the only pose
support in this source-intake preview is `TurnRig` (rotates the Head subtree);
the authored GLB has "Persona forearm check" (lowerarm_l 35°) and "Persona
neck check" (neck_01 15°) clips, but the preview path does not evaluate GLB
clips — `groom:FRAME` only turns the head. Adding those would be new
evaluator work, not a bounded capture.

**Combined hair+cloth assembled:** not feasible from existing bounded paths.
This source-intake preview states "Groom and outfit assembly requires separate
bindings" and contains hair only; there is no assembled hair+cloth preview
fixture/path in the repo. No hair/cloth-body intersection measurement or
predeclared tolerance exists; synthetic cloth shoulder failure remains
untouched. Still no three-quarter/profile LOD continuity, no Player LOD1
continuity, no temporal pop threshold, no acceptance thresholds. G5-4 remains
FAIL / not re-audited.

**Test status:** `cargo test -p foreplay-editor --lib hair_lod_continuity`
retried after the pose27 test was added but still blocked on the shared cargo
lock at wrap (`Blocking waiting for file lock on build directory`); not
recorded as passing. Metrics computed from the PNGs via ffmpeg raw-RGBA.

---

## Round 45 — bounded GLB clip-pose evaluator (implementation added; build blocked)

`crates/foreplay-editor/src/persona_studio.rs` adds
`PersonaSourceHair::VolumetricGroomClip { clip: &'static str, time: f32 }`.
`main.rs` exposes two bounded tokens for `--persona-source`:
`clip:neck` → clip "Persona neck check" at time 0.6 s, and `clip:forearm` →
"Persona forearm check" at 0.6 s (the authored rotation_clip is rest→bend→rest
at [0, 0.6, 1.2]; forearm = lowerarm_l +35° about Z, neck = neck_01 +15° about X —
`foreplay-persona/src/metahuman_dcc/skin.rs`).

`source_intake.rs` adds `sample_glb_clip_world(asset, clip_name, time)`:
matches the named authored GLB clip, samples its translation/rotation/scale
tracks with linear/step interpolation and quaternion slerp (same rules as the
Player portable-persona sampler), then computes posed node world matrices. The
result is used as `posed_world` for the existing skinning path; `turn_frame`
stays None for clip poses (TurnRig head-turn remains the only other pose path).
Morph-weight tracks are rejected, not silently ignored.

**NOT YET VERIFIED / NO CAPTURES THIS ROUND.** `cargo check -p
foreplay-editor --lib` hit `Blocking waiting for file lock on build directory`
(EXIT 124) and an unwrapped background `cargo build -p foreplay-editor --bin
foreplay-editor` (`bash-39b209a054964e37`) was still waiting at wrap, with
multiple other agents' cargo builds holding the lock. Therefore no
`clip:neck` / `clip:forearm` hair LOD0/LOD1 silhouette (IoU/symdiff/bbox)
has been produced yet; the verified sweep remains neutral + pose9 + pose27
above. No three-quarter/profile LOD capture was produced this round either
(the existing CLI `profile` angle is available for a future bounded run).
G5-4 still FAIL / not re-audited.

---

## Round 46 — GLB clip poses verified: `clip:neck` + `clip:forearm`

Build: `cargo build -p foreplay-editor --bin foreplay-editor` → EXIT 0,
`Finished dev profile` in 6m58s; fresh binary (22:59). `clip:neck` /
`clip:forearm` tokens accepted. Captures are 512² front head, 68,005 curves
for LOD, under `port_mounts/persona-mc-tina-hair-round46/`.

### clip:neck (Persona neck check, neck_01 +15° X @0.6 s)

- `neck-lod0-subdiv2.png` sha `75427c88…`, `neck-lod1-subdiv1.png` sha
  `76b4e13a…`, `neck-baseline.png` sha `58261eaa…`
- mask 38,812 → 38,763 px; inter 38,353; union 39,222; symdiff **869**;
  **IoU 0.977844**; area ratio 0.998738
- bbox [122,44,445,445] → [122,44,445,445]; shift [0,0,0,0]
- pose baseline vs neutral baseline = 89,576 changed RGB px (a real pose)

### clip:forearm (Persona forearm check, lowerarm_l +35° Z @0.6 s)

- `forearm-lod0-subdiv2.png` sha `5c505c66…`, `forearm-lod1-subdiv1.png` sha
  `a72e0c0d…`, `forearm-baseline.png` sha `b8759d6f…`
- mask 35,362 → 35,260 px; inter 34,886; union 35,736; symdiff **850**;
  **IoU 0.976214**; area ratio 0.997116
- bbox [96,49,410,431] → [96,49,409,431]; shift [0,0,−1,0]
- forearm LOD0 vs neutral LOD0 changed 4,953 px (arm moved) but the hair mask
  metrics are exactly the neutral values → forearm pose does not change the
  hair silhouette. Forearm baseline vs neutral baseline = 4,980 px; vs neck
  baseline = 89,576 px.

**Verified sweep now 5 fixed poses × 2 LODs (front):** neutral, pose9, pose27,
clip:neck, clip:forearm. Still no shoulder pose, no combined hair+cloth,
no intersections/tolerance, no profile/three-quarter LOD capture yet, no Player
LOD continuity, no temporal threshold. G5-4 remains FAIL / not re-audited.

---

## Round 47 — profile and three-quarter (Studio) views, clip:neck

CLI angle support exists: `front` [0,0], `profile` [90,0], `studio` [18,4]
(the only three-quarter-like option; `three_quarter` token does not exist).
`clip:neck` pose, 512², 68,005 curves, `--hair-look subdiv=2|1`, baseline
`--strand-budget 0`; all exit 0 under
`port_mounts/persona-mc-tina-hair-round47/`.

| view | LOD0 mask | LOD1 mask | inter | union | symdiff | IoU | bbox (both) | area ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| profile (90° yaw) | 109,426 | 109,339 | 109,224 | 109,541 | **317** | **0.997106** | [94,69,466,511] | 0.999205 |
| studio (18° yaw, 4° pitch) | 87,017 | 86,966 | 86,835 | 87,148 | **313** | **0.996408** | [95,100,474,511] | 0.999414 |

bbox shift [0,0,0,0] both views. Hash: profile lod0 `8ae00c26…`, lod1
`9889233f…`, baseline `dc90948e…`; studio lod0 `21826ec1…`, lod1 `cc107f74…`,
baseline `48cd01cb…`. Cross-view: profile LOD0 vs front LOD0 123,092 changed
px; studio LOD0 vs front LOD0 109,721 changed px (different views).

**Clip inventory (GLB JSON chunks):** exactly 3 clips — "Persona forearm
check" (lowerarm_l rotation), "Persona neck check" (neck_01 rotation),
"Persona wardrobe fit check" (clavicle_l rotation + thigh_l rotation). There
is **no explicit shoulder / upperarm clip**; the wardrobe fit check arguably
moves the shoulder girdle (clavicle_l) but has no CLI token yet and was not
rendered this round.

**Verified sweep now 5 poses × 2 LOD × 3 views** where available: neutral,
pose9, pose27, clip:neck, clip:forearm (front); clip:neck profile + studio.
Still missing: shoulder-girdle (wardrobe fit check) capture, combined
hair+cloth, intersections/tolerance, Player LOD continuity, temporal pop
threshold. G5-4 remains FAIL / not re-audited.

---

## Round 48 — `clip:wardrobe` (Persona wardrobe fit check: clavicle_l + thigh_l)

Added CLI token `clip:wardrobe` → "Persona wardrobe fit check" sampled at
0.5 s (clip keys [0, 0.5, 1.0], bend at 0.5; channels clavicle_l rotation +
thigh_l rotation). Build: `cargo build -p foreplay-editor --bin
foreplay-editor` EXIT 0 in 5m03s. 512², 68,005 curves, subdiv2/1, baseline
--strand-budget 0; all exit 0 under
`port_mounts/persona-mc-tina-hair-round48/`.

| view | LOD0 mask | LOD1 mask | inter | union | symdiff | IoU | bbox (both) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| front | 35,362 | 35,260 | 34,886 | 35,736 | 850 | 0.976214 | [96,49,410,431] → [96,49,409,431] |
| profile | 103,270 | 103,205 | 103,136 | 103,339 | 203 | 0.998036 | [96,80,464,511] |
| studio | 78,553 | 78,501 | 78,305 | 78,749 | 444 | 0.994362 | [75,103,453,511] |

area ratio 0.997116 (front) / 0.999371 (profile) / 0.999338 (studio);
bbox shift [0,0,0,0] except front [0,0,−1,0]. sha: front lod0
`5cac561b…` lod1 `bbd263ce…` baseline `594bc815…`; profile lod0 `4e7862b4…`
lod1 `a400847a…` baseline `2ed51d67…`; studio lod0 `458161fa…` lod1
`f4346e0a…` baseline `fc4a77d9…`.

Front wardrobe pose changes 8,990 px vs neutral (baseline differs 9,014 px)
but the front hair mask metrics equal neutral exactly (35362/35260/850) —
the clavicle_l/thigh_l pose does not change the hair silhouette from the
front. Profile/studio give distinct values.

**Gaps:** still no combined hair+cloth or intersection/tolerance; no Player
LOD continuity; no temporal pop threshold; the shoulder-girdle pose is
captured but hair silhouette is unchanged at front. G5-4 remains FAIL /
not re-audited.

---

## Round 50 — combined assembled hair+cloth presence across 4 front states

**Correction to earlier rounds:** the `--persona-source Tina.persona.json`
preview used since round 43 loads the 4-mesh assembled source GLB — Head (incl.
teeth/eyes), body_lod0_mesh, `Tina • vivi tt101` (top, ChaosClothAsset_0) and
`Tina • ARCJ Shorts Black Denim` (shorts, ChaosClothAsset_1). So those captures
already included **static cloth geometry** (not hair-only). Cloth is skinned
source geometry, not a cloth simulation.

Round 50 adds the missing LOD1/baseline cells for blink and jaw front and
measures LOD0 it→LOD1 for all four front states (`port_mounts/persona-g6-1-matrix-round49/`):

| front state | LOD0 mask | LOD1 mask | inter | union | symdiff | IoU | bbox |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| neutral | 35,362 | 35,260 | 34,886 | 35,736 | 850 | 0.976214 | [96,49,410,431]→[96,49,409,431] |
| blink | 35,446 | 35,345 | 34,958 | 35,833 | 875 | 0.975581 | [96,49,410,431]→[96,49,409,431] |
| jaw | 35,020 | 34,882 | 34,499 | 35,403 | 904 | 0.974465 | [95,49,408,432] both |
| turn | 22,187 | 22,134 | 21,941 | 22,380 | 439 | 0.980384 | [54,43,298,347] both |

New files: `front-blink-lod1.png` (69f1c6ba…), `front-blink-baseline.png`
(53fed28c…), `front-jaw-lod1.png` (c9dd1124…), `front-jaw-baseline.png`
(4fae349a…). New renders all exit 0; 68,005 curves, subdiv2/1.

**Predeclared threshold:** none exists. These IoU/symdiff numbers are
descriptive, not an acceptance tolerance; there is no declared hair/cloth
intersection tolerance.

**Hair/cloth intersection measurement:** not performed. We attempted a
hair-only comparison by removing the two cloth scene roots from a copied GLB
(and repatching the authored-groom source fingerprint); the resulting
neutral images were byte-identical to the combined captures, showing the
preview still draws those nodes (root removal does not hide cloth in this
path) — so it is not a valid hair-only comparison and was not used. A true
hair-only/cloth-hidden comparison still requires a renderer hide mask or a
geometry-level intersection tool.

**Still missing:** geometric/screen hair-cloth intersection (proximity,
triangle or depth test) and a tolerance; cloth simulation (ClothAsset
geometry is static/skinned only); G5-4 remains FAIL / not re-audited.
