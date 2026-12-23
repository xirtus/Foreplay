# Round 9 — seated MessyWavy hair, density, and pinned scalp

**Status: diagnostic seat fixed; authoritative comparison switched to the pinned
authored assembly. Hair parity is not claimed.**

> **Round 10 follow-up (2026-12-20):** the pinned Studio tile in this report
> was rendered at 20,000 of 68,005 curves (uniform stride, 29.41 %).
> [tina-hair-round10.md](tina-hair-round10.md) adds an explicit `--strand-budget`
> flag, re-shoots the same camera with all 68,005 curves and an opt-in
> `--hair-self-shadow` volume, and records `hair_metrics.json`. The seat/placement
> conclusions below are unchanged.

The Round‑8 "corrected" all-followers tile (`round8-corrected/mc-tina-groom-followers-all-board.png`)
rendered the 68,005 source MessyWavy strands in a coordinate frame that is
not the MC Tina DNA/Persona head frame. The all-followers hair floated about
14 cm above the decoded scalp; the source-width guide tile looked sparse and
nearly black. Both are **retracted as placement evidence**. The raw widths,
colours, root directions, vertex counts and source-root→target-surface
correspondence from Round 8 remain valid measurements **inside the
`SKM_MH_Groom_Head` binding's own basis**.

The error was not a wrong closest-surface computation: it was using that
binding-internal result as a coordinate transform into the wrong head. The
correct current comparison path is the **pinned authored Tina assembly**
(Character.glb + `.pgbind` + `.pgdraw` + Creator-fitted garments). That path
already uses the actual authored scalp triangles and should be the evidence for
any appearance claim. The unbound clay path has a diagnostic-only seat below.

## 1. Raw target triangles vs the actual decoded head

I dumped the binding's raw rest target triangles with a temporary optional
`-TargetDump=` path in the existing `GroomCppProbe` (same run as the Round‑8
probe, no source data changed):

- 3,927 unique triangles / 11,781 float32 triangle-corner positions, plus
  67,290 shuffled root-target positions and source roots. The reconstituted
  source-root→target distance reproduces the Round‑8 value (mean 0.0066518 cm;
  max 0.0362233 cm), so it is the same binding evidence.

In the raw UE source frame the MessyWavy target triangle bounds are:

`min=(-7.7227,-6.4452,154.5528) cm`, `max=(7.7352,10.0163,173.5812) cm`.

Using the existing guide mapping
`P = (ue.y, ue.z, ue.x) *0.01 + (0, 0.131, 0.024)` gives
`x -0.0645..0.1002`, `y 1.6765..1.8668`, `z -0.0532..0.1014 m`.
The actual decoded `head_lod0_mesh` (24,049 positions, 24,408 layouts,
48,004 triangles in this LOD) is
`x -0.1494..0.1494`, `y 1.3736..1.7284`, `z -0.0592..0.1509 m`.

So the raw target scalp is **13.84 cm too high at its top** in the DNA head frame
(1.8668 vs 1.7284) and its x centre is off by ~1.76 cm. That is the missing
transform. It is not safe to leave the hair at source position, and it is not
enough to subtract a guessed head-top shift.

I measured the raw triangle cloud against the decoded head surface directly
(point-to-triangle distance, no nearest-vertex approximation) and fit a rigid
seat with a coarse-to-fine coordinate descent on target vertices:

- no shift: sample mean 85.675 mm
- old guessed −0.1382 m Y shift: sample mean 12.128 mm
- fitted 3D translation: **mean 6.96 mm, p50 4.40 mm, p95 20.59 mm, max
  24.92 mm** on a 241-vertex sample; the optimum is
  **t = (−0.0175, −0.1416, +0.0031) m** relative to the existing guide
  mapping. A repeated 122-sample fit gave t=(−0.0175,−0.1413,+0.0031) m
  (mean 7.11 mm), so the fit is stable.
- adding a uniform scale gave **s = 1.0000** (no improvement); this is not a
  uniformly smaller/larger head proxy.
- translation-only target bounds after seat: `x -0.0820..0.0827`,
  `y 1.5349..1.7252`, `z -0.0501..0.1045 m`; top is 3.2 mm below decoded
  top. A one-dimensional Y-shift scan alone bottomed at ~11.4 mm mean, so the
  X/Z components are part of the seat.

Important limitation: the target is a **generic/groom scalp proxy** — its
surface is not literally MC Tina's decoded skin. Even the best rigid seat has
a few-centimetre tail. Therefore the fitted translation is applied as the
defensible seat for the **unbound clay diagnostic only**; it is not promoted
to an identity or a ground-truth affine. The authoritative path is the pinned
bind in §2.

### Diagnostic code change

In `crates/foreplay-render/examples/persona_mc_tina_clay.rs`:

```rust
const MESSY_WAVY_SEAT_M: Vec3 = Vec3::new(-0.0175, -0.1416, 0.0031);
```

It is added **only** to MessyWavy guide and follower coordinates after the
normal UE-axis conversion. Updo and HighPonytail are unchanged: their raw
guide-root maxima already land at 1.72795 / 1.72835 m on the decoded head top
1.72838 m (`groom_strands` bounds in the run log), so they have no 14 cm error.
The root tangent is still normalized `P1−P0`, source widths remain the exact
Round‑8 values, and source per-strand mean tints are unchanged. There is no
`head_top_y` read and no tail/taper synthesis.

Run output with the fix reports the seated MessyWavy guide-root bounds
`x -0.08163..0.07969`, `y 1.54269..1.72503`, `z -0.04990..0.10422 m`
(the previous float bounds were 1.6843..1.8666 in Y).

## 2. Authored pinned path — authoritative scalp binding

The PR review correctly requires the pinned path. Its exact construction is
already in [authored-groom-documents.md](authored-groom-documents.md) and the
Wardrobe Fit Study. I verified it directly from the files:

- `MC Tina - Persona Wardrobe Fit Study/Character.glb` sha256
  `c85bda24a7cb20e95e1c37b6238be4c23633492e8ec04c23a7357a7687ab403c`;
  four meshes (`Head`, `body_lod0_mesh`, Vivi top, ARCJ shorts), two skins,
  three clips.
- `groom/Roots.pgbind` (2,448,228 B) is PGBIND01 with **68,005** roots and
  24,408 head vertices; source hash in the header matches that exact GLB.
  Root **i** is
  `weights·head_triangle[corners] + rest_offset` on the actual posed head.
  `groom/Curves.pgdraw` also matches that source hash and stores all 68,005
  original source-order curves.
- I decoded the pinned rest roots from the visible Character.glb head:
  bounds `x -0.0732..0.0735`, `y 1.4933..1.6873`, `z -0.1102..0.0628 m`
  against that head's `y 1.3435..1.68741 m`; rest-offset length median
  **0.0517 mm**, p95 0.166 mm, max **0.3609 mm**. They are on the scalp,
  not hovering. This is the actual root→authored-head correspondence.
- The native preview command was re-run from the untouched pinned document:

```sh
target/debug/foreplay-editor \
  --persona-source "/Users/xmacbookm5/Projects/persona/metahuman/MC Tina - Persona Wardrobe Fit Study/Tina.persona.json" \
  port_mounts/persona-mc-tina-hair-round9/pinned/face-front.png front head
target/debug/foreplay-editor --persona-source ... front
target/debug/foreplay-editor --persona-source ... profile
```

Each log reports 4 meshes, 2 skins, 3 clips, 6 editable morph weights,
**20,000 rendered curves · 68,005 packed · 68,005 pinned roots**. This is the
same authored assembly the other thread opened in native Studio/Player: neck
seated, shorts legs visible, ponytail following the scalp. Use this for any
new comparison, not the old unbound clay arrays.

There is no global offset to add to the pinned path. Its correct seat is the
authored attachment formula above (barycentric triangle position + the
sub-millimetre rest offset). Do not add `MESSY_WAVY_SEAT_M` to a pinned
`pgbind`/`AuthoredGroomAttachment` root; that would move already-seated roots
off the scalp.

## 3. Density / width check

Using the seated diagnostic path, keeping the actual Round‑8 source widths,
per-vertex linear colours and root tangents, with the **full 68,005 MessyWavy
strands** (67,290 followers + 715 guides):

- The all-68k seated tile has a continuous hairline and a full ponytail/bun
  silhouette on the scalp. It no longer looks bald or detached. The 715-guide
  subset alone is still sparse and dark (all its guide Color is zero and its
  effective guide radius is 0.05 mm); that is expected source data, not a
  placement failure. The 32,768 follower subset is also filled; the all-68k
  tile is denser still.
- Measured on the same 640×640 clay baseline: 86,933 pixels differ by >2/255
  from the clay-only head (21.22% of the tile) for all-68k vs 53,319 (13.02%)
  for guide-only. 32,768 follower subset vs all-68k differs on 80,416 pixels
  (19.63%) — the density increase is visible, not a no-op.
- No card conversion or thickness inflation is needed to pass this hairline
  coverage check. The source non-guide radii are 0.00186–0.0550 mm (mean
  0.03277 mm); with the full follower count they produce visible coverage.
  Card conversion remains an option for future close-up strand realism, not a
  prerequisite for seat/coverage. The result is a diagnostic hero-strand
  preview, not hair parity: it is shinier, more clumped/ribbon-like and more
  brown-orange than the UE reference, with an estimated 20,000-curve preview
  cap in the native Studio capture (68,005 pinned; the offscreen pinned
  capture drew all 68,005).

## 4. New captures and what they show

All under ignored `port_mounts/persona-mc-tina-hair-round9/`. No existing
Round‑8 image was overwritten.

**Authoritative pinned path, same pinned document (the comparison to use):**

- `pinned/face-front.png` — 512×512, 211,096 B, sha256
  `778fb9bd9a08bc1caaa14f80480a9eb6af62ba627e80141ccb68b490bd0daccd`.
  Fresh native capture, hairline + shoulders included. It shows the authored
  scalp white/black hairline low on the forehead and bun behind the crown;
  the roots are on the head. This pinned path was already correctly seated.
- `pinned/front.png` (118,747 B) and `pinned/profile.png` (108,053 B), 512²,
  full-body pinned captures. Their log files are alongside.
- **`pinned-hair-vs-ue-face-board.png`** — 1280×640, 587,174 B, sha256
  `8f155cd3523086304c36ffb2484f62260dddca9ab12750195be3a64c46abf724`.
  Left = existing UE matched head/shoulder capture
  (`mc-tina-ue-reference-matched.png`); right = pinned authored face-front.
  Both are resized to 640² without changing composition. Hairline and shoulders
  are included. This is the honest same-input comparison; it still does not
  show parity (the pinned hair is a thinner half-up style with light specular
  streaks, while the UE reference has a fuller dense hairline).
- `pinned-hair-front-profile-board.png` — 1024×512, 162,301 B, full-body pinned
  front/profile pair for neck/shorts/hairline context.

**Unbound diagnostic after the fitted seat (supporting, not the comparison):**

- `diagnostic-unbound-seat-all-followers-board.png` — 1280×640, 793,741 B,
  sha256 `7e5fa034c051e54e3c9afbb04221a7e74b02e82ade95a95c910d24e7db77eec5`.
  Left 32,768 source followers; right all 68,005 (body clay). Hairline on scalp.
- `diagnostic-unbound-seat-all-followers.png` — 640×640, 409,823 B.
- `diagnostic-unbound-seat-guides-messy.png` — 640×640, 340,676 B; sparse but
  now on scalp (only 715 guides).
- Round‑9 full `/tmp` render also produced `mc-tina-groom-neutral.png` (640²)
  and the original clay head-only tile; those are not copied here.

## 5. Retractions / what changed in the docs

- The Round‑8 all-followers and guide tiles in
  `port_mounts/persona-mc-tina-visual-board/round8-corrected/` are retained as
  history but **retracted as placement evidence**. Their widths/colors/root
  normals are correct source data; the coordinate placement is wrong for the
  decoded DNA head.
- The "no Y shift for every groom" conclusion in
  [mhpkg-groom-attrs-round8.md](mhpkg-groom-attrs-round8.md) and the "Roots
  unchanged" mapping in [mhpkg-visual-board.md](mhpkg-visual-board.md) are
  superseded by this report. The binding's own surface-distance proof is still
  valid; it is not a proof of alignment to a different decoded mesh.
- The old −0.1382 m shift was also a guess, not the correct general seat. The
  fitted **diagnostic** delta is `MESSY_WAVY_SEAT_M`
  `(-0.0175, -0.1416, +0.0031) m`, MessyWavy only.
- For appearance comparisons the correct route is the pinned
  `Tina.persona.json` / `Character.glb` / `.pgbind` / `.pgdraw` scaffold, not
  the unbound diagnostic arrays. The signed top clearance/strap-fit issue is
  independent (still open; this hair fix does not close it).
- No library, Cargo manifest, unrelated module, source asset or user-folder
  input was changed. Local reference-only source material remains local.
