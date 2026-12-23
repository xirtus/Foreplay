# Open-anus pass 6 — cut the 5 mm funnel floor and seam it to the tet anal canal

**Date:** 2026-12-23. **Mode:** ENGINE R&D (external anatomy authoring).
**Branch:** `codex/genny-vulva-anus-open` from composed candidate `33f1e119`.
**Status:** the perineum funnel is now a real open pore: the closed 5 mm
height-field floor is removed and an 8-vertex collar ring is sewn one-to-one
to the tet anal canal's lumen mouth. New active no-leak gate (rays along the
axis reach the tet end; no side holes; outside ring hits skin; boundary =
block boundary + tet deep rim only). Pucker/raphe/perineum geometry unchanged
outside the pore; all 8 `perineum_anus_gate` tests pass (was 7), `people` 30,
`foreplay-anatomy --test pelvic_system` 4. No push.

## 1. Seam contract: the mouth ring moves down into the pore

The pass-5 intro ring was a **tilted** 10.8 mm circle at the external anus
plane (`anal_intro_center`, radius `0.0065 h`, plane ⊥ the 30° canal axis).
That ring cannot be stitched to the horizontal perineum sheet: on its forward
half it lies **5.4 mm below** the skin plane (r sin 29.7°), so any collar to it
passes through the bed, and cutting the whole ring's 21.6×18.8 mm xz footprint
would delete the pucker (pucker band is r 1.7–5.5 mm). A direct 22→8 zipper
also folded (see §3).

Pass 6 therefore makes the tet canal's first ring **the pore floor mouth**:

* new `foreplay_anatomy::pelvic_system::anal_canal_mouth(h,y,z)` =
  `anal_intro_center + (0, 0.0050, 0)` (mirrors `ANUS_DEPTH`; 5.00 mm deep);
* new `ANAL_CANAL_INTRO_RADIUS = 0.00065` → **1.081 mm** at h 1.66343 (the
  funnel floor flat radius is 1.7 mm; the pore's closed floor was the thing
  being removed);
* the 4-station × 8-sector anal tube now starts at `mouth` and ends at the
  **unchanged** `anal_canal_deep` (axis still inward/up: 62.8 mm long vs
  67.1 mm from the old start). Its rings are horizontal (`Builder::
  horizontal_rings`, set only for this tube) so the first ring is a clean
  horizontal seam with the perineum collar. Counts/radii of the deep ring
  (`0.0075 h` inner), outer wall and the 4 quadrant sleeve groups are
  unchanged; the sleeve still starts at the corrected external anus.
* old radius facts (`0.0065 h` intro, old `anal_canal_deep - anus` length)
  are gone; the old "funnel floor lies inside the 10.8 mm intro bore" gate is
  superseded by the seam gate below.

## 2. Perineum bed: cut + two-stage collar (`perineum_bed.rs`)

`PerineumBed::cut_anus_aperture` runs at the end of `build`:

1. **Cut.** Remove every triangle that has any vertex with xz radius <
   `cut_r = 1.12 × ANAL_CANAL_INTRO_RADIUS h` (= 1.211 mm at seed 12). The
   resulting hole boundary is a single closed **22-edge** loop, radius
   1.22–2.48 mm, all on the old pore floor (dy 4.6–5.4 mm).
2. **Mouth ring.** Add 8 vertices at `mouth`, radius 1.081 mm, angle
   `TAU k/8` in the same `(cos,0,sin)` basis the tube builder uses. Each is
   flagged **`open_rim`** (new `PerineumBed::is_open_rim`), kept *out* of the
   welded host-block `boundary` flags, and gets a host bind (nearest host
   triangle, exact rest-frame local offset) so `place(rest)` round-trips and
   the whole collar poses with the host skin.
3. **Mid ring.** Angle-sort the hole loop (checked to be angle-monotone),
   add a 22-vertex mid ring at constant radius `0.5 (ring + min hole radius)`
   = 1.151 mm. Stage 1: radial quad strip (44 triangles). Stage 2: sector fan
   from the mid ring to the 8 ring vertices (30 triangles). A direct zipper
   was rejected (next section). If anything fails the code falls back to the
   old greedy zipper (still covers all holes; not taken at seed 12).
4. **Compaction.** Unreferenced pore-floor vertices are dropped:
   14,993 → **15,010** verts (30 removed + 22 mid + 8 ring), 29,184 →
   **29,212** triangles.

No change to `perineum_relief`, pucker amplitudes, raphe, host window or the
hidden block. Outer block boundary stays 800 boundary edges; the only new
boundary loop is the 8-edge mouth ring.

## 3. Probes (`anus_open_probe`, ≥12 runs)

Baseline h = 1.66343, anus `(0, 0.8544245, −0.0060000)`, 14,993 verts /
29,184 tris; near-pore face normals were 155 down / 0 up.

| probe | result |
|---|---|
| single "all verts inside" cuts 1.2–2.2 mm (9 values) | 8–51 tris removed; hole loops 12–33 edges; **non-convex boundary vertices dip to r 0.17 mm** (e.g. cut 1.5: 18 edges r 0.17–1.38) → zipper folds; rejected |
| "any vertex inside" cuts 1.0–2.0 mm (10 values) | 1.0: no cut; 1.1–1.2: 30 tris, 22-edge loop r 1.22–2.48; 1.3: 26 edges r 1.31–2.70; 1.4: 26 edges 1.47–2.73; 1.6: 30 edges 1.65–3.01; 2.0: 36 edges 2.01–3.31 |
| chosen cut `1.12 r = 1.211 mm` | 30 tris removed, single 22-edge loop, min r 1.22 mm (**0.13 mm margin** to the 1.081 mm ring), all dy 4.58–5.36 mm |
| ring radii: 0.0065 h (old intro) | 10.81 mm: spilling below the skin on the forward half; would delete pucker; rejected |
| ring radius 0.0009 h (1.497 mm) | boundary min r 1.22 mm → ring outsizes the hole in some angles; rejected |
| **ring radius 0.00065 h (1.081 mm)** | inside hole loop (min 1.22), matches `ANAL_CANAL_INTRO_RADIUS`; **chosen** |
| direct 22→8 distance-greedy zipper | topologically valid (0 dup directed edges) but **7 of 30 collar triangles faced up** (folded) |
| direct 22→8 angular sector fan | **3 of 30** upward folded spanning triangles (slivers at sector boundaries) |
| two-stage mid-ring collar (chosen) | 27/30 ring-adjacent collar triangles face down; 3 residual tiny slivers (0.0055 / 0.0078 / 0.0224 mm²) at mid-ring sector boundaries; manifold tests green |
| 4-station anal tube, horizontal rings | tet validations, counts & deep ring radius intact; mouth ring centre 0.164 mm from funnel floor (stature-scale residual) |
| seam pairing | 8↔8 bijective, worst offset **0.166 mm**; deep ring 0.174 mm from `anal_canal_deep` |
| merged mesh boundary scan | only **outer 800 + deep rim 8** boundary edges; no side holes |
| axis rays (4 offsets ≤ 0.65 rr) | all reach the tet end (no hit in 62.8 mm) |
| radial rays at 15 / 50 / 85 % | 8/8 hit the lumen wall within the expected cone radius at each station |
| outside-ring rays r 1.6–2.8 mm | all hit the skin (no leak outside the pore) |

## 4. Gate changes (`perineum_anus_gate.rs`)

* `perineum_funnel_is_aligned_to_the_tet_anal_canal` replaced by
  **`perineum_anus_aperture_is_welded_to_the_tet_anal_canal`**: 8 `open_rim`
  verts in the horizontal floor plane, centroid = mouth, radius
  `0.00065 h ± 3 %`; zero bed vertices inside the ring; tet mouth ring centre
  within 1 mm (0.164 mm) and radius horizontal; 8↔8 seam pairing within
  0.5 mm (worst 0.166 mm); deep ring still `anal_canal_deep` (±2 mm, radius
  0.0075 h ± 5 %); quadrant sleeve unchanged. The old "funnel floor inside
  the 10.8 mm canal bore (axial 3.98 mm, radial 3.78 mm)" assertions are
  deliberately deleted — the floor no longer exists.
* **new `perineum_anus_aperture_is_watertight_and_passes_axis_rays`**:
  merges the bed with the 32 appended anal lumen skin verts / 48 triangles
  from `with_pelvic_system` (welding the 8 seam pairs by positions ≤ 0.5 mm),
  then checks boundary-edge census, axis rays, outside-ring rays and radial
  rays (see §3). This is the explicit no-leak gate.
* `perineum_bed_is_a_closed_welded_manifold_patch` boundary-flag check now
  unions `is_boundary || is_open_rim` (host-block seam + aperture ring).
* Pucker gate unchanged and still passing: the pucker band (r 1.7–5.5 mm)
  survives the r ≤ 1.21 mm cut; pucker span gate still in 0.5–4 mm.
* Gate count: `perineum_anus_gate` **7 → 8**.

## 5. Renders

`cargo run --release -p foreplay-people --example vulva_review -- OUT`
now also appends the tet anal lumen skin (last 32 appended verts, dark
mucosa colour) and snaps its 8 mouth verts onto the bed aperture ring
(0.166 mm) so the open pore shows the canal depth.

Committed figures (in `docs/people/figures/anus/`):
`open1-anus-under.png`, `open1-anus-rear.png`, `open1-anus-closeup.png`,
`open1-natural-under.png`, `open1-natural-rear.png`,
`open1-perineum-under.png`.

**Visual verdict:** (see committed images) the under/closeup views show a
real dark pore with the channel receding inward where before there was a
blunt 5 mm dimple; the pucker folds/rim remain; the rear and natural views
read as an open dark anus, no skin flap or rectangular seam. Residual: the
collar has 3 sub-0.03 mm² slivers (not visually resolvable); the lumen at
the ring is only 2.16 mm across, so at natural distance the opening is small
(aperture could be widened in a later pass by cutting a wider floor ring).

## 6. Gates (release, this HEAD)

| suite | result |
|---|---|
| `foreplay-people --test perineum_anus_gate` | **8 passed** (2 rewritten/new) |
| `foreplay-people --test people` | **30 passed** |
| `foreplay-anatomy --test pelvic_system` | **4 passed** |
| `foreplay-people --test vulva_mesh_measure` | **17 passed, 5 ignored** |
| `foreplay-people --test vulva_layer_occlusion_gate` | **3 passed** |
| `foreplay-people --test pelvic_pose_coupling_gate` | **2 passed** |
| `foreplay-people --test skin_bed_seam_gate` | **1 passed** |
| `foreplay-people --test crotch_resurface_gate` + `crotch_front_resurface_gate` | **2 + 2 passed** |

All eight active gate families above are green after the aperture; only the
GPU/VBD (`pelvic_opening_gate`, no GPU adapter in this timebox) and lib suites
were not rerun.

## 7. Still open

1. 3 tiny upward slivers in the mid-ring fan (0.005–0.022 mm²) — no gate
   catches them; fix would re-phase the mid-ring angles with the ring.
2. Seam pair residual 0.166 mm is the pre-existing anatomy-vs-person stature
   scale gap; the gate welds by position and the render snaps.
3. Lumen mouth radius is 1.081 mm (2.16 mm diameter). If a wider visible opening
   is wanted, raise BOTH `ANAL_CANAL_INTRO_RADIUS` and the bed cut together
   (cut = 1.12 r → loop min 1.22 r at seed 12) after re-probing the pucker band.
4. No fresh GPU/VBD activation run this pass (geometry-only change; tet counts,
   deep ring and quadrant groups unchanged).
