# Vulva reference preset — pass 2: NaN-safe signed re-extraction

**Date:** 2026-12-23. **Mode:** ENGINE R&D.
**Branch:** `codex/genny-vulva-preset-tune` @ `63937166` (base).
**Verdict:** the numeric depth table is now matched (built vs vr14 reference
6.7 / 4.4 / 1.7 / 8.0 mm, all within 0.4 mm) and the two bulbous upper lobes
are gone from the front read (single central mound with a recessed ±4 mm
groove). **Still not visually accepted:** the corrected, lower introitus
valley now exposes the pre-existing canal throat ring as two brown collar
spikes, and the mound still carries residual grid-level creasing. See
"Visual verdict".

## Root cause of the two lobes (measured)

The old preset came from: front depth → 1.2 mm disc max "envelope" →
mirror → 12 mm box-mean high-pass → `max(R,0)` clamp → smooth → int16.

At the upper clitoral rows the raw depth data are not defined over wide
patches (the rays fall into the cavity: finite depth 0..30 mm, or NaN).
The disc-max left **NaN holes inside the box mean**. `boxsum(valid*E)/count`
then divided by a *smaller count*, lowering the local mean. Neighbouring
samples (just outside the hole) therefore got a spuriously large residual.
Reproduced on Vicky at H 0.513: box mean at the hole columns fell from
~62 mm to ~56 mm → residual 12–20 mm where the true relief is 2–4 mm. After
the old `max(R,0)` clamp this became the two **+10..+13 mm upper lobes at
x ≈ ±4–6 mm** over a lower midline — exactly the "two bulbous upper lobes
over a wrinkled column" of `rpbed1-*`. It is an artefact of NaN handling,
not reference anatomy.

The vr14 visual-review depth table was already showing the opposite sign:
at the clit-group centre the midline is +2.83 mm and x=±4 mm is −3.85 mm;
at z+4/+8 the ±4 mm columns are still negative. The old "smoothed preset vs
depth table" disagreement was the symptom.

## Corrected extraction

1. **Outer surface only:** `valid = finite(depth) && depth > 36 mm`. Cavity /
   interior hits (0..36 mm) are rejected. (Vicky valid fraction ≈ 35 %. This
   threshold choice is swept below.)
2. **Harmonic fill** of the remaining holes: repeatedly set each NaN to the
   mean of its four defined neighbours until the whole grid is defined (no
   NaN left → the 12 mm box mean has full counts everywhere).
3. Mirror-symmetrise.
4. 12 mm box-mean high-pass **on the fully filled field**.
5. **Keep the sign** (no `max(R,0)` clamp). Negative = groove below baseline.
6. Window as before (|x| ≤ 8 mm feather 5.5..8, H 0.4995..0.5185 feather).
7. Gaussian σ = 1.0 grid samples (~0.4 mm) after windowing.
8. Quantise to **signed** int16 (same LSB 1e-5 h); loader applies
   `RELIEF_GAIN = 1.45` (was 2.46 on a wrongly-clamped map).

New maps: `crates/foreplay-people/data/vulva_preset_{vicky,mandy,nicole}.i16`
(sha256 `7ca9d6b7…`, `94c7c60e…`, `f388b4f5…`); `vulva_preset.json` updated
(size 121×161, signed, threshold 36, σ1.0, gain 1.45).

### Probe / variant sweep (all against the vr14 Vicky table, mid/side at
z = 0 / +4 / +8 / −4 mm relative to the clit-group centre, target
(2.83,−3.85) (1.78,−2.53) (1.22,−0.44) (4.59,−3.39) mm)

| # | variant | RMS err (mm) | go/no-go |
|---:|---|---:|---|
| 1 | **thr 30** (outer >30 mm) | **0.260** | best RMS, but the glans row centre becomes a dip (−5.73 mm at x=0 vs peak ±1.54) → fails the glans-midline-max gate → no-go |
| 2 | thr 35 | 0.413 | centre-max ok, but imax at x=±0.38 → fails exact-centre gate |
| 3 | **thr 36** | 0.468 | glans centre is the row max → **go (chosen)** |
| 4 | thr 40 (first fixed attempt) | 0.746 | go, used for the first r1 render |
| 5 | thr 45 | 1.064 | low contrast at z−4 → no-go |
| 6 | thr 50 | 1.549 | loses the mound → no-go |
| 7 | box mean 5.0 mm | 0.765 | less contrast → no-go |
| 8 | box mean 5.5 mm | 0.749 | no-go |
| 9 | box mean 6.0 mm | 0.746 | baseline |
| 10 | box mean 6.5 mm | 0.790 | no-go |
| 11 | box mean 7.0 mm | 0.860 | no-go |
| 12 | σ 0.6 | 0.736 | (vs thr40 baseline) |
| 13 | σ 1.0 | 0.771 | chosen smoothing (thr36) |
| 14 | σ 1.5 | 0.859 | softer, contrast falls |
| 15 | σ 2.0 | 0.963 | to blurry, contrast falls |
| 16 | nearest-neighbour fill (same as harmonic for thr40; same 0.746) | — | no difference in score; harmonic kept |
| 17 | disc-max envelope r=1.2 → fill | 1.286 | max-filter kills the grooves → no-go |
| 18 | disc-max envelope r=2.0 | 1.727 | no-go |
| 19 | disc-max envelope r=3.0 | 1.971 | no-go |

(The old map's RMS vs the same table is >3 mm on the two upper rows
(mid−side −6.4 mm at z+8 vs +1.7 target): wrong sign.)

### Integration / calibration

- `RELIEF_GAIN 1.45`; `pelvic.rs::vulva_z_shift` `DZ_MM` retuned from
  `[-4.73, 1.98, -1.79]` to `[-5.52, 3.76, -1.75]` so the **corrected
  anchors** hold (glans dz −0.01, introitus +0.06, fourchette −0.01 mm).
  This row-only shift is the existing anchor-calibration knob; it does not
  alter the cross-section relief.
- The gates in `people.rs` and `vulva_mesh_measure.rs` now measure the
  **built mesh** against the calibrated vr14 table (6.7 / 4.4 / 1.7 / 8.0
  ±0.5 mm) instead of against the preset's own sampled numbers (the old
  built-vs-preset check was circular and passed the wrong-sign map).
  Depth now: **7.07 / 4.63 / 1.94 / 7.93 mm**.
- `vulva_preset` unit tests now assert the maps are *signed* and carry a
  recessed groove (the old non-negative assertion encoded the bug). The
  peak ranking (Nicole< Vicly) no longer holds after the fix — the old Vicky
  peak was a NaN artefact; the test now checks per-reference variation.

## Verification (this tree)

| suite | result |
|---|---|
| `people` | **29 passed** |
| `vulva_mesh_measure` | **12 passed / 9 ignored** |
| `pelvic_pose_coupling_gate` | 2 passed |
| `crotch_front_resurface_gate` | 2 passed |
| `crotch_resurface_gate` | 2 passed |
| `skin_bed_seam_gate` | 1 passed |
| `grip` | 1 passed |
| `--lib` | 17 passed / 2 ignored |

Depth gate print: `built 7.07 / 4.63 / 1.94 / 7.93 mm` vs calibrated reference
`6.70 / 4.40 / 1.70 / 8.00 mm`; anchors `glans z 0.07037`, `introitus
0.06895`, `fourchette 0.06475`.

## Renders

`docs/people/figures/vulva/rpbed2-{closeup-front,closeup-three-quarter,
closeup-lateral,under,clit-zoom-front,open-front}.png` (own mesh only,
`vulva_review`, same recipe/views as before). Compare with `rpbed1-*`.

## Visual verdict — improved, NOT accepted

Fixed:
- The two bulbous upper lobes are **gone**; at the clitoral-group centre the
  midline is now the row max and the ±4 mm columns are recessed (the sign
  matches the reference).
- The front closeup reads as a single soft central mound with two side
  grooves, rising above a smoother lower fold; far less "wrinkled column".
- Depth table now matches the calibrated reference (above).

Still wrong:
1. **Introitus collar spikes** (new/now visible): the canal throat is
   unchanged (`female_canal_inner_at` station 0/1). Station 1 keeps its
   *unscaled* z radius (ring z 0.058..0.075; x/y scaled 0.649) while the
   corrected introitus valley surface is lower than the old lobes. The
   collar strip from the aperture rim to ring-1 (y 0.839 → 0.853) now
   projects in front of the mound: two brown rabbit-ear spikes, clearly
   visible in the front, clit-zoom and open renders. Position was measured:
   the frontmost point at y≈0.8392 is an extra throat-ring vertex
   (z 0.0737 vs surface 0.0696); the strip stays in front to y≈0.846.
   The old preset hid this with the (wrong, +10 mm) upper lobes. This is the
   main blocker.
   **Partial mitigation applied:** the station-1 ring now scales its z
   around the ring centre by the same `kscale` (0.649) as x/y, so the throat
   end no longer keeps its raw z radius. Gates stay green (centre on canal
   axis, ring width 1.08× cut, throat ring still the only inner boundary)
   and the spikes are visibly shorter, but they are NOT gone — most of the
   exposure is the station-0 ring (which must stay exactly on the canal
   first-ring circle for the alignment gate) and the collar strip to it.
2. Residual horizontal creasing/faceting across the mound: the extraction
   still has fill/grid-scale ripple; σ1.0 only takes the edge off. A larger
   σ lowers contrast below the calibrated gate.
3. Still a single-valued height field: **0 back-facing** clit-window
   triangles, no hood/minora undercut, no anus/perineum. 0 overhang.
4. The big rectangular layer skirt/bench from `w` feather is unchanged
   (pre-existing, visible in `rpbed2-closeup-front`).
5. Pending gates remain pending (the 9 ignored in vulva_mesh_measure:
   minora ridge, unreferenced vertices, winding, self-intersections, closed
   neutral slit, global row max, overhang, collar backfaces, anus).

Note (not fixed here): the layer `f.max(0.00004)` floor clamps signed
grooves to the bed level; the built mid-side gate passes because the mound
rises above the floor, but this is why the built reading is ~3–6 mm less
than the raw signed preset contrast (preset 10.8 vs built 7.07 at z0).
Removing the clamp alone would let the bed occlude the layer; it needs a
bed-aware signed field, not a flip.

## Next

- Fix the throat further: the station-1 z scale is in, but the station-0
  ring is pinned to the canal circle (alignment gate) and still pokes out
  at the introitus valley. Needs either a raised introitus hood term, a
  narrower collar, or an aperture side-wall that stays under the surface.
- Bed-aware signed relief (no floor clamp) so the grooves are not clipped.
- Undercut shells / anus remain separate lanes.
