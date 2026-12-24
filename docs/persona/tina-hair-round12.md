# Round 12 — lookdev authority: per-vertex source colour (H02) and a fitted authored-groom roughness (H19)

**Status:** the authored-groom default sheen roughness moves from the hair-card
defaults `0.22 / 0.34` to **`0.55 / 0.75`** at 68,005 curves. Measured at the
same camera: **spec p95/p50 11.166 → 8.439 (−24.4 %)**, hair mask 36,268 →
35,253 px (−2.8 %), **hairline arc unchanged 63/97**, mean L\* +7.0 %, chroma
+3.5 %. Per-vertex source colour authority (H02) is implemented behind
`--hair-vertex-colour` but is **opt-in**: it darkens the hair (L\* −7.7 %) and
raises spec ratio 2.7 %, so it is not the default. `--hair-legacy-look`
reproduces the Round 10 68k PNG byte-for-byte (`5126a90a…`). **No parity claim.**

**Round 13 follow-up:** the shared `AuthoredGroomLook` and all-curves budget now also reach the portable Player runtime — see [tina-hair-round13.md](tina-hair-round13.md). **Round 14 follow-up:** the default look is now `AuthoredGroomLook::ROUND14` (this look + redness .60 + tint 1/.85/.72); `--hair-round12-look` reproduces this report's default hash (`f96e6e03…`). See [tina-hair-round14.md](tina-hair-round14.md). `Player` legacy is `FOREPLAY_PLAYER_AUTHORED_GROOM_LEGACY=1` (8,000 curves + old Player look).

Reads with: [tina-hair-round10.md](tina-hair-round10.md),
[hair-research.md](research/hair-research.md),
[hair-round12-metrics.json](research/hair-round12-metrics.json),
[hair-round12-roi.json](research/hair-round12-roi.json).

---

## 1. Code

| File | Change |
| --- | --- |
| [persona_hair_gpu.rs](../../crates/foreplay-render/src/persona_hair_gpu.rs) | `HeroStrandSegmentGpu` gains `tint_end: [f32;4]` (endpoint tint at `p1`). WGSL `HeroStrandSegment.tint_end`; vertex shader `out.tint = select(seg.tint_strand_id.xyz, seg.tint_end.xyz, is_end)`. New `pack_strand_segments_with_vertex_tints` and `upload_strands_with_radii_and_tints` (old functions delegate with `None`). Tints are linearly resampled over the Catmull-Rom subdivision. **Segment record 80 → 96 B.** |
| [persona_gpu.rs](../../crates/foreplay-render/src/persona_gpu.rs) | `PersonaGpuFrameDispatch.hero_strand_vertex_tints: Option<Vec<Vec<Vec3>>>` (root first, then `control_points`); the hero upload now calls `upload_strands_with_radii_and_tints`. |
| [persona_groom_followers.wgsl](../../crates/foreplay-render/src/persona_groom_followers.wgsl) | Its `Segment` mirror of `HeroStrandSegmentGpu` also gains `tint_end` (set to the same follower tint at both ends; no behaviour change). Caught by the existing GPU follower test after the struct grew. |
| [source_intake.rs](../../crates/foreplay-editor/src/persona_studio/source_intake.rs) | Loads `--hair-vertex-colour` (raw f32×3, source vertex order; must be full 68,005 set: 3,115,191 points = 37,382,292 B, sha `36918e40…`). New default constants `AUTHORED_HAIR_ROUGHNESS_LONGITUDINAL = 0.55`, `AUTHORED_HAIR_ROUGHNESS_AZIMUTHAL = 0.75`; `--hair-look` overrides melanin/redness/rough_long/rough_az/tilt/gain; logs `Authored hair look · …` and `Authored groom vertex colour · …`. |
| [main.rs](../../crates/foreplay-editor/src/main.rs) | Flags `--hair-vertex-colour FILE`, `--hair-look k=v,…` (`melanin, redness, rough_long, rough_az, tilt, gain`), `--hair-legacy-look`. Tests: parser, legacy values. |
| [persona_studio.rs](../../crates/foreplay-editor/src/persona_studio.rs) | `PersonaSourceHairLook` (six `Option<f32>` overrides); comparison entry takes vertex-colour path + look. |

Unchanged fields: melanin 0.83, redness 0.24, cuticle tilt 0.058 rad, dual-lobe
gain 1.15, radii `[1e-5, 2.5e-4]` m, per-strand mean tint. H06 self-shadow
stays **off** by default (`--hair-self-shadow` only).

### Buffer consequence (report requested)
96 B/segment × 6,094,372 segments = **585,059,712 B exact**, power-of-two
capacity **805,306,368 B** (was 487,549,760 / 671,088,640 at 80 B). The 805 MB
binding still fits the device's raised limit (min(1 GiB, adapter)); no upload
code change was needed. This affects all hero-strand draws (the field exists
even when no vertex tints are supplied).

---

## 2. 68,005 result — Round 10 default vs Round 12 default

Same pinned document, `front head` 512², `--strand-budget 68005`.

| metric | Round 10 default | Round 12 default | Δ |
| --- | ---: | ---: | ---: |
| rendered curves | 68,005 | 68,005 | — |
| hair_mask_px | 36,268 | 35,253 | −2.80 % |
| hair_mask_frac | 0.138351 | 0.134480 | −0.003871 |
| mean_lab_l | 21.2856 | **22.7712** | +6.98 % |
| mean_lab_a | 8.3941 | 8.4959 | +1.21 % |
| mean_lab_b | 11.8959 | 12.9355 | +8.74 % |
| mean_chroma_ab | 16.6524 | **17.2409** | +3.53 % |
| luma_p50 | 0.021410 | 0.026212 | +22.43 % |
| luma_p95 | 0.239065 | 0.221207 | −7.47 % |
| **spec_ratio (p95/p50)** | **11.165879** | **8.439159** | **−24.42 %** |
| hairline_arc (covered/97) | 63 (0.649485) | **63 (0.649485)** | **unchanged** |
| hf_luma_energy | 0.005244220 | 0.002418224 | −53.9 % |
| preview_ms (single run) | 2590.3 | 3186.0 | noisy; see §6 |
| packed_segments | 6,094,372 | 6,094,372 | — |
| segment_bytes / capacity | 487,549,760 / 671,088,640 | **585,059,712 / 805,306,368** | 80→96 B record |

PNG hashes: Round 12 default `f96e6e03…e2e0917` (== `sweep-roughB.png`);
Round 10 default `5126a90a…4c452c`. `--hair-legacy-look` at 68,005 reproduces
`5126a90a…` **exactly** (verified this pass). `--strand-budget 68005 --hair-look rough_long=0.55,rough_az=0.75` reproduces the new default exactly.

Boards (ignored `port_mounts/persona-mc-tina-hair-round12/`):
- [pinned-hair-r12-legacy-vs-fit-board.png](../../port_mounts/persona-mc-tina-hair-round12/pinned-hair-r12-legacy-vs-fit-board.png)
  — 1024×512, left legacy 68k, right Round 12 default 68k, sha `4073796f3dbcd7de…`.
- [pinned-hair-r12-look-board.png](../../port_mounts/persona-mc-tina-hair-round12/pinned-hair-r12-look-board.png)
  — 1024×1024: top legacy / new default; bottom per-vertex colour / per-vertex + new default (sha `9ef834b69d7e9de3…`).
- Combined metrics: [hair_metrics.json](../../port_mounts/persona-mc-tina-hair-round12/hair_metrics.json),
  committed copy [hair-round12-metrics.json](research/hair-round12-metrics.json).

---

## 3. H02 — per-vertex source colour authority (opt-in)

The verified source attribute array is 3,115,191 × 3 float32 (37,382,292 B,
sha `36918e40…`), linear RGB, source vertex order. Pattern (re-probed here):
60,025 non-guide curves are exactly the root→tip ramp `k/(n−1)` 0→1 (mean 0.5,
which is the per-strand tint the old PGDRAW mean carries); 7,265 non-guides and
all 715 guides are exactly zero. So the old pipeline's mean collapses a genuine
root→tip brightness ramp to 0.5.

Implementation: `--hair-vertex-colour FILE` loads the array; strands are sliced
sequentially (requires the full curve count); `pack_strand_segments_with_vertex_tints`
resamples the tint across the Catmull-Rom subdivision and fills `tint_end`.

Result at 68,005 (default roughness; `pinned-face-front-68k-vc.png`,
sha `cbad5969…`):

| metric | Round 10 default | 68k + per-vertex colour | Δ |
| --- | ---: | ---: | ---: |
| hair_mask_px | 36,268 | 36,305 | +0.10 % |
| mean_lab_l | 21.2856 | 19.6480 | −7.69 % |
| mean_chroma_ab | 16.6524 | 14.1753 | −14.9 % |
| spec_ratio | 11.1659 | 11.4725 | **+2.75 %** |
| hairline_arc | 63/97 | 63/97 | unchanged |
| hf_luma_energy | 0.005244 | 0.005072 | −3.3 % |

With the new default roughness + vertex colour (`cand-vcRoughB`): L\* 20.81,
chroma 14.65, spec_ratio 9.19 — still worse than the 8.44 new default without
vertex colour. **Decision: keep opt-in** (`--hair-vertex-colour`); source
authority is real but its measured effect is a darker, less chromatic look that
does not help the highlight ratio.

---

## 4. H19 fit — 68,005 look sweep

16 look variants at 68,005 (same camera) vary melanin, redness, longitudinal/
azimuthal roughness, cuticle tilt and dual-lobe gain. Full table in
`hair_metrics.json` → `sweep`. Key rows (all hairline 63/97 unchanged):

| variant | melanin | redness | rl / rz | gain | L\* | chroma | spec | mask px |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Round 10 default | .83 | .24 | .22 / .34 | 1.15 | 21.29 | 16.65 | 11.17 | 36,268 |
| roughA | .83 | .24 | .40 / .55 | 1.15 | 22.06 | 16.76 | 9.18 | 35,712 |
| **roughB (new default)** | .83 | .24 | **.55 / .75** | 1.15 | 22.77 | 17.24 | **8.44** | 35,253 |
| gainC | .83 | .24 | .22 / .34 | 0.45 | 19.00 | 17.16 | 11.20 | 36,214 |
| mixD | .83 | .24 | .40 / .55 | 0.50 | 19.52 | 17.46 | 10.72 | 35,737 |
| mixG | .55 | .05 | .40 / .55 | 0.55 | 26.49 | 19.78 | 5.37 | 35,651 |
| melE | .70 | .12 | .22 / .34 | 1.15 | 24.16 | 18.20 | 8.25 | 36,228 |
| melF | .65 | .05 | .22 / .34 | 1.15 | 25.22 | 18.41 | 7.28 | 36,214 |
| melJ | .93 | .30 | .22 / .34 | 1.15 | 18.72 | 14.18 | 14.11 | 36,314 |
| tiltI | .83 | .24 | .22 / .34 | 1.15, tilt .12 | 22.53 | 16.50 | 10.59 | 36,220 |
| r60 | .70 | .60 | .55 / .75 | 1.15 | 26.57 | 20.47 | 5.69 | 35,337 |
| roughB_m70 | .70 | .24 | .55 / .75 | 1.15 | 25.93 | 19.07 | 6.09 | 35,277 |

Readings: **roughness is the measured lever for the highlight ratio**
(roughA −17.8 %, roughB −24.4 %). Lowering melanin also lowers the ratio
(median brightens) — melF −34.8 %, mixG −51.9 % — but that is a much larger
look change (L\* +18–24 %) and was not adopted. Gain alone barely moves the
ratio (gainC +0.3 %) with this mask definition. `roughB` was chosen because it
is a single-axis field change, keeps the mask/hairline, and its brightness
change (+7 %) is modest.

### Directional UE-comparator ROI (not a fit target)

The UE comparator is a **camera-only match with UE default lights**; its hair is
not segmented. Hand-chosen hair boxes on the Round 9 640 px tile
(`(215,82)-(425,140)`, `(170,185)-(228,300)`, `(415,185)-(472,300)`) give mean
CIELAB: UE **(19.38, 15.36, 16.97)**, Round 10 default (19.25, 7.17, 10.83),
Round 12 default (20.81, 7.11, 11.41), per-vertex colour (17.81, 5.94, 8.93).
`r60` (redness .60) got (25.03, 8.03, 15.24) — closer in a*/b* but +brightness.
So the UE hair is **more chromatic** (a\* ≈ 15 vs 7) at similar L\*; our hue
gap is not closed by this pass. These ROIs are directional only (different
lighting, no segmentation) and are recorded in `hair-round12-roi.json`.

---

## 5. Honest residual

- The fit is **one 512² view, one groom (MessyWavy), one light rig**. The UE
  comparator is camera-only matched with different lighting; no pixel-aligned
  UE hair target exists, so the "fit" is a direction + a measurable internal
  gate, not parity. Hair parity is still not claimed.
- The default change is **roughness only**: spec p95/p50 11.17 → 8.44. It does
  not close the hue gap (UE hair a\* ≈ 15 vs our 7); "redder" direction remains
  open (H02 per-vertex colour darkens/desaturates; `r60` moves a\* to 8 only).
- **H05 dual scattering was not implemented**; the multicattering model is
  still the existing single-scatter lobe math.
- **H02 is opt-in.** At the default roughness, vertex colour gives spec 9.19
  vs 8.44 without it and L\* 20.81 vs 22.77. It is available for a future hue
  pass but not promoted.
- Mask fell 2.8 % (35,253 vs 36,268): the softer highlight removes some
  pixels that previously differed from the groomless baseline. Hairline and
  geometry roots are unchanged.
- Segment record grew 80 → 96 B (capacity 671 MB → 805 MB) for all hero
  draws because `tint_end` is in the segment. A future compact form could
  store an optional tint side buffer (not done).
- No cards / physics / LOD / editor work. H06 self-shadow remains off.
- `preview_ms` is single-run and noisy (new default 3186 ms; earlier runs
  2300–3600 ms).

---

## 6. Tests / reproduction

| Command | Result |
| --- | --- |
| `cargo check --locked -q -p foreplay-editor --bin foreplay-editor` | exit 0 |
| `cargo test --locked -q -p foreplay-render --lib pack_strand_segments_interpolates_per_vertex_tints` | 1 passed (627 filtered) |
| `cargo test --locked -q -p foreplay-render --lib persona_hair_gpu::tests` | 6 passed, 0 failed |
| `cargo test --locked -q -p foreplay-editor --bin foreplay-editor` | **9 passed** (7 hair flag/look tests + 2 existing persona_entry tests) |
| `cargo test --locked -q -p foreplay-editor --lib source_intake::tests` | 10 passed, 3 ignored |
| `cargo test --locked -q -p foreplay-persona --lib authored_groom` | 2 passed |
| hash checks | new default == `sweep-roughB.png`; `--hair-legacy-look` == Round 10 68k |

```sh
SRC="/Users/xmacbookm5/Projects/persona/metahuman/MC Tina - Persona Wardrobe Fit Study/Tina.persona.json"
OUT=port_mounts/persona-mc-tina-hair-round12
VC="$OUT/messy-vertex-color-f32.bin"        # gunzip of the verified colour array

# new default (roughness 0.55 / 0.75)
target/debug/foreplay-editor --persona-source "$SRC" "$OUT/pinned-face-front-68k-r12.png" front head --strand-budget 68005
# legacy look (reproduces Round 10 hash)
target/debug/foreplay-editor --persona-source "$SRC" "$OUT/pinned-face-front-68k-legacy.png" front head --strand-budget 68005 --hair-legacy-look
# H02 per-vertex source colour (opt-in), optionally with look overrides
target/debug/foreplay-editor --persona-source "$SRC" "$OUT/pinned-face-front-68k-vc.png" front head --strand-budget 68005 --hair-vertex-colour "$VC"
# sweep example
target/debug/foreplay-editor --persona-source "$SRC" "$OUT/cand-r60.png" front head --strand-budget 68005 \
  --hair-look melanin=0.70,redness=0.60,rough_long=0.55,rough_az=0.75

cargo run --locked -q -p foreplay-render --example persona_hair_metrics -- \
  --groomed "$OUT/pinned-face-front-68k-r12.png" \
  --baseline port_mounts/persona-mc-tina-hair-round10/pinned-face-front-0k-baseline.png \
  --log "$OUT/pinned-face-front-68k-r12.log" --out "$OUT/hair_metrics_68k_r12_default.json"
```
