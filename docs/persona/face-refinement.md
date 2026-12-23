# MC Tina face refinement: skin response and the Round 9 eye-highlight pass

Companion to the verified comparison
[`mc-tina-parity-light-eyes-board.png`](../../port_mounts/persona-mc-tina-visual-board/mc-tina-parity-light-eyes-board.png)
(1280x640, sha-256 `c11cbcfa461c254f191267730c3377a5aee68d1f2ac162a0b76dcd608e68a1fb`;
left = UE 5.9 matched capture, right = pre-mip Persona `is_eye:true` parity tile
`7c769f84…00ffb64`). Material contract:
[`mhpkg-material-contract.md`](mhpkg-material-contract.md); texture decode:
[`mhpkg-texture-findings.md`](mhpkg-texture-findings.md); board context:
[`mhpkg-visual-board.md`](mhpkg-visual-board.md).

All reference assets stay in the ignored `port_mounts/` directory. No geometry
or texture was copied into the repository and no Unreal asset was modified.
`persona_mc_tina_clay.rs` was **not edited** by this work (another worker
changed it at 19:48); this work uses the separate
`persona_face_refinement.rs` example. Hair/cloth were not touched in Round 9.

> **Round 9 update (mip-era baseline + eye-highlight gate).** Opaque-material
> mip filtering landed in `persona_gpu.rs` / `persona_material_mips.rs` after
> the Round 8 face pass. Every tile in `face-refinement/` was re-rendered
> through it. The re-rendered `before` now differs from the pre-mip verified
> parity tile on 65,335 / 1,638,400 pixels (3.988 %, mean |delta| 3.171/255,
> max 37) — expected texture-filtering change, not a regression. The earlier
> "byte-identical" claim and all pre-mip numbers below are superseded by the
> mip-era tables. **Round 9 changed only the eye/lid material path.**

## TL;DR — skin (Round 8) and eye (Round 9)

The "harsher, less refined" look is not one bug. The verified parity tile was a
**clay-mode material** rendered with the 4K albedo/normal maps:

- roughness/specular come from the constant `CLAY_SRMF = [112,184,255,0]`
  (specular 0.439, roughness 0.722, cavity 1.0, flush 0);
- the skin complexion is deliberately neutralised (`scatter_radius_mm = 0.06`,
  `hemoglobin_flush = 0`, `oil_sheen = 0`, `pore_scale = 0`, no freckles);
- no authored face SRMF/Cavity exists in the package (both are runtime
  synthesised; the 97 decoded Texture2D sources contain only head Basecolor and
  head Normal character-override maps);
- the eye pass uses legacy diagnostic eye constants (pupil dilation 0.22,
  limbus darkening 0.28, sclera tint `[0.71,0.68,0.63]`, fibre contrast 0.35)
  instead of authored look values (`0.955 / 0.775 / [0.878,0.837,0.817] /
  shadow_details 0.9998`);
- the head mesh's **neutral-open eye aperture** exposes a much larger visible
  sclera area than the UE capture (numbers below), and the 4-submesh comparator
  has no lashes/brows/hair (the lash mesh exists but no lash texture or groom
  data exists in the 97 sources).

**Round 8 skin change** (same camera, same UE-default light remap, same
geometry): skin-class complexion (`scatter_radius_mm 2.0`,
`hemoglobin_flush 0.30`, `oil_sheen 0.22`, `pore_scale 1.0`); scalar SRMF prior
from the **authored** `T_Body_SRMF` source-pixel means (specular 0.602,
roughness 0.718 -> `[154,183,255,0]`; the body UV layout cannot be mapped onto
the head, so this is a scalar prior, not a face mask); authored
`T_SkinMicro3_N` micro normal at the authored head tiling 44, strength 0.7,
composed into the 4K head normal. Before mips landed the example prefiltered
the micro map 1024 -> 64 to avoid aliasing; with mips landed the composite is
filtered by trilinear sampling, so `micro-normal-unfiltered` is now the
properly filtered raw composite (see the mip-era HF table).

**Round 9 eye change** (`after` -> `eye-refined`; same face material, same
camera/light): calibrated the eyelid-shadow arc to the measured eye aperture
(eyeball-radius units `[upper 0.302, lower -0.470, upper arch 0.387, lower arch
ratio 0.42]`); radial iris rim darkening; reduced amber collarette; authored
limited-ring size (0.775) and iris shadow detail (0.9998); darker/warmer sclera
tint (`[0.55,0.47,0.42]`); corneal specular/environment gain 0.45; iris colour
from the look-derived value reduced 0.6x. Kept pupil dilation 0.22 (the
authored 0.955 still over-dilates this procedural radius mapping and was
rejected again) and kept authored sclera tint out (it brightens sclera).

Measured eye band (`x 380..900, y 490..600`, 1280 frame; sclera-like = max>100
and max-min<45):

| Tile | sclera-like px | sclera mean RGB | >=350-sum bright px | peak sum | eye band mean RGB |
| --- | ---: | --- | ---: | ---: | ---: |
| UE reference | 255 | 115.1, 96.5, 88.2 | 20 | 553 | 33.9 |
| `after` (Round 8 face + legacy eye) | 1661 | 135.2, 122.0, 115.5 | 1000 | 734 | 43.4 |
| `eye-tone` (tone only, legacy eyelid) | 1385 | 122.1, 103.4, 95.6 | — | 682 | 41.7 |
| `eye-lid` (aperture only, legacy tone) | 914 | 124.5, 112.3, 106.0 | — | 697 | 41.7 |
| **`eye-refined` (both)** | **585** | **115.0, 99.0, 91.6** | **75** | **607** | **40.5** |

"Sclera-like px" drops 6.5x -> 2.3x of UE; its mean colour moves onto the UE
sclera mean; the blown-out highlight footprint (>=350-sum) falls 1000 -> 75
pixels vs UE 20, and the peak pixel goes 734 -> 607 (UE 553). No pixel is
near-white (all channels >=245) in any tile. **There is no final-parity claim:
the remaining 2.3x sclera area is geometry, and hair/lash/brow/iris texture
are still missing.**

## Mip-era measurements (1280x1280 tiles, same camera)

Region channel means (8-bit sRGB):

| Region (px box) | UE reference | `before` (mip-era) | `after` (Round 8 face) | `eye-refined` |
| --- | --- | --- | --- | --- |
| forehead (540,300)-(720,400) | 142.1, 76.2, 39.7 | 126.4, 69.0, 34.0 | 129.4, 71.0, 35.9 | 129.4, 71.0, 35.9 |
| cheek (760,560)-(850,650) | 118.9, 60.3, 35.6 | 130.1, 68.2, 36.7 | 133.6, 71.9, 41.0 | 133.6, 71.9, 41.0 |
| nose (610,600)-(690,700) | 154.4, 74.6, 43.3 | 128.4, 63.9, 35.9 | 130.9, 65.6, 37.7 | 130.9, 65.6, 37.7 |

High-frequency energy: mean absolute 4-neighbour Laplacian of luma, cheek box
`(790,570)-(850,650)` and forehead `(560,300)-(700,400)`:

| Tile | cheek HF | forehead HF |
| --- | ---: | ---: |
| UE reference | 5.77 | 9.02 |
| `before` | 1.71 | 2.72 |
| `skin-optics` | 1.47 | 1.85 |
| `micro-normal-prefiltered` = `after` | 2.29 | 3.36 |
| `micro-normal-unfiltered` (raw composite, now mip-filtered) | 2.81 | 4.41 |

Reading (mip era): trilinear filtering removed the pre-mip aliasing and most
of the measured micro-contrast (pre-mip `before` was 5.74/7.78 with the same
box). The skin optics still soften the clay response and the micro-normal
composite restores some detail, but the UE capture keeps more fine detail than
our mip-filtered path exposes (5.77/9.02 vs 2.81/4.41 at best). The
`prefiltered` micro map is now a double filter; the raw composite is the
correct one to promote in a follow-up (not changed in this eye-only round).

## Round 9: shader-fixable vs geometry-limited

### Fixed in the procedural eye pass (`PERSONA_EYE_WGSL` + eye look override)

New `PersonaEyeUniforms` fields (240 -> 272 bytes; defaults byte-reproduce the
old shader): `eyelid_shape: [upper_y, lower_y, upper_arch, lower_arch_ratio]`
(default `[0.62,-0.54,0.24,0.65]`) and
`iris_shape: [rim_darkening_strength, collarette_strength, cornea_specular_gain,
reserved]` (default `[0.0,0.44,1.0,0.0]`).

- **Eyelid aperture calibration.** The shader's upper/lower lid arc and its
  cast-shadow / orbital-AO / corner darkening were authored for an opening
  about twice the actual neutral head opening (`0.62 / -0.54`), so the shadow
  arc sat above the visible eyeball. `print_eye_aperture_envelope` measures the
  head's open-boundary eye loops in eyeball-radius units: upper 0.302, lower
  -0.470, max |x| 0.897, with per-|x| envelopes
  `0.06 -> 0.302/-0.472, 0.18 -> 0.293/-0.468, 0.30 -> 0.273/-0.460,
  0.42 -> 0.244/-0.444, 0.54 -> 0.181/-0.423`; a parabola fit gives
  `[0.302, -0.470, 0.387, 0.42]`. Feeding that through the override moves the
  existing cast shadow onto the visible eye: sclera-like px 1661 -> 914 and the
  sclera mean 135.2,122.0,115.5 -> 124.5,112.3,106.0 with the iris unchanged
  (`eye-lid`).
- **Iris rim + collarette.** `iris Shape.x` multiplies a
  `smoothstep(0.34,1.0,iris_t)` radial darkening; `.y` scales the amber
  collarette mix (0.44 -> 0.15). With the authored limbal ring size (0.775) and
  iris shadow detail (0.9998) and the look-derived iris colour at 0.6x this
  turns the flat mustard ring into a darker brown iris with a graded rim
  (`eye-tone`, 4x ablation board).
- **Cornea highlight.** `iris_shape.z` scales the existing GGX corneal lobes,
  softbox catchlight and environment coat. Gain 0.45 removes the clipped peak
  (734 -> 607, UE 553); the catchlight is still a crisp small dot at the same
  geometric reflection point (around (764,523) in the 1280 frame) and the
  >=350-sum highlight footprint shrinks 1000 -> 75 px (UE 20). This is the
  "eye highlight" gate: the previous highlight was a clipped, over-wide
  emitter, not a missing one.
- **Sclera tone.** Legacy `sclera_tint_rgb [0.71,0.68,0.63]` -> `[0.55,0.47,
  0.42]` (the authored sclera tint `[0.878,0.837,0.817]` makes sclera brighter
  and is not used). The resulting sclera-like mean (115.0,99.0,91.6) is within
  ~2.5/255 of the UE sclera-like mean (115.1,96.5,88.2).
- **Rejected:** full authored eye look (`eye-look-full`: pupil dilation 0.955
  -> near-black pupil, sclera-like 1753 px mean 147.3,133.3,130.2, worse than
  legacy); authored sclera tint; limbus-only (`eye-look-limbus`) was visually
  near-baseline.

The `PersonaEyeLookOverride` struct gained exactly these knobs:
`eyelid_aperture: [f32;4]`, `iris_rim_darkening`, `iris_collarette`,
`cornea_specular_gain` (all existing call sites keep the legacy values).
With the override `None`, eye uniforms are byte-for-byte legacy (tested).

### Geometry-limited (not shader-fixable without different geometry/pose)

- Head eye-aperture boundary loops: closed 52-vertex loops **22.0 x 10.3 mm**
  (viewer right, centre `(0.0312,1.6227,0.1147)` m) and **21.9 x 10.2 mm**
  (viewer left, centre `(-0.0309,1.6228,0.1149)` m); eye centre AABB radius
  0.0133 m, eye-centre distance 60.3 mm (IPD in the neutral bind pose).
- At 1280 the visible sclera-like bounding boxes are UE right 35x33 px / left
  33x34 px vs pre-Round-9 Persona right 87x36 px / left 79x34 px; after the
  shader shading work 585 rather than 1661 sclera-like px remain but the
  **area is still 2.3x UE (585 vs 255)**: the horizontal aperture is wider than
  UE's expression/lid opening (UE's visible sclera bbox is much narrower
  because its lids cover the sides and its lash line darkens the top).
  Narrowing that requires a different blink/expression or lid geometry.
- `eyelashes_lod0_mesh` exists (2,144 verts / 1,722 tris, bounds
  x -0.0509..0.0519, y 1.6126..1.6325, z 0.1087..0.1294 m) but was deliberately
  excluded from the parity 4-submesh set; the look requests a `LongCurl` lash
  groom (melanin 0.3, redness 0.28, roughness 0.25, `enable_grooms:true`) and
  there is **no lash or brow opacity/colour texture among the 97 decoded
  sources**. Brows exist only painted in the head albedo. That is still the
  biggest missing "refined" signal and it is not a shader change.
- The corneal/eye shell mesh was not added (transparent shell not supported by
  the opaque eye pass); no authored `Iris006` texture exists (`T_Gray_Eyes_D` is
  a grey placeholder), so the procedural iris pattern remains an approximation.
- Pinned native assembly: the native `foreplay-editor --persona-source` capture
  uses the same `PersonaEyeGpuPass`, but with the authored eye albedo texture
  blend (`tex_blend > 0`) and no `eye_look` override (uniform defaults). The
  procedural Round 9 changes therefore affect the parity/procedural tiles, not
  the pinned native capture's textured eye path. That capture was not re-run in
  this round; the UE 1280 matched capture is the measuring reference here.

## What was changed (code)

- `crates/foreplay-render/src/persona_skin_eye_gpu.rs`: `PersonaEyeUniforms`
  +`eyelid_shape` (vec4) +`iris_shape` (vec4) (size 272; defaults equal old
  constants); `PERSONA_EYE_WGSL` uses them for the lid arc constants, iris
  radial rim darkening, collarette strength, and corneal/environment specular
  gain. New unit test `eye_shape_uniform_defaults_match_the_legacy_shading`.
- `crates/foreplay-render/src/persona_gpu.rs`: `PersonaEyeLookOverride` new
  fields + apply them to the eye uniforms; the pre-existing
  `eye_look_override_changes_eye_pass_and_default_keeps_legacy_values` test
  updated; new test `eye_refined_shading_override_changes_procedural_eye_pass`
  renders an eye sphere with legacy, refined and aperture-only overrides and
  asserts all differ (proves the new fields reach the shader).
  (`eye_look` itself / `PersonaEyeLookOverride` were added in Round 8.)
- `crates/foreplay-render/examples/persona_face_refinement.rs`: adds
  `eye-tone`, `eye-lid`, `eye-refined` tiles; `iris_rgb` is now per request
  (refined = look-derived * 0.6); prints the measured aperture envelope and
  eye-band statistics; writes the Round 9 boards below.
- `crates/foreplay-render/src/unified_pipeline.rs`: one-line explicit
  `Result<UnifiedGpuCommandTiming, RenderHardwareError>` annotation to unblock
  a type-inference compile error introduced by a concurrent edit (not part of
  the eye change).

## Boards (all under `port_mounts/persona-mc-tina-visual-board/face-refinement/`)

Round 9:

| File | Size | SHA-256 |
| --- | ---: | --- |
| `face-refinement-eye-highlight-board.png` (1920x640: UE \| after-face + legacy eye \| eye-refined) | 586,339 | `e293a42a69cd0a7ac25a4d8295a34963670059ba26b5fc3205bb8ddb5ce049b7` |
| `face-refinement-eye-highlight-ablation-board.png` (2560x640: after \| eye-lid \| eye-tone \| eye-refined) | 687,823 | `6864bcc0821725754c607bfe30ab5bda98e080f50b0c684c66bb09a3e505d3a1` |
| `face-refinement-eye-highlight-crops-ue-before-after.png` (1680x150: both eyes, UE \| after \| eye-refined at 1280) | 317,058 | `4d8a18c18c298ebf7ea452f1fe16a3b047c71358ce2d06bcf97fff6556979c2f` |
| `face-refinement-eye-highlight-zoom-ue-before-after.png` (2160x520: right eye 4x, UE \| after \| eye-refined) | 1,015,184 | `b6a7cfd608a52ead514b00bb754cf706f5964c5a01fae03639dd4c37cdb67a7f` |
| `face-refinement-eye-highlight-zoom-ablation.png` (2880x520: right eye 4x, after \| eye-lid \| eye-tone \| eye-refined) | 1,249,595 | `3fa9e3f792704c57457237d27b30d08576403eee4a3e0b1444e0f7e3aa6e5a21` |
| `face-refinement-eye-refined.png` (1280x1280, recommended eye tile) | 655,326 | `5fd5b03b9e40da707a816574e6daa08dc5e5868c12dd390ae16d3b270140371a` |
| `face-refinement-eye-tone.png` / `face-refinement-eye-lid.png` | 655,802 / 655,580 | `95a1a9de…` / `229c3415…` |

Face tiles re-rendered through mips (new hashes):

| File | Size | SHA-256 |
| --- | ---: | --- |
| `face-refinement-before.png` | 614,259 | `e0f35a8dae9d12834e2bf4173887278cb038228355b173b674b2e2485d2fd6d2` |
| `face-refinement-after.png` | 655,949 | `98a2045d517992f98c64840de0925ea9df55ecfe28d08e3f1946d07e887c4c34` |
| `face-refinement-ue-before-after-board.png` (UE \| before \| after) | 575,808 | `f664ba89923315f0e0b6a7c04ee10ab2387ffa63b03f89194a53ca2ae2b68617` |
| `face-refinement-stages-board.png` | 667,946 | `df1e1f617c54249be77bb0f934ceaf6b70f32681772ff0224cbef5e7ad4d745a` |
| `face-refinement-micro-detail-board.png` | 681,992 | `9d463335c48bfde49e7ec737f1e57e8a72564c18c730654287e994a0b212cb02` |
| `face-refinement-eyelid-board.png` | 667,459 | `5de88f93d031cfdb616e4e3ba84ad634b64fc5d2aafe6a7eb84c25917de9c5dd` |
| `face-refinement-crop-{eyes,cheek,mouth}-ue-before-after.png` | 445,783 / 336,958 / 252,313 | `1d06e435…` / `c74db8c4…` / `d41b4e8d…` |

Per-pixel diffs (1280 tiles, changed = sum |RGB delta| > 6) from the mip-era
run:

| comparison | changed px | mean |delta| on changed | max |
| --- | ---: | ---: | ---: |
| `before` vs pre-mip verified parity tile | 65,335 (3.988 %) | 3.171 | 37 |
| before -> skin-optics | 180,534 (11.02 %) | 3.237 | 61 |
| before -> micro-normal-prefiltered (= after) | 205,557 (12.55 %) | 3.560 | 62 |
| before -> micro-normal-unfiltered (raw composite) | 210,517 (12.85 %) | 3.644 | 64 |
| before -> eye-look-full (old rejected full override) | 184,750 (11.28 %) | 3.720 | 131 |
| before -> eye-refined | 209,942 (12.81 %) | 4.279 | 130 |

Eye-band-only diffs (box `x 380..900, y 490..600`, 57,200 px):

| comparison | changed px | mean |delta| | max |
| --- | ---: | ---: | ---: |
| after -> eye-lid | 3,456 | 28.08 | 119 |
| after -> eye-tone | 4,380 | 21.89 | 69 |
| after -> eye-refined | 4,385 | 38.01 | 130 |

## Still open

1. The 2.3x residual sclera area and wider horizontal lid opening are geometry /
   expression. Compare at the reference's lid pose or supply a narrower
   aperture; a shader cannot close the opening.
2. Lashes/brows/hair and their opacity/colour maps are missing from the
   sources; `eyelashes_lod0_mesh` cannot be alpha-cut out without them.
3. No authored face SRMF/Cavity (runtime-synthesised) — roughness/cavity/flush
   remain a scalar prior on the head.
4. No authored `Iris006` texture — procedural iris remains an approximation.
5. Mip filtering lowered our fine skin detail (HF 1.71/2.72 before) vs UE
   (5.77/9.02); the raw composed micro normal reaches 2.81/4.41 and should
   replace the stale prefiltered `after` by a follow-up (eye-only round did not
   change the skin recommendation).
6. The pinned native capture's textured eye path (`tex_blend>0`) and the
   native source path do not set `eye_look`; whether the look JSON's eye
   parameters should be wired there is a separate decision (the look's
   authored dilation still does not match the procedural radial mapping).

## Verify

```sh
cargo run --locked -p foreplay-render --example persona_face_refinement -- \
  port_mounts/persona-mc-tina-visual-board/face-refinement

cargo test -p foreplay-render --lib persona_gpu::tests -- --test-threads=1
# 18 passed; 0 failed (incl. eye_look_override..., eye_refined_shading_override...,
# wgsl_entrypoints_and_wgpu_naga_validation)
cargo test -p foreplay-render --lib persona_skin_eye_gpu::tests -- --test-threads=1
# 6 passed; 0 failed (incl. eye_shape_uniform_defaults_match_the_legacy_shading)
cargo test -p foreplay-render --lib material_mips  # 1 passed
```

The example run prints the measured aperture envelope, the eye-band table
above, and the per-tile diffs. Rendering used the Apple M5 Metal adapter
(hardware accelerated). No final parity is claimed.

## Round 10 — eye-band gate v2 + opaque lash-mesh trial (2026-12-20)

Code changed: `crates/foreplay-render/examples/persona_face_refinement.rs`
only (no library shader change). Default output directory unchanged; old
tile hashes reproduced byte-for-byte.

### Why a v2 gate

The Round-9 aggregate `eye-band` sclera-like count (585 vs 255) is
shadow-confounded. A CPU re-measure split the same mask
(`max > 100`, `max − min < 45`, ROI x380..900 y490..600) into 4-connected
components and by eye. The UE capture only has the viewer-right (lit) eye in
that mask: 244 px, 19×24 bbox (785..803, 576..599); its viewer-left eye is in
shadow (0 px). `eye-refined` = 346 px lit (242+104) + 234 px shadow (213+21),
so the aggregate 2.3× is mostly the shadow eye; the lit eye is 1.42×. The two
tiles are also vertically offset ~46 px at 1280 (eye rows 569..603 vs
523..557): eye numbers are per-region statistics, never pixelwise parity.

### Gate v2 (printed after the old `eye-band` line)

- `eye-band-v2 {label}: lit-right ... shadow-left ... lid-strip ...`
- lit-right = viewer-right (`x >= 640`) mask pixels; shadow-left = `x < 640`.
  `n` counts all sclera-like pixels on that side; `comps=[Npx WxH@(x0,y0)-(x1,y1); ...]`
  lists 4-connected components with ≥8 px, sorted by size.
- `lid-strip` = the 6 rows immediately above the top sclera-like row of the
  lit side, over that side's full sclera-like x span: Rec.709 mean luma and
  fraction below 60.

Measured (1280 tile):

| tile | lit-right n (comps) | shadow-left n (comps) | lid-strip mean / frac<60 | old aggregate |
| --- | ---: | ---: | ---: | ---: |
| UE reference | 249 (244, 19×24) | 6 (none ≥8) | 11.4 / 1.00 | 255 |
| after (face Round 8, legacy eye) | 939 (618+316) | 722 (390+327) | 42.9 / 0.71 | 1,661 |
| eye-refined | 350 (242+104) | 235 (213+21) | 32.4 / 0.84 | 585 |
| eye-refined-lashes | 347 (242+104) | 234 (213+21) | **17.2 / 0.96** | 581 |

Proposed gates from the research note (§5): lit-eye ≤ 300; shadow-eye ≤ 40;
lid-strip mean ≤ 20 and frac<60 ≥ 0.95.

### Opaque lash-mesh trial — the numeric lid gate passes, the look is NO-GO

`eyelashes_lod0_mesh` was already built by the example and printed as an
omitted part. Round 10 submits it as its own submesh through the existing
hair/eyelash path (`is_hair_or_eyelash: true`; no albedo/normal/SRMF texture;
constant linear keratin tint `[0.060,0.035,0.022,1]`). No texture or shader was
invented. New tile: `face-refinement-eye-refined-lashes.png`; the only change
from `eye-refined` is the lash submesh.

Results:

- lid-strip mean 32.4 → **17.2** (target ≤ 20) and frac<60 0.84 → **0.96**
  (target ≥ 0.95): **pass**.
- lit-eye sclera-like 350 → 347: **fails** the ≤ 300 gate; shadow 235 → 234
  fails ≤ 40 (the lash surface does not change the sclera area).
- The 4× crop shows the authored lash mesh is an opaque polygon/card set:
  chunky dark blocks around both lids that cover the corneal catchlight at
  (764,523) — pixel sum 607 → 28, band peak 607 → 365. The apparent "peak
  ≤ 580" pass is therefore occlusion, not an improvement.
- 14,102 eye-band pixels (sum RGB delta > 6) change between eye-refined and
  eye-refined-lashes (16,704 whole-image, bbox 401,497–839,652).

Verdict: gate v2 is now the per-eye diagnostic, and the lash omission is
confirmed. The opaque lash mesh is a **diagnostic only, not promoted to the
recommended tile**. Next is S12's fallback: own generated lash strands (or a
procedural coverage derived from the lash UVs) from the lid-margin loops,
then re-run the same gates.

New artifacts (ignored `port_mounts/persona-mc-tina-visual-board/face-refinement/`):

| file | bytes | sha-256 |
| --- | ---: | --- |
| `face-refinement-eye-refined-lashes.png` | 652,800 | `d87e5d3ed2e3d31d9291ded96a603de71ab91af496c0597298660c57b5b26aed` |
| `face-refinement-eye-v2-board.png` (UE \| eye-refined \| eye-refined-lashes, 1920×640) | 585,907 | `2af47dc4a259ff974a24de50d5d77eb43eade288fe480dd7cd850c86525425b8` |
| `face-refinement-eye-v2-zoom.png` (viewer-right eye 4×, 2160×520) | 995,419 | `00ae7a0e631648e453b4a521c35ca63e65a4154b90d52a0afcac6784b92e7b8c` |
| `face-refinement-eye-v2-crops.png` (both eyes 1:1, 1680×150) | 314,512 | `982a903ebf0f536b1c3106052c16eac55d5a1c35ba83ca8fa77da3ba7afae5f4` |

Full stdout of this run (including every `eye-band-v2` line):
`face-refinement-round10-run.log` in the same ignored directory.

Old hashes reproduced (e.g. `face-refinement-eye-refined.png`
`5fd5b03b…140371a`, `after` `98a2045d…5ecb`, eye-highlight board
`e293a42a…049b7`).

```sh
cargo test --locked -p foreplay-render --example persona_face_refinement
# 3 passed: classifier thresholds; per-eye components/bbox/lid-strip;
#            opaque lash submesh has no texture binding
cargo run --locked -p foreplay-render --example persona_face_refinement -- \
  port_mounts/persona-mc-tina-visual-board/face-refinement
# prints eye-band-v2 ... lines; writes face-refinement-eye-v2-*.png
```

## Round 11 — owned procedural lash strands from the lid-margin loops (2026-12-20)

Code changed: `crates/foreplay-render/examples/persona_face_refinement.rs`
only (no library shader change). The Round-10 opaque card trial
(`eye-refined-lashes`) is kept as a diagnostic; the new recommended lash
candidate is `eye-refined-strands`. No authored lash mesh or texture is used
by it.

### Generator

`generate_lash_strands` (deterministic SplitMix64, seed
`0x5EED_1A54_0000_0001`) reads only the neutral head's 52-vertex eye-aperture
boundary loops and the eye meshes:

- The head has 8 open boundary loops; the 52-vertex eye loops appear twice per
  side (104 points per side). A monotone x→y profile is taken from the upper
  (max y) and lower (min y) loop points.
- 260 upper + 80 lower strands per eye = 680 strands. Each is a 5-segment
  tapered ribbon (12 verts / 30 indices): 8,160 verts / 6,800 tris. Bounds
  x −0.04213..0.04283, y 1.61622..1.63442, z 0.11853..0.12668 m.
- Roots sit on the frontmost aperture-loop z (`rim_z`), because the loop z
  spans 0.10949..0.11856 and the lid skin above the eye is z≈0.1180..0.1215
  in the first 7 mm above the eye centre. A first mostly-up strand was
  completely buried (only 4 pixels changed, v2 numbers identical). The working
  parameterisation leaves the rim forward (+z) first and then curls up/down:
  `dir=(fan*0.36, 0.28, 1.0)` + `curl=(0, 0.72, 0.22)` upper;
  `dir=(fan*0.28, -0.28, 1.0)` + `curl=(0, -0.55, 0.16)` lower.
- Per-strand jitter covers x, z, length, fan and width; root width is
  0.62 mm upper / 0.34 mm lower, tapering to 0.04 mm with a slow `s^1.4`
  taper. Tint `LASH_STRAND_TINT = [0.040, 0.023, 0.015, 1]` (the Round-10
  opaque-card tint is unchanged so that tile is byte-identical).
- UVs are `u = across, v = along` so the existing hair path's bitangent
  tangent follows the strand. No texture is bound; `lash_strand_submesh` is
  `is_hair_or_eyelash: true` and uses `fs_persona_mesh_hair`.

### Results through the eye-band-v2 gates (1280)

| tile | lit-right sclera-like | shadow-left sclera-like | lid-strip mean / frac<60 | old aggregate |
| --- | ---: | ---: | ---: | ---: |
| UE reference | 249 | 6 | 11.4 / 1.00 | 255 |
| eye-refined (baseline, preserved) | 350 | 235 | 32.4 / 0.84 | 585 |
| eye-refined-strands | 350 | 233 | **17.3 / 0.99** | 583 |

- lid-strip gates **pass**: mean 32.4 → 17.3 (target ≤20), frac<60 0.84 →
  0.99 (target ≥0.95).
- the lit-eye sclera gate **fails** (350, target ≤300) and shadow-eye ≤40
  fails (233): lashes sit above the sclera opening and do not narrow it.
- catchlight preserved: band peak 607 at (764,523) in both eye-refined and
  eye-refined-strands (the opaque card tile had 607 → 365 and 607 → 28 at
  that pixel). Aggregate sclera-like 585 → 583; band mean RGB 40.5 → 39.4.
- eye-refined → eye-refined-strands: 6,485 whole-image changed pixels
  (sum RGB delta >6), 5,700 in the eye band, mean |d| 20.9 on changed, max
  253; bbox (404,490)-(804,637). `before` → strands: 212,280 changed
  (12.96 %), mean 4.772, max 136.
- Visual: reads as a dense upper + lower lash line with the catchlight
  intact. Residual: the 4× zoom shows a heavy dark band with no-AA jagged
  edges; it is not final parity, needs a human art pass (thinner taper /
  fewer roots / soft coverage) and brows are still only painted.

New artifacts (ignored `port_mounts/persona-mc-tina-visual-board/face-refinement/`):

| file | bytes | sha-256 |
| --- | ---: | --- |
| `face-refinement-eye-refined-strands.png` | 658,614 | `2c395492b89304dee3c9134500de90f78a64c564e740db664315fdd75164ae0c` |
| `face-refinement-eye-strands-board.png` (UE \| eye-refined \| eye-refined-strands) | 586,460 | `dd5926a10385bf94b58426cf66e9ab3ce63d63ecc4a72bc96aaa51c31a7edb3a` |
| `face-refinement-eye-strands-zoom.png` (viewer-right 4×) | 1,029,544 | `57fcd2ed0b90986442db26bd8ed7dd586383502b36dde16fdb74be39149a27d5` |
| `face-refinement-eye-strands-crops.png` (both eyes 1:1) | 320,602 | `4757ed6bd78d9ad2c1cb41deba36a9831bd9733f192fe6e59c82d1329f5d9fd8` |

Final stdout: `face-refinement-round11-run.log` (same ignored directory).
Preserved hashes: `eye-refined.png` `5fd5b03b…140371a`, `after`
`98a2045d…5ecb`, `eye-refined-lashes.png` `d87e5d3e…b5b26aed`, eye-highlight
board `e293a42a…049b7`.

```sh
cargo test --locked -p foreplay-render --example persona_face_refinement
# 5 passed: classifier thresholds; eye_band_v2 synthetic components/lid-strip;
#   opaque lash submesh no-texture; procedural strand determinism/bounds/taper;
#   SplitMix64 unit interval
cargo run --locked -p foreplay-render --example persona_face_refinement -- \
  port_mounts/persona-mc-tina-visual-board/face-refinement
```

S8 normal-variance roughness was not applied in this round (left as the next
low-risk quick win; no library shader changed).

## Round 12 — S8 variance roughness, soft lash art pass, socket AO (2026-12-20)

Code changed: `crates/foreplay-render/src/persona_gpu.rs`,
`crates/foreplay-render/src/persona_skin_eye_gpu.rs`, and
`crates/foreplay-render/examples/persona_face_refinement.rs`.
All new switches default **off / 0**, so `eye-refined` and all older tiles
stay byte-identical (see hashes below).

### S8 — micro-normal variance → roughness (opt-in)

- `PersonaGpuFrameDispatch::micro_normal_variance: bool` (default `false`)
  feeds `PersonaMeshFrameUniforms::micro_normal_controls =
  [enabled, gain, 0, 0]` (new trailing `vec4<f32>` in the WGSL struct).
- `fs_persona_mesh` uses the sampled normal map as an unnormalised
  box-filtered normal: `var = clamp(1 − dot(map_raw, map_raw), 0, 0.25)`,
  multiplied by the toggle/gain. A linear change of d over a pixel is d²/12;
  this is the sampled-mip version of the P2 probe (mean |E[n]|² loss).
- `roughness_with_normal_variance(r, v) = sqrt(sqrt(r⁴ + v))` (GGX α = r²;
  α_eff = sqrt(α² + v)). Applied to both `rough_base` and `rough_oil`.
  A first screen-space `dpdx/dpdy` version was too small (max Δ3/765) and was
  replaced by the sampled normal length, which is the quantity the mip chain
  actually loses. Gain is 1.0; no arbitrary tuning.
- Isolated tile `eye-refined-s8` (eye-refined + S8, same prefiltered normal):
  v2 gates unchanged (lit 350, shadow 235, lid 32.4 / 0.84), catchlight 607,
  HF 2.29→**2.25** cheek and 3.36→**3.35** forehead. Eye-refined→s8:
  109 px changed (sum RGB >6), max 12, mean 2.58 on changed. **Wiring is
  validated by a render test; the visible effect at this camera is small**
  (the sampled mip's variance is much smaller than the mip-7 9.5 % ceiling
  from the probe). No gate claim for S8.

### Lash art pass — soft style, no change to the Round-11 baseline

`LashStrandStyle` now parameterises the generator; `LASH_STYLE_ROUND11` keeps
the exact previous arithmetic and hash (`eye-refined-strands.png`
`2c395492…` restored). `LASH_STYLE_SOFT`:

- 170 upper + 48 lower per eye (was 260 + 80), root width 0.34 mm / 0.20 mm
  (was 0.62 / 0.34), tip 0.03 mm, taper power 1.2 (was 1.4);
- lengths 5.2 mm / 1.8 mm, wider length jitter
  (upper 0.62 + 0.58·r, lower 0.60 + 0.65·r) for a feathered tip edge;
- lighter keratin tint `LASH_SOFT_TINT = [0.075, 0.045, 0.030, 1]`
  (Round-11 tint `[0.040, 0.023, 0.015, 1]`);
- 5,232 verts / 4,360 tris, bounds x −0.04174..0.04228, y 1.61635..1.63366,
  z 0.11854..0.12559 m. Same aperture-loop roots / forward-first direction.

Result `eye-refined-soft-strands` (vs eye-refined): lid-strip **32.4 → 26.5**,
frac<60 **0.84 → 0.96**; lit 350 / shadow 235 unchanged; aggregate 585;
catchlight 607; HF 2.29 / 3.36. The frac<60 gate passes, the mean ≤20 gate
does **not** (Round-11's heavier style was 17.3 / 0.99); this is the intended
lighter/thinner trade-off and an art-pass candidate, not a gate win.

### Round-12 combined candidate `eye-refined-v12`

soft strands + S8 + the **raw** composed 4K micro normal (the documented
Round-9 follow-up to the stale prefiltered `after`):

lid-strip 26.6 / 0.96; lit 350; shadow 235; aggregate 585; catchlight 607
(764,523); HF **2.60 / 4.38** vs eye-refined 2.29 / 3.36. `before` → v12:
209,182 changed (12.77 %), mean 4.502, max 130.

### Socket AO experiment (partial — lit-eye gate now passes, shadow does not)

`PersonaEyeLookOverride.socket_ao: f32` (new, default 0 = legacy) is passed
as the previously reserved `iris_shape.w`. In `PERSONA_EYE_WGSL` it adds an
extra `upper_ao * corner_ao` factor on the existing eye shadow curves
(`socket_ao_extra = mix(1, upper_ao*corner_ao, clamp(w,0,1))`). This is an
analytic socket-AO gain, not geometric SSAO.

| tile | lit-right | shadow-left | lid mean / frac<60 | catchlight peak | HF cheek / forehead |
| --- | ---: | ---: | ---: | ---: | ---: |
| eye-refined (default, unchanged) | 350 | 235 | 32.4 / 0.84 | 607 | 2.29 / 3.36 |
| eye-refined-s8 | 350 | 235 | 32.4 / 0.84 | 607 | 2.25 / 3.35 |
| eye-refined-soft-strands | 350 | 235 | 26.5 / 0.96 | 607 | 2.29 / 3.36 |
| eye-refined-v12 | 350 | 235 | 26.6 / 0.96 | 607 | 2.60 / 4.38 |
| **eye-refined-v12-socket** (socket_ao 0.9) | **298** | **196** | 25.6 / 0.97 | 606 | 2.60 / 4.38 |
| UE reference | 249 | 6 | 11.4 / 1.00 | 553 | 5.79 / 9.24 |

- socket_ao 0.35 → lit 331 / shadow 219; 0.80 → 302 / 200; 0.85 → 301 / 199;
  0.90 → **298 / 196**. The lit-eye ≤300 gate passes only at 0.90; the
  shadow-eye ≤40 gate is still far off (196). aggregate sclera-like 585→494,
  band mean RGB 40.3→40.0; v12→socket: 1,579 px >6, mean 9.3, max 65.
- HF numbers use the example's own `box_hf` (0.2126/0.7152/0.0722 luma,
  mean |4-neighbour Laplacian|, half-open boxes): UE 5.79 / 9.24 (the
  earlier external script printed 5.77 / 9.02 — same metric, small box
  convention difference); after 2.29 / 3.36; our numbers are comparable
  across tiles.
- no parity vector claims: shadow-eye, brows, geometry-led lid opening and
  art review remain open. socket_ao 0.9 is a diagnostic gain, not a
  calibrated UE look value.

New artifacts (ignored `.../face-refinement/`):

| file | bytes | sha-256 |
| --- | ---: | --- |
| `face-refinement-eye-refined-s8.png` | 655,110 | `f795981e84a4afa2abe78cb6c72ab64eae1237b09941bb3ce86a212c2e2bc707` |
| `face-refinement-eye-refined-soft-strands.png` | 658,678 | `8d247e3ff41b8f8255aa533fe33ae156d5a0710d38561ef5e6c11b8533c59155` |
| `face-refinement-eye-refined-v12.png` | 694,510 | `666049c46938c31c8356c294e20ade687889b51f653ac2d672271e8120cdcd41` |
| `face-refinement-eye-refined-v12-socket.png` | 694,336 | `4d88a4aceeda221fd44dd5b50b996fa462066618939534d52fcabb0566846cff` |
| `face-refinement-eye-v12-board.png` (UE \| eye-refined \| v12) | 589,524 | `023460dd4dbb72a3d6bdb77aa76bfb0f82706e9dcf6a89c10850a011c42375af` |
| `face-refinement-eye-v12-zoom.png` | 1,040,074 | `7bb729d15735b45d6e5c42132e2560798fcc6a9124b9199d476155ca777a5ef6` |
| `face-refinement-eye-v12-crops.png` | 322,919 | `30be2b3acc797affd3de47f299ff968b6f4f6a85a5ee71b4f4291808152596e9` |
| `face-refinement-eye-v12-socket-board.png` (UE \| refined \| v12 \| v12-socket) | 763,799 | `1ebe18825d7e1c81182dafdd6c62b52d8d0713638d20646292d8ce3c65abaddb` |
| `face-refinement-eye-v12-socket-zoom.png` | 1,378,535 | `e89a2f50b0f5b7eaef7057bcd1134bc5212fac1ab4e8e35b2f38cce3c0c1641d` |
| `face-refinement-eye-v12-socket-crops.png` | 419,232 | `2edcd88059105a36e21de695d4021b1c37cb1fd1b00c2bef264d86dd76b3e3e4` |

Preserved hashes: `eye-refined.png` `5fd5b03b…140371a`,
`eye-refined-strands.png` `2c395492…64ae0c`, `eye-refined-lashes.png`
`d87e5d3e…b5b26aed`, `after.png` `98a2045d…5ecb`, eye-highlight board
`e293a42a…049b7`. Final stdout: `face-refinement-round12-run.log`.

```sh
cargo test --locked -p foreplay-render --example persona_face_refinement
# 6 passed (+ soft style deterministic/fewer/thinner/lighter test)
cargo test --locked -p foreplay-render --lib micro_normal_variance
# 1 passed (render toggle changes output; default false)
cargo test --locked -p foreplay-render --lib eye_shape_uniform_defaults
cargo test --locked -p foreplay-render --lib eye_look_override_changes_eye_pass
cargo test --locked -p foreplay-render --lib eye_refined_shading_override_changes
cargo test --locked -p foreplay-render --lib wgsl_entrypoints_and_wgpu_naga_validation
```

## Round 13 — owned procedural brow layer (2026-12-20)

The geometric brow band above each eye was sampled from the 4K head albedo:
luma is 118–131 across the band with no dark brow cluster (the only 0-luma
vertices are the lid-margin UV holes ~3 mm above the eye centre). So the
"brows are already painted" assumption did not hold in this build; Round 13
adds the brow shape and pigment as owned procedural geometry.

### Generator (`generate_brow_strands`)

- Brow band = an arched strip above the eye bounds: centreline
  `center.y + 0.0085 + 0.0028 * (1 − u²)` with `u = (x − center.x)·side / 0.0155`,
  half-thickness 0.0016 m. Candidate front-facing triangles (`normal.z ≥ 0.25`,
  `z > 0.05`) are sampled area-weighted with a uniform barycentric point and
  rejected unless inside the band.
- 260 strands per brow (520 total), length 4.2 mm × (0.60–1.25 random), root
  width 0.18 mm → tip 0.022 mm, taper 1.2, tint `[0.043, 0.026, 0.016, 1]`.
  Direction is a per-side brow-flow field (inner more upright, tail fans
  outward) projected into the local tangent plane plus a normal lift of
  ~0.32; each ribbon is placed 0.12 mm above the root and curls along the
  sampled head normal (`append_lash_ribbon` now takes a ribbon normal).
  6,240 verts / 5,200 tris; 5 segments per fibre; deterministic SplitMix64
  seed `0x0B20_0013_5EED_0001`.
- Stats: 520 strands from 1,700 attempts; bounds x −0.05069..0.05070,
  y 1.63068..1.63866, z 0.11547..0.12912 m.
- **No-pierce proxy:** clearance is measured from the sampled skin point along
  its normal. Min **+0.0154 mm**, mean **+0.8717 mm**; every ribbon vertex is
  across the local tangent plane. A unit test checks determinism, counts,
  finite/indexed geometry, positive min clearance, roots in the band, and the
  hair submesh (no texture). Full surface-interpenetration BVH is not claimed.
- A brow submesh is appended only when `brows: true` (`brow_submesh`, same
  untextured fiber path). Legacy tiles do not get brows.

### Brow-band metrics (1280 tile, luma 0.2126/0.7152/0.0722)

Boxes: lit-right (690,465)-(820,515), shadow-left (440,465)-(570,515);
columns are mean luma / frac<60.

| tile | lit-right | shadow-left | lit/shadow sclera-like | lid strip | catchlight | HF cheek / forehead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| UE reference | 73.5 / .340 | 20.9 / 1.000 | 249 / 6 | 11.4 / 1.00 | 553 | 5.79 / 9.24 |
| eye-refined | 34.6 / .762 | 8.4 / .976 | 350 / 235 | 32.4 / .84 | 607 | 2.29 / 3.36 |
| eye-refined-v12 | 34.1 / .788 | 8.8 / .988 | 350 / 235 | 26.6 / .96 | 607 | 2.60 / 4.38 |
| eye-refined-v12-socket | 34.1 / .788 | 8.8 / .988 | **298 / 196** | 25.6 / .97 | 606 | 2.60 / 4.38 |
| **eye-refined-v12-brows** | **30.6 / .797** | 9.2 / .996 | 350 / 235 | 26.6 / .96 | 607 | 2.60 / 4.38 |
| **eye-refined-v13** (socket + brows) | **30.6 / .797** | 9.2 / .996 | **298 / 196** | **25.6 / .97** | 606 | 2.60 / 4.38 |

The UE row samples the same fixed 1280 boxes on the differently-framed UE
image, so it is context only (not a matched parallax gate).

- v12 → v12-brows / v12-socket → v13: lit brow band mean **34.1→30.6
  (−10.3 %)**, frac<60 .788→.797; 3,129 px differ >6 (mean 24.3 on changed
  lit-right; max 178), bounding boxes lit x 677..832 / y 475..541 and
  shadow x 425..566 / y 473..604 (the latter includes brow shadow on the lid
  and outer eye). That is 970/6500 = 14.9 % of the lit box and 1360/6500 =
  20.9 % of the shadow box changed >6. The shadow-left box is already near black: mean ticks
  +0.4 from strand sheen (8.8→9.2) while frac<60 still deepens .988→.996.
- Brow changes do **not** move the eye gates: v13 = 298 lit / 196 shadow,
  lid 25.6 / .97, catchlight 606, HF identical to v12-socket. Eye-band-v2
  rows for v12-brows = v12; for v13 = v12-socket.
- Remaining: full-shadow eye (196 vs target ≤40), lid-strip mean (25.6 vs
  ≤20 with soft lashes) and the parity gap in brow tint/shape vs UE (UE band
  mean 73.5 / .340) are open. No parity claim.

New artifacts / hashes (ignored `.../face-refinement/`):

| file | bytes | sha-256 |
| --- | ---: | --- |
| `face-refinement-eye-refined-v12-brows.png` | 699,937 | `e4d5db18660a08966ea79fc950a4c298619f0564b977fb4e8a1824f9554625f0` |
| `face-refinement-eye-refined-v13.png` | 699,763 | `42e53d4ca86eb109a3a4febd658cf136662a68b8ff7916eb4bb5c1541e1d804f` |
| `face-refinement-eye-v13-board.png` (UE \| eye-refined \| v12-socket \| v13) | 764,764 | `4d455fbc29a28d0c1f54f4ab70038a3cb6d0e0817093e392dea96ad2a02d75b8` |
| `face-refinement-eye-v13-zoom.png` | 1,399,125 | `6f5a89bfc0aa53975c162f45bb50e80acfe6cf2d1c63c6586f653a458ca8c15e` |
| `face-refinement-eye-v13-crops.png` | 425,259 | `397de7880bc68c487bf5ccf33af639477a647fa719ce8275be404e6232488790` |

Preserved hashes: eye-refined `5fd5b03b…`, eye-refined-strands `2c395492…`,
v12 `666049c4…`, v12-socket `4d88a4ac…`. Final log:
`face-refinement-round13-run.log`.

```sh
cargo test --locked -p foreplay-render --example persona_face_refinement
# 7 passed (+ procedural brow strands deterministic/in-band/no-pierce test)
```

## Round 14 — real key-shadow-map occlusion for the eye pass (2026-12-21)

Goal: attack shadow-left sclera (196 vs ≤40 in v13) using actual lighting
occlusion, not another gain. `eye-refined-v14` = v13 + `shadow_occlusion: 1.0`.
All round-13 defaults remain opt-in and byte-identical (hashes below).

### What changed

- `PersonaEyeUniforms` 272 → **368 bytes**: added `shadow_view_proj: mat4x4`,
  `shadow_params: [inv_res, world_texel, normal_offset, depth_bias]` (the same
  values the mesh shader uses) and `shadow_strength = [0, 0, 0, 0]` by default.
  `PersonaEyeLookOverride.shadow_occlusion: f32` (default `0.0`) → the eye
  uniform's `shadow_strength.x`.
- The procedural eye pass bind group now binds the scene's real **2048²
  Depth32Float key shadow map** and its comparison sampler at bindings 3/4
  (layout gained `texture_depth_2d` + `sampler_comparison`). The shadow map
  texture view is created before the submesh loop so both the mesh and eye
  passes see the same view. `create_bind_group_with_shadow(…, &shadow_view,
  &shadow_sampler)` is the new entry point; the old `create_bind_group` binds a
  1×1 depth fallback + comparison sampler, so callers that leave
  `shadow_strength == 0` keep working unchanged.
- `PERSONA_EYE_WGSL`: `sample_eye_key_shadow_pcf` is the same normal-offset /
  depth-bias 16-tap Poisson PCF as the skin shader, applied in the eye pass
  with `world_pos`, the eye mesh normal and the actual `light_dir` (from
  `u_eye.light_dir_intensity`, i.e. the scene key direction).
  * Visibility multiplies sclera direct irradiance and iris diffuse key.
  * `eye_shadow_ao = mix(1, visibility, 0.35)` also attenuates the eye ambient
    by up to 35 % in blocked areas (socket ambient-occlusion coupling).
  * `shadow_strength.x == 0` returns 1 and skips the sample entirely → all
    previous tiles are hash-identical.
  * **Specular is deliberately not multiplied by visibility**: the first
    attempt did so and lost the catchlight (peak 606/765@764,523 → 350/765 at
    a different coordinate); the shadow map includes the eyeball and is too
    coarse for the corneal dome. With specular left unshadowed the catchlight
    is 606/765@(764,523), unchanged from v13.

### v14 metrics (1280 tile, same eye-band-v2 boxes/gates)

| tile | lit-right | shadow-left | lid-strip mean / frac<60 | catchlight peak | HF cheek/forehead |
| --- | ---: | ---: | ---: | ---: | ---: |
| eye-refined-v13 | 298 | 196 | 25.6 / .97 | 606 | 2.60 / 4.38 |
| **eye-refined-v14** | **215** | **36** | 25.3 / .96 | **606** | 2.60 / 4.38 |
| UE reference | 249 | 6 | 11.4 / 1.00 | 553 | 5.79 / 9.24 |

- **Shadow-eye gate now passes: 196 → 36 (≤40). Lit-right remains under the
  ≤300 gate and improves 298 → 215. Lid strip mean 25.6 → 25.3 (still fails
  ≤20; frac<60 .96 still passes); catchlight 606 preserved; HF unchanged.**
  Sclera bbox mean luma: lit 65.6→57.6, shadow 67.8→26.7. aggregate 494→251,
  band mean RGB 40.0→39.1. v13→v14: 1,846 px >6 (max 297; 1,101 left / 745
  right), bbox x 464..800, y 522..557; before→v14 210,199 changed (12.83 %),
  mean 4.869, max 165. Brow-band and HF metrics unchanged.
- Note lit-right moving 298→215 is the same actual shadow map also darkening
  lash/brow-occluded sclera, not a gate regression. Shadow 36 is one pixel
  below its ≤40 gate — no parity claim; this is a bounded occlusion path, not
  UE-matched shadows.
- Remaining: lid-strip mean (25.3 vs ≤20) and brow/tint + lid geometry art;
  shadow map is 2048² single key light (no screen-space or multi-light AO).

New artifacts / hashes (ignored `.../face-refinement/`):

| file | bytes | sha-256 |
| --- | ---: | --- |
| `face-refinement-eye-refined-v14.png` | 699,515 | `1719bed2d7da8d3194431777e4bcebc7fb09b30c55ace6477f2af584cc18e240` |
| `face-refinement-eye-v14-board.png` (UE \| eye-refined \| v13 \| v14) | 765,669 | `fecbe431150a252921c6760a6c870bf419a3bb3bb9e9138376ff30519cce1b24` |
| `face-refinement-eye-v14-zoom.png` | 1,419,411 | `bd66e6c6433e67f91a27654e0209ce286c95db4938c3e35e64924718c9fe114f` |
| `face-refinement-eye-v14-crops.png` | 431,025 | `7a664c8e6f3ce9ef87a42118b6a3d452cacffd4f4f9ecc8e13e1b1e49861bd9f` |

Preserved: eye-refined `5fd5b03b…`, v12-socket `4d88a4ac…`, v13
`42e53d4c…`. Final log: `face-refinement-round14-run.log`.

```sh
cargo test --locked -p foreplay-render --lib eye_refined_shading_override_changes
# passed: shadow_occlusion 1.0 changes output; 0.0 byte-equals refined
cargo test --locked -p foreplay-render --lib eye_shape_uniform_defaults
# passed: per-pixel v13 refs and shadow defaults (0) + WGSL shadow bindings/functions
cargo test --locked -p foreplay-render --lib wgsl_entrypoints_and_wgpu_naga_validation
cargo test --locked -p foreplay-render --example persona_face_refinement   # 7 passed
```

## Round 15 — soft-dense upper lash coverage closes the lid-strip gate (2026-12-21)

`eye-refined-v15` = v14 + `LASH_STYLE_SOFT_V15` via the new `dense_strands`
TileRequest flag. v14 keeps its own tile/flags and hash; nothing before v15
changed. No library shader change this round.

### Lash style change

`LASH_STYLE_SOFT_V15` reuses the Round-12 soft generator, aperture roots,
direction/curl, seed, length-jitter and taper; only density/root size move:

| | Round-12 SOFT (v12/v14) | Round-15 SOFT_V15 |
| --- | ---: | ---: |
| upper roots / eye | 170 | **360** |
| lower roots / eye | 48 | 48 |
| upper length | 5.2 mm | 5.9 mm |
| upper root width | 0.34 mm | 0.60 mm |
| tip width / taper | 0.03 mm / 1.2 | 0.03 mm / **1.25** |
| tint | `[.075,.045,.030]` | **`[.058,.034,.023]`** (`LASH_SOFT_DENSE_TINT`) |

- 816 strands total → **9,792 verts / 8,160 tris**; bounds x −0.04228..0.04240,
  y 1.61623..1.63434, z 0.11853..0.12656 m. Still lighter than Round-11's
  `[.040,.023,.015]` tint; the tip jitter is unchanged.
- Tuning path (lid mean): 235 upper / .45 mm / 5.5 mm → 23.6; 290 / .56 / 5.8
  → 22.1; 320 / .60 / 5.9 + darker tint → 20.3; 360 → **18.7**. Earlier
  attempts are not promoted; only the final v15 is in the tree/artifacts.
- Brow contour was left unchanged this round (optional item).

### Metrics

| tile | lit-right | shadow-left | lid-strip mean / frac<60 | catchlight | HF cheek/forehead |
| --- | ---: | ---: | ---: | ---: | ---: |
| eye-refined-v14 | 215 | 36 | 25.3 / .96 | 606 | 2.60 / 4.38 |
| **eye-refined-v15** | **188** | **36** | **18.7 / 1.00** | **606** | 2.60 / 4.38 |
| UE reference | 249 | 6 | 11.4 / 1.00 | 553 | 5.79 / 9.24 |

- **Lid-strip mean gate PASS: 25.3 → 18.7 (≤20); frac<60 1.00.**
  lit-right stays under ≤300 and improves 215 → 188; shadow-left 36 unchanged
  (≤40 PASS); catchlight 606 @ (764,523) preserved; HF unchanged.
  Aggregate sclera-like 251→224, band mean RGB 39.1→38.8. Sclera-bbox mean
  luma lit 57.6→53.3, shadow 26.7→26.7; lid-strip box mean 25.2→19.0.
- v14→v15: 5,236 px >6 (max 232; left 2,261 / right 2,975), bbox x 407..805,
  y 492..629 (lash geometry + its shadow). before→v15: 211,393 changed
  (12.90%), mean 5.069, max 165.
- Brow-band numbers move because the fixed brow box overlaps upper lashes:
  v15 lit 30.6/.816, shadow 10.5/1.000 (v14 30.6/.797, 9.2/.996); no brow
  geometry changed.
- This closes all current eye-band-v2 thresholds for the diagnostic tile
  (lit ≤300, shadow ≤40, lid mean ≤20, frac ≥.95, catchlight present). That
  is a bounded internal gate, **not** UE parity.

New artifacts / hashes (ignored `.../face-refinement/`):

| file | bytes | sha-256 |
| --- | ---: | --- |
| `face-refinement-eye-refined-v15.png` | 699,486 | `7977e69ec265861d4358a2f9d7f653895a06602d944eecf40cd99cbc928a9bae` |
| `face-refinement-eye-v15-board.png` (UE \| eye-refined \| v14 \| v15) | 765,525 | `ef554c016d11a90f74d69910bbef7eb2326806040f5ecdfe13cbca3a11eb6622` |
| `face-refinement-eye-v15-zoom.png` | 1,414,594 | `47d17a9fbd7f78cf17761d1f4aed69cf3728a8dc7c8b959cef00a40636b317f5` |
| `face-refinement-eye-v15-crops.png` | 431,381 | `54904c70ff45f0b1460164eec1e383d7905143f5e1b0ca457225531ef71489a4` |

Preserved: eye-refined `5fd5b03b…`, v13 `42e53d4c…`, v14
`1719bed2…`. Final log: `face-refinement-round15-run.log`.

```sh
cargo test --locked -p foreplay-render --example persona_face_refinement
# 8 passed (+ v15 dense-soft style determinism / count / tint test)
```

## Round 16 — brow contour v16 + stronger raw micro-normal HF (2026-12-21)

`eye-refined-v16` = v15 + a contoured brow variant + a stronger raw-composed
micro normal. Two ablations isolate them: `eye-refined-v16-brow` (contour only,
0.70 normal) and `eye-refined-v16-hf` (1.50 normal only, Round-13 brows).
No library shader or flag default changed; v15/v14 hashes remain intact.

### Changes

- **Brow contour** (`brow_v16` flag, default false): `BROW_CONTOUR_V16` moves
  the arch peak toward the outer third (`+0.0012·u(1−u²)` m), tapers the band
  half-thickness 42 % toward the tail (smoothstep from u=.05), and shortens
  tail fibres ×0.76. Tint `BROW_V16_TINT = [.050,.029,.018]` vs Round-13
  `[.043,.026,.016]`. Still 260 strands/brow (520 total; 6,240 verts / 5,200
  tris), 1,756 attempts; min clearance +0.0156 mm, mean +0.8345 mm. Bounds
  x −0.04911..0.04949, y 1.63079..1.63922, z 0.11565..0.12912 m.
- **HF** (`MICRO_NORMAL_STRENGTH_V16 = 1.50` vs 0.70): same authored
  T_SkinMicro3_N micro map, same tiling 44 and raw 4K composition; only XY
  strength rises (mean |x|/|y| 0.0979/0.1002 → 0.1880/0.1911). No prefilter or
  library change. Strength 1.15 gave 3.68/6.63; **1.50 gives 4.50/8.26**.

### Metrics

| tile | lit-right | shadow-left | lid mean / frac<60 | catchlight | HF cheek / forehead | band mean RGB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| eye-refined-v15 | 188 | 36 | 18.7 / 1.00 | 606 | 2.60 / 4.38 | 38.8 |
| eye-refined-v16-brow | 188 | 36 | 18.7 / 1.00 | 606 | 2.60 / 4.38 | 38.9 |
| eye-refined-v16-hf | 188 | 36 | 18.7 / 1.00 | 606 | 4.50 / 8.26 | 39.0 |
| **eye-refined-v16** | **188** | **36** | **18.6 / 1.00** | **606** | **4.50 / 8.26** | 39.1 |
| UE reference | 249 | 6 | 11.4 / 1.00 | 553 | 5.79 / 9.24 | 33.9 |

- All eye-band-v2 gates stay green: lit 188 ≤300, shadow 36 ≤40, lid 18.6
  ≤20, frac 1.00 ≥.95, catchlight 606 present. **HF improves cheek
  2.60→4.50 (+73 %), forehead 4.38→8.26 (+89 %)**, closing 78 % / 89 % of the
  UE HF gap (from 45 % / 47 %). Tone mean RGB trends 38.8→39.1, i.e. slightly
  *farther* from UE 33.9; no beauty grade was added (would be a fake parity
  tweak).
- v15→v16-brow: 2,786 px >6 (max 178), brow-band lit 30.6/.816 → 31.4/.813
  (lighter tint + tapered tail), shadow 10.5→10.7 / 1.000. v15→v16-hf:
  59,039 px >6 (max 42, full-face fine detail), and v15→v16 61,767 px >6
  (max 182). before→v16: 248,658 changed (15.18 %), mean 5.509, max 165.
- **v15 density recommendation:** v15 and v16 preserve all eye gates, so v15
  upper-lash density is the current recommended candidate (not a changed
  default). Earlier hashes/flags remain reproducible.
- Limit: HF still below UE (4.50 vs 5.79 cheek, 8.26 vs 9.24 forehead); the
  1.50 strength is the "safe" stop (1.15 was visibly flat, 1.50 adds no gate
  regression); tone and UE hair/lighting remain unmatched. No parity claim.

New artifacts / hashes (ignored `.../face-refinement/`):

| file | bytes | sha-256 |
| --- | ---: | --- |
| `face-refinement-eye-refined-v16-brow.png` | 698,883 | `1584755fde1ca3eb13a70c9c62b04c1575937a5ce0bede1cf8efcf6cc560c93f` |
| `face-refinement-eye-refined-v16-hf.png` | 811,610 | `f590daadc903654f843be8b0ca44b30735da113212cb75ef987ebc300283dd75` |
| `face-refinement-eye-refined-v16.png` | 811,086 | `5f21379192b3ca4cf53a5b701df5dfad94ed3090d559faa73368ee3a9a1a0644` |
| `face-refinement-eye-v16-board.png` (UE \| before \| v15 \| v16) | 774,554 | `fa6fa6e08229d6028cf7cd346771713753d63bb3949654014fb4fb05add7936a` |
| `face-refinement-eye-v16-ablation-board.png` (v15 \| v16-brow \| v16-hf \| v16) | 740,898 | `3bc23deb321113b189ed4e4b3735cb892308aed7651d6b3512fb545c946528e7` |
| `face-refinement-eye-v16-zoom.png` | 1,427,105 | `b77bd56665fd8036f68fa2d438e6380924da9432597a57b0c04a7d9dc6d9146b` |
| `face-refinement-eye-v16-crops.png` | 437,958 | `abb8b77d5c4d2de28c2e91610deaf819dccc9f37e8f07ad30fa4e1b3ade4a32a` |

Preserved: eye-refined `5fd5b03b…`, v13 `42e53d4c…`, v14 `1719bed2…`,
v15 `7977e69e…`. Final log: `face-refinement-round16-run.log`.

```sh
cargo test --locked -p foreplay-render --example persona_face_refinement
# 9 passed (+ v16 brow contour outward-arch/taper/non-pierce determinism test)
```

## Round 18 — owned procedural iris detail (2026-12-21)

After v16 all eye-band-v2 gates are green, so the next visible gap is iris /
cornea fidelity. No authored iris map exists in the source (the eye albedo
fallback is 1×1 alpha 0 → `tex_blend = 0`, pure procedural path). This round
adds an opt-in **owned procedural iris-detail pattern** — no proprietary map
is sampled or invented.

### Changes

- `PersonaEyeUniforms` 368 → **384 bytes**: appended
  `iris_detail_controls = [amount, 0, 0, 0]` after `shadow_strength`.
  `PersonaEyeLookOverride.iris_detail: f32` (default `0.0`) maps to it.
  `eye_look_v18 = eye_look_v14 + iris_detail 1.0`;
  `eye-refined-v18 = eye-refined-v16 + iris_detail 1.0`.
- WGSL (inside the procedural iris block): new `detail_warp` and
  `detail_crypt_noise` from `value_noise_eye`, a finer angular
  `detail_rays = sin(96θ + …)`, and
  `detail_pattern = detail_rays·(0.55 + 0.45·crypt)`. At amount 1 the fibre
  pattern becomes `mix(base, mix(base, detail_pattern, 0.80), amount)`;
  a mid-ciliary `detail_crypt_occlusion` darkens up to 45 % in crypt zones;
  the collarette edge warps ±0.04. **amount 0 is a numerical no-op** (mix 0 /
  ×1) → all earlier tiles and hashes untouched.
- Iteration: a 0.55 / 30 % blend changed 687 px >6 and iris HF only
  10.86→11.19; final 0.80 / 45 % gives 927 px >6 (max 78) and a visibly
  richer radial/crypt pattern. Deterministic, resolution-dependent only via
  the existing screen-space procedural path.

### Metrics (v16 → v18; all eye-band-v2 gates unchanged)

| tile | lit-right | shadow-left | lid mean / frac<60 | catchlight | HF cheek / forehead | band mean RGB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| eye-refined-v16 | 188 | 36 | 18.6 / 1.00 | 606 | 4.50 / 8.26 | 39.1 |
| **eye-refined-v18** | **188** | **36** | **18.6 / 1.00** | **606** | **4.50 / 8.26** | **39.1** |

- v16→v18: 927 px >6 (max 78; left 451 / right 476), bbox x 485..772,
  y 530..557 — both iris regions only. before→v18: 248,656 changed
  (15.18 %), mean 5.514, max 165. Brow-band and lid/HF metrics unchanged.
- Iris detail proxy (`print_iris_stats`; same Laplacian as `box_hf`, fixed
  28×31 px boxes): lit-right (735,528)-(763,559) mean 16.1→15.7, **HF
  10.86→13.56 (+25 %)**; shadow-left (488,528)-(516,559) mean 16.1→15.5,
  **HF 10.30→13.04 (+27 %)**; std 17.16→17.03 / 16.77→16.53.
- Same-box UE context is not alignment-matched (sclera centroids differ by
  ≈32 px right / 38 px down): those boxes read mean 30.7 / HF 7.49 (lit) and
  20.0 / 8.23 (shadow). Shifting our lit iris box by that centroid gives UE
  mean 33.6 / std 33.7 / HF 8.70. So the UE iris is brighter and smoother;
  this round adds procedural structural detail, **not** a parity claim
  (our iris HF proxy was already above UE at v16; we did not grade toward it).
- No catchlight / lid / sclera gate moved.

New artifacts / hashes (ignored `.../face-refinement/`):

| file | bytes | sha-256 |
| --- | ---: | --- |
| `face-refinement-eye-refined-v18.png` | 811,368 | `0519d80ba7dbb7397cf9c2ee57d16596426347fe876cebea4ec402f1ae892ac3` |
| `face-refinement-eye-v18-board.png` (UE \| before \| v16 \| v18) | 794,086 | `51f640a908d55c58926fe6d6b686db1785fd5eb9d8966b1d5ac43a4d76e0cbbd` |
| `face-refinement-eye-v18-zoom.png` | 1,453,782 | `514a4256fc9c0b61a8d3b4682d89b5845e1a13bdb4437d6401ca96599ae2bb88` |
| `face-refinement-eye-v18-crops.png` | 448,780 | `ce6945be78c74167bea03186ebc02a7007476c4dbad175214b6b6e3a67a2ec37` |
| `face-refinement-eye-v18-iris-zoom.png` (v16 \| v18, 6× iris crop) | 568,287 | `ee7a3d21dabc440e01f1369ba6e9d0e57ecaf768e20032d7d358cc28d76e4fad` |

Preserved: eye-refined `5fd5b03b…`, v13 `42e53d4c…`, v14 `1719bed2…`,
v15 `7977e69e…`, v16 `5f213791…`. Final log: `face-refinement-round18-run.log`.

```sh
cargo test --locked -p foreplay-render --lib eye_refined_shading_override_changes
# passes: iris_detail 1.0 changes output; 0.0 byte-equals refined; shadow toggles
cargo test --locked -p foreplay-render --lib eye_shape_uniform_defaults
# passes: iris_detail defaults 0 + WGSL iris detail strings
cargo test --locked -p foreplay-render --example persona_face_refinement   # 9 passed
```


## Round 37 — authored eye/teeth/skin optics transport (G4-4, partial)

The v18 calibration is not the authored look. Round 37 wires the actual
`MhpkgLookSpec` eye values (pupil 0.9550, limbal ring 0.7750, sclera tint
0.878/0.837/0.817, iris shadow detail 0.99977) into a new
`eye-refined-v37-authored-eye` tile, consumes `freckles.density 0.1200` and
binds the supplied `T_Gray_Teeth_D` 1024² atlas on
`eye-refined-v37-authored`, with 8 explicit missing-channel warnings. Numeric
receipt: **lit 188→372 (fails ≤300), shadow 36→166 (fails ≤40), lid 19.5/1.00,
catchlight 606, HF 4.50/8.26, band 39.1→39.5**; v18→v37-authored-eye 3,117 px
>6 (bbox both eyes), v37-authored adds only 2 px in this closed-mouth tile
(teeth atlas not verifiable; need jaw-open). No authored iris/eye/teeth SRMF
or face SRMF map exists; scatter MFP still scalar. **G4-4 not passed; do not
promote raw authored eye tile.** Full evidence:
[round-37 authored optics](research/face-skin-round37-authored-optics.md) and
`face-refinement-round37-run.log`. Example
tests 10 passed; 2 existing eye override tests passed. Prior hashes preserved.


## Round 38 — bounded authored-eye calibration + jaw-open teeth (G4-4 candidate)

Raw authored eye failed v37 on sclera tint: isolation shows pupil-only
188/36/18.6 passes and sclera-only alone is 372/166/19.5. A bounded luma
calibration (authored sclera chroma, gain 0.57242 → tint 0.502657/0.479270/
0.467576, luma 0.48340; authored pupil 0.955) yields **v38-cal: lit 140,
shadow 29, lid 18.3/1.00, catchlight 606, HF 4.50/8.26, sclera-like 169,
band 38.9** — all prior eye-band-v2 gates pass. Candidate only; no G4-4 pass.
Jaw-open `.jawOpen=0.77` now renders and the authored `T_Gray_Teeth_D` atlas
changes 8,872 px >6 (max 70) in the mouth bbox (552,826)-(708,902); first
attempt was identical because a label allowlist missed the tile, fixed and
tested. Full evidence/hashes: [Round 38 authored-eye calibration](research/face-skin-round38-authored-eye-calibration.md).


## Round 40 — authored iris material path (G4-4 partial)

Audited the actual look: 15 iris keys = 21 leaves per eye (19 numeric
components + pattern/blend labels; not 30). `PersonaEyeIrisAuthored` now
carries them via `PersonaEyeLookOverride.iris_authored`; `PersonaEyeUniforms`
grows 384→464 B; WGSL uses rotation, tint/value, radial colour blend and
softness, blend method, shadow detail, limbal size/softness/colour,
saturation (17/19 numerics). The two `*_color_u` picker coordinates, the
Iris006 atlas, eye normal/SRMF maps are absent → explicit no-go; procedural
fallback remains. `eye-refined-v40-authored-iris` keeps all gates: **lit 140,
shadow 29, lid 18.3/1.00, catchlight 606, HF 4.50/8.26, band 39.0**; v38-cal→v40
795 px >6 (iris only). Example 13 passed. No promoted G4-4 claim. Details:
[Round 40 authored iris](research/face-skin-round40-authored-iris.md).


## Round 55 — local authored eye maps wired (G4-4, no promotion)

Found local licensed eye exports: UE 5.9 DCC `Eye Left/Right - Authored Base
Color.png` (2048², f1d8a057/e31d3622, match Eye Material Receipt) and Iris006
raw maps (hashes match Source Adaptation). Wired the official basecolor per
eye into `eye_submesh` albedo and adapted 1024² normal `bacd7d5a…` through a
new optional `t_eye_normal` binding + `eye_normal_strength` (old tiles 0).
v40→v55-base: **2,090 px >6**, real golden iris/blood-vessel sclera. Gate
delta: **lit 140→5, shadow 29→1, sclera-like 169→6** (old low-chroma gate
collapses on authored pink sclera; catchlight 606, lid 18.3/1.00, HF
unchanged) → fail, not promoted. Normal effect only 1 px >6 at strength .35.
No eye SRMF/roughness map exists; maps are local-only, not committed. See
[Round 55 authored eye maps](research/face-skin-round55-authored-eye-maps.md).


## Round 60 — eye roughness/metal/fuzz/SRMF absence + fail-closed hero gate

Re-inspected DCC bake README/receipts, `PersonaEyeBake.cpp`, both GLBs and
the Iris006 raw set: none of eye roughness, metallic, fuzz, SRMF exists as an
authored map or source scalar. `Character.glb` roughnessFactor 0.22 /
metallicFactor 0 is hardcoded by our own `scripts/attach_persona_dcc_eyes.py`
(lines 85–86), so it is a preview fallback, not authored. The look JSON has
no eye roughness/metal/fuzz fields. Added pure fail-closed
`authored_hero_output_allowed(&warnings)`; the example prints
`authored-optics HERO GATE: FAIL (8 missing-channel blockers…)` and the
round60 test passes. G4-4 remains FAIL; no assets changed. Detail:
[Round 60 absence audit](research/face-skin-round60-eye-channel-absence.md).
