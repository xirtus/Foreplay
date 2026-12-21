# Face, eye and skin-material visual gaps: research and ranked plan

**Date:** 2026-12-20 · **Owner:** `face-skin-research` · **Status:** research and
design record, no source file was edited for it, no parity or acceptance claim.

This note is the face/eye/skin companion to
[`research-plan.md`](../research-plan.md). It reads the local Super Persona
evidence first, then surveys 19 distinct approaches (current baseline,
conventional, and unconventional), and ends with a ranked plan and one first
step. "Pure-Rust" here means: algorithms are re-implemented in this repository's
MPL-2.0 runtime crates from papers/specifications; no borrowed shader text,
texture pixels, or GPL code is pulled into a runtime crate. Reference art stays
in git-ignored `port_mounts/`.

Only one new file was written by this task:
`docs/persona/research/face-skin-research.md` (plus its optional index JSON,
`face-skin-research.json`). Nothing under `crates/` was touched.

---

## 0. TL;DR

**Top 3, in order**

| Rank | Slice | Approaches | Why it is first | First measurable gate |
| ---: | --- | --- | --- | --- |
| **1** | **Lash + brow layer** | S12, S13 | The biggest missing "refined" signal. Lashes exist as geometry (2,144 v / 1,722 tris) but are not submitted; brows exist only as paint in the albedo. The lit-eye lid strip above the sclera is luma **32.4** in Persona vs **11.4** in UE (6 rows, 1280 tile). | lid-strip luma ≤ 20, fraction below luma 60 ≥ 0.95; lit-eye sclera-like ≤ 300; no pupil occlusion |
| **2** | **Skin transport stack**: pre-integrated LUT + thickness/curvature bake + dual-lobe specular | S2, S7, S3 (with S8 first as a quick fix) | Region channel mean error is **10.17 / 255** across the 9 documented box-channel values; cheek/forehead high-frequency energy is **2.05× lower** than UE in both boxes. The clay look is a transport/data problem, not a tone-op problem. | mean \|ΔRGB\| ≤ 7.6; cheek HF ≥ 3.6 (from 2.81), forehead HF ≥ 5.8 (from 4.41); no new aliasing |
| **3** | **Eyelid aperture + socket shadow calibration** | S11, S17 | The 2.3× sclera-like aggregate is **confounded**: when counted per connected eye, the lit UE eye has 244 px vs Persona 346 px (1.42×), while the UE shadow eye has 0 vs Persona 234. The other eye's sclera needs light/AO, not a narrower shader eyelid. | lit-eye sclera-like ≤ 280; shadow-eye sclera-like ≤ 40; same lit-eye lid-strip gate as #1 |

**First step (one small PR, pure Rust, no new assets):** build the **per-eye
eye-band gate v2** and, in the same render, submit the existing
`eyelashes_lod0_mesh` from the same DNA as a distinct lashes submesh using an
opaque keratin/fiber shading (or own generated strands if the mesh only works
as alpha cards). Render A/B against `eye-refined`, print both eye components,
and go/no-go on the #1 row above. Details in §6.

**Round-10 result (implemented after this note was accepted):** the slice
exists in the example; the numeric lid-strip gate passes (mean 32.4 → 17.2,
frac<60 0.84 → 0.96) but the opaque lash surface reads as blocky cards and
covers the corneal catchlight, so the look is a visual **no-go** and it is not
promoted. The lit-eye sclera gate also still fails (350 → 347, target ≤ 300).
See §9 and [face-refinement.md Round 10](../face-refinement.md).

**Round-12 result (implemented after this note was accepted):** S8
micro-normal variance roughness is an opt-in dispatch flag (default off;
effect is small at this camera), the soft lash art pass is in (170+48/eye,
lid strip 26.5 / 0.96), and an analytic socket-AO gain gets the lit-eye gate
to 298 (shadow 196 still fails). `eye-refined` stays hash-identical. See §11.

**Round-13 postscript:** an owned procedural brow layer (260 fibres/brow) now
exists; v13 = v12-socket + brows keeps 298/196 and adds visible brow-band
darkening (34.1→30.6 lit mean) with min +0.0154 mm tangent-plane clearance.
See §12.

**Round-14 postscript:** the eye pass now samples the real 2048² key shadow
map via a minimal eye-uniform extension (bindings 3/4). v14 = v13 +
shadow_occlusion 1.0: shadow-left 196→36 (PASS), lit 298→215 (PASS), lid
25.6→25.3, catchlight 606 intact, HF unchanged. See §13.

**Round-15 postscript:** `LASH_STYLE_SOFT_V15` (360 upper roots, .60 mm root,
lighter than Round-11 tint) closes the lid-strip mean: 25.3→18.7, frac<60 1.00,
lit-right 188, shadow 36, catchlight 606, HF 2.60/4.38. See §14.

**Round-16 postscript:** `BROW_CONTOUR_V16` and 1.50 raw micro-normal
strength. `eye-refined-v16`: HF cheek 2.60→4.50, forehead 4.38→8.26;
lit 188 / shadow 36 / lid 18.6 / catchlight 606 unchanged. Tone 38.8→39.1
(UE 33.9, slightly farther). No parity claim. See §15.

**Round-18 postscript:** owned procedural iris detail (`iris_detail` 0→1,
uniform 384 B) deepens the ciliary fibres/crypts; all gates unchanged
(188/36/18.6/1.00/606, HF 4.50/8.26); iris ROI HF +25 %/+27 % (10.86→13.56,
10.30→13.04). Not UE parity (UE iris brighter/smoother). See §16.

Two CPU probes run for this note changed how the eye gap should be read
(§1.2 and §1.3): the existing 2.3× sclera metric mixes geometry, lighting and
the shadowed eye; and the authored micro-normal's hardware mips already lose
**9.5 %** normal variance by mip 7, which the shader currently renormalises
away without converting it to roughness.

---

## 1. Local evidence (what is actually true now)

Read for this note: [`face-refinement.md`](../face-refinement.md) (300 lines),
[`super-persona-preview.md`](../super-persona-preview.md) (325),
[`mhpkg-material-contract.md`](../mhpkg-material-contract.md) (735),
[`mhpkg-visual-board.md`](../mhpkg-visual-board.md) (relevant eye/light sections
·923–1100), [`super-persona-status.md`](../super-persona-status.md) (140),
[`authored-eye-import.md`](../authored-eye-import.md), plus
`crates/foreplay-render/src/persona_gpu.rs`,
`persona_skin_eye_gpu.rs`, `persona_material_mips.rs`, and
`crates/foreplay-persona/src/skin_optics.rs`.

### 1.1 Current state in one paragraph

The MC Tina face comparator renders the 4K authored head albedo + normal, a
**scalar** SRMF prior `[154,183,255,0]` (specular 0.602, roughness 0.718, from
the authored body SRMF means), scalar `SkinComplexionParams` (melanin 0.25,
hemoglobin flush 0.30, scatter radius 2.0 mm, pore 1.0, oil sheen 0.22),
`T_SkinMicro3_N` at authored tiling 44 / strength 0.7, a 6-tap separable SSS
pass, and the textured micro-normal plus `CLAY` cavity fallback. The eye pass is
the procedural `PersonaEyeGpuPass` (ray-sphere cornea IOR 1.376, iris plane
3.1 mm, radial fibre iris, limbal ring, GGX corneal catchlight, sclera wrap,
calibrated eyelid shadow arc, tear-line meniscus). Round 9 narrowed the
eyelid shadow, shrunk the iris/limbus and reduced the corneal gain; it did not
add geometry. The comparison 4-submesh set deliberately excludes the lash
mesh; brows are painted into the head albedo; no iris, lash, brow, authored eye
SRMF or face SRMF/cavity map exists among the 97 decoded sources. Opaque
material mips are generated by `persona_material_mips.rs` for every texture
with >1 level.

The current numbers that matter ([`face-refinement.md`](../face-refinement.md)
·88–115, ·265–283):

| Measure (1280 tile, sRGB) | UE reference | mip-era `after` | `eye-refined` | Read |
| --- | --- | --- | --- | --- |
| forehead (540,300)-(720,400) mean | 142.1, 76.2, 39.7 | 129.4, 71.0, 35.9 | same as after | −12.7, −5.2, −3.8 |
| cheek (760,560)-(850,650) mean | 118.9, 60.3, 35.6 | 133.6, 71.9, 41.0 | same as after | +14.7, +11.6, +5.4 |
| nose (610,600)-(690,700) mean | 154.4, 74.6, 43.3 | 130.9, 65.6, 37.7 | same as after | −23.5, −9.0, −5.6 |
| cheek HF (mean abs Laplacian luma) | 5.77 | 2.81 (raw micro composite) | 2.81 | **0.487× UE** |
| forehead HF | 9.02 | 4.41 | 4.41 | **0.489× UE** |
| eye-band sclera-like px (`max > 100`, `max−min < 45`) | 255 | 1,661 | 585 | **2.29× UE** (confounded — see P1) |
| eye-band ≥350-sum bright px | 20 | 1,000 | 75 | 3.75× UE |
| eye-band peak pixel sum | 553 | 734 | 607 | +54 |
| eye-band mean RGB | 33.9 | 43.4 | 40.5 | +6.6 |
| head eye aperture loops | — | 22.0×10.3 mm and 21.9×10.2 mm | unchanged | too wide vs UE lid opening |
| eye AABB radius / IPD | — | 0.0133 m / 60.3 mm | unchanged | |
| exposed sclera bbox (docs) | 35×33 / 33×34 px | 87×36 / 79×34 px | — | geometry-limited |
| highlight: near-white (all ch ≥245) | 0 | 0 | 0 | fine |

The baseline mean absolute channel error across the nine documented
region×channel values is **10.17 / 255** (recomputed here from the table).

Open items already recorded in [`face-refinement.md`](../face-refinement.md):
wider horizontal lid opening (2.3× residual sclera area), missing lashes/brows
and maps, no authored face SRMF/cavity, no Iris006 texture, mip filtering
lowering fine detail while the raw composite is the correct one to promote,
and the pinned native capture using the textured eye path without the
procedural `eye_look` override (`·265–283`).

The renderer facts that constrain the design:

- `PERSONA_MESH_SSS_WGSL` (`persona_gpu.rs` ·1445, `fs_persona_mesh` ·~1854)
  samples `t_albedo`, `t_normal`, `t_srmf`; SRMF is **R specular · G roughness
  · B micro-cavity/AO · A vascular flush mask (×2)**. There is no metallic or
  fuzz semantic in Persona's SRMF slot.
- **Channel-contract trap.** The MetaHuman contract is different
  ([`mhpkg-material-contract.md`](../mhpkg-material-contract.md) ·144–148):
  `T_Body_SRMF` is **R specular · G roughness · B metallic (constant 0) · A
  fuzz**; `T_Body_Scatter` RGB is mean-free-path data (not albedo). An importer
  must remap, e.g. `Persona.cavity ← T_skinMicro3_CAV.r` or a procedural
  cavity, `Persona.flush ← authored flush/albumin mask or a derived mask`;
  never blind-sample MH SRMF into Persona's SRMF slot. This is a design
  constraint for every approach below that consumes authored body maps.
- `SkinComplexionParams` (`skin_optics.rs` ·54–98) is uniform/scalar, with a
  fixed 6-tap RGB weight kernel. Per-vertex `SkinOpticsVertex` is a 2-byte
  `[scatter_radius_u8, thickness_u8]` (defaults 0.55/0.55 when no buffer). So
  "thickness exists per vertex in the old path but is not authored per texel".
- `fs_persona_sss_separable` (`persona_gpu.rs` ·684–712) is a symmetric
  6-tap H→V blur driven by `pigment_scatter.z * 0.5 * depth_optics.g`; it uses
  no depth rejection and no per-channel radius. It is run by the mesh scene
  path between pass 1 and the unblurred eye re-shade (`persona_gpu.rs` ·4258–4287).
- `PersonaEyeUniforms` is 272 bytes (`persona_skin_eye_gpu.rs` ·85–165); the
  procedural eye already has IOR 1.376/1.333, cornea radius 7.8 mm, iris depth
  3.1 mm, limbus darkening, tear-line meniscus, eyelid-arc shadow and
  pupil/blink inputs. What it lacks is geometry/source data, not the basic
  refractive model.
- `persona_material_mips.rs` fills a full box-filtered mip chain for every
  material texture (sRGB color and linear data pipelines). The GPU
  renormalises normals after sampling; it has no normal-variance channel.
- Super Persona's editor preview uses a **different** path from the MC Tina
  comparator: `skin_preview_textures()` (`foreplay-editor/src/super_persona_preview.rs`
  ·519) synthesises one deterministic square `PersonaSkinRegion::Body` tile
  (albedo/normal/SRMF) and repeats it 16× over MHR `TEXCOORD_0`
  ([`super-persona-preview.md`](../super-persona-preview.md) ·86–126, ·289–313).
  It has no per-chart authored regions and no thickness map. The generated
  tile is one resolution; the renderer's opaque material-mip path (round 9)
  now applies to it like any other opaque submesh.

### 1.2 Probe P1 — the eye-band number is a shadow-confounded aggregate

**Run for this note** (CPU only, Pillow + NumPy, ~2 s; read-only). Inputs:
`port_mounts/persona-mc-tina-visual-board/mc-tina-ue-reference-matched.png`
(UE 1280) and
`port_mounts/persona-mc-tina-visual-board/face-refinement/face-refinement-eye-refined.png`
(Persona 1280). Criterion identical to `print_eye_stats` in the example:
ROI `x 380..900, y 490..600`; "sclera-like" = `max > 100 && max − min < 45`.
I additionally split that mask into 4-connected components (≥8 px).

| Tile | total sclera-like | viewer-right (lit) eye components | viewer-left (shadow) eye components |
| --- | ---: | --- | --- |
| UE reference | 255 | **244 px**, 19×24 bbox at (785..803, 576..599) | none (0 px; that eye is in shadow) |
| `eye-refined` | 585 | **346 px** = 242 + 104 (bbox 25×21 at 763..787,537..557 and 16×16 at 723..738,540..555) | **234 px** = 213 + 21 (bbox 24×19 at 520..543,537..555 and 6×7 at 481..486,543..549) |

Consequences:

- "585 vs 255 = 2.3×" is **not a pure eyelid-area fact**. On the lit eye it is
  346 vs 244 = 1.42×; the rest (234 vs 0) is the shadow-side eye being far
  brighter in Persona than in the UE capture. Some of the remaining gap is
  shading (socket AO / occlusion / light contrast), not the shader eyelid arc
  or aperture geometry.
- The two tiles are **not pixel-aligned vertically**: UE's eye mask sits at
  y 569..603, Persona's at y 523..557 (~46 px offset at 1280). All eye numbers
  are per-region statistics, not pixel-pair diffs. Do not quote pixelwise eye
  diffs or "same camera" without checking alignment.
- A lit-eye lid-strip probe (rows immediately above the lit-eye sclera mask,
  same x span): 6 rows above → UE mean luma **11.4** (100 % <60) vs Persona
  **32.4** (84 % <60); 12 rows → 15.6 vs 50.2. The UE lid margin is a dark
  lash line; Persona's is bright bare lid. This is consistent with the
  missing lash geometry and is the metric proposed for the lash slice.

Limitations: one fixed ROI; the sclera-like classifier can change with every
tone/exposure change; the lid-strip probe has no occlusion mask beyond the
sclera x span. The gate must keep these caveats and always print per-eye
numbers next to the aggregate. (The existing `after` tile's 1,661 px is the
pre-Round-9 state and was not component-split here.)

### 1.3 Probe P2 — micro-normal mip variance is already 9.5 %

**Run for this note** (CPU, ~1 s, read-only). Input:
`port_mounts/persona-mc-tina-texture-pixels/persona-mc-tina-source-T_SkinMicro3_N.png`
(1024² RGB, `rgb*2−1`, normalised). Mips were built as 2×2 box averages **in
vector space** (the hardware mip path); `var = 1 − mean(|E[n]|²)` is the normal
variance lost by averaging and then renormalising.

| mip | size | mean \|E[n]\| | var |
| ---: | ---: | ---: | ---: |
| 0 | 1024 | 1.0000 | 0.0000 |
| 1 | 512 | 0.9978 | 0.0044 |
| 2 | 256 | 0.9924 | 0.0150 |
| 3 | 128 | 0.9827 | 0.0340 |
| 4 | 64 | 0.9699 | 0.0587 |
| 5 | 32 | 0.9580 | 0.0813 |
| 6 | 16 | 0.9524 | 0.0924 |
| 7 | 8 | 0.9515 | 0.0946 |
| 8 | 4 | 0.9511 | 0.0954 |

Reading: by mip 5–8 the authored detail has lost ~8–9.5 % of its normal
variance. With a mid roughness α = 0.5, the variance-aware effective
α′ = sqrt(α² + var) would be **0.576–0.588** (+15–17 %) — a specular lobe
that is visibly too tight in the current shader after renormalising. This is a
property of the map; it does not by itself prove which mip a 1280 face pixel
samples (with tiling 44 and a 1024 map that is high — log `textureSampleGrad`
or the analytic texel density in the follow-up). Still, it is cheap to
compute variance mips at load and wire Toksvig/LEAN-style `α_eff`.

### 1.4 What the local evidence cannot tell us

- Whether the eye-opening difference is best fixed by a blink/squint pose,
  a lid-shape morph, or only new geometry (P1 separates lighting from area
  but not the geometry cause).
- Which mip level the micro normal actually samples per pixel; the variance
  table is a ceiling, not a measurement of sampled mips.
- Whether the UE reference's "same camera" means the same framing; P1 says
  the eye rows differ by ~46 px, so any pixelwise statement is invalid
  without alignment.
- Texture bytes for `Iris006` etc. are not in the 97 decoded sources. The
  authored-eye route (`authored-eye-import.md`) can use locally exported
  Creator maps, but the MC Tina parity comparator intentionally does not.
- All UE numbers are read from the local matched capture, not re-rendered
  here. No GPU build was run by this task.

---

## 2. Approach index (19)

Cost s = small (≤ a day), m = medium (days), l = weeks. "Bucket" says where the
approach sits in §4. Source links and licence/feasibility detail per approach
are in §3.

| ID | Approach | Primary gap it closes | New data | Rust/wgpu | Cost | Bucket |
| --- | --- | --- | --- | --- | --- | --- |
| S1 | Baseline: scalar SRMF + analytic wrap + 6-tap separable + micro normal | reference point | none | shipped | — | baseline |
| S2 | Pre-integrated skin LUT (curvature × N·L) | flat terminator, wrong falloff | LUT (e.g. 128×64) | trivial (1 fetch) | s | **Top 2** |
| S3 | Dual-lobe specular driven by authored roughness/sebum mask | too-tight/wrong sheen & highlight | roughness/spec mask | existing 2-lobe code, retune | s | **Top 2** |
| S4 | Melanin/haemoglobin concentration LUT | scalar pigment, palette variation | 2 maps or fit; LUT | LUT fetch; generator | s/m | later |
| S5 | Random-walk / multi-layer BSSRDF reference; fit our kernel | calibrating transport | offline compute | offline; runtime unchanged | m | reference |
| S6 | Depth-aware separable SSS upgrade (bilateral, per-channel) | halo at creases/eyes | depth buffer | 2 fullscreen passes | m | quick after 2 |
| S7 | Thickness + curvature bake from the head mesh | no per-texel thickness | 2-channel map | offline CPU raycast | s | **Top 2** |
| S8 | NDF/normal-variance filtering (Toksvig/LEAN/Kaplanyan) | lost variance, highlight aliasing | variance mips | tiny (shader+load) | s | quick (runs with 2) |
| S9 | Authored micro-cavity/mask port (`T_skinMicro3_CAV`, tiling mask) | only micro normal is used | already local | tiny | s | quick |
| S10 | Texture-space UV diffusion | alternative to screen-space | chart id / padding | 2 compute passes, seams | m/l | later |
| S11 | Eyelid aperture / expression calibration | wider lid opening | DNA eyeBlink/squint | trivial eval | s | **Top 3** |
| S12 | Lash strand/card layer (existing lash mesh + LongCurl) | no lashes at all | lash mesh exists; no maps | hair/fiber path | m | **Top 1** |
| S13 | Eyebrow reconstruction | painted brow only | brow mask/strands | own strand gen | s/m | **Top 1** |
| S14 | Authored iris pattern or improved procedural iris | flat procedural iris | authored map or generator | UV/texture or WGSL | s | after 15 |
| S15 | Layered corneal/lacrimal surfaces + tear film | no shell / wet line | eye-edge/shell geometry | existing eye pass + alpha-over | m | after 3 |
| S16 | Sclera vascularity + scleral subsurface | uniform sclera tint | authored or procedural masks | tiny | s | later |
| S17 | Socket/eyelid AO + lighting calibration | shadow-side eye fully lit | depth/curvature | SSAO or bake | s | **Top 3** |
| S18 | Offline MC fit / differentiable SSS / tiny neural proxy | unify S2/S5 | offline training | LUT or tiny MLP | l | moonshot |
| S19 | Procedural Super Persona skin-synthesis upgrade | first-slice synthetic tile | procedural only | CPU generator | m | later |

---

## 3. Approach cards

Common licence rules apply to every card and are spelled out in §7: papers and
manuals are read for ideas; code/texture pixels are never copied; any MIT /
BSD / Apache source is a reading reference and, if actually reused, needs its
notice in the provenance record. Blender/Cycles and UE shader source are
**GPL-2.0-or-later / proprietary** respectively — read-only reference,
no copying into MPL runtime crates.

### S1 — Baseline: the current mip-era skin + procedural eye path

- **Algorithm.** `fs_persona_mesh`: 4K authored albedo/normal → scalar SRMF
  prior `[154,183,255,0]` → `SkinComplexionParams` (melanin .25, flush .30,
  scatter 2.0 mm, pore 1.0, oil .22) → `T_SkinMicro3_N` at tiling 44 /
  strength 0.7 → analytic wrap + back-scatter + two GGX lobes → two-pass
  6-tap separable blur → procedural eye pass re-shaded unblurred.
- **Data:** all local MC Tina references; nothing new.
- **Licence:** own MPL-2.0 code; art local-only (`port_mounts/`, ignored).
- **Rust/wgpu:** shipped; `persona_gpu.rs` ·4258–4287 describes the passes.
- **Tradeoff:** cheap; "clay" because one scalar SRMF cannot express the face,
  scatter is uniform, detail is filtered, lashes/brows are absent.
- **Probe / gate:** reproduce the documented numbers (9-value mean |ΔRGB|
  10.17; HF 2.81/4.41 vs 5.77/9.02; HF ratio 2.05× in both boxes; eye
  585 vs 255 under the old aggregate, see P1). No-go if an ablation moves
  more than one number class (tone, HF, eye) without isolation.

Sources: [`face-refinement.md`](../face-refinement.md) ·88–115,
[`mhpkg-visual-board.md`](../mhpkg-visual-board.md) ·1036–1099,
[`mhpkg-material-contract.md`](../mhpkg-material-contract.md) ·142–163.

### S2 — Pre-integrated skin shading (curvature × N·L LUT)

- **Gap:** flat diffuse terminator; the "orange clay" read. Cheek is +14.7 R
  too bright while nose is −23.5 R too dark — a transport/terminator shape
  problem, not a global exposure one.
- **Algorithm:** integrate the scattering response over curvature for each
  N·L once (offline, Rust) into a 2D LUT: `LUT(N·L, curvature)` (128×64 is
  plenty). Runtime: `diffuse *= LUT(n_dot_l, curvature)` instead of
  `max(N·L,0)`; optionally a small wrap for below-horizon. Curvature comes
  from screen-space normal derivatives (`fwidth(n) / fwidth(p)` — proportional
  to 1/radius) or from the S7 bake when available. The LUT is only
  multiplicative on albedo, so the existing SRMF/specular path is untouched.
- **Data:** no authored map needed for the first slice; LUT is ~8 KiB.
- **Licence:** Penner & Borshukov, "Pre-Integrated Skin Shading", GPU Pro 2
  chapter (O'Reilly page). Godot's `subsurf_scatter_skin_mode` (MIT; boosts
  the red terminator) and Orillusion's `SkinMaterial` docs (MIT; explicitly a
  2D LUT keyed by N·L and curvature) are implementable precedents; write our
  own integration.
- **Rust/wgpu:** high. A uniform or small texture, one extra fetch, no new
  pass. Integrate into `eval_studio_light` (the surface's diffuse term).
  Curvature from derivatives is a one-liner in WGSL but is noisy at UV seams
  and silhouettes → clamp and test.
- **Tradeoff:** strongest quality-per-line on the transport side; no true
  blur across geometry. Curvature is view-dependent; use a blend of
  screen-space and baked curvature for stability.
- **Probe → go/no-go:** re-render the 1280 tile and measure (a) the 9-value
  mean |ΔRGB| — go if ≤ 7.6 (≥25 % improvement), (b) cheek/forehead HF must
  not fall below 2.81/4.41, (c) a 1-D luma profile across the nose wing must
  be monotonic and not red-haloed. No-go if the gain is <10 % or HF drops.

Sources: <https://www.oreilly.com/library/view/gpu-pro-2/9781439865606/chapter-16.html>
· <https://docs.godotengine.org/en/stable/classes/class_basematerial3d.html>
· <https://www.orillusion.com/api/classes/SkinMaterial.html>.

### S3 — Dual-lobe specular with authored roughness / sebum mask

- **Gap:** the highlight/sheen reads too uniform; the skin's two reflection
  lobes (rough dermis + tight sebum) must be data-driven. The mesh shader
  already has `rough_base` / `rough_oil`, but both are derived from one
  roughness scalar and `oil_sheen`.
- **Algorithm:** lobe 1 = broad GGX with roughness = SRMF.G (dermis/skin
  micro-roughness); lobe 2 = narrow GGX with roughness derived from the same
  map (e.g. `0.5*g` clamped, or the authored oil roughness if available),
  weighted by an oil/T-zone mask (`oil_sheen` now; later SRMF cavity or
  `T_skinMicro3_CAV`). Energy split ~85/15 (Digital Ira: lobe 2 ≈ 15 % of
  highlight energy). Keep Fresnel `f0 = ((1−ior)/(1+ior))²` (ior 1.4).
- **Data:** roughness/specular maps (SRMF; face currently scalar prior, so the
  first win is **data**, not more math: per-texel roughness/specular from a
  fitted prior or authored body map remapped as in §1.1). Optional oil mask.
- **Licence:** paper/slides read-only (Digital Ira SIGGRAPH 2014 talk); the
  two-lobe GGX is standard. Blender Principled "Coat" docs show the same
  layered structure conceptually.
- **Rust/wgpu:** high — the shader already evaluates two GGX lobes; this is
  wiring the weights to maps plus tuning. No extra pass.
- **Tradeoff:** very cheap; a second lobe costs ~10 extra ALU; needs a good
  mask or it just makes all skin shiny.
- **Probe → go/no-go:** with the head in the matched light, measure specular-only
  contribution by rendering diffuse-off A/B: bright-pixel footprint above a
  threshold, lobe FWHM on nose/forehead, and blown highlight count. Go if the
  lit forehead/nose highlight footprint moves into the UE range and the
  cheek sheen is not globally raised (mean ΔRGB doesn't worsen by >2).

Sources: <https://doi.org/10.1145/2614028.2615407> (Digital Ira slides)
· <https://docs.blender.org/manual/en/latest/render/shader_nodes/shader/principled.html>
(Coat/Sheen concepts).

### S4 — Melanin / haemoglobin concentration model + LUT

- **Gap:** a single scalar melanin and a scalar flush; the albedo already
  carries the look, so scalar tweaks fight it. Tissue colour variation (lips,
  eyelids, ears, cheek), "flush" maps and any future skin-tone controls need a
  additive model.
- **Algorithm:** per-texel melanin and haemoglobin (optionally oxygenation)
  concentration maps → absorb through a spectral basis → linear RGB via a 2D
  LUT (`LUT(melanin, haemoglobin) → linear RGB`, e.g. 64×64). Tsumura et al.
  extract the two chromophores by ICA; Donner & Jensen's multi-layer diffusion
  and Donner et al.'s layered heterogeneous model give the physically based
  direction. Practical first step: fit the existing 4K albedo into the
  2-parameter model (least squares on log RGB), store the residual as a
  detail map only if needed.
- **Data:** two scalar maps (or a fit from Head.png); LUT; baseline absorption
  basis. No extra textures shipped.
- **Licence:** papers only. No open code copied.
- **Rust/wgpu:** high; LUT fetch replacing the ad-hoc `melanin_gain`; the
  generator can write maps in `foreplay-persona`.
- **Tradeoff:** cheap at runtime, good for customisation and mental-health
  flush; not a transport model by itself; risk of fighting a painted albedo.
- **Probe → go/no-go:** compute 2-constituent fit error on the head albedo:
  go if mean ΔE00 ≤ 2 and the residual is low-frequency (no lost pores/lips);
  vary haemoglobin 0..1 and look for plausible reddening. No-go if the fit
  needs >2 chromophores to stay under ΔE 2 — keep the authored albedo.

Sources: <https://doi.org/10.1145/1201775.882344> (Tsumura 2003)
· <https://doi.org/10.1145/1073204.1073308> (Donner & Jensen 2005)
· <https://doi.org/10.1145/1409060.1409093> (Donner et al. 2008).

### S5 — Random-walk / multi-layer BSSRDF: offline reference and kernel fit

- **Gap:** our separable kernel weights are a fixed constant and the scatter
  radius is a scalar; they were never calibrated against a transport
  reference.
- **Algorithm:** use a true monolayer diffusion solution (Jensen 2001), the
  empirical profile of Christensen & Burley (sum of two exponentials, Pixar
  memo 15-04), or Blender's **Random Walk (Skin)** (Cycles, "radius
  automatically adjusted based on the texture color … mix of diffuse and
  specular transmission with custom IOR"). Run a brute-force random walk on a
  slab/head for a small thickness grid in Rust (rayon, seconds–minutes),
  then fit our 6 weights + per-channel radius curve so the runtime separable
  pass reproduces the reference profile. Use the same reference to validate
  S2's LUT. This approach does not ship a random walk; it ships a fitted
  kernel.
- **Data:** no new textures; the existing radius/weights stay the runtime
  contract, refitted.
- **Licence:** papers; Cycles source is GPL-2.0-or-later → read only. pbrt-v4
  (Apache-2.0) and Mitsuba 3 (BSD-3-Clause) have readable BSSRDF/hair
  implementations if needed as a sanity check.
- **Rust/wgpu:** offline only; runtime unchanged (just constants).
- **Tradeoff:** best accuracy per runtime cost on the current architecture;
  the fit is only as good as the assumed layer stack (we have no layer
  data). Not a substitute for spatially varying thickness (S7).
- **Probe → go/no-go:** compare fitted profiles on 3 slab thicknesses vs the
  Monte-Carlo reference. Go if mean relative profile error ≤ 5 % and R/G/B
  radii ordering matches. If not, don't touch the weights.

Sources: <https://graphics.stanford.edu/papers/bssrdf/>
· <https://graphics.pixar.com/library/ApproxBSSRDF/paper.pdf>
· <https://doi.org/10.1145/2010324.1964951>
· <https://docs.blender.org/manual/en/latest/render/shader_nodes/shader/principled.html>
("Random Walk (Skin)")
· <https://github.com/blender/blender/blob/main/intern/cycles/kernel/closure/bssrdf.h>
(GPL — read only) · <https://github.com/mmp/pbrt-v4>
· <https://github.com/mitsuba-renderer/mitsuba3>.

### S6 — Depth-aware separable SSS upgrade

- **Gap:** the current `fs_persona_sss_separable` blur is a fixed symmetric
  6-tap box scaled by `scatter_radius_mm*0.5*depth_optics.g` and has **no
  depth rejection** — it can bleed across the eyelid edge, nose wing, or the
  eye/nose boundary. It also ignores per-channel radii.
- **Algorithm:** Jimenez et al. 2010 screen-space perceptual SSS / 2015
  separable SSS: per-channel diffusion widths, 7 importance-sampled taps with
  jitter, and bilateral depth weights so irradiance only diffuses across
  connected surfaces. Read depth from the existing depth attachment; reject
  neighbours whose depth differs by more than a tolerance proportional to
  the radius. Reuse the existing H→V pass structure.
- **Data:** depth texture (exists), scatter/thickness maps (S7 would help).
- **Licence:** papers; no copied shader code.
- **Rust/wgpu:** medium. Two passes already exist; add a depth sample and a
  per-channel `vec3` radius; use a bilinear-friendly depth texture.
- **Tradeoff:** removes halo/bleed; small ALU increase; needs careful
  screen-edge handling and tune to avoid a hard transition at the nose.
- **Probe → go/no-go:** define a crease-leak metric: mean luma in a 6-px strip
  on the dark side of the nose/eyelid edge vs the bright side. Go if leakage
  halves while interior (cheek box) changes < 1/255 and cost stays under the
  current pass budget. Measure timing via a frame capture.

Sources: <https://www.iryoku.com/sssss/> · <https://www.iryoku.com/separable-sss/>
· <https://onlinelibrary.wiley.com/doi/10.1111/cgf.12529>.

### S7 — Thickness + curvature bake from the head mesh

- **Gap:** no per-texel thickness/scatter data on the face; per-vertex 2-byte
  optics exist in the legacy path only (default 0.55 when absent). S2/S3/S6
  all benefit from a thickness map.
- **Algorithm:** build a BVH over the head mesh (24,408 layout verts at LOD0;
  re-use the existing MHR / DNA geometry loader); for each texel centre of a
  512–1024² UV map cast a ray inward along −N until the next surface; store
  thickness (mm, e.g. R16F) and a curvature channel (R = thickness, G =
  curvature from the same BVH or from `fwidth`). Simple, deterministic, pure
  Rust. Distinguish skin from lips/nostrils with a coverage mask.
- **Data:** head POSITION/NORMAL/TEXCOORD_0 (already in `MhrPreviewBase`;
  the MC Tina DNA path has UVs too); one derived map per head. No authored
  SSS maps exist locally.
- **Licence:** geometry is ours/local reference; technique is standard
  (inward-ray thickness, Blender "Pointiness"/bake tutorials as reading).
- **Rust/wgpu:** offline CPU, trivial; store the map in `port_mounts/` for
  now (git-ignored), later in the persona asset. Ray count = 512² × 1 ≈ 262k
  rays, a few seconds with a decent BVH.
- **Tradeoff:** enables spatially varying scattering for the first time;
  thickness is ambiguous at intersecting/open meshes (eyelid vs eyeball) —
  mask/clamp; the DCC-painted thickness would be better but absent.
- **Probe → go/no-go:** bake a 512² thickness map. Go if < 60 s, > 95 % of
  face texels get a value, median ∈ [2, 15] mm, nose wing/ear < cheek/lip
  ordering holds; otherwise stop and fall back to screen-space curvature only.

Sources: `crates/foreplay-editor/src/super_persona_preview.rs` (`MhrPreviewBase`
UV/NORMAL) · Blender manual Pointiness/subdivision (geometry as reading)
· <https://docs.blender.org/manual/en/latest/render/shader_nodes/shader/sss.html>
(radius/scale/anisotropy semantics).

### S8 — NDF / normal-variance filtering (Toksvig, LEAN, Kaplanyan)

- **Gap:** GPU box-filter mips shrink averaged normals; the fragment
  renormalises but the shading distribution should get rougher. Probe P2:
  variance grows from 0 at mip 0 to **0.095 at mip 7–8** (mean normal length
  0.951). With α=0.5, α_eff≈0.587 (+17 %). This is not handled today.
- **Algorithm:** (a) Toksvig 2005: per-mip variance from averaged unit
  normals → scale gloss/roughness by ~sqrt(1−|mean n|²); (b) LEAN mapping
  (Olano & Baker 2010): store mean tangent normal and second moments (M1,M2)
  per mip — more accurate, slightly more texture memory; (c) Kaplanyan et
  al. 2016: filter the NDF itself using the covariance of the normal
  distribution → the most accurate for grazing angles and high roughness.
  Start with (a): compute `variance_mip` (R16F) in the same pass as
  `persona_material_mips.rs`, or from a compute shader over the base map;
  in the shader `alpha' = sqrt(alpha² + variance)`.
- **Data:** variance mip chain derived from any authored normal map (no new
  authored art). 1 channel / mip level.
- **Licence:** papers; GPU Pro / blog implementations are references only.
- **Rust/wgpu:** small: extend the mip job to write the variance (or a
  separate compute), add one sample in `fs_persona_mesh`. `textureSample`
  with derivatives already chooses the mip; sample the variance map with the
  same mip via `textureSampleLevel(..., textureNumLevels...)` or explicit
  gradient.
- **Tradeoff:** fixes sparkle/energy at distance and after filtering for
  almost no cost; adds a subtle roughness bias in detail-dense regions —
  this is physically right, not a bug. LEAN is more accurate but stores 3
  channels/mip; Kaplanyan is a bigger rewrite.
- **Probe → go/no-go:** log the actually sampled normal mip for the cheek
  box (or derive from texel density). If variance there < 1 %, skip. If ≥ 1 %
  (P2 suggests strongly positive at high mips), implement (a) and compare a
  moving-camera highlight stability capture and static ΔE; go if temporal
  sparkle/energy variance drops and static change is < 1 ΔE.

Sources: <https://doi.org/10.1080/2151237x.2005.10129203> (Toksvig 2005)
· <https://doi.org/10.1145/1730804.1730834> (LEAN 2010)
· <https://dl.acm.org/doi/10.1145/2977336.2977356> (Kaplanyan et al. 2016)
· <https://doi.org/10.1145/3306131.3317026> (Tokuyoshi & Kaplanyan 2019).

### S9 — Authored micro-cavity / micro-mask port

- **Gap:** the head uses `T_SkinMicro3_N` (micro normal) but not the paired
  `T_skinMicro3_CAV` cavity R channel. The material contract says micro cavity
  drives roughness/specular interpolation and concavity/convexity effects on
  **both head and body** ([`mhpkg-material-contract.md`](../mhpkg-material-contract.md)
  ·220–235). Today the face SRMF cavity is a scalar prior.
- **Algorithm:** sample `T_skinMicro3_CAV.R` at the same authored tiling 44;
  feed it as Persona SRMF.B (`cavity ← 1−CAV` or `CAV` as inverse; the
  contract puts the cavity into the roughness/specular interpolation, so
  match by A/B against the UE capture). If useful, derive flush from
  albedo chroma or `T_Skin_Microtiling_M` for the body. For the head,
  `T_Skin_Microtiling_M` is all-zero — do not expect mask weights there.
- **Data:** `T_skinMicro3_CAV` 1024² RGBA is already decoded locally
  (`port_mounts/persona-mc-tina-texture-pixels/`); no new asset.
- **Licence:** local reference art (ignored, never shipped).
- **Rust/wgpu:** tiny: add a texture binding or bake CAV into the SRMF prior
  tile; sample in the mesh shader at the same UV scale as the micro normal.
- **Tradeoff:** cheap detail restoration; risk of double-darkening cavities
  with the authored albedo's baked AO; needs the correct channel sign.
- **Probe → go/no-go:** apply CAV to cavity, re-render: go if cheek/forehead HF
  rises (toward 5.77/9.02) and 9-value mean |ΔRGB| does not worsen; no
  visible dark speckle. If no measurable move, revert.

Sources: [`mhpkg-material-contract.md`](../mhpkg-material-contract.md) ·220–235;
§1.1 channel map.

### S10 — Texture-space UV diffusion

- **Gap:** screen-space diffusion cannot share irradiance across disconnected
  surfaces (eyelid over eyeball) and is view-dependent; a UV-space blur is the
  alternative.
- **Algorithm:** render irradiance/stored light into UV space (unique chart
  per face island), blur there with per-channel diffusion widths (convolution
  on the chart with edge padding), then sample the result in the visible pass.
  Handles thin surface proximity without screen-space bleeding; costs fixed
  memory and needs seam/padding handling. Literature: separable SSS
  (Jimenez 2015) as the efficient convolution; DCC workflow "texture-space
  diffusion" from real-time character demos.
- **Data:** existing UV charts; chart ids/padding; one extra render target
  sized to the chart atlas (e.g. 1024² RGBA16F).
- **Licence:** papers; implement our own; no copied UV-blur shader.
- **Rust/wgpu:** moderate (new offscreen target and a UV-space chart pass).
  UVs must have no overlaps; the head has authored 4K UVs but the MC Tina
  parity example uses `v_persona = 1 − v_dna`; check seams.
- **Tradeoff:** best for beard/lip/eyelid seam-free look, but more complex and
  not needed to get the first win. Defer until S2/S6 show a residual that is
  clearly screen-space-unfixable.
- **Probe → go/no-go:** don't build until a screen-space baseline exists;
  then go if UV-space diffusion gives ≥10 % lower 9-value mean |ΔRGB| with
  no seam line in the nose/lip chart boundary and <1 ms cost.

Sources: <https://www.iryoku.com/separable-sss/>;
<https://onlinelibrary.wiley.com/doi/10.1111/cgf.12529>;
<https://www.iryoku.com/sssss/>.

### S11 — Eyelid aperture / expression calibration

- **Gap:** the neutral head's opening is wider than the UE capture: aperture
  boundary loops are 22.0×10.3 mm (mesh space); at 1280 the docs record
  visible sclera-like bboxes 35×33 / 33×34 px (UE) vs 87×36 / 79×34 px
  (pre-Round-9). P1 shows the lit eye still has components 25×21 + 16×16
  vs UE's 19×24.
- **Algorithm:** evaluate the same DNA v2.8 head at small `eyeBlinkL/R`
  values (existing `dna_v28` evaluator, `.eyeBlinkL/.eyeBlinkR` controls exist
  in the docs & evaluator) and/or a squint/lower-lid expression; render a
  small sweep (0.05, 0.10, 0.15, 0.20) and match the per-eye opening against
  UE. This is a pose change, not a shader constant: the shader lid arc is
  already calibrated to the neutral opening. If the sweep can't reach the UE
  width, a lid-shape morph stands in for the missing authored expression.
- **Data:** existing DNA + evaluator; no new texture.
- **Licence:** our DNA/reference; the neutral pose must remain available as
  an authoring default. Do not bake an expression as "neutral" silently —
  record it as a named pose.
- **Rust/wgpu:** trivial compute; re-skinned DNA head, same renderer.
- **Tradeoff:** may fix the eyelid read with zero geometry work, but it also
  changes the character's resting expression; the UE reference might simply
  have a squint pose. Do not conflate "expression parity" with "material
  parity". Blink also moves lash geometry/lids together.
- **Probe → go/no-go:** render the sweep; compute per-eye sclera-like area,
  bbox, and pupil coverage. Go if one fixed pose puts the lit eye ≤250 px
  without covering the pupil and the lid shape looks natural in the 4× crop;
  failure → new lid geometry/width morph (not a shader hack).

Sources: [`face-refinement.md`](../face-refinement.md) ·166–194;
`crates/foreplay-persona/src/dna_v28_eval.rs` (`.eyeBlinkL`);
`crates/foreplay-render/examples/persona_face_refinement.rs`
(aperture-envelope probe).

### S12 — Lash strand / card layer (the top gap)

- **Gap:** the comparison set has no lashes at all. The `eyelashes_lod0_mesh`
  exists (2,144 verts / 1,722 tris; bbox x −0.0509..0.0519, y 1.6126..1.6325,
  z 0.1087..0.1294 m) but was excluded because there is **no lash opacity or
  colour texture** in the 97 decoded sources. The look requests a `LongCurl`
  lash groom (melanin 0.3, redness 0.28, roughness 0.25, `enable_grooms`)
  and eyebrows.
- **Algorithm (first slice):** submit the existing lash mesh from the same DNA
  as its own submesh with an opaque keratin/fiber shading (no alpha map
  needed). Since the mesh is 1,722 tris of real strands, even a dark
  Marschner/Chiang-style fiber lobe (`R/TT/TRT`, melanin absorption) should
  read as lashes. If it is authored as cards, generate our own strands:
  sample root positions along the lid margin, sweep a quadratic/cubic curve
  out and up with a per-strand jitter, convert to ribbons or screen-space
  lines, shade with the Principled Hair/Chiang model. Use the look's
  `LongCurl` parameters for colour/roughness.
- **Data:** existing lash mesh + look groom parameters; no texture pixels.
  For the generator: lid-margin positions from the head mesh loop (already
  measured in Round 9: 52-vertex loops).
- **Licence:** Blender Principled Hair / Chiang 2016 / Marschner 2003 are the
  model references (Blender code GPL → no copy). MatMADNESS HumanShaders is
  MIT (code) + CC BY 4.0 (content) — reading reference; don't copy its
  textures. Write our own WGSL fiber shading.
- **Rust/wgpu:** medium. The renderer already has `PERSONA_HAIR_CARD_WGSL`
  (Kajiya-Kay + Marschner cards, alpha-dithered) and a hero-strand shader path
  (see docs); the least work is to route the lash submesh through the hair
  shader and/or add a small untextured fiber pipeline. The lash meshes are
  small (2k verts).
- **Tradeoff:** the highest "refined" signal per pixel; could slightly
  overdraw; needs anti-aliasing. No texture → procedural strands are fully
  ours and licence-clean.
- **Probe → go/no-go:** P1 gate: lid-strip luma (6 rows above lit sclera)
  from 32.4 to ≤20, fraction <60 from 0.84 to ≥0.95; lit-eye sclera-like
  346 → ≤300; close-up eye crop should show individual lashes and no
  see-through gaps. No-go if the opaque mesh reads as blobs; switch to the
  strand generator.

Sources: <https://docs.blender.org/manual/en/latest/render/shader_nodes/shader/hair_principled.html>
· <https://doi.org/10.1145/2775280.2792559> (Chiang 2016)
· <https://doi.org/10.1145/882262.882345> (Marschner 2003)
· <https://github.com/matmadness/HumanShaders> (MIT + CC BY 4.0)
· <https://www.sidefx.com/docs/houdini20.0/nodes/vop/kma_hair.html>
· [`face-refinement.md`](../face-refinement.md) ·166–194.

### S13 — Eyebrow reconstruction

- **Gap:** brows exist only painted in the 4K albedo. The look has eyebrow
  groom settings (`enable_grooms`), but no texture/groom payload is in the
  parity comparator. The lit-eye lid-strip probe is the lash analogue; the
  brow read is visibly soft/flat in the 1280 crop.
- **Algorithm:** two options: (a) use the look's groom data (if it carries
  brow curves in the current study) with the same fiber shader as S12; or
  (b) derive a brow mask from the painted albedo (dark hair pixels above the
  eye), then grow short curved strand cards along the flow direction; modulate
  alpha with a per-strand coverage. Do not double-darken: reduce the baked
  brow paint contribution if the strands cover it.
- **Data:** brow groom attributes (existing docs list grooms), else a computed
  mask from the albedo; no new art.
- **Licence:** same hair model references; own generator.
- **Rust/wgpu:** S/M: can reuse S12 shading; generation is a small CPU pass.
- **Tradeoff:** strong perceived refinement on close-ups; contributes little
  at full-body distance; risk of looking "stickered" if direction/density are
  uniform.
- **Probe → go/no-go:** define a brow ROI (above each eye, outside the sclera
  bbox), measure HF energy and dark-pixel coverage vs UE; go if HF rises and
  the coverage histogram becomes bimodal like hair, with no double-darkening
  of the brow. Ship only if the 4× crop looks better.

Sources: `mhpkg-look-import.md` (grooms flag); S12 sources.

### S14 — Authored iris pattern or improved original procedural iris

- **Gap:** no `Iris006` in the 97 decoded sources; the procedural iris is
  radial-clean, the UE capture has irregular brown fibres, crypts and a
  darker limbal edge. Round 9 already added rim darkening and cut the
  collarette.
- **Algorithm:** (a) if the authorised authored route is used, sample an
  authored Iris006-derived albedo on the eyeball UVs (the Studio
  `authored-eye-import` path already samples eye color maps + normal maps);
  (b) otherwise improve the procedural generator with angular-frequency
  variation, fibre wedges with per-angle noise, a collarette contraction
  ring, crypts (small dark lacunae), and a colour gradient from iris root to
  limbus; keep pupil dilation/clamping and the existing corneal refraction.
- **Data:** authored map (not in the parity sources) or procedural noise;
  0 new assets for the generator; deterministic seed.
- **Licence:** local authored art not shipped; procedural generator is ours.
- **Rust/wgpu:** easy: WGSL math (2D noise in polar coords); no extra passes.
- **Tradeoff:** visible at board scale; iris quality is less important than
  the lash line/lid for the first read; procedural iris will never match a
  photo exactly.
- **Probe → go/no-go:** compare the iris ROI (e.g. 64×64 around each iris
  centre) spectral radial power / histogram vs UE; go if the radial spectrum
  becomes more broadband while the limbus ordering stays. Also A/B with the
  authored eye import path and pick the permitted one.

Sources: [`mhpkg-visual-board.md`](../mhpkg-visual-board.md) ·1020–1099;
[`authored-eye-import.md`](../authored-eye-import.md).

### S15 — Layered corneal / lacrimal surfaces + tear film

- **Gap:** no corneal shell, no lacrimal layer in the parity comparator; the
  procedural eye approximates the tear line. The eye-edge study records 276
  authored eye-edge vertices, 552 shell vertices, their weights, UVs, three
  pose samples, authentic eye-edge masks and lacrimal normals.
- **Algorithm:** get the authored eye-edge and eye-shell primitives into the
  comparator (the Studio optical-layers path already appends them; adapter
  documented in `authored-eye-import.md`). Draw with the existing depth-tested
  alpha-over path (wet edge 0.015 max opacity, roughness 0.22, tiled normal
  detail; shell: UV shadow attenuation) — then add the missing live
  scene-colour sampling/screen-space refraction separately. For the
  procedural parity eye, a refractive shell can be added to the existing
  `PersonaEyeGpuPass` rather than another renderer.
- **Data:** local lacrimal study (not in the parity tile), eye-edge masks,
  lacrimal normals. The face-refinement example already builds `eyeEdge` and
  `eyeshell` surfaces (it prints them as omitted parts), so the first mesh
  test needs no new loader.
- **Licence:** local reference; anatomic papers read-only (Francois 2007,
  Biomimetic eye 2019); OpticSim.jl MIT for anatomical numbers.
- **Rust/wgpu:** medium; alpha-over path exists in Studio; the eye pass needs
  an extra transparent draw and depth-test ordering; refraction via current
  ray-sphere is already there.
- **Tradeoff:** improves highlight shape/tear-line catchlight and the
  "wetness" read; more geometry & sort order. The eye highlight footprint
  is 75 vs 20 px, so this is the natural next fix after the aperture/AO.
- **Probe → go/no-go:** eye-band ≥350-sum bright px 75 → ≤40, peak 607 → ≤580,
  sclera mean within ±3 of current, plus a visible tear-line highlight in
  the 4× crop. No ghosting/over-refraction.

Sources: <https://doi.org/10.1145/1278780.1278852> (Francois et al. 2007)
· <https://history.siggraph.org/learning/biomimetic-eye-modeling-deep-neuromuscular-oculomotor-control-by-nakada-lakshmipathy-chen-ling-zhou-et-al/>
· <https://github.com/microsoft/OpticSim.jl> (MIT)
· <https://github.com/matmadness/HumanShaders> (eye + eye wetness, MIT)
· [`authored-eye-import.md`](../authored-eye-import.md).

### S16 — Sclera vascularity + scleral subsurface

- **Gap:** current sclera is a flat tint (`[0.55,0.47,0.42]` after Round 9; the
  authored tint was rejected because it brightened it). UE's sclera has warm
  corners, attenuation and faint vascularity. The authored sclera/eye-edge
  textures exist in the Creator export (not in the parity comparator).
- **Algorithm:** add a low-contrast procedural vein network (world/UV-anchored
  noise, thin red strands near the canthi) plus scleral SSS wrap/thickness
  darkening and a limbal gradient; or sample authored sclera maps when the
  authorised eye route is used. Keep the sclera-like mean ≈ (115, 99, 92)
  from Round 9.
- **Data:** procedural or local authored sclera maps.
- **Licence:** local authored maps not shipped; our generator.
- **Rust/wgpu:** easy (WGSL noise, existing eye pass uniforms).
- **Tradeoff:** subtle at this scale; could hurt the sclera-like classifier
  if it darkens/changes chroma — measure carefully.
- **Probe → go/no-go:** sclera-region vein contrast (std of low-pass chroma)
  increases while sclera-like mean stays within ±4/255; don't proceed if the
  aggregate metric only changes via classifier noise.

Sources: `authored-eye-import.md`; S15 sources.

### S17 — Socket / eyelid ambient occlusion + lighting calibration

- **Gap:** P1's shadow-eye finding: UE's viewer-left eye is dark (0
  sclera-like px) while Persona's is lit (234 px). The UE default-light remap
  is heuristic ([`mhpkg-visual-board.md`](../mhpkg-visual-board.md) ·961–995)
  and the procedural lid shadow is an arc in eye shader space, not the real
  brow/socket occlusion.
- **Algorithm:** (a) bake or screen-space compute a horizon-based AO/bent
  normal for the face and feed it into ambient + eye socket darkening; (b)
  add an eyelid cast-shadow term on the eye from the actual head geometry
  (shadow map exists: 16-tap PCF), and/or (c) re-check the fill/ambient
  light scale using the real matched UE light values rather than only the
  image-space luma match. Evaluate per-eye.
- **Data:** depth/geometry, existing shadow map; no new textures (SSAO from
  depth is cheap).
- **Licence:** horizon-based AO literature/own implementation; UE light
  numbers are local measurements only.
- **Rust/wgpu:** s/m; depends on path: SSAO pass in the offscreen scene or a
  CPU-baked AO map (from S7 bake) sampled in the current path.
- **Tradeoff:** fixes the aggregate "sclera area" number partly by making
  the shadow side match; avoid over-darkening the lit side; do not game the
  metric with global exposure.
- **Probe → go/no-go:** shadow-eye sclera-like 234 → ≤40 while lit-eye
  sclera-like changes ≤10 % and the forehead/cheek region means move ≤1
  ΔRGB; then the aggregate is no longer confounded.

Sources: [`mhpkg-visual-board.md`](../mhpkg-visual-board.md) ·961–995;
[`face-refinement.md`](../face-refinement.md) ·117–158; Probe P1.

### S18 — Offline Monte-Carlo fit / differentiable SSS / tiny neural proxy

- **Gap:** a single calibrated transport model instead of the hand-tuned LUT
  / kernel; the 2026 differentiable SSS line (e.g. "A Lightweight
  Differentiable Method for Real-Time Skin Rendering and Digitization",
  arXiv 2611.14451) optimises spatially-varying base texture and scattering
  distances from single-view captures.
- **Algorithm:** run an offline random-walk/diffusion simulation over a
  parameter grid (N·L, N·V, curvature, thickness, melanin/haemoglobin,
  roughness) in Rust; bake a LUT or fit a small MLP (e.g. 6→16→8, evaluated
  in WGSL); optionally use the differentiable model only to fit parameters
  offline. Not a neutral network shipped with learned weights from a
  third party (licence/weight provenance unknown), only our own fit.
- **Data:** offline compute; no new authored art.
- **Licence:** papers; train ourselves. Check the arXiv paper license
  separately before using more than the idea.
- **Rust/wgpu:** offline training in Rust; runtime is a LUT or tiny MLP
  (float math). High effort; only justified if S2/S5 leave visible error.
- **Tradeoff:** can unify PSS + SSS + specular; risk of overfitting the
  synthetic model; no ground-truth photo capture exists to validate.
- **Probe → go/no-go:** hold out grid points; go if max relative error ≤2 %
  vs the Monte-Carlo reference and the runtime cost is ≤ a 2D LUT; otherwise
  keep the hand LUT.

Sources: <https://export.arxiv.org/abs/2611.14451>
· <https://graphics.pixar.com/library/ApproxBSSRDF/paper.pdf>
· <https://www.pbr-book.org/3ed-2018/Volume_Scattering> (BSSRDF theory).

### S19 — Procedural Super Persona skin-synthesis upgrade

- **Gap:** the Studio Super Persona preview's skin look is one synthetic
  512 px `PersonaSkinRegion::Body` tile (albedo/normal/SRMF) repeated 16× over
  the MHR `TEXCOORD_0` atlas; no per-chart authored regions, no thickness map,
  no SSR. It reads dark-ish and generic.
- **Algorithm:** (a) split the single 8 cm tile into 2–3 scales: low-frequency
  chromophore variation (S4), mid-frequency pore/cavity fields, high-frequency
  micro normal; (b) generate cavity as SRMF.B and flush masks per region
  (forearm vs palm vs torso) where the MHR atlas permits; (c) break tiling
  with hex-tiling / hash offset or UV-chart-aware variation; (d) add a
  thickness proxy (e.g. constant by region or from the MHR geometry) and wire
  S2's LUT; (e) confirm the existing material-mip path covers the generated
  tile and log the sampled mip (no generator-owned mip chain is needed).
- **Data:** procedural only; any learned statistics should be ours.
- **Licence:** our generator; procedural skin generation reading:
  "An Artist-Friendly Method for Procedural Skin Generation and
  Visualisation in Houdini" (SIGGRAPH 2024 Talks, ACM) and Blender bump/
  noise workflows.
- **Rust/wgpu:** generator is CPU (`foreplay-persona::skin_synthesis`);
  runtime already samples the maps. Medium work, no new dependency.
- **Tradeoff:** directly improves the promised Super Persona preview path,
  not the MC Tina parity tile; lower urgency than #1–#3; good parallel work
  for the unowned "original generator only first slice".
- **Probe → go/no-go:** use the existing preview example; measure generated
  tile variance per channel, tiling visibility (autocorrelation at the repeat
  lag), and HF energy on a 768 render; go if tiling autocorrelation falls and
  HF rises vs the current tile without seams. Use the preview's manifest
  digest for determinism.

Sources: [`super-persona-preview.md`](../super-persona-preview.md) ·86–126,
·289–313; <https://dl.acm.org/doi/fullHtml/10.1145/3641233.3665166>
· <https://docs.blender.org/manual/en/latest/render/shader_nodes/displacement/bump.html>.

---

## 4. Ranked plan

### Rank 1 — Lash + brow layer (S12, S13)

**Why.** Lashes are the largest wholly missing element in the "face" read.
The comparator excludes the existing lash mesh, and brows are only paint.
Probe P1 finds the strongest quantitative support: the 6-row band just above
the lit-eye sclera is mean luma **32.4** in Persona vs **11.4** in UE (the
same band is 16 % ≥ luma 60 in Persona, 0 % in UE) — i.e. the reference has a
dark lash line where we have bare lid. The lash geometry already exists; the
only missing thing was an opacity/colour map, which means the first slice can
avoid new authored assets entirely by using opaque fiber shading / own
generated strands.

**Slice (ordered).**

1. Gate: print per-eye connected components + the lid-strip metric (P1) next
   to the current aggregate (`eye-band`).
2. Submit the existing `eyelashes_lod0_mesh` in the parity comparator with
   opaque keratin/fiber shading (own WGSL); no texture. If the mesh is an
   alpha card atlas without usable coverage, generate own lash strands from
   the lid-margin loop with the look's `LongCurl` colours (melanin 0.3,
   redness 0.28, roughness 0.25).
3. Brows: same fiber shader; either the look's brow groom or strands seeded
   from a computed brow mask (derived from the painted brow in the albedo).
4. Review the 4× eye crop (like the Round-9 zoom boards) plus the numeric gate.

**Gate.** lid-strip 6-row mean luma ≤ 20 and fraction < 60 ≥ 0.95; lit-eye
sclera-like ≤ 300; no pupil occlusion; 4× crop passes human review. If not,
report no-go and stop before generating large strands.

### Rank 2 — Skin transport stack (S2 + S7 + S3; run S8 as its quick fix)

**Why.** The region channel means are off by **10.17 / 255** on average and
the error has structure: cheek is too bright/red (+14.7 R), nose and forehead
too dark (−23.5 / −12.7 R). This is what a missing terminator/transport model
does. Both cheek and forehead HF are ~2.05× lower than UE (a systematic
detail/filtering loss). S2 is the best quality-per-line transport fix; S7
unlocks per-texel thickness; S3 converts the single roughness prior into the
two-lobe behaviour the reference has. S8 is a two-line roughness correction
that the P2 probe says is already needed.

**Slice (ordered).**

1. **Quick, shader-only:** S8 normal-variance roughness using variance mips
   (or LEAN second moments); S9 CAV port into cavity at tiling 44; promote
   the raw micro composite to `after` (the documented follow-up).
2. **S2 PSS LUT** with curvature from screen-space derivatives (no asset
   bake). This is the cheapest first look at the terminator.
3. **S7 thickness/curvature bake** from the head mesh; feed LUT/SSS radius.
4. **S3 dual-lobe specular** weights from per-texel roughness + seam masks;
   eventually refit separable weights via S5.

**Gate.** 9-value mean |ΔRGB| ≤ 7.6 (from 10.17); cheek HF ≥ 3.6 and forehead
HF ≥ 5.8; no loss of the existing no-blowout property (all-channel ≥245
remains 0 in the eye band); no new aliasing on a moving-camera capture. Do
not land a step that only changes global exposure.

### Rank 3 — Eyelid aperture + socket shadow calibration (S11, S17)

**Why.** P1: the lit UE eye has 244 sclera-like px vs Persona 346 (1.42×),
and the UE shadow eye has **0** vs Persona 234. A blink/lid sweep is a cheap
way to test the geometry hypothesis; a socket AO / eyelid-shadow term is
the cheap way to fix the shadow side. The aggregate 2.3× number must not be
used as the sole gate until both parts are separated.

**Slice (ordered).**

1. Land the per-eye gate (gate in Rank 1 step 1).
2. Sweep `eyeBlinkL/R` (0.05 / 0.10 / 0.15 / 0.20) on the same DNA, render
   each, and compare lit-eye component area + lid contour to UE.
3. Add a socket AO/eyelid contact-shadow term driven by the actual head
   geometry (horizon AO or a baked AO map from S7; not a scalar).
   Optionally re-check the fill/ambient scale for the shadow side.
4. If blink cannot reach the opening: add a lid-width/shape morph (or accept
   the wider geometry and record it). Do not hide it with a shader hack.

**Gate.** lit-eye sclera-like ≤ 280; shadow-eye ≤ 40; lid-strip gate as
Rank 1; lit-eye region means unchanged within 1 ΔRGB; natural open-eye pose.

### Quick wins to slot before/with Rank 2 (in order)

| Order | Action | Evidence | Why so cheap |
| ---: | --- | --- | --- |
| Q1 | Promote the **raw micro composite** to the `after` tile | documented Round-9 follow-up; HF raw = 2.81 / 4.41 vs prefiltered 2.29 / 3.36 vs UE 5.77 / 9.02 | already rendered by the example; flips one selector |
| Q2 | **S8** variance-aware roughness | P2: variance 0.095 at mip 7–8; α=0.5 → α_eff≈0.587 | variance mips + one shader line |
| Q3 | **S9** `T_skinMicro3_CAV.R` into cavity at tiling 44 | contract ·227–235; local texture already decoded | one extra sample |
| Q4 | **S6** depth-weighted separable blur | current blur has no depth rejection / per-channel radius | 2 passes already exist |

### Later / conditional

- **S15 → S16 → S14** (corneal/lacrimal layers, sclera vascularity, iris) —
  authored eye layers are already implemented in the Studio optical-layers
  route (`authored-eye-import.md`); the parity comparator is the remaining
  user. Do this after Rank 3 because it acts on the eye's "wet" highlight
  footprint (75 vs 20) and iris texture, which are smaller than the lash
  line in the read.
- **S4** melanin/haemoglobin and **S19** procedural skin-synthesis generator —
  strong for customisation and the Super Persona preview; not needed to move
  the MC Tina tile.
- **S5 / S18** offline reference/fit — use to re-derive constants when the
  transport stack is in; not a standalone deliverable.
- **S10** texture-space diffusion — defer until screen-space residual is
  proven unfixable.

### Do not do

- Do not import Blender Cycles WGSL/GLSL (GPL-2.0-or-later) or UE shader
  source into `foreplay-render` (MPL-2.0 runtime). Read for ideas only.
- Do not copy textures from a Creator export, Iris006, or third-party skin
  material into the repo. Local reference assets stay in ignored
  `port_mounts/`; only original generator output may ship.
- Do not run a real-time random-walk SSS or aim a path tracer at the hero
  preview; fit/offline reference only (S5/S18).
- Do not fix the aggregate sclera-like count by globally darkening the face.
  The per-eye gate exists exactly to prevent that.
- Do not trust the "same camera" claim for pixelwise eye diffs — P1 measured
  a ~46 px vertical offset between the two 1280 tiles.

---

## 5. Proposed numeric gates for the next round

These are *proposals* derived from the existing Round-9 numbers and the two
probes; they are not an acceptance receipt. All 1280×1280, sRGB bytes, same
matched lights/camera as `persona_face_refinement`.

| Metric | Current (after / eye-refined) | UE reference | Proposed go |
| --- | ---: | ---: | ---: |
| mean absolute RGB error over the three documented boxes (9 channel values) | 10.17 | 0 | **≤ 7.6** |
| cheek HF (mean abs Laplacian luma, box 790,570-850,650) | 2.81 | 5.77 | **≥ 3.6** |
| forehead HF (box 560,300-700,400) | 4.41 | 9.02 | **≥ 5.8** |
| eye-band sclera-like, aggregate (for continuity with Round 9) | 585 | 255 | report; not a sole gate |
| sclera-like, viewer-right **lit** eye | 346 | 244 | **≤ 280** |
| sclera-like, viewer-left **shadow** eye | 234 | 0 | **≤ 40** |
| 6 rows above lit-eye sclera: mean luma | 32.4 | 11.4 | **≤ 20** |
| same strip: fraction with luma < 60 | 0.84 | 1.00 | **≥ 0.95** |
| eye-band bright footprint (sum ≥ 350) | 75 | 20 | **≤ 40** |
| eye-band peak pixel sum | 607 | 553 | **≤ 580** |
| near-white pixels (all channels ≥ 245) in eye band | 0 | 0 | **stay 0** |

Housekeeping that must accompany the gate: per-eye connected components
(≥8 px), sclera-like bbox, and a small 4× eye crop board. Also print the
vertical offset / alignment between the UE tile and the Persona tile so it is
obvious the numbers are ROI statistics, not pixelwise parity.

---

## 6. First step (hand-off brief)

**One PR: `eye-band gate v2` + existing lash mesh submitted.**

1. **Gate v2 (analysis only).** In the `persona_face_refinement` example
   (or a sibling small binary) print for every tile:
   - the existing exact `eye-band` line, unchanged (continuity);
   - 4-connected sclera-like components per eye: n, bbox, width×height;
   - the P1 lid-strip: for each lit-eye component, the mean luma and fraction
     <60 in the 6 rows immediately above its top row across its x span;
   - the vertical alignment between the UE and Persona sclera bboxes.
   Keep the existing ROI/criterion (`max>100 && max−min<45`,
   `x 380..900, y 490..600`).
2. **Lash first slice.** Read `eyelashes_lod0_mesh` from the same DNA
   (it is part of the decoded LOD0 geometry; the example already builds the
   `eyelashes`, `eyeEdge` and `eyeshell` surfaces and only prints them as
   "omitted-by-verified-parity part") and submit the lashes as their own
   submesh, separate from the head /
   teeth / two eyes. Shade it with opaque keratin/fiber shading: no authored
   opacity or colour texture exists. If the mesh only reads with alpha cards,
   stop that attempt and switch to generating own strands from the lid
   margin (S12) using the `LongCurl` look parameters. Do not add any external
   asset.
3. **Render & compare.** Output the three tiles (after, eye-refined, +lashes)
   at 1280 and a 4× eye crop; print gate v2 for all. Use the same lights and
   camera as the existing example.
4. **Go/no-go.** Go only if: lid-strip mean ≤20 and fraction <60 ≥0.95;
   lit-eye sclera-like ≤300; no pupil occlusion; a human quick look (or the
   lead) says the lashes read as lashes. If it fails, write down which
   counter moved and stop; do not tune other knobs in the same PR.
5. **Do not** touch the shader lighting or global exposure in this PR; the
   point is to isolate the lash layer and to freeze the new per-eye gate.

Expected size: one example/report edit + one submesh dispatch + (if needed)
one small strand generator. No changes to the core mesh shader are required
if the hair-card/fiber path is reused. Est. 1–2 days.

---

## 7. Licence and clean-room summary

| Source | Licence | Use in a runtime crate |
| --- | --- | --- |
| This repo (`foreplay-render`, `foreplay-persona`) | MPL-2.0 / project split per AGENTS.md | own code only |
| MC Tina reference maps, DNA, captures (`port_mounts/`) | local reference, ignored | never shipped; read for measurement |
| Blender manual & Cycles source (`bssrdf.h`, `bsdf_*hair*.h`) | manual is docs; source **GPL-2.0-or-later** | concepts only; **do not copy code** |
| Houdini docs / tutorials / Karma Hair VOP | proprietary docs/tutorials | read for method; no code/text copy |
| `MatMADNESS/HumanShaders` | code MIT + content CC BY 4.0 | reading reference; if code reused → MIT notice; don't copy textures |
| `godotengine/godot`, `mrdoob/three.js`, `Orillusion/orillusion` | MIT | reading reference; notices if reused |
| `mmp/pbrt-v4` | Apache-2.0 | reading reference; notice if reused |
| `mitsuba-renderer/mitsuba3` | BSD-3-Clause (LICENSE file) | reading reference |
| `microsoft/OpticSim.jl` | MIT | eye anatomy reference |
| `AcademySoftwareFoundation/MaterialX` | Apache-2.0 | optional BSDF schema reference |
| Papers (Jensen 2001, Christensen-Burley 2015, Jimenez 2010/2015, Penner GPU Pro 2, d'Eon-Irving 2011, Donner 2005/2008, Tsumura 2003, Chiang 2016, Marschner 2003, Kaplanyan 2016, Tokuyoshi 2019, LEAN 2010, Toksvig 2005, Francois 2007, arXiv 2611.14451 …) | paper copyright | implement from the described method; do not copy figures/text |
| UE 5.9 material contract | proprietary; only our own reflection notes in this repo | never copy its shader or assets; the numbers in `mhpkg-material-contract.md` are local notes |

Unreal/MetaHuman textures must not enter the repo. The parameter/channel
contract in `mhpkg-material-contract.md` is our own read-only reflection; it
is also why the SRMF channel remap in §1.1 matters.

---

## 8. What was not verified / open questions

- No GPU build or render was run by this task. Every pixel number is quoted
  from the local docs or is one of the two CPU probes (P1/P2) on the existing
  PNGs. The probes are read-only and lived in `/tmp`.
- Did not measure the actually sampled normal mip (texel density) — do it by
  logging the derivative / selected mip in the shader; P2 is an upper
  bound on the possible correction, not a proof of which mip is used.
- The UE tile and the Persona tile are vertically misaligned (P1); any
  pixelwise diff over the eyes should be dropped unless re-aligned. Check
  whether the UE reference capture's camera/target differs from the
  "matched" claim; this is a measurement bug in the current round-9 report.
- Whether a blink/squint can produce the UE opening was not tested (S11).
  If not, a lid-shape morph will be needed.
- Whether `eyelashes_lod0_mesh` reads correctly as opaque geometry is not
  tested; the fallback is generated strand cards.
- The authored Studio eye route (authored-eye-import.md) may already supply
  iris/sclera/lacrimal layers for that path; the parity MC Tina comparator
  does not use them. Don't double-implement; decide which path the
  comparison is measuring.
- Links were checked on 2026-12-20 (HTTP 200 or repository/license lookup).
  ACM/DOI links sometimes return 403 to `curl` via bot protection but are
  valid citations; no copied code comes from them.

---

## 9. Round 10 result — first slice implemented (2026-12-20)

Implemented in `crates/foreplay-render/examples/persona_face_refinement.rs`
only (no library shader change):

- **eye-band gate v2** is printed for UE, `after`, `eye-refined` and
  `eye-refined-lashes` after the old aggregate line. It splits the sclera-like
  mask at x=640, reports all-side pixel totals, 4-connected components of
  ≥8 px with bboxes, and the 6-row lit lid-strip mean luma / frac<60. (The
  side totals are all mask pixels: eye-refined lit 350 vs component sum 346.)
- **`eye-refined-lashes`**: the existing `eyelashes` surface is now its own
  submesh (`is_hair_or_eyelash: true`, no albedo/normal/SRMF texture, constant
  keratin tint `[0.060,0.035,0.022,1]`). No new texture or shader. This is the
  implemented S12 first attempt.
- **Results:** UE lit 249 (244 comp, 19×24), shadow 6; eye-refined lit 350
  (242+104), shadow 235 (213+21), lid strip 32.4 / 0.84; eye-refined-lashes
  lit 347, shadow 234, lid strip **17.2 / 0.96**; old aggregate 585 → 581.
  Lid-strip gate passes. Lit-eye ≤300 fails (347), shadow ≤40 fails (234).
  The 4× crop shows the mesh is opaque polygon lash cards: chunky dark blocks
  covering the corneal catchlight at (764,523) (pixel sum 607 → 28; band peak
  607 → 365, so the "peak ≤580" pass is occlusion, not quality).
- **Verdict:** gate v2 accepted as the new per-eye diagnostic; opaque lash
  mesh kept as a diagnostic tile only (`face-refinement-eye-refined-lashes.png`),
  not promoted to the recommended tile. Next S12 step is own generated lash
  strands (or procedural UV coverage) from the lid-margin loops, then the same
  gates. Boards: `face-refinement-eye-v2-board.png`, `-zoom.png`, `-crops.png`
  in the ignored `face-refinement/` directory. 3 example tests pass:
  classifier thresholds, per-eye components/bbox/lid-strip, lash submesh has
  no texture binding.
- The old tile hashes reproduced byte-for-byte; the example still renders the
  same 10 old tiles plus the one new diagnostic tile.

## 10. Round 11 result — owned procedural lash strands (2026-12-20)

Implemented the S12 fallback in the same example (`generate_lash_strands`):
deterministic SplitMix64 (seed `0x5EED_1A54_0000_0001`) strands sampled from
the neutral head's 52-vertex eye-aperture boundary loops. 260 upper + 80 lower
strands per eye, 5-segment tapered ribbons (12 verts / 30 indices each) =
8,160 verts / 6,800 tris; no authored lash mesh or texture; hair path,
`is_hair_or_eyelash: true`, UV u across / v along, tint
`LASH_STRAND_TINT [0.040,0.023,0.015,1]`.

Key geometry finding: the aperture loop's z spans 0.10949..0.11856 m and the
lid skin above the eye is z≈0.1180..0.1215 m over the first 7 mm above the
eye centre. A mostly-up strand is buried (first attempt changed only 4
pixels; v2 numbers unchanged). Working parameterisation: root at the
frontmost loop z, leave the rim forward (+z) first, then curl up/down.

New tile `eye-refined-strands` (only change vs `eye-refined`):

| metric | eye-refined | eye-refined-strands | UE |
| --- | ---: | ---: | ---: |
| lit-right sclera-like | 350 | 350 | 249 |
| shadow-left sclera-like | 235 | 233 | 6 |
| lid-strip mean luma | 32.4 | **17.3** | 11.4 |
| lid-strip frac<60 | 0.84 | **0.99** | 1.00 |
| band peak | 607 at (764,523) | 607 at (764,523) | 553 |

Lid-strip gates pass (≤20, ≥.95). Lit-eye ≤300 and shadow-eye ≤40 still fail
(lashes do not narrow the aperture); catchlight is preserved (unlike the
Round-10 opaque cards: 365 peak, 28 at the catchlight pixel). 6,485
whole-image pixels change vs eye-refined (5,700 in band). Visual residual:
heavy dark band with no-AA jagged edges at 4×; needs an art pass, brows
still painted only. S8 variance/roughness not applied. Full write-up,
artifact hashes and boards: [face-refinement.md Round 11](../face-refinement.md).

## 11. Round 12 result — S8, soft lash art, socket AO (2026-12-20)

Implemented in `persona_gpu.rs`, `persona_skin_eye_gpu.rs`, and the example:

- **S8**: `PersonaGpuFrameDispatch::micro_normal_variance` (default false) →
  `micro_normal_controls`; `fs_persona_mesh` reads the sampled normal map as an
  unnormalised box-filtered normal, `var = clamp(1 − dot(map_raw,map_raw),0,.25)`,
  and `roughness_with_normal_variance(r,v)=sqrt(sqrt(r⁴+v))` on both GGX lobes.
  Isolated `eye-refined-s8`: v2 gates unchanged, HF 2.29→2.25 / 3.36→3.35;
  109 px >6 vs eye-refined. Wiring validated by a render test; visible effect
  is small at this camera (sampled mip variance ≪ mip-7 9.5% ceiling).
- **Soft lash art**: `LashStrandStyle`; ROUND11 unchanged (hash restored
  2c395492…), SOFT = 170 upper + 48 lower/eye, root .34/.20 mm, tip .03 mm,
  taper 1.2, lengths 5.2/1.8 mm with wider jitter, tint [.075,.045,.030].
  5,232 verts / 4,360 tris. lid strip 32.4→26.5, frac .84→.96; lit 350,
  shadow 235, catchlight 607, HF 2.29/3.36. Mean ≤20 not met (intended
  lighter/thinner trade-off; Round-11 dense style was 17.3/.99).
- **v12 candidate** (soft + S8 + raw composed normal): lid 26.6/.96, lit 350,
  shadow 235, catchlight 607, HF **2.60/4.38** (vs 2.29/3.36).
- **Socket AO**: `PersonaEyeLookOverride.socket_ao` → `iris_shape.w`; extra
  `upper_ao*corner_ao` factor. At 0.9 `eye-refined-v12-socket`: lit **298**
  (first pass of ≤300), shadow **196** (still far from ≤40), lid 25.6/.97,
  catchlight 606, HF 2.60/4.38, aggregate 585→494. Analytic gain, not SSAO;
  no parity claim. UE 5.79/9.24 for reference under the example's `box_hf`.

`eye-refined` remains hash-identical (5fd5b03b…); details, artifact hashes
and boards in [face-refinement.md Round 12](../face-refinement.md).

## 12. Round 13 result — owned procedural brow layer (2026-12-20)

The geometric brow band sampled from the 4K head albedo is smooth (luma
118–131; no dark brow cluster), so the old "brow only paint" assumption was
not borne out. Round 13 adds 260 deterministic short keratin fibres per brow
(520 total, 6,240 verts / 5,200 tris) by area-weighted sampling of front-facing
head triangles in an arched band (`center.y + .0085 + .0028(1−u²)`, half-width
.0155, half-thickness .0016 m); 4.2 mm length × .60–1.25, root .18 mm → tip
.022 mm, tint [.043,.026,.016], flow field tangent + .32 normal lift.
Clearance from the sampled skin point: min **+0.0154 mm**, mean **+.8717 mm**
(no-pierce tangent-plane proxy; unit test). 1,700 attempts for the 520 roots.

Brow-band boxes (lit-right 690,465–820,515; shadow-left 440,465–570,515):
`eye-refined` 34.6/.762 and 8.4/.976 → `v12-brows` / `v13` **30.6/.797** and
9.2/.996 (shadow box near-black; mean +0.4 from sheen, frac<60 still deepens).
v12-socket → v13: 3,129 px >6 (max 178). Eye gates unchanged by brows:
**v13 = 298 lit / 196 shadow, lid 25.6/.97, catchlight 606, HF 2.60/4.38**.
Full-shadow eye, lid-strip mean ≤20, and brow shape/tint parity remain open.
Details, hashes and v13 boards: [face-refinement.md Round 13](../face-refinement.md).

## 13. Round 14 result — real key-shadow occlusion in the eye pass (2026-12-21)

Added the scene's 2048² key shadow map to the procedural eye pass (bindings
3/4, comparison sampler), extended `PersonaEyeUniforms` 272→368 bytes with
`shadow_view_proj` + mesh-compatible `shadow_params` + `shadow_strength`, and
`PersonaEyeLookOverride.shadow_occlusion` (default 0). The eye WGSL samples the
same 16-tap Poisson PCF as the skin shader (`sample_eye_key_shadow_pcf`) with
the actual key light direction; visibility scales direct sclera/iris
irradiance and a 35 % ambient AO link. Specular is left unshadowed because
the map includes the eyeball: the first pass killed the catchlight
(607→350) until that was fixed.

v14 = v13 + shadow_occlusion 1.0: **shadow-left 196→36 (≤40 PASS), lit-right
298→215 (≤300 PASS), lid-strip 25.6→25.3 (mean still fails ≤20, frac .96
passes), catchlight 606 preserved, HF 2.60/4.38.** Sclera bbox mean luma lit
65.6→57.6 / shadow 67.8→26.7; 1,846 px >6; aggregate 494→251. Defaults and
round-13 hashes are byte-identical. Remaining: lid-strip mean, brow/tint
parity, single-key shadow limitations. Details/hashes:
[face-refinement.md Round 14](../face-refinement.md).

## 14. Round 15 result — soft-dense lash coverage closes lid-strip (2026-12-21)

`eye-refined-v15` = v14 + new `LASH_STYLE_SOFT_V15` (`dense_strands` flag).
Same generator/aperture roots/seed and soft length jitter; upper roots
170→360, upper length 5.2→5.9 mm, root width .34→.60 mm, taper 1.2→1.25,
new tint [.058,.034,.023] (lighter than Round-11 [.040,.023,.015]).
9,792 verts / 8,160 tris. Tuning: 235→23.6, 290→22.1, 320→20.3, 360→18.7.

**v15: lit-right 188 (≤300 PASS), shadow-left 36 (≤40 PASS), lid-strip
18.7 / frac 1.00 (≤20 PASS), catchlight 606 intact, HF 2.60/4.38.** v14 was
215 / 36 / 25.3/.96 / 606 / 2.60/4.38. v14→v15 5,236 px >6; aggregate
251→224; band mean 39.1→38.8. Earlier hashes and flags are unchanged. Brow
contour unchanged this round. All current eye-band-v2 thresholds pass for
this diagnostic tile; still no parity claim (UE lid 11.4, cheek HF 5.79).
Details/hashes: [face-refinement.md Round 15](../face-refinement.md).

## 15. Round 16 — brow contour + raw micro-normal HF (2026-12-21)

`eye-refined-v16` = v15 + `BROW_CONTOUR_V16` + `MICRO_NORMAL_STRENGTH_V16
= 1.50` (raw 4K composed micro normal, same tiling 44; 0.70 was v15).
Ablations: `v16-brow` and `v16-hf`. No library change; flags default false.

- Brow contour: arch shifted outward (`+.0012·u(1−u²)` m), half-thickness
  tapered 42 % toward tail, tail fibre length ×.76, tint [.050,.029,.018]
  (was [.043,.026,.016]); 520 strands, min clearance +.0156 mm.
- HF **cheek 2.60→4.50 (+73 %), forehead 4.38→8.26 (+89 %)**; 78 %/89 % of UE
  (was 45 %/47 %). 1.15 strength gave 3.68/6.63; 1.50 kept all gates.
- v16 gates: **lit 188, shadow 36, lid 18.6/1.00, catchlight 606**; band mean
  RGB 38.8→39.1 (UE 33.9 — slightly farther, no colour grade added).
  61,767 px >6 vs v15, before→v16 248,658 changed (15.18 %), mean 5.509.
  v16-brow band lit 31.4/.813 (v15 30.6/.816), shadow 10.7/1.000.
- v15 density stays the recommended candidate; not made a new default.
  Earlier hashes preserved. Details/hashes:
  [face-refinement.md Round 16](../face-refinement.md).

## 16. Round 18 — owned procedural iris detail (2026-12-21)

`PersonaEyeUniforms` 368→384 B adds `iris_detail_controls` (default 0);
`PersonaEyeLookOverride.iris_detail` default 0 → `eye-refined-v18` =
v16 + 1.0. Non-mapped, owned procedural iris layer: noise-warped fine
`detail_rays = sin(96θ+…)`, irregular `detail_crypt_noise`, mixed 80 % into
the base pattern and a mid-ciliary crypt occlusion up to 45 %; collarette
edge warps ±.04. Amount 0 is a numerical no-op. No authored iris map used.

All gates unchanged: **lit 188, shadow 36, lid 18.6/1.00, catchlight 606,
HF 4.50/8.26**, band RGB 39.1. v16→v18 927 px >6 (max 78, both irises only),
bbox x485..772 y530..557; before→v18 248,656 changed (15.18 %), mean 5.514.
Iris ROI HF (same Laplacian, fixed 28×31 boxes): lit 10.86→13.56 (+25 %),
shadow 10.30→13.04 (+27 %); means 16.1→15.7 / 16.1→15.5. UE same-box context
is not alignment matched; shifted-lit UE box is mean 33.6 / std 33.7 / HF 8.70,
i.e. brighter and smoother than ours — not a parity claim. Details/hashes:
[face-refinement.md Round 18](../face-refinement.md).

## Appendix A — reproducing P1 and P2

Pillow + NumPy, no repo changes:

```python
import numpy as np
from PIL import Image

def load(p):
    return np.asarray(Image.open(p).convert("RGB")).astype(np.float32)

# P1: same criterion as print_eye_stats in the example
def sclera_mask(img, x0=380, x1=900, y0=490, y1=600):
    b = img[y0:y1, x0:x1]
    mx, mn = b.max(2), b.min(2)
    return (mx > 100) & ((mx - mn) < 45)

# 4-connected components on that mask (>= 8 px), then bbox + area.
# Inputs:
#   port_mounts/persona-mc-tina-visual-board/mc-tina-ue-reference-matched.png
#   port_mounts/persona-mc-tina-visual-board/face-refinement/face-refinement-eye-refined.png
# Output (see P1 table):
#   UE: 255 total; 244 px component 19x24 at (785..803, 576..599)
#   Persona: 585 total; 346 lit (242+104), 234 shadow (213+21)

# P2: normal-map mip variance, vector-space 2x2 box averages
n = load("port_mounts/persona-mc-tina-texture-pixels/"
         "persona-mc-tina-source-T_SkinMicro3_N.png") / 255.0 * 2.0 - 1.0
n = n / np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-6)
for k in range(0, 9):                    # mips 0..8
    s = 2 ** k
    h, w, _ = n.shape
    m = n.reshape(h // s, s, w // s, s, 3).mean((1, 3))
    L = np.linalg.norm(m, axis=2)
    print(k, h // s, L.mean(), 1.0 - (L ** 2).mean())
```

The P1 lid-strip probe: take the top row of the lit-eye sclera-like mask
component, its x span, average luma over the 6 rows above that top row
within the same x span: UE 11.4 vs Persona 32.4 (fraction <60: 1.00 vs 0.84).

## Appendix B — external sources used (accessed 2026-12-20)

Blender: [Principled BSDF](https://docs.blender.org/manual/en/latest/render/shader_nodes/shader/principled.html)
· [Principled Hair BSDF](https://docs.blender.org/manual/en/latest/render/shader_nodes/shader/hair_principled.html)
· [Subsurface Scattering](https://docs.blender.org/manual/en/latest/render/shader_nodes/shader/sss.html)
· [Bump](https://docs.blender.org/manual/en/latest/render/shader_nodes/displacement/bump.html)
· [4.0 shading notes](https://developer.blender.org/docs/release_notes/4.0/shading/)
· [Cycles bssrdf.h](https://github.com/blender/blender/blob/main/intern/cycles/kernel/closure/bssrdf.h)
· [Cycles bsdf_principled_hair_chiang.h](https://github.com/blender/blender/blob/main/intern/cycles/kernel/closure/bsdf_principled_hair_chiang.h)
· [Cycles bsdf_hair.h](https://github.com/blender/blender/blob/main/intern/cycles/kernel/closure/bsdf_hair.h).

Houdini: [SSS support 21.0](https://www.sidefx.com/docs/houdini21.0/solaris/support/sss.html)
· [Physical SSS VOP](https://www.sidefx.com/docs/houdini20.0/nodes/vop/physicalsss.html)
· [MtlX Standard Surface](https://www.sidefx.com/docs/houdini21.0/nodes/vop/mtlxstandard_surface.html)
· [Karma Hair VOP](https://www.sidefx.com/docs/houdini20.0/nodes/vop/kma_hair.html)
· [Intro to look development and lighting](https://www.sidefx.com/tutorials/intro-to-look-development-and-lighting/)
· [Shading theory with Karma](https://www.sidefx.com/tutorials/shading-theory-with-karma/)
· [An Artist-Friendly Method for Procedural Skin Generation and Visualisation in Houdini (SIGGRAPH 2024 Talks)](https://dl.acm.org/doi/fullHtml/10.1145/3641233.3665166).

Papers: [Jensen et al. 2001](https://graphics.stanford.edu/papers/bssrdf/)
· [Christensen & Burley 2015](https://graphics.pixar.com/library/ApproxBSSRDF/paper.pdf)
· [Jimenez et al. 2010 SSSSS](https://www.iryoku.com/sssss/)
· [Jimenez et al. 2015 separable SSS](https://www.iryoku.com/separable-sss/)
· [Wiley CGF 10.1111/cgf.12529](https://onlinelibrary.wiley.com/doi/10.1111/cgf.12529)
· [Penner & Borshukov, GPU Pro 2 ch.16](https://www.oreilly.com/library/view/gpu-pro-2/9781439865606/chapter-16.html)
· [d'Eon & Irving 2011](https://doi.org/10.1145/2010324.1964951)
· [Donner & Jensen 2005](https://doi.org/10.1145/1073204.1073308)
· [Donner et al. 2008](https://doi.org/10.1145/1409060.1409093)
· [Tsumura et al. 2003](https://doi.org/10.1145/1201775.882344)
· [Kaplanyan et al. 2016](https://dl.acm.org/doi/10.1145/2977336.2977356)
· [Tokuyoshi & Kaplanyan 2019](https://doi.org/10.1145/3306131.3317026)
· [Olano & Baker 2010 LEAN](https://doi.org/10.1145/1730804.1730834)
· [Toksvig 2005](https://doi.org/10.1080/2151237X.2005.10129203)
· [Chiang et al. 2016](https://doi.org/10.1145/2775280.2792559)
· [Marschner et al. 2003](https://doi.org/10.1145/882262.882345)
· [Francois et al. 2007](https://doi.org/10.1145/1278780.1278852)
· [PBRT 3ed Volume Scattering](https://www.pbr-book.org/3ed-2018/Volume_Scattering)
· [A Lightweight Differentiable Method for Real-Time Skin Rendering and Digitization (arXiv 2611.14451)](https://export.arxiv.org/abs/2611.14451)
· [Digital Ira and Beyond slides](https://doi.org/10.1145/2614028.2615407)
· [Biomimetic eye modeling (SIGGRAPH Asia 2019)](https://history.siggraph.org/learning/biomimetic-eye-modeling-deep-neuromuscular-oculomotor-control-by-nakada-lakshmipathy-chen-ling-zhou-et-al/).

OSS: [godot](https://github.com/godotengine/godot) (MIT)
· [three.js r185 SubsurfaceScatteringShader](https://github.com/mrdoob/three.js/blob/r185/examples/jsm/shaders/SubsurfaceScatteringShader.js) (MIT)
· [MatMADNESS/HumanShaders](https://github.com/matmadness/HumanShaders) (MIT + CC BY 4.0 content)
· [pbrt-v4](https://github.com/mmp/pbrt-v4) (Apache-2.0)
· [Mitsuba 3](https://github.com/mitsuba-renderer/mitsuba3) (BSD-3-Clause)
· [OpticSim.jl](https://github.com/microsoft/OpticSim.jl) (MIT)
· [Orillusion](https://github.com/Orillusion/orillusion) (MIT)
· [Orillusion SkinMaterial docs](https://www.orillusion.com/api/classes/SkinMaterial.html)
· [MaterialX](https://github.com/AcademySoftwareFoundation/MaterialX) (Apache-2.0).
