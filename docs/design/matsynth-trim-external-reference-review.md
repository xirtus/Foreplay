# MatSynth trim — external reference review and dense-truth protocol (R6)

**Date:** 2026-12-21  
**Wave:** B / R6 of [matsynth-trim-review-remediation-plan.md](matsynth-trim-review-remediation-plan.md)  
**Mode:** ENGINE R&D  
**Authority:** [completion report §6.3–6.5](continuum-tessera-rea-completion-report.md) · [proof report](matsynth-trim-proof-report.html) · [evidence index](matsynth-trim-evidence-index.md)  
**Companion evidence:** [matsynth-trim-dense-truth-v1](matsynth-trim-dense-truth-v1/README.md) · [dense_truth_report.json](matsynth-trim-dense-truth-v1/dense_truth_report.json) · [script](../../scripts/matsynth_trim_dense_truth.py)

**Status in one sentence.** This adds (a) a source-cited review of public AAA
texture/trim/depth practice, (b) an executable dense-truth protocol, and (c) one
owned synthetic dense-truth micro-readout with measured numbers — and it does
**not** establish, and must not be cited as, an external AAA quality comparison.

---

## 0. Evidence vs plan — read this first

| Class | What it is | Where |
|---|---|---|
| **Measured here (owned)** | Dense prefilter normal/height angles and round-trip error, seam statistics, 24-layer parallax depth error vs a 2048-layer solve — one region, one deterministic script, raw JSON | §5, `dense_truth_report.json` |
| **Public-source observation** | What named public talks/docs/articles actually say, paraphrased with links | §2, §7 |
| **Plan / gate only** | Thresholds and the full render protocol; none of the render-level gates has been measured in this wave | §4; source labels "gate" |
| **Not measured / unknown** | silhouette, AO, GI/shadow, POM self-shadow, performance, temporal, second-verifier rerun, external matched peer | §4.3, §5.4 |
| **Limitation of the micro-readout** | Its "truth" is an interpolation of the *same* owned height samples; it is a prefilter self-consistency check, not independent ground truth | §5.1, §5.4 |

The plan for this wave (R6, line 20) asks for "a carefully licensed/reference-only
comparison note and a measurable delta against a dense truth; no copyrighted
screenshots copied". This document plus the companion JSON satisfy the note and
the dense-truth half for one region; the matched external readout remains
deliberately absent because no licensed, matched-pipeline reference exists.

---

## 1. Method and source rules

* Public URLs only, fetched 2026-12-21; links are in §7 and inline. No image,
  texture, screenshot or clip from any game or vendor was copied into the repo.
* Claims about other studios are **read from their own words or vendor docs**.
  Where a page was only available as a search-index abstract, that is marked
  (the ArtStation trim breakdown numbers are the only such case).
* Fetch limits encountered: GDC Vault returned only the session header; the
  ArtStation project page returned HTTP 403; the SIGGRAPH 2015 and SIGGRAPH 2006
  slide decks are public PDFs and were read directly. Substrate overview was read
  through Epic's own documentation text (search index excerpts); the Beta banner
  was confirmed on the Substrate landing page.
* A public technique statement never counts as a measurement of Foreplay. The
  only quantitative comparison allowed is against an owned dense truth (§4), or
  later against a licensed, pinned, same-asset peer run.
* "AAA" is not a standard or a target number. There is no single AC/Epic/Naughty
  Dog/Insomniac recipe to check against; §2 is a map of ideas and costs, not a
  leaderboard.

---

## 2. Curated reference table

Column 3 is what the source actually says (specific, paraphrased). Column 4 is
what it can legitimately support in our docs. Column 5 is what it must not be
used for.

| # | Source (publisher, date) | Specific observation | Can support | NOT comparable / must not be used to claim |
|---|---|---|---|---|
| S1 | Haar & Aaltonen, *GPU-Driven Rendering Pipelines*, SIGGRAPH 2015 Advances in Real-Time Rendering — [deck](https://advances.realtimerendering.com/s2015/aaltonenhaar_siggraph2015_combined_final_footer_220dpi.pdf) | RedLynx half: virtual texturing keeps only visible texels — a **virtual 256k² texel atlas**, **128² texel pages**, **8k² page cache**, **5-slice texture array** (albedo/specular/roughness/normal/…), DXT BC5/BC3; "constant memory footprint, regardless of texture resolution and number of assets". AC Unity half is **mesh-cluster rendering** (64-triangle clusters, ~10× instances vs earlier AC), not a texture-density talk. | Existence and mechanics of a **virtual atlas / texture array** as a memory & batching system; "shared texture atlas" is a production technique, not a quality score. | No trim-sheet layout, no texel-density numbers, no image metric. The two halves are different projects (Ubisoft Montreal + RedLynx). It does not say AC Unity uses this virtual atlas. Do not cite as a quality bar. |
| S2 | Ubisoft Sofia (Petar Zvezdanov), *Creating Organic and Man-Made Assets for AC Valhalla*, 80.lv, 2020-12-02 — [article](https://80.lv/articles/creating-organic-and-man-made-assets-for-assassin-s-creed-valhalla) | Jotunheim shader mixes a **baked unique normal with two tileable textures** (tileable normal intensity, texture blend controls), because "even a 4k albedo map with a detail normal wouldn't get us good crisp results up close". Mirrored/rescaled stone blocks keep the **same baked normal** but change the tileable tiling size "to keep everything with more or less the same **texel ratio**". Bark: unique albedo in the distance, soft transition to tileables at close distance. | **Trim/tiling hybrid + constant texel ratio** as a design pattern; one baked normal plus retiled detail is a legitimate AAA stack. | An artist interview, no numbers and no captures under a controlled camera. Different content, no depth metric, no POM/SSIM. Not evidence our generated sheets look like Valhalla. |
| S3 | Ubisoft, *Inside Anvil: the technology behind AC Shadows*, 2026-04-14 — [page](https://www.ubisoft.com/en-us/game/assassins-creed/news/3aw71nNlR7kZJzoCATuNtm/inside-anvil-the-technology-behind-assassins-creed-shadows) | **Micropolygon geometry**: artists create a high-quality asset and "automated systems lower resolution and detail dependent on distance"; described as "pixel-precise model quality". Also raytraced GI, Atmos weather. No texture sizes, no texel density. | Clear example that **virtualized geometry ≠ texture density**; "micro" in a request is ambiguous and likely refers to this or to generic micro-detail. | A marketing-level technology page, not a measurement. No trim/height/POM claims. Cannot be turned into a target number. |
| S4 | Naughty Dog (Jonathan Benainous), *Designing the Last of Us: 3D Materials and Shaders*, Adobe Substance 3D Magazine, 2023-01-17 — [article](https://www.adobe.com/products/substance3d/magazine/designing-the-last-of-us-3d-materials-and-shaders.html) | For the Capitol gates: "an opacity mask and … a height map with some **parallax occlusion mapping** in the shader" fakes the thickness of ornate detail; "the only geometry here is the frame of the door and the handrail". Gazebo: two trims matched to scale, a stone wall and a tiling flat stone; blends for cracks/moss/wetness; vertex-colour blending; "**constant texel density across the scene**", no up- or downscaling; 1:1 baked assets; ~100 materials. | **Trim + tiling + constant density** in a shipped AAA project; POM used as thickness faker where geometry is a frame — exactly the POM limitation we care about. | A material-artist breakdown, not a controlled study. No depth error, no camera-locked data, no numbers. Screenshots are copyrighted; cannot copy or SSIM them. Artist's per-scene choices, not a universal gate. |
| S5 | Naughty Dog (Matthew Trevelyan Johns), *The Last of Us Part I Trim Pipeline* — [ArtStation](https://www.artstation.com/artwork/qQGK6y), summarized by [80.lv, 2023-10-23](https://80.lv/articles/the-last-of-us-remake-s-trim-pipeline-in-substance-3d-explained) | A shared trim layout to replace many uniquely baked 1:1 assets; Substance 3D Designer templates, example assets, tutorials; the author notes this layout "no longer represents our workflows" after further evolution. The indexed ArtStation text additionally reports **512 px/m** trims and ~80% of one artist's Lab assets using them, with a Houdini auto-unwrap tool — *treat those two numbers as index-derived pending a browser recheck*. | The **trim-sheet-as-pipeline** (shared layout, density discipline, tooling/templates), and 512 px/m as a realistic hero-trim target order of magnitude. | 512 px/m is not a law and is not our measured UV density (our 768 px/m is authored-rectangle only). Different assets. ArtStation returned 403 to automated fetch; the layout has since changed. Not a quality score. |
| S6 | Insomniac Games (Morten Olsen), *The Ultimate Trim: Texturing Techniques of Sunset Overdrive*, GDC 2015 — [GDC Vault](https://gdcvault.com/play/1022323/The-Ultimate-Trim-Texturing-Techniques) | A standardised trim layout + normal-map structure: horizontal trim strips with **45° normal-map bevels**, each subsequent strip roughly twice the vertical resolution of the previous; materials can be swapped without changing UVs; motivated by production speed, memory and performance. | **Trim layout discipline and bevel layout via normal map**; "the visible bevel" is authored, not a natural consequence of noise. | GDC session description/abstract (GDC Vault gave only the header to the fetch); no raw measurements. A technique, not a quality level. |
| S7 | Epic, *Nanite Virtualized Geometry*, UE 5.9 docs — [page](https://dev.epicgames.com/documentation/en-us/unreal-engine/nanite-virtualized-geometry-in-unreal-engine) | Hierarchical clusters, automatic LOD, fine-grained streaming; "use high-poly detailing rather than baking detail into normal map textures"; per-vertex tangents are not stored (tangent space derived in the pixel shader; discontinuities at edges possible); **the `ParallaxOcclusionMapping` material function "might result in artifacts with Nanite"**, because Nanite lacks analytic derivative support. | Where the AAA industry's "depth" is going: **geometry, not texture density**; also a documented incompatibility between Nanite and POM-style nodes. | Docs, not measurements of our pipeline. Nanite is not a competitor to a trim atlas and says nothing about texel density. Not a target for a depth/trim claim. |
| S8 | Epic, *Working with Nanite-Enabled Content* → Nanite Tessellation, UE 5.9 docs — [page](https://dev.epicgames.com/documentation/en-us/unreal-engine/working-with-naniteenabled-content) | Tessellation is **experimental**; "Only works on Nanite meshes"; **scalar displacement only**; displacement does not change shading — supply a normal map or derive from derivatives; **"There is currently no solution for crack-free displacement"** (UV seams, hard-edge normals, any non-smooth vertex attribute → cracks); incompatible with Pixel Depth Offset; displacement is local-space along the normal; large Magnitude hurts culling and virtual shadow maps; compressed height can show staircase artifacts. | Concrete evidence that **Nanite tessellation is a poor fit for trim strips/hard edges** and is not a free "texture depth" solution; another path, not ours. | Experimental, version-specific docs for Nanite meshes. Not measured on Foreplay, not applicable to a non-Nanite quad. Not a quality comparison. |
| S9 | Epic, *Streaming Virtual Texturing*, UE 5.9 docs — [page](https://dev.epicgames.com/documentation/en-us/unreal-engine/streaming-virtual-texturing-in-unreal-engine) | Sampling a virtual texture is **always more expensive** than a traditional sample (at least two fetches + math); same-UV/sampler stacks combine up to 8; **tile-border size limits anisotropic filtering** (default 4); trilinear between mips is stochastic; VT streaming is **reactive → popping** as higher-res tiles load; lowest mip is limited by tile size → aliasing/Moiré on noisy textures; UDIM can have non-uniform pixel density. | The **costs and caveats of a virtual atlas** — the memory benefit is not free and not a quality claim. | UE-specific implementation guidance, not a measurement for us and not a quality ranking. |
| S10 | Epic, *Substrate Materials* and *Overview* — [landing](https://dev.epicgames.com/documentation/en-us/unreal-engine/substrate-materials-in-unreal-engine), [overview](https://dev.epicgames.com/documentation/en-us/unreal-engine/overview-of-substrate-materials-in-unreal-engine) | The landing page carries the **Beta** banner. Overview: multiple **Slabs** without parameter blending make the second slab more expensive and later slabs cost almost linearly; parameter blending merges two slabs into one lighting evaluation; Adaptive GBuffer targets visual fidelity with more cook time, Blendable GBuffer has a fixed-memory, predictable-speed goal. | Layered material **cost is real**; "more layers" is not a free quality win; Adaptive GBuffer is content/hardware dependent (matches §6.3). | Beta, version-specific docs; no measurement for Foreplay. Not about texture density. |
| S11 | NVIDIA / Natalya Tatarchuk, *Practical Parallax Occlusion Mapping*, SIGGRAPH 2006 course — [PDF](https://advances.realtimerendering.com/s2006/Tatarchuk-POM.pdf) | POM adds parallax + **soft self-shadowing**, but "**Silhouettes are not computed correctly**"; "less samples means more possibility for missed features and incorrect intersections → stair stepping"; "Beware of silhouettes" on curved surfaces; plain POM leaves depth at the reference surface unless Z is rewritten ("Simply using parallax occlusion mapping will yield incorrect object intersection"). | The canonical **POM limitations** and why silhouette must be `NOT_MEASURED` for any POM path; defines the bias-vs-layers trade-off. | A 2006 technique paper, not a quality measurement of our implementation. Our proof harness is a simplified UV-shift march, not the full technique. |
| S12 | SideFX, *Bake Geometry Textures* (Houdini 22.0) — [docs](https://www.sidefx.com/docs/houdini/nodes/cop/bakegeometrytextures.html) | High→low bake outputs: tangent normal, rounded-edge normal, world normal, position, AO, curvature, edge, cavity, thickness, **height = true displacement between low/high**, alpha, custom attributes (IDs). Requirements: final UVs on the low-poly mesh, low-res normals/tangents, optional cage; "make sure your UV layout provides enough **texel density and padding**"; UV boundary filling fixes edge pixels before mip-mapping; curvature ≈ overall shape/worn edges, cavity ≈ fine detail. | The **map-set/workflow model**: curvature vs cavity vs AO are different bakes; seam dilation is part of the bake; a height field alone is not an AO/curvature/game asset. | Software capability/workflow documentation, not a measurement of our content. |
| S13 | SideFX, *Copernicus* [docs](https://www.sidefx.com/docs/houdini/copernicus/index.html) and *Project Skylark — Trimsheet* [tutorial](https://www.sidefx.com/tutorials/project-skylark-trimsheet/) (Houdini 20.5, 2025-06-18) | Copernicus is Houdini's 2D/3D GPU image-processing framework. The 48-minute Skylark tutorial builds a **procedural trim sheet from a geometry layout** (→ height map, normal, colour) and then applies it automatically to a 3D model. | That a **procedural trim-sheet workflow** (geometry layout → Copernicus height/normal/colour → automatic assignment) is an active production target; a model for our M2 pipeline. | A tutorial/workflow demo. No quantitative result. Houdini 20.5; licence-gated software, not copied. |
| S14 | Ninja Theory, *Senua's Saga: Hellblade II* — [Digital Foundry interview 2024-08-08](https://www.digitalfoundry.net/articles/digitalfoundry-2024-the-big-senuas-saga-hellblade-2-tech-interview), [Xbox Wire 2024-05-20](https://news.xbox.com/en-us/2024/05/20/hellblade-2-environmental-design-inspired-by-iceland/) | 370+ photogrammetry pieces vs 1 in the first game; environment pipeline built on **dense scanned geometry, Nanite and photogrammetry**, not trim-sheet depth. Nanite switch was "all or nothing"; they "got away with … a 50 percent reduction in poly count on a lot of assets' Nanite meshes … with no visible difference"; memory is the new bottleneck; shipped UE 5.3; no Nanite for characters; virtual shadow map cost; software Lumen only on console; DEM ≈ 7 px/m, drone photogrammetry height fields processed in Houdini; Houdini flow maps for water; 30 fps target. | Reality check on **what produced the image**: scanned high-poly geometry and lighting, with memory/platform constraints. This is *different* from our procedural height-first trim path. | Not about trim sheets or texel density; no material-density numbers; different hardware/content/budget. Do not put our quad capture next to a Hellblade screenshot as if they were comparable. |

### 2.1 What this table changes about our own claims

1. **No single "AAA depth" recipe exists.** The sources describe at least four
   different investments: virtual atlas/memory (S1, S9), trim layout + bevels (S5,
   S6), layered normal + tiling (S2, S4), and virtualized/scan geometry (S3, S7,
   S8, S14). Our flat trim atlas is one small piece of the second.
2. **The most transferable discipline is layout/density**, not a generator:
   shared trim strip layout, 45° bevels, constant target px/m, and map sets from
   one height/ID state (S4–S6, S12).
3. **POM has a hard ceiling:** no silhouette change, missed intersections with
   too few samples, no self-shadow by default (S11). Every one of these is in the
   gate ledger already. Our 24-layer proof is therefore a preview, not a depth proof.
4. **Nanite tessellation is not the answer for trim strips** in its current
   documented form: experimental, scalar-only, not crack-free at UV seams/hard
   edges (S8). Do not propose "use Nanite tessellation" as the next step.
5. **Virtual texturing is a memory system with costs** (2+ fetches, tile-border-limited
   anisotropy, popping) — not a quality upgrade, and out of scope until working
   set is measured (S1, S9).
6. **The AAA look in the sources is mostly geometry or art direction**, and our
   proof is a 768×384 region of a procedural height field. A "visually informed
   by" sentence is honest; "beats/equals AAA" is not.

---

## 3. What is and is not comparable

### 3.1 The four labels (from completion report §6.5; do not interchange)

| Label | Definition | Available now? |
|---|---|---|
| **Truth** | Dense displaced / ray-traced / implicit-depth reference from the same owned height data | **Partial** — T1 prefilter and layer-convergence readouts in §5; T3 render truth not run |
| **Matched peer** | Same asset, camera, light, viewport, pinned engine build — licensed | **No** |
| **Hero reference** | Permissioned/owned capture for qualitative panels | **No** |
| **Inspiration** | Public game screenshots/docs, reference-only, different camera/content; no SSIM, no asset tracing | Yes (read, not copied) |

### 3.2 What may be said today

* "Source reading: AAA teams use shared trim layouts, bevel-shaped normal maps,
  layered normal+tiling, constant texel density and, separately, virtualized
  geometry / photogrammetry (S1–S14)."
* "Owned dense-truth micro-readout on one region measured …" (§5 numbers).
* "Current proof is a partial proof chain with explicit `NOT_MEASURED` fields."

### 3.3 What may not be said (or implied)

* That any capture "looks like / rivals / beats" a named AAA game.
* That a public technique list is a benchmark; that a 512 or 768 px/m target is
  a AAA quality fact; that Nanite/Micropolygon is a texel-density tool; that a
  texture array is a trim sheet; that POM changes silhouette; that our flat quad
  is comparable to Hellblade II's scanned Nanite geometry.
* Any numeric comparison (SSIM/FLIP/PSNR/LPIPS) against public screenshots: no
  matched camera/content, no raw data, no licence to copy.

### 3.4 What a future matched-peer run would require

A written licence/permission for the reference; pinned engine build and project
hash; same asset, camera, light, exposure/LUT, resolution and frame; raw
HDR/depth/IDs (not a compressed screenshot); a pre-registered manifest; and a
second verifier. Until then the only allowed phrase is "visually informed by",
never "beats AAA".

---

## 4. Dense-truth protocol (exact, runnable)

### 4.1 Truth classes (label every number)

| ID | Reference | Status | Notes |
|---|---|---|---|
| **T0** | The authored level-0 metric height `H0` (16-bit decode) | exists | 768×384, PTV 20.3699 mm, quantisation 3.14 µm |
| **T1** | Interpolation-defined dense height at k× (Catmull-Rom), area-integrated to the level-0 footprint | **executed** (§5) | shares samples with H0 → self-consistency, not independent truth |
| **T2** | Resolution-invariant higher-resolution procedural evaluation of the same surface | **not available** | MatSynth `grow(n)` is resolution-dependent (masonry/rock `scale = n/1024`), so regrowing at 2n is a *different* surface, not a truth. Requires a generator change or analytic evaluator. |
| **T3** | Dense geometry / height-field ray intersection rendered at ≥4× supersampling (displaced mesh or implicit depth) under a pinned orthographic/oblique camera | **not run** | the actual "relief vs dense truth" reference for depth, normals, silhouette |
| **T4** | Licensed matched-peer AAA scene | **not available** | §3.4 |

**Rule:** T1 may only be reported with `truth_class:
"T1-interpolation-defined"`. It is never called independent ground truth and is
never used to claim the generated material is realistic.

### 4.2 Estimators (candidates to score against truth)

`flat albedo` (control) → `authored normal_gl` → `finite-difference normal from H0`
→ `normal regenerated from box-filtered height` (mip path) → `24-layer parallax`
(proof harness) → `physically parameterised POM` → `displaced mesh` (when
available). Each candidate must record which source maps / filter it used.
`normal from filtered height` is the normal of the mean surface; the area-mean
normal is the mean of the normals. They are **not the same estimator** (§5 shows
the difference).

### 4.3 Metrics and gates

All thresholds below are quoted from the existing completion report (§6.2 M-09 /
§6.5 candidate gates). They are **targets**, not previously measured results.
`PTV = max(H) − min(H)` per region. Dropping a 3-texel border for boundary
statistics is standard; state the count.

| Metric | Definition | Pass threshold | Source |
|---|---|---|---|
| Height error | `e = H_est − H_truth`; RMS and max, in mm and % PTV | RMS ≤ 1% PTV; max ≤ 5% PTV | 6.5 |
| Depth error (ray/POM) | `abs(t_est − t_truth)` in metres; p95, max, RMS, fraction > 1 mm | p95 ≤ 1 mm; zero holes; RMS ≤ 1% PTV; max ≤ 5% PTV | M-09 + 6.5 |
| Normal angle | `θ = acos(clamp(n_est·n_truth))`; mean, p95, p99, max (deg) | mean ≤ 2°; p95 ≤ 6° | 6.5 |
| Silhouette | IoU and symmetric contour distance (px) vs geometry truth, same camera | p95 ≤ 1 px; mismatch ≤ 0.5% area at 0.5 m; **POM = NOT_MEASURED** | M-09 |
| AO | MAE vs dense AO reference | ≤ 0.05 | 6.5 |
| Seam | wrap-boundary adjacent step vs interior adjacent-texel distribution; also rendered seam A/B | "boundary step ≤ interior adjacent-texel p99" — **must state the quantile**; report p50/p95/p99/max + ratios | 6.5 |
| Density | per-triangle UV-derived px/m (never metadata) | ≥95% triangles within ±5% target (M-03); or mean within ±15%, p95/p5 ≤1.25 (6.5) — choose the tier and record it | M-03 / 6.5 |
| Image (reproduction) | SSIM, FLIP per view, report worst view | SSIM ≥ 0.970, FLIP ≤ 0.050 | 6.5 |
| Image (reconstruction) | as above | SSIM ≥ 0.985, FLIP ≤ 0.10; HDR-FLIP optional | 6.5 |
| Temporal / grazing | reprojection-compensated residuals over 60-frame sweep | ≤ pilot p99; no crawling seam/shimmer; alternate light must win | 6.5 |
| Cost | cook, bytes/VRAM, GPU p95 | cook ≤ +20%; bytes/VRAM ≤ +25%; p95 ≤ +10% or +0.5 ms at 1080p | 6.5 |
| Anti-repetition | autocorrelation peak at repeat lag, 8 m repeat view | < 0.2 | M-10 |
| Sun visibility | held-out sun vs 64-spp reference, 5,000 samples | ≥ 98% | M-07 |
| Coverage | NaN / missing / holes | zero | M-09 |

**Seam ambiguity (found while measuring §5):** the wording "seam boundary step
≤ interior adjacent-texel p99" does not say whether "boundary step" is the
seam's median, p95, p99 or max. On the measured region those four readings
disagree: p95 ratio 2.30×, p99 ratio 1.08×, max ratio 1.09×, median 1.11× (and
median ≈ interior median). Resolve the gate wording **before** quoting a
pass/fail: propose "seam p99 ≤ interior p99 AND seam max ≤ interior max" and
report all quantiles.

### 4.4 Procedure (ordered; outputs go into a manifest)

1. **Freeze inputs.** `trim_sheet_spec.json`, `height16.png` + decode range,
   `normal_gl.png`, roughness/AO; record SHA-256 of every file, the MatSynth
   revision (`daf0bd…`), seed, recipe, tool versions. Use one region per run;
   never tune on the test region.
2. **Build truth.** For T1: decode H0 (metres) → 4× Catmull-Rom upsample with
   edge clamp → dense normals from dense metric height (GL +Y) → area-mean over
   the 4×4 footprint. For T3: same H0 (or a faithful upsampled height) → dense
   displaced mesh / ray-intersection at a pinned orthographic camera (e.g.
   35° and 60°), 4× supersampling, raw depth + normal + mask. Store truth
   artifacts + manifest; never overwrite them.
3. **Run estimators** under the same camera/light: flat, authored normal,
   height-derived normal, 24-layer parallax, physically parameterised POM,
   displaced mesh. Record layer counts, max_uv_shift, view/light vectors, clamp
   or wrap per axis.
4. **Compute metrics** with the definitions in §4.3. Report count, mean, p50,
   p95, p99, max, per region and per view; report worst view, not a cherry-picked
   mean. Drop a stated border for boundary statistics.
5. **Gate table**: `pass | fail | NOT_MEASURED | not run`. Never convert
   `NOT_MEASURED` to a pass. Put POM silhouette in `NOT_MEASURED` by policy.
6. **Negative controls**: a flat normal must fail the normal gate; a deliberately
   wrong wiring (roughness as height, the old defect) must fail; if a candidate
   passes too, the harness is broken. (Before this wave, the roughness-as-height
   defect was caught by a regression test, not by a quality metric.)
7. **Anti-overfit**: pre-register gates; tune only on dedicated seeds/views;
   hold out a new seed, light, camera and material; keep the unmodified baseline;
   report ablation rows (flat / normal-only / normal+AO / both).
8. **Second verifier**: an independent run from the manifest (hashes, command,
   counts); record it. No metric counts as "verified" without it.

### 4.5 What would falsify the current claims

* Packed-atlas gutter remains 0 px: a cross-region bilinear-sampled mip must
  bleed → any claim that the 3072×1536 atlas is mip-safe fails.
* 24-layer parallax vs dense truth (§5.5): p95 passes 1 mm but RMS (2.77% PTV)
  and max (82% PTV) fail the plan's gates → "24-layer parallax equals dense
  truth" fails, and the depth claim is not closed.
* `wrap_u = true` is spec metadata: the measured seam p99 is 1.08× the interior
  p99; the manifest's own caveat says a cropped edge is not a measured seam
  guarantee.
* A silhouette claim from POM fails by policy: POM cannot change silhouette
  (S11, M-09).

---

## 5. Executed dense-truth micro-readout (owned)

**Files:** [dense_truth_report.json](matsynth-trim-dense-truth-v1/dense_truth_report.json) ·
[README](matsynth-trim-dense-truth-v1/README.md) ·
[script](../../scripts/matsynth_trim_dense_truth.py)

**Command (already run):**

```sh
python3.14 scripts/matsynth_trim_dense_truth.py \
  --fixture docs/design/matsynth-trim-baseline-fixture \
  --out docs/design/matsynth-trim-dense-truth-v1 \
  --region trim_mid_medieval_blocks_05
```

`python3.14` is the host interpreter with numpy 2.4.6 and Pillow 12.3.0; the
default `python3` lacks both and the script exits with a clear message.

### 5.1 Region and truth class

| Field | Value |
|---|---|
| Region | `trim_mid_medieval_blocks_05` (seed 128034743844866) |
| Pixels / physical | 768×384 px · 1.0×0.5 m · 768 px/m · 1.302 mm/texel |
| PTV | **20.3699 mm** (min −0.0013528 m, max 0.0190171 m) |
| Height decode | global min + u16/65535 × range; quantisation step 0.003141 mm |
| Truth class | **T1 — interpolation-defined**, 4× Catmull-Rom (a = −0.5), edge clamp, 3072×1536 dense field, 4×4 area mean |
| Normals | GL +Y; dense central-difference normals of dense metric height; truth = unit area-mean of the dense normals |
| Statistics | 288,036 pixels after dropping a 3-texel border |

This is a **prefilter self-consistency** check. The dense reference interpolates
the same owned samples the candidates come from; it is not independent truth and
does not establish that the procedural material looks realistic or AAA-like.
MatSynth `grow(n)` at higher n was **not** used as truth: the pinned checkout
scales feature sizes with resolution (`src/masonry.rs` `let scale = nf / 1024.0;`,
`src/rock.rs` the same), so a regrow is a different surface, not a supersample.

### 5.2 Results — prefilter normal / height (measured)

Angular error of candidate normals vs the area-mean dense truth, degrees:

| Candidate normal | mean | p95 | max | gate (mean ≤2°, p95 ≤6°) |
|---|---:|---:|---:|---|
| authored `normal_gl` | **0.912** | **5.032** | 20.272 | PASS / PASS |
| finite-difference from H0 | 0.860 | 5.034 | 20.086 | (reproduces the stored normal: 0.176° median, 0.292° p95) |
| regenerated from prefiltered height | **1.190** | **6.770** | 28.746 | PASS mean / **FAIL p95** |
| identity area-mean (sanity) | 0 | 0 | 0 | arithmetic check, not an estimator |

Height round-trip, H0 vs area-mean dense height:

| metric | value | gate |
|---|---:|---|
| mean signed | −0.0000055 mm | — |
| RMS | **0.05346 mm = 0.262% PTV** | ≤1% PTV PASS |
| max abs | **0.8042 mm = 3.948% PTV** | ≤5% PTV PASS |

**Reading (what this actually says):** the authored level-0 normal and the
finite-difference normal agree with the footprint-mean dense normal to under 1°
on average but have a 5° p95 tail at height edges. The normal *regenerated from
box-filtered height* — the mip-tail recipe — is systematically **further** from
the area-mean truth (mean 1.19°, p95 6.77°) than the authored normal. This is
not a bug: it is the normal of the averaged height, whereas the area-mean normal
is the average of normals. It is a **measured reason not to claim** "height-aware
mip normals are the ground truth"; the completion report's mip work already
avoided that claim. The height round-trip is an analogue of the depth gate, not
a relief measurement.

### 5.3 Results — seam (measured)

`wrap_u = true`; region is a top-left crop, and the manifest itself says the
cropped edge is not a guaranteed wrap.

| Statistic (mm) | seam step (u wrap) | interior adjacent dx |
|---|---:|---:|
| p50 | 0.0942 | 0.0848 |
| p95 | 4.4696 | 1.9412 |
| p99 | 4.7750 | 4.4226 |
| max | 4.8373 | 7.2904 |

Ratios: p95 **2.30×**, p99 **1.08×**, max 0.66×. The v top/bottom step p95 is
14.55 mm vs interior dy p95 2.01 mm — v is clamped (`wrap_v=false`), so that is
the expected cut edge, not a seam failure. **Verdict:** no clean pass/fail can
be quoted until the plan says which quantile it means; under "seam p99 ≤
interior p99" the u seam is a marginal **fail** (1.08×). Report it; do not hide
it.

### 5.4 Results — parallax depth × layer count (measured)

Model: exactly the `parallax_sample` in `matsynth_trim_proof.rs` — normalized
view (−0.40, 0.34, 0.85), `max_uv_shift = 0.035`, clamp sampling, same 24-layer
default. Truth = the same model at **2048 layers**; 1024 vs 2048 p95 0.0099 mm,
max 0.0135 mm, cap hits 0 → the reference is converged. This is a
**layer-resolution** check of a UV-shift parallax model, not a physically
parameterised POM and not a ray-traced geometry truth.

| Layers | p95 mm | RMS mm | max mm | pixels >1 mm | layer-cap hits |
|---:|---:|---:|---:|---:|---:|
| 8 | 2.4548 | 1.6554 | 19.472 | 66.98% | 90,467 |
| 16 | 1.2043 | 0.8022 | 17.286 | 21.84% | 5,997 |
| **24** | **0.8058** | **0.5639** | **16.717** | **0.0648% (191 px)** | **1,067** |
| 32 | 0.6067 | 0.4172 | 16.649 | 0.0346% | 342 |
| 64 | 0.3083 | 0.2257 | 15.083 | 0.0163% | 56 |
| 128 | 0.1492 | 0.1550 | 15.242 | 0.0119% | 14 |
| 256 | 0.0696 | 0.1030 | 15.163 | 0.0058% | 4 |
| 512 | 0.0298 | 0.0612 | 14.151 | 0.0020% | 1 |
| 1024 | 0.0099 | 0.0099 | 0.0135 | 0 | 0 |

**Gate adjudication (plan thresholds, not tuned):**

| Gate | Value | Threshold | Verdict |
|---|---:|---|---|
| p95 depth error vs truth | 0.8058 mm | ≤ 1 mm | PASS |
| RMS depth error | 0.5639 mm = 2.768% PTV | ≤ 1% PTV | **FAIL** |
| max depth error | 16.717 mm = 82.07% PTV | ≤ 5% PTV | **FAIL** |
| zero holes | — | — | **NOT_MEASURED** (the proof harness always returns a UV; no hole signal) |
| silhouette | — | — | **NOT_MEASURED** (POM cannot change silhouette) |

**Reading:** 24 layers meets the single 1 mm p95 headline but misses the RMS
and max gates by a wide margin because ~0.065% of pixels (191 of 294,912) land
on a wrong, much deeper intersection; 1,067 pixels hit the 24-layer budget
without crossing. This is exactly the "missed feature / wrong intersection"
failure S11 warns about. The layer count to meet all three gates on this model
is ≥ 1024 (and even it is a UV-shift model). `zero holes` remains unmeasured
and must not be claimed.

### 5.5 What this readout does and does not prove

**Does:** shows the protocol runs end-to-end on owned data, produces a
hash-pinned JSON, and already falsifies two candidate claims: "height-aware mip
normals equal the dense-truth normal" (p95 6.77° > 6°) and "24-layer parallax
equals dense truth" (RMS/max fail); quantifies the u-seam ambiguity.

**Does not:** prove AAA quality, prove the generator's realism, measure
silhouette/AO/GI/shadow/performance/temporal, or replace T3 (displaced mesh /
ray-traced reference) or a licensed matched peer. Truth class is T1. No capture
was rendered in this wave.

---

## 6. Actions

| ID | Action | Cost / owner hint |
|---|---|---|
| A1 | Record R6 status as **reference review + protocol + one owned micro-readout done; external comparison not done**. Do not reopen the "AAA parity" wording. | lead, this wave |
| A2 | Add the new files/script to the evidence index and `scripts/verify_matsynth_trim_evidence.py` (hash + expected fields) — lead's merge rule. | lead |
| A3 | Fix the seam gate wording (quantile). Then either accept the marginal u-seam (1.08× p99) or re-crop/wrap and re-measure; the packed atlas gutter remains 0 and mip tails remain the only safe path. | R4/M-05 follow-up |
| A4 | Run the real **T3** dense-truth capture next: one region, 35°/60°, 4× supersampling, displaced-mesh or height-field ray truth, then the solver. Report depth, normal, silhouette (only if geometry-capable), AO. The current proof harness's UV-shift parallax is not physically parameterised. | R5/M-09 follow-up |
| A5 | Run the same micro-readout on a held-out region (e.g. `trim_bottom_cobblestone_01`) without changing the gates; a different kernel (bilinear vs Catmull-Rom) is the sensitivity check. | cheap; verifier |
| A6 | If an external numeric comparison is ever required: license + pin a same-asset matched peer per §3.4; otherwise remain "visually informed by". Public screenshots stay inspiration only. | not scheduled |
| A7 | Do not propose Nanite tessellation as the trim fix (experimental, scalar, cracks at seams/hard edges — S8); do not propose virtual textures before a working-set measurement (S1, S9). | next design review |

---

## 7. Sources (all public; accessed 2026-12-21)

1. Haar, U. & Aaltonen, S. — *GPU-Driven Rendering Pipelines*, SIGGRAPH 2015,
   Advances in Real-Time Rendering. https://advances.realtimerendering.com/s2015/aaltonenhaar_siggraph2015_combined_final_footer_220dpi.pdf
   (slides 9, 40–46; read directly from the public PDF)
2. Zvezdanov, P. (Ubisoft Sofia) — *Creating Organic and Man-Made Assets for
   Assassin's Creed Valhalla*, 80.lv, 2020-12-02.
   https://80.lv/articles/creating-organic-and-man-made-assets-for-assassin-s-creed-valhalla
3. Ubisoft — *Inside Anvil: The Technology Powering Assassin's Creed Shadows*,
   2026-04-14.
   https://www.ubisoft.com/en-us/game/assassins-creed/news/3aw71nNlR7kZJzoCATuNtm/inside-anvil-the-technology-behind-assassins-creed-shadows
4. Benainous, J. (Naughty Dog) — *Designing the Last of Us: 3D Materials and
   Shaders*, Adobe Substance 3D Magazine, 2023-01-17.
   https://www.adobe.com/products/substance3d/magazine/designing-the-last-of-us-3d-materials-and-shaders.html
5. Johns, M. T. (Naughty Dog) — *The Last of Us: Part I … Trim Pipeline*,
   ArtStation. https://www.artstation.com/artwork/qQGK6y · summary:
   https://80.lv/articles/the-last-of-us-remake-s-trim-pipeline-in-substance-3d-explained
   (ArtStation returned 403 to automated fetch; the 512 px/m and ~80% numbers
   come from the indexed abstract, flagged as such.)
6. Olsen, M. (Insomniac Games) — *The Ultimate Trim: Texturing Techniques of
   Sunset Overdrive*, GDC 2015. https://gdcvault.com/play/1022323/The-Ultimate-Trim-Texturing-Techniques
   (session header only via fetch; technique detail from GDC abstract and
   https://80.lv/articles/001agt-ultimate-trim-animated-forcefield-material-study)
7. Epic Games — *Nanite Virtualized Geometry*, UE 5.9 documentation.
   https://dev.epicgames.com/documentation/en-us/unreal-engine/nanite-virtualized-geometry-in-unreal-engine
8. Epic Games — *Working with Nanite-Enabled Content* (Nanite Tessellation,
   Nanite Static Displacement Mapping), UE 5.9 documentation.
   https://dev.epicgames.com/documentation/en-us/unreal-engine/working-with-naniteenabled-content
9. Epic Games — *Streaming Virtual Texturing*, UE 5.9 documentation.
   https://dev.epicgames.com/documentation/en-us/unreal-engine/streaming-virtual-texturing-in-unreal-engine
10. Epic Games — *Substrate Materials* (Beta banner) and *Overview of Substrate
    Materials*.
    https://dev.epicgames.com/documentation/en-us/unreal-engine/substrate-materials-in-unreal-engine ·
    https://dev.epicgames.com/documentation/en-us/unreal-engine/overview-of-substrate-materials-in-unreal-engine
11. Tatarchuk, N. — *Practical Parallax Occlusion Mapping*, SIGGRAPH 2006
    course. https://advances.realtimerendering.com/s2006/Tatarchuk-POM.pdf
    (also GPU Gems 3 ch. 5; slides "Silhouettes are not computed correctly",
    "Correct Depth Output", "Beware of silhouettes")
12. SideFX — *Bake Geometry Textures* Copernicus node, Houdini 22.0.
    https://www.sidefx.com/docs/houdini/nodes/cop/bakegeometrytextures.html
13. SideFX — *Copernicus* https://www.sidefx.com/docs/houdini/copernicus/index.html ·
    *Project Skylark | Trimsheet* https://www.sidefx.com/tutorials/project-skylark-trimsheet/
14. Digital Foundry — *The making of Senua's Saga: Hellblade 2 — the Ninja
    Theory interview*, 2024-08-08.
    https://www.digitalfoundry.net/articles/digitalfoundry-2024-the-big-senuas-saga-hellblade-2-tech-interview
    · Xbox Wire — *The Wanderers…*, 2024-05-20.
    https://news.xbox.com/en-us/2024/05/20/hellblade-2-environmental-design-inspired-by-iceland/

Local pinned MatSynth (no web claim): Cargo dependency `matsynth` git
`https://github.com/xirtus/Matsynth`, rev `daf0bd23dbc0ae10b444f85f3fe440f231559944`,
MPL-2.0; resolution-dependent growth at `src/masonry.rs` (`let scale = nf / 1024.0;`)
and `src/rock.rs` (`let scale = nf / 1024.0;`).

---

## 8. Provenance and licence

* No third-party image, texture, screenshot or video was downloaded into the
  repository. Only public text/PDF documents were read for this review.
* The dense-truth micro-readout reads the owned baseline fixture
  (`height16.png`, `normal_gl.png`) generated by the project's own MatSynth-based
  builder; inputs and the script are hash-pinned in the report.
* MatSynth is MPL-2.0 at the pinned revision; the report cites no third-party
  code or assets. Public source names are used for attribution/behavioural
  comparison only (AGENTS.md §4/§6.7).
* This review does not import any vendor technique, code, or asset.

---

*Evidence: [dense_truth_report.json](matsynth-trim-dense-truth-v1/dense_truth_report.json)
(script SHA-256 `53d9dd26899c8dd0c53e0e0d8f6883a18a39bfd1cc51cb92ba9c4a8ec14d756d`,
report SHA-256 `a607a2d8484935691615a7209467eaf6d9aef1878ad1a11bd68898d9711bc0cb`).*
