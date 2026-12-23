# GNM Head v4 — usefulness audit for Super Persona

**Snapshot:** 2026-12-21. **Scope:** research only — no GNM artifact was added to
the tree. Read the public repository and technical report, then downloaded the
v4 head checkpoint to `/tmp` and inspected its arrays with NumPy (the model
code was not executed).

Sources: [google/GNM](https://github.com/google/GNM) (shallow clone `2852a99`,
2026-12-21; GitHub API showed 5,588 stars / 482 forks and commits on that day) · [GNM Head technical report](https://arxiv.org/abs/2607.23687)
(v3, HTML) · [GNM Head v4 model card](https://huggingface.co/google/gnm-v4) ·
[project page](https://google.github.io/GNM/).
Checked model file:
`https://huggingface.co/google/gnm-v4/resolve/main/v4_0/gnm_head.npz`
(53,838,789 B, SHA-256 `89bfb586614cf9baf7afbbe552877d6e96ea9d1877117fb8d01ebca0b0a2fc44`)
matches the published checksum.

## Bottom line

GNM is worth taking seriously, but it is **not a drop-in MetaHuman replacement**
and there is **no GNM-vs-MetaHuman evidence** in the report (it compares
FLAME). Its immediate value to Super Persona is:

1. an open, auditable parametric head **geometry prior** (Apache-2.0 code and
   weights) that can generate identities/expressions we cannot author by hand;
2. a real **internal-anatomy** model — two-sphere cornea/sclera, iris/pupil,
   teeth/gums and tongue — usable as an anatomical reference for our procedural
   eye and mouth work;
3. a public **capture/fitting stack** (729 dense landmarks, face fixture,
   monocular fitter, OpenXR mapper) that can eventually turn a photo/video into
   a Persona take; our own [GNM mapper verification](../gnm-face-capture.md)
   already covers the last step.

It does **not** bring appearance: no released face albedo/normal/SRMF maps,
no hair/brow/lash grooms, and no high-frequency expression wrinkle system.
It is 17.8k vertices with 4 LBS joints (neck, head, two eyes), not an
870-joint MetaHuman face rig. Do not swap out the MC Tina textured head for
GNM and call it better; use GNM as a separate, opt-in basis/reference track
until a matched-camera, same-shader comparison says otherwise.

## What is actually published (verified facts)

### GNM Head v4 checkpoint (inspected arrays)

| item | value |
| --- | ---: |
| vertices / triangles | **17,821** / **35,324** (17,662 quads) |
| float32 arrays, uncompressed | **150.0 MB** total (identity basis 54.1 MB, expression 81.9 MB) |
| identity components | **253** = head 170 + eyes 3 + teeth 80 |
| expression components | **383** = left eye 100 + right eye 100 + lower face 150 + tongue 32 + pupil 1 |
| joints | 4: `neck`, `head`, `left_eye`, `right_eye`; LBS weights 4×17,821 |
| mesh components | 6: skin (12,466 v), left eye (771), right eye (771), upper teeth+gums (1,440), lower teeth+gums (1,440), tongue (933) |
| named vertex groups | 46, incl. eye interiors 770, eye exteriors 772, scleras 480, irises 290, pupils 98, gums/teeth 1,868, brow regions 152+110+152, lip/cheek/orbital regions |
| UV | quad/tri UVs in the `.npz`; 7-tile UDIM layout computed at runtime from groups (not stored in the binary) |
| template bounds | x ±0.128 m, y 0.066..0.407 m, z −0.092..0.147 m |
| extras in file | joint identity basis, skinning weights, pose-corrective regressor (36×53,463), mirror indices |

The eye is a **two-sphere ocular model** (technical report §3.7.3): sclera
radius held at ≈14.6 mm; limbus radius μ 6.0 mm, σ 0.44 mm; corneal radius
μ 8.5 mm, σ 0.73 mm; 3 eye identity components built from 10,000 sampled
cross-sections; pupil dilation is a single expression range [−3,3]. We
currently use a procedural eyeball and a 13.3 mm lash reference radius — those
values should be reconciled before any eye adapter claims anatomical
consistency.

### Prediction stack (v4, release news 2026-12-17)

- **GLR** 2D landmark regressor: 729 landmarks (663 face + 66 tongue) with
  per-point variance; small ViT-Edge-XXS (~33 MB) or ViT-L (~1.59 GB), 448².
- **GMR** ViT-L mesh regressor (~1.87 GB, 252²) → identity 253, expression
  383, 4×3×3 joint rotations, camera-space translation. Optional intrinsics.
- **Fitter** (JAX): 2D reprojection + priors + anatomical/collision penalties
  + temporal smoothness + shared identity over multi-photo/video + intrinsics
  estimation.
- **OpenXR mapper** → 68 standard face channels. We have already run the real
  v4 mapper locally and passed its 68 weights through the Persona take wrapper
  ([gnm-face-capture.md](../gnm-face-capture.md)).
- Model cards state code **and model weights** are Apache-2.0. Model is
  Python 3.12+ only; no Rust/C++/ONNX runtime in the repo (309 `.py` files).
- Training data: ~5,000 people / ~150,000 static captures from a private
  22-camera rig; not released. Use commercial-safe generated characters, not
  identity claims; model card notes demographic/representation limits.

### Published evaluation (FLAME only)

- Held-out 15,000 scans scan-to-mesh mean error: GNM **0.748 mm** vs FLAME
  0.971 mm and FLAME w/o jaw 0.968 mm (median 0.623 vs 0.780; SD 0.529 vs
  0.734).
- Synthetic single-view dense-landmark fit (2,000 images): GNM **1.683 mm**
  vs FLAME 2.172 mm.
- Qualitatively better lower-face/open-mouth, tongue, individual teeth and
  extreme ocular movement; these are the same gaps our current head/eye pass
  hit. No MetaHuman comparison exists in the paper.

## Where it could make Super Persona better than MetaHuman

1. **Open, local, deterministic parametric authoring.** GNM code + weights are
   Apache-2.0; no Unreal host, plugin, vendor runtime or account is needed.
   This directly fits the [Super Persona](../super-persona.md) rule "one
   portable, editable, deterministic human character document". MetaHuman's strength is not
   open data; our differentiator can be a fully inspectable basis + metrics.
2. **Identity synthesis beyond a fixed preset library.** 253-dimensional
   identity basis (head/eye/teeth) with an `IdentitySampler` and semantic
   labels can generate fresh, plausible faces and extreme anatomy; GNM reports
   specificity and held-out generalization evidence. A "GNM variation" or
   "GNM identity" operator could sit beside our MetaHuman-derived looks.
3. **Anatomy we currently approximate:** 3-component two-sphere eye (cornea
   dome + limbus + pupil), 32 tongue components, upper/lower teeth and gums,
   729 landmarks including 66 tongue points. This can make our eye catchlight,
   lid contact, open-mouth and tongue animation more defensible than a purely
   painted/dome-only eye.
4. **Capture/retarget front end.** GLR+GMR+Fitter gives photo/monocular-video
   fitting; OpenXR 68 weights feed existing Persona takes. That turns
   "author by sliders" into "start from a local consenting image"; our mapper
   path is already real, only image-based fitting is unverified locally.
5. **A factual improvement bar.** Since GNM's public evaluation and data are
   inspectable, we can test our stack against "fit quality / identity coverage
   / anatomy consistency" instead of asserting a visual slogan. This is how a
   claim of "better than MetaHuman" should be earned.

## Where it does not help (and can hurt)

- **Appearance:** no albedo/normal/SRMF set was released (repo `textures`
  only has `edgeflow_bw_4k.png`); no hair, brows, eyelashes, skin pores, oil,
  SSS or wrinkles. Our 4K MC Tina maps + procedural shader remain the look.
- **Rig density:** 4 joints vs MC Tina's 870-joint face DNA (and 342-joint
  body); no body, no groom LODs. GNM's 35k triangles are much less dense than
  the reference DCC head (63,327 positions/120,818 tris).
- **No independent MetaHuman comparison.** The win condition is a held-out
  same-camera/same-shader comparison, not the FLAME table.
- **Data provenance:** training scans are private, so full reproduction and
  bias audit are impossible; model card acknowledges demographic limits.
- **Dependencies/scale:** Python 3.12, TensorFlow/JAX/LiteRT/trimesh and
  1.6–1.9 GB regressors for the good presets; no native runtime.
- **Wiring cost:** the head topology/UV/groups do not match our current
  `SurfaceMesh` / DNA rig; a direct import would need a new adapter and UV
  texture transfer. Existing capture docs already require keeping the body
  rig and GNM face adapters separate.

## Bounded next experiments (ranked)

1. **Geometry-only oracle (0.5 day, no engine change).** Pin v4 checkpoint
   checksum, run the NumPy model for the neutral template and 3–5 sampled
   identities; record bounds, region counts, eye radii and landmark vertex
   IDs. Output a JSON receipt. This proves we can evaluate GNM offline and
   gives constants for calibration. Pass if counts match the arrays above and
   the template/identity outputs are finite and deterministic.
2. **Eye adapter/calibration (1–2 days).** Use GNM's eye vertex groups and
   the 14.6/6.0/8.5 mm means; compare our procedural eye (currently 13.3 mm
   lash reference radius) by building a diagnostic eye-only tile. Gate:
   catchlight, eye-band-v2 gates and lid-strip unchanged or better, with a
   plausible corneal bulge/limb us. No full-head swap.
3. **Identity basis adapter (2–4 days).** Convert the 253/383 basis + groups
   into an opt-in `gnm` path (Rust or an offline JSON/RLE blob), generate
   coefficient variations and render clay at matched camera; measure silhouette
   and feature-landmark error, not screenshots/taste. Preserve old hashes.
4. **Photo capture probe (separate, 1–2 weeks).** On a synthetic/local consenting
   plate, run GLR-small → GMR → Fitter → existing OpenXR mapper → Persona take.
   Gates: identity coefficient stability across frames, landmark uncertainty,
   no self-intersection; compare to our current face-fitting path.
5. **Do not do**: replace the textured head with GNM geometry before appearance
   and rig parity exist; claim MetaHuman superiority without G8-style held-out
   same-shader evidence.

## Bottom-line framing

GNM is not "better than MetaHuman" today in look or rig maturity. It is a
credible route to a **better open foundation**: a licensed, documented,
parametric face+eye+mouth basis we can inspect, fit and extend ourselves —
combined with our existing 4K skin/eye shaders, procedural lash/brow work and
gates. The first useful slice is the **eye/anatomy calibration + geometry
oracle**, not a head replacement.
