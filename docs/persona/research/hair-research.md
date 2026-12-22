# Hair research — closing the Super Persona hair gap

**Owner:** `hair-research` (delegated research note, 2026-12-20 CST)
**Scope:** Super Persona hair appearance (density / shine / hue), groom authoring
for arbitrary styles, LOD, and simulation.
**This pass made no source-code or asset changes.** It adds this report and its
machine register [hair-research-register.json](hair-research-register.json) only.
Numeric claims come from the linked local evidence or from the read-only probes
recorded in §1.5. External sources were accessed 2026-12-20 and are listed with
their licence in §7.

Reads with: [tina-hair-round9.md](../tina-hair-round9.md) ·
[mhpkg-groom-attrs-round8.md](../mhpkg-groom-attrs-round8.md) ·
[mhpkg-groom-cpp-findings.md](../mhpkg-groom-cpp-findings.md) ·
[mhpkg-visual-board.md](../mhpkg-visual-board.md) ·
[super-persona-status.md](../super-persona-status.md) ·
[authored-groom-documents.md](../authored-groom-documents.md).

> **Round 10 implementation status (2026-12-20):** the P0 measurement slice
> landed — [tina-hair-round10.md](../tina-hair-round10.md). `--strand-budget`
> exists on the Studio CLI and the same camera was re-shot at 68,005 curves:
> hair mask 30,918→36,268 px (+17.30 %), hairline arc 48/97→63/97, spec
> p95/p50 9.29→11.17 (+20.18 %), mean L* 27.51→21.29. H06 was wired behind
> `--hair-self-shadow` and **failed its gate** (spec ratio +19.6 % at 20k,
> +27.6 % at 68k) so it is opt-in, not default. H02/H19, H03, H05 remain open.
> Delivered: [persona_hair_metrics.rs](../../../crates/foreplay-render/examples/persona_hair_metrics.rs)
> and [hair-round10-metrics.json](hair-round10-metrics.json).

> **Round 12 lookdev status (2026-12-20):** H02 per-vertex source colour is
> implemented (`--hair-vertex-colour`, opt-in; it darkens L\* −7.7 % and raises
> spec ratio 2.7 %, so not default). H19 swept 16 look variants at 68,005 curves;
> default authored-groom roughness moved 0.22/0.34 → **0.55/0.75**: spec
> p95/p50 11.17 → 8.44 (−24.4 %), hairline 63/97 unchanged, L\* +7.0 %,
> chroma +3.5 %. `--hair-legacy-look` restores the Round 10 hash. H05 dual
> scattering is still open. See [tina-hair-round12.md](../tina-hair-round12.md)
> and [hair-round12-metrics.json](hair-round12-metrics.json).

> **Round 13 runtime unification (2026-12-20):** `AuthoredGroomLook` (ROUND12 /
> LEGACY / PLAYER_LEGACY) and `AUTHORED_GROOM_ALL_CURVES` live in
> `foreplay_persona::authored_groom`. Studio and Player both default to all
> 68,005 curves and ROUND12 (roughness 0.55/0.75); the unified
> `AuthoredGroomPass` now maps that look into `MarschnerHairParams` instead of
> hard-coding dark-raven defaults. Player full-curve capture: 27,583 vs 19,771
> neutral coverage px, 10.44 % changed px vs legacy, 3,047,186 segments /
> 402,653,184 B capacity, 852 MB max RSS. See
> [tina-hair-round13.md](../tina-hair-round13.md).

> **Round 14 hue pass (2026-12-21):** `AuthoredGroomLook::ROUND14` is the new
> default (ROUND12 + redness .60 + shared `tint_rgb` 1/.85/.72, tint applied
> via `tint_strands` in Studio and Player). At 68,005: mean a* 8.50 → 10.36
> (+21.9 %), chroma 17.24 → 18.97 (+10.0 %), spec 8.439 → 8.380, hairline
> 63/97 unchanged, mask +0.22 %. 26-variant sweep; H05 not attempted.
> `--hair-round12-look` / `FOREPLAY_PLAYER_AUTHORED_GROOM_ROUND12=1` restore
> the previous default. See [tina-hair-round14.md](../tina-hair-round14.md).

> **Round 15 dual-scatter pass (2026-12-21):** `AuthoredGroomLook::ROUND15`
> = ROUND14 + melanin .93 + `dual_scatter_scale` 2.25 (existing hero
> dual-scatter weight .55→1.2375, not a full Zinke rewrite). At 68,005: mean
> a* 10.36→11.70 (+13 %), chroma 18.97→20.19 (+6.5 %), spec 8.380→8.252,
> hairline 63/97 unchanged, mask +0.09 %. 31-variant sweep; pure dual weight
> >1.0 breaks hairline (61/97) unless compensated. `--hair-round14-look` /
> `FOREPLAY_PLAYER_AUTHORED_GROOM_ROUND14=1` restore R14. No parity claim.
> See [tina-hair-round15.md](../tina-hair-round15.md).

> **Round 16 style breadth (2026-12-21):** ROUND15 look + all-curve default
> evaluated unchanged on the original Hair Variants coiled buns fitted to Tina
> (High Bun / Low Bun, 24,576 curves): a* 14.07→14.75 and 14.20→15.15,
> chroma +2.4 / +4.3 %, mask & hairline boundary unchanged, High Bun spec
> +3.0 %. Buns' PGDRAW tints are warm (mean .2389/.1037/.0408) vs MessyWavy's
> grey .4413, so chroma is source-tint-driven — no per-style override. High
> Ponytail / Dutch Braid lacked authored curves+binding in workspace. See
> [tina-hair-round16.md](../tina-hair-round16.md).

> **Round 17 H06 revisit (2026-12-21):** old H06 spec ratio still fails
> (8.25→11.65). A calibrated diffuse multiple-scatter fill of blocked direct
> energy + `shadow_energy` uniform lets opt-in H06 pass at fill 3.0:
> spec 7.58, a* 13.81, chroma 23.69, hairline 63/97, mask +0.27 %. Default
> no-shadow unchanged (d21635aa…); fill 0 restores old H06. Fill=1.0 does not
> pass (10.72) — it is a calibrated gain, not strict conservation. See
> [tina-hair-round17.md](../tina-hair-round17.md).

> **Round 18 H06 breadth (2026-12-21):** fill 3.0 is NOT general. On High/Low
> Bun it raises spec 4.759→6.965 / 6.013→7.161 and a* 14.75→20.02 /
> 15.15→17.46; fill 5 still a* 24.3. Keep H06 opt-in, MessyWavy-tuned.
> Player has no voxel grid path (placeholder 4³, no upload_voxel_grid); a
> plan is in [tina-hair-round18.md](../tina-hair-round18.md).

> **Round 19 H06 normalisation + Player (2026-12-21):** adds `shadow_chroma`
> (chroma retention, shadow_energy.z) to the fill. One setting fill 6 / c0.5 clears
> spec+chroma guards on wavy/High/Low but wavy L* +19 % and High a* 18.2 — not a
> clean look win. Player H06 volume path implemented behind
> FOREPLAY_PLAYER_AUTHORED_GROOM_SELF_SHADOW=1: spec 1.525→1.424, a* 7.78→8.49,
> chroma 13.94→16.50, 6.75 % px changed; default unchanged. See
> [tina-hair-round19.md](../tina-hair-round19.md).

> **Round 20 tint-derived H06 rule (2026-12-21):** r = HSV sat(mean tint)/0.28;
> chroma=1/r; fill=3*r^0.75 (shared helper). Studio: wavy unchanged (fill3/c1),
> High spec 4.759→3.934 a* 15.296, Low 6.013→5.210 a* 15.059; lightness +6–14 %
> on buns. Player wavy validated; Player High Bun a* regresses 11.74→10.74.
> See [tina-hair-round20.md](../tina-hair-round20.md).

> **Round 21 Player H06 fix (2026-12-21):** Player chroma = sqrt(1/r) (Studio
> 1/r); fill same. Player H06 now passes all three: High spec 1.4459→1.2699,
> a* 11.74→13.07, chroma 14.60→16.72; Low 1.4994→1.4279, a* 11.66→12.22,
> chroma 14.61→15.40; wavy hash unchanged. See
> [tina-hair-round21.md](../tina-hair-round21.md).

> **Round 23 decision (2026-12-21):** H06 self-shadow stays **opt-in**. It
> improves spec all 6 cases and chroma 5/6, but brightens buns (Studio High
> L* +13.7 %, Low +6.4 %; Player +5.7/+3.1 %), plus volume cost → not clearly
> better. Default unchanged. See [tina-hair-round23.md](../tina-hair-round23.md).

> **Round 24 LOD (2026-12-21):** Studio `--hair-look subdiv=1` compact tier
> (same 68,005 curves; 3,047,186 segments, 292,529,856 B exact, −50 % from
> LOD0) is near-lossless: spec 8.2516→8.2122, mask −0.29 %, hairline 63/97,
> chroma 20.19→20.24. Curve-budget tiers rejected (hairline 51–56/97). See
> [tina-hair-round24.md](../tina-hair-round24.md).

---

## 0. Bottom line

The hair gap is **three stacked confounds plus a missing authoring layer**, not
one shading bug. The two cheapest discoveries in this pass:

1. **The authoritative pinned comparison rendered 20,000 of 68,005 curves** —
   29.41 %, selected by uniform stride. The log line is literally
   `Authored groom · 20000 rendered curves · 68005 packed · 68005 pinned roots`
   ([pinned/face-front.log](../../../port_mounts/persona-mc-tina-hair-round9/pinned/face-front.log)).
   Player is worse: `PLAYER_GROOM_CURVES = 8_000`.
   "Thinner" cannot be attributed to shading until this is fixed or the
   comparison is re-shot at 68,005 curves (the offscreen path already did).
2. **The authored-groom shading path supplies no self-occlusion volume and
   collapses per-vertex colour to a per-strand mean, using fixed hair-card
   defaults.** The unified pass constructs an empty 4³ `HairVolumeVoxelGrid`
   and never calls `upload_voxel_grid`; the density texture therefore returns
   zero transmittance loss for a fresh process. The per-vertex `groom_color`
   ramp (88.3 % of curves vary by more than 0.02 from their mean; mean absolute
   deviation 0.2457) is reduced to one mean tint per strand.

**Top three, in order**

| Rank | Idea | Why now | Cost | Go/no-go (short) |
| ---: | --- | --- | ---: | --- |
| 1 | **A — Measure, then draw all 68,005 curves (H01 + H08)** | Removes the largest confound in the published board; pure budget change; also defines the metric harness every later probe needs | 1–2 days | pinned log shows `68005 rendered curves`; ≤ 2.5× the 20k frame time; ≤ 512 MB buffer; hair-mask area grows and hairline does not regress |
| 2 | **B — Lookdev authority pass: per-vertex source colour + real self-shadow, then dual scattering (H02 + H06 + H05)** | Directly attacks "redder / shinier / flat"; source colour and self-shadow are data/wiring fixes, not new shading models | 2–4 days | hair-mask chroma error vs UE falls ≥ 25 % and spec p95/p50 ratio ≥ 15 % toward the reference, hairline coverage not down > 5 % |
| 3 | **C — Root-UV groom authoring layer: guide association → interpolate / clump / frizz (H09–H11)** | The only route to density, styling and editing for **arbitrary** styles; 715-guide → 68k children is the concrete fixture; existing `GroomNodeGraph` nodes are index-grouped, not spatial | 1–2 weeks | 715 guides reproduce held-out 68k curves at hair-mask IoU ≥ 0.92 and root displacement 0; clump strength is monotonic with silhouette area; frizz raises high-frequency luminance variance toward the reference |

Everything else (physics, cards, thick-hair LOD, neural, shells) is sequenced
behind these three in §5.

**First step (about one day, no lookdev tuning):** extend the existing pinned
capture so the same 512² `front head` shot can be taken at the full 68,005
curve budget and records a small `hair_metrics.json` (definitions §2). Baseline
it against the current 20,000 line before changing any shading constant.

---

## 1. What the evidence actually says

### 1.1 Pinned state (keep; do not re-derive)

| Fact | Value | Source |
| --- | --- | --- |
| Rooted curves | **68,005** roots / curves (67,290 followers + 715 guides); 3,115,191 vertices | Round 8/9, [authored-groom-documents.md](../authored-groom-documents.md) |
| Seat | `.pgbind` barycentric head triangle + sub-mm rest offset; median 0.0517 mm, max 0.3609 mm; no global shift | [tina-hair-round9.md](../tina-hair-round9.md) §2 |
| Width | per-vertex source diameter cm → radius m; MessyWavy non-guide radius 0.00186–0.0550 mm, mean 0.03277 mm; guides 0.05 mm (0.01 cm fallback) | [mhpkg-groom-attrs-round8.md](../mhpkg-groom-attrs-round8.md) §1.1, [mhpkg-visual-board.md](../mhpkg-visual-board.md) §Round 8 |
| Colour | per-vertex `FVector3f` linear RGB; MessyWavy is grayscale (192 distinct channel values); 60,025 non-guides are a 0→1 ramp, 7,265 non-guides and all guides are exactly zero | same, §1.2 |
| Root direction | derived `normalize(P1−P0)` = root tangent (no stored normal attribute) | same, §1.3 |
| Hairline | continuous on the pinned authored scalp; place is authoritative | Round 9 §2–4 |
| Gap, truthful | still thinner / shinier / redder than the UE reference; no cards / physics / LOD for arbitrary styles; no authored groom editor | [super-persona-status.md](../super-persona-status.md) |

### 1.2 The comparison the Round 9 board actually shows

`pinned/face-front.png` is a 512² Studio capture. Its log – and the code that
produces it – shows:

- `STUDIO_AUTHORED_STRAND_BUDGET: usize = 20_000`
  ([source_intake.rs:40](../../../crates/foreplay-editor/src/persona_studio/source_intake.rs));
  `AuthoredGroom::strands_at_pose` takes **uniform stride** samples
  (`index * curves.len() / count`, [authored_groom.rs:155](../../../crates/foreplay-persona/src/authored_groom.rs)).
- Ratio: 20,000 / 68,005 = **29.41 %** of curves. Curve lengths are similar
  enough that the sampled **segment** fraction is also 29.41 % (probe §1.5).
- The shot is compared against the UE reference (`pinned-hair-vs-ue-face-board.png`,
  left = UE, right = pinned Studio capture). The UE render is not a 29 % sample.
- Round 9 records that an *off-screen* pinned capture drew all 68,005; the
  off-screen example `crates/foreplay-render/examples/persona_bound_groom.rs`
  accepts an uncapped strand list. The comparison tile is the Studio capture
  (20,000); only the Studio/Player budgets are low.
- Player: `PLAYER_GROOM_CURVES = 8_000`
  ([portable_persona/groom.rs:13](../../../crates/foreplay-player/src/portable_persona/groom.rs)).

**Consequence:** "thinner" is at least partly a sampling-rate difference. It is
not proof that the shading or the style is thin. This is the first thing to
settle.

### 1.3 Shading facts in the authored-groom path

All from code read this pass; none were recorded in Round 9.

| Fact | Evidence |
| --- | --- |
| Studio authored groom calls `with_hair_appearance([1,1,1], 0.83, 0.24).with_hero_strands(strands, None)` | [source_intake.rs:1675](../../../crates/foreplay-editor/src/persona_studio/source_intake.rs) |
| Radii clamp `[0.00001, 0.00025]` m (0.01–0.25 mm) for the authored path | `source_intake.rs:1676`; [authored_grooms.rs:28](../../../crates/foreplay-render/src/unified_pipeline/authored_grooms.rs) |
| Unified authored-groom pass hard-codes `melanin: 0.83, pheomelanin_redness: 0.24` | [authored_grooms.rs:111-112](../../../crates/foreplay-render/src/unified_pipeline/authored_grooms.rs) |
| Sheen roughness etc. stay at `default_character_hair_sheen()`: longitudinal 0.22, azimuthal 0.34, cuticle tilt 0.058 rad, dual-lobe gain 1.15 | [persona_gpu.rs:2196-2204](../../../crates/foreplay-render/src/persona_gpu.rs) |
| `groom_color` is collapsed to a per-strand mean at PGDRAW build; `HairStrand` has one `tint` | [mhpkg-visual-board.md](../mhpkg-visual-board.md) §Round 8; `HairStrand` [hair_groom.rs:20-31](../../../crates/foreplay-persona/src/hair_groom.rs) |
| Shader clamps `tint` to `[0.02, 1.0]` and multiplies a Marschner-like absorption computed from melanin/redness | `PERSONA_HAIR_STRAND_3D_WGSL` in [persona_hair_gpu.rs](../../../crates/foreplay-render/src/persona_hair_gpu.rs) |
| **Self-shadow volume never gets density in the authored path**: the unified pass builds `HairVolumeVoxelGrid::new(... [4,4,4] ...)` with an empty density buffer and never calls `upload_voxel_grid` | [authored_grooms.rs:103-127](../../../crates/foreplay-render/src/unified_pipeline/authored_grooms.rs); `upload_voxel_grid` only called from [persona_gpu.rs:5981](../../../crates/foreplay-render/src/persona_gpu.rs) (and tests) |
| The Studio authored path passes `None` for the volume (`with_hero_strands(strands, None)`) and falls into the `None` branch: empty 4³ grid used only for bounds; no upload | `source_intake.rs:1675`; `persona_gpu.rs:5980-6014` |
| The shader's shadow function exists and would use it (`sample_hair_self_shadow`, Beer–Lambert over the 3D texture) | `persona_hair_gpu.rs` shader |

So the current look is: **fixed melanin absorption · one mean tint · no self
shadowing · default hair-card roughness · per-ribbon alpha cutout**. Whether
each contributes to "shinier/redder" is a measurement question (§2).

### 1.4 Existing library building blocks (not wired into the main path)

[hair_groom.rs](../../../crates/foreplay-persona/src/hair_groom.rs) already has
(library-level, tested): `StrandToCardBaker` / `HairCardAtlas` /
`HairLockCluster` (cards), `GroomNodeGraph` with `GroomModifierKind::{Scatter,
Interpolate, MultiLevelClump, Curl, Braid, WetnessClump, HairAgingMelanin}`,
`HairVolumeVoxelGrid` (density/pressure/vkhr quantisation, optical depth),
`HairCurveXpbdAttrs` (ponytail/braid/bun ABI), `HairGuideTube`, a Dirichlet
dermal reconstructor and FUE shingling. [persona_hair_gpu.rs](../../../crates/foreplay-render/src/persona_hair_gpu.rs)
has `PersonaHeroStrandPass`, `upload_voxel_grid`, a Marschner compute shader
with a curve CWBVH8, and an in-flight `HairXpbdGpuUpload` / FTL-XPBD compute
shader (`cs_persona_hair_ftl_xpbd`). A grep shows the XPBD dispatch is only
called from `persona_hair_gpu.rs` tests/(examples) and `foreplay-verifier`, not
from the Studio/Player authored-groom path. The editor has a
light **hair-card recipe** (`groom_authoring.rs`: primary-guide bindings and
`fringe_density` / `body_density` 0.25–1.5) but no strand-groom editing.

**Implication:** the plan should wire what exists before building new systems.
Round 8/9's "no cards/physics/LOD for arbitrary styles" means "no product
path/wiring", not "no code at all".

### 1.5 Probes run for this report (read-only, no source edit)

| Probe | Method | Result |
| --- | --- | ---: |
| P1: render budget share | read `persona-mc-tina-groom-cpp-strand-meta.bin` MessyWavy slice; reproduce `strands_at_pose` stride (i*68005//20000) | **20,000 curves / 916,187 vertices / 896,187 segments = 29.41 %** of 68,005 / 3,115,191 / 3,047,186 |
| P2: full vs preview buffer | segment count × `size_of::<HeroStrandSegmentGpu>()` (80 B), `next_power_of_two` capacity as `reserve_segments` does | 20k → 71,694,960 B (next pow2 **83,886,080 B**); 68,005 → 243,774,880 B (next pow2 **335,544,320 B**). [wgpu_backend.rs:457-515](../../../crates/foreplay-render/src/wgpu_backend.rs) raises the desktop limits to min(1 GiB, adapter) storage binding / min(2 GiB, adapter) buffer → full density fits on this desktop; a minimum-spec WebGPU device (128 MiB binding) needs chunking |
| P3: colour collapse | per-vertex grey array + meta (37,382,292 B = 3,115,191×12) | **88.3 %** of strands (60,025) have a grey deviation > 0.02 from their strand mean; mean absolute deviation **0.2457**, max 0.5; **7,980 strands (11.7 %)** have mean tint < 0.02 (clamped up to shader floor); mean tint 0.4413 |
| P4: radius clamp exposure | source width values vs `[1e-5, 2.5e-4]` m (Round 8/visual board) | Round 8 board already records 10.51 % of MessyWavy vertices raised to the 1e-5 m floor (652,610 / 11,475,378 all-groom; 5.69 %); no new count needed |

Command shape used for P1–P3 is a Python read of
`port_mounts/persona-mc-tina-groom-cpp-strand-meta.bin` and the gzip
`...-messy-vertex-color-f32.bin.gz`; it is deterministic and reproduced the
published counts exactly. These are the only new numbers in this report.

### 1.6 Hypotheses (explicitly not facts yet)

- **Hue**: MessyWavy's source colour is grayscale, so the visible hue comes
  entirely from the fixed melanin/redness absorption (+ lighting). "Redder"
  could be the fixed 0.83/0.24 pair, the light rig, or the tone map. The UE
  hair material's hair-shading scalars were never extracted – a C++ probe
  could read them like the Round 8 attribute probe did.
- **Shine**: the missing self-shadow and the default roughness (0.22 / 0.34)
  are the leading suspects, plus aliasing / alpha cutout at 512². Could also
  be the 4× lower strand count (less occlusion).
- **Thinness**: dominated by the 20,000 / 68,005 sample cap, not proven to be
  style. Also the 0.01 mm radius floor raises thin tips (10.51 % of vertices).
- **Flatness**: one mean tint cannot reproduce a root-to-tip ramp; 88.3 % of
  curves are affected.

---

## 2. The measurement harness every probe below refers to

Use the existing matched pin (same camera, same lights, same 512² frame) and
add **one** new output: `hair_metrics.json`.

| Metric | Definition | Motions it detects |
| --- | --- | --- |
| `hair_mask_px` / `hair_mask_frac` | pixels where any channel differs from the same-frame **groomless** render by > 2/255 (1-px dilate) | density / coverage |
| `chroma_ab` (mean a\*, b\* in CIELAB, or R/G and B/G) | mean over hair mask | redder / hue |
| `spec_ratio` | p95(luma) / p50(luma) over hair mask (linearise first) | shininess / highlights |
| `hairline_arc_frac` | fraction of a fixed forehead-arc sample that is in the hair mask | hairline continuity |
| `silhouette_iou` | IoU of a hair-only alpha against a UE hair mask (only when the UE side can be segmented the same way) | style shape |
| `hf_luma_energy` | mean squared 1-px Laplacian of luma over hair mask | frizz / noise / AA |
| `rendered_curves` / `segments` / `segment_bytes` | from the render log and the packer | budget honesty |
| `ms_prepare` / `ms_frame` | CPU prep + GPU frame time from the run | cost gate |

Decision rules:

- A probe **go** requires an effect bigger than measurement repeatability × 3
  and at least 3 % of the hair mask; otherwise record "no measurable change".
- Never accept an appearance win that **reduces** `hairline_arc_frac` or
  introduces new mask outside the head. Hairline is a hard constraint.
- Each probe is a named variant recorded in the JSON: `{variant, params,
  image_sha256, metrics}`. Store in the ignored `port_mounts/` tree, never
  overwrite Round 9's files.
- The harness must first regenerate `pinned/face-front.png` bit-identically
  (or ≤ 0.5 % changed pixels) from the current document. If not, fix
  determinism first — no appearance claim on a moving reference.

**Pre-existing baselines to record in the JSON**: rendered curves 20,000;
packed 68,005; segments 896,187; segment bytes 71.69 MB; `hair_mask_px` etc.
from the Round 9 board.

---

## 3. External landscape (what to take, not copy)

- **Houdini** — *Guide Groom* viewport tools (Clump, Bend, …); *Guide Process*
  (Set Direction, Set Lift, Set Length, Displace, Make Wavy, Smooth, Frizz,
  Bend, Set Simulation Attributes); *Hair Clump* (clump size / blend /
  preserve-length / accurate bundling using the `width` attribute); *Vellum
  Hair* constraints (edge distance + bend incl. twist); *Guide Collide With
  VDB*. These are the reference for the **procedural layer** and for what a
  "groom editor" means. Documentation is proprietary → read ideas, write own
  Rust.
- **Blender** — hair geometry-node family (`Interpolate Hair Curves`,
  `Clump Hair Curves`, `Frizz Hair Curves`, `Curl Hair Curves`,
  `Hair Curves Noise`, `Braid`, `Shrinkwrap`, `Set Hair Curve Profile`, …);
  *Principled Hair BSDF* with the **Chiang** (Gaussian longitudinal/azimuthal
  roughness) and **Huang** (microfacet, elliptical cross-section) models.
  Blender code is GPL-2.0-or-later → do not copy; re-derive from the papers.
- **OSS** — [TressFX](https://github.com/GPUOpen-Effects/TressFX) (MIT; GPU
  strand sim/render; TressFX 5.0 adds continuous LOD);
  [vkhr](https://github.com/CaffeineViking/vkhr) (MIT; hybrid raster + volume
  raymarch, 100k+ strands); [frostbitten-hair-webgpu](https://github.com/Scthe/frostbitten-hair-webgpu)
  (MIT; WebGPU, analytical AA + tile OIT, Kajiya-Kay/Marschner, FTL); Unity
  [com.unity.demoteam.hair](https://github.com/Unity-Technologies/com.unity.demoteam.hair)
  (Unity Companion License — **not** OSI; ideas only; hierarchical clustering,
  density/pressure volume LOD); [DiscreteElasticRods](https://github.com/millag/DiscreteElasticRods)
  (MIT); [libWetHair](https://github.com/raymondyfei/libWetHair) (MPL-2.0);
  [HairMSNN](https://github.com/facebookresearch/HairMSNN) (MIT).
- **Press/papers** — Marschner et al. 2003; Kajiya–Kay 1989; Zinke et al.
  dual scattering 2008; Yuksel & Keyser deep opacity maps 2008; Yuksel et al.
  hair meshes 2009; Chiang et al. 2016; Huang et al. 2022; Huang et al.
  real-time strand LOD 2024 (arXiv:2405.10565); Strands2Cards (SIGGRAPH Asia
  2025); XPBD (Macklin et al. 2016); Karis 2016 UE hair course slides;
  Frostbite "Every Strand Counts" and the s2019 hair deck.
- **UE** — Groom LOD docs (up to 8 LOD entries per group, screen-size
  thresholds, geometry/binding type); hair shading model (dual scattering).

**Licensing boundary:** ideas and equations are fine; code is not. Do not copy
GPL Blender or Unity Companion code/textures/models into runtime crates;
re-implement from the papers in original Rust (MPL-2.0). No source assets or
grooms were copied for this note.

---

## 4. Approaches (20)

Legend: **Tier** P0 = do now · P1 = next · P2 = after the lookdev layer ·
P3 = research/moonshot. "Probe" is the go/no-go experiment; all probes use the
§2 harness and the pinned camera unless stated.

### H01 — Baseline: pinned authored strand path + controlled A/B board
**Tier P0.** *Solves:* measurement; nothing visual by itself.
**Sources:** Round 9 + [authored groom docs](../authored-groom-documents.md);
`persona_bound_groom` example.
**Algorithm:** no rendering change. One command renders groomless / current /
named-parameter variants at the matched camera; writes `hair_metrics.json`.
**Maturity / licence:** in-repo (MPL-2.0).
**Data/compute:** 3 extra 512² renders; seconds.
**Rust feasibility:** already there; the example takes arbitrary strand counts.
**Probe / gate:** regenerated Round 9 tile matches ≤ 0.5 % changed pixels. If
not, fix determinism before any appearance claim. Baseline numbers of §2 go
into the JSON.

### H02 — Source-colour authority: per-vertex `groom_color`, calibrated absorption
**Tier P0.** *Solves:* redder; loss of root→tip gradient.
**Sources:** [Marschner 2003](https://doi.org/10.1145/882262.882345);
[Chiang 2016](https://history.siggraph.org/wp-content/uploads/2022/10/2015-Talks-Chiang_A-Practical-and-Controllable-Hair-and-Fur-Model-for-Production-Path-Tracing.pdf)
(absorption-from-colour, §4.2); [Blender Principled Hair BSDF manual](https://docs.blender.org/manual/en/latest/render/shader_nodes/shader/hair_principled.html).
**Algorithm:** two colour paths to A/B: (a) treat source `groom_color` as an
explicit linear tint/target albedo and derive the absorption coefficient from
that colour (`σa = (ln C / f(βN))²`, Chiang/Blender form) rather than a fixed
melanin pair; (b) keep melanin/redness and **fit** them plus roughness to the
UE reference. Carry the per-vertex ramp as per-endpoint tint (or side buffer).
Optionally extract the UE groom material's HairColor/scatter scalars with the
existing C++ probe pattern.
**Maturity / licence:** production (Blender, UE); papers; own code.
**Data/compute:** none new; an 8 B/vertex tint side buffer is ~25 MB for 3.1 M
vertices (or 16 B/segment).
**Rust feasibility:** small. `HeroStrandSegmentGpu.tint_strand_id` is
per-segment; `pack_strand_segments` would need to take per-endpoint tints. Studio's
`with_hair_appearance([1,1,1], 0.83, 0.24)` (source_intake.rs:1675) and
`authored_grooms.rs:111` are the two hard-coded default sites.
**Probe / gate:** variants=current / melanin=0 redshift test / per-vertex tint.
Go if hair-mask chroma error vs UE falls ≥ 25 % and `spec_ratio` moves ≥ 15 %
toward reference; hairline not down > 5 %; per-vertex gradient changes ≥ 5 %
of hair-mask pixels. Otherwise the model family is the issue → H03/H04.

### H03 — Chiang 2016 energy-conserving BCSDF
**Tier P1.** *Solves:* "shiny / plastic" from the ad-hoc lobe math; controllable
roughness.
**Sources:** [Chiang et al. 2016](https://history.siggraph.org/wp-content/uploads/2022/10/2015-Talks-Chiang_A-Practical-and-Controllable-Hair-and-Fur-Model-for-Production-Path-Tracing.pdf)
(DOI 10.1145/2775280.2792559); [Blender manual](https://docs.blender.org/manual/en/latest/render/shader_nodes/shader/hair_principled.html) (Chiang model).
**Algorithm:** longitudinal Gaussian in θh with roughness, azimuthal
logistic/von Mises (or equivalent) with its own roughness, absorption from
colour, energy-conserving R/TT/TRT lobes, remapped roughness; evaluate only
(forward raster, no importance sampling).
**Maturity / licence:** production since 2016 (Disney, Blender); paper; don't
copy Blender code.
**Data/compute:** no new data; similar ALU to today.
**Rust feasibility:** medium — replace the lobe math in the WGSL
`PERSONA_HAIR_STRAND_3D_WGSL` behind a uniform switch.
**Probe / gate:** A/B against current: go if hair-mask luminance error falls
≥ 15 % and `spec_ratio` within 15 % of the reference; else don't add.

### H04 — Huang 2022 microfacet BCSDF + elliptical cross-section
**Tier P3.** *Solves:* as H03, plus elliptical fibre shape; the physical base
for aggregated thick-hair LOD (H13).
**Sources:** [Huang, Hullin & Hanika 2022](https://doi.org/10.1111/cgf.14588);
[Blender manual](https://docs.blender.org/manual/en/latest/render/shader_nodes/shader/hair_principled.html) (Huang model).
**Algorithm:** microfacet reflection/transmission, longitudinal and azimuthal
distributions, ellipse aspect ratio, major axis along the curve normal (a
per-strand roll frame is required).
**Maturity / licence:** research → Blender 4.x; paper only.
**Data/compute:** same; no roll/aspect data exists today.
**Rust feasibility:** medium; needs `root_normal`-based frame + roll/ellipse
authoring.
**Probe / gate:** only after H03; go if ≥ 10 % better than the best of
H02/H03 on chroma + spec; else park it for LOD.

### H05 — Dual scattering / multiple scattering
**Tier P0/P1.** *Solves:* hair reads thin / flat / see-through; adds the soft
multiple-scattered lobe and brightness of light passing through hair.
**Sources:** [Zinke et al. 2008 dual scattering](https://www.cemyuksel.com/research/dualscattering/)
(DOI 10.1145/1399504.1360631); [Karis 2016 UE hair slides](https://blog.selfshadow.com/publications/s2016-shading-course/karis/s2016_pbs_epic_hair.pdf);
UE forum implementation notes.
**Algorithm:** single scattering + local scattering (nearby fibres) + global
scattering (n−1 forward-scattered light), through a small precomputed LUT
parameterised by hair thickness (or an analytic fit); fold with a light-space
transmittance/depth pass. UE generates a dual-scattering LUT; a real-time
approximation is enough for a first probe.
**Maturity / licence:** production (UE, RenderMan, Frostbite); papers only.
**Data/compute:** LUT (e.g. 64×64×2 × f16) + one depth/transmittance pass.
**Rust feasibility:** medium; ties into H06 (the same depth pass).
**Probe / gate:** front-lit and back-lit pair; go if back-lit hair brightness /
softness moves ≥ 20 % toward the reference and the effect survives luminance
normalisation (not just a tint change); else keep single scattering.

### H06 — Deep opacity maps / real self-shadowing
**Tier P0.** *Solves:* no self-occlusion in the authored path (flat shine,
bright roots, light leaks).
**Sources:** [Deep Opacity Maps — Yuksel & Keyser 2008](https://www.cemyuksel.com/research/deepopacity/);
UE hair self-shadow; the local `HairVolumeVoxelGrid`/shader.
**Algorithm:** light-space opacity layers (a depth map of opacity
distribution) sampled for transmittance; or, first, the existing density
volume (splat + Beer–Lambert). The shader already has
`sample_hair_self_shadow`; the missing piece is data + the `upload_voxel_grid`
call.
**Maturity / licence:** production; paper.
**Data/compute:** 32³–96³ grid × 4 × f16 = 0.26–7 MB; a splat + optical-depth
build per pose, 1 light.
**Rust feasibility:** high — `HairVolumeVoxelGrid::from_strands`, `splat_strands`,
`sample_optical_depth`, `PersonaHeroStrandPass::upload_voxel_grid` all exist;
build them in `AuthoredGroomPass::stage` (unified) and set
`hero_hair_voxel_grid` in Studio.
**Probe / gate:** A/B with a real grid: go if `spec_ratio` falls ≥ 20 % toward
the reference, roots/hairline contrast improves without darkening the hair
mask by > 20 %, and it costs < 2 ms at 512²; else implement deep opacity maps.

### H07 — Order-independent transparency + analytic anti-aliasing
**Tier P2.** *Solves:* alpha-cutout shimmer, hard "shiny" speckle, strand
order.
**Sources:** [frostbitten-hair-webgpu](https://github.com/Scthe/frostbitten-hair-webgpu)
(MIT) and Frostbite *Every Strand Counts* (YouTube / SIGGRAPH 2022); Laine &
Karras HPG 2011 software rasterization.
**Algorithm:** analytical coverage of each line, per-tile lists + depth bins,
two-pass front-to-back blending; strand-space shading precompute; optional
stratified coverage.
**Maturity / licence:** production technique; MIT demo + papers.
**Data/compute:** tile buffers; sort; moderate.
**Rust feasibility:** medium. The current hero pass is forward with alpha
cutoff 0.55. Start with analytic coverage AA + alpha-to-coverage at 512²;
full OIT later.
**Probe / gate:** sub-pixel camera shifts: go if flicker (variance of adjacent
sub-pixel frame deltas) drops ≥ 30 %, hairline unchanged, cost < 2 ms at
512²; otherwise only adopt the AA half.

### H08 — Full-density draw + coverage-driven budget
**Tier P0.** *Solves:* "thinner" confound; future arbitrary-style LOD budget.
**Sources:** local §1.2/§1.5; [UE groom LOD docs](https://dev.epicgames.com/documentation/en-us/unreal-engine/setting-up-level-of-detail-for-grooms-in-unreal-engine);
TressFX 5.0 continuous LOD.
**Algorithm:** (a) when in focus, draw all curves; (b) otherwise select by
projected screen coverage (largest silhouette contributors) instead of uniform
stride; (c) chunk draws by byte budget if a low-limit adapter; optionally
compact the 80 B segment (the power-of-two capacity costs 335.5 MB for 68k;
halving to f16 would fit minimum WebGPU limits).
**Maturity / licence:** in-repo.
**Data/compute:** full 68,005 = 3,047,186 segments = 243.77 MB exact, 335.5 MB
pow2 buffer; the renderer asks for raised limits (min(1 GiB, adapter)) so the
desktop should fit. Min-spec WebGPU (128 MiB binding) must chunk.
**Rust feasibility:** easy: `STUDIO_AUTHORED_STRAND_BUDGET` (source_intake.rs:40),
`PLAYER_GROOM_CURVES` (8,000, groom.rs:13), `strands_at_pose` stride.
**Probe / gate:** pinned capture at 68,005 → log
`Authored groom · 68005 rendered curves · 68005 packed · 68005 pinned roots`;
go if it renders, frame time ≤ 2.5× the 20k time and buffer ≤ 512 MB; measure
the `hair_mask_px` change. If slow → coverage selection, then re-measure.
**Note:** this is a probe of the confound, not an automatic "fix" — it may
show the style really is thinner.

### H09 — Guide → follower interpolation (children from guides)
**Tier P1.** *Solves:* density for arbitrary styles from few guides; authoring;
a sim proxy.
**Sources:** [Blender Interpolate Hair Curves](https://docs.blender.org/manual/en/latest/modeling/geometry_nodes/hair/generation/interpolate_hair_curves.html);
[Houdini Guide Groom](https://www.sidefx.com/docs/houdini/nodes/sop/guidegroom.html);
source attributes `groom_guide`, `groom_root_uv`, `groom_basis_type`,
`groom_curve_type` (Round 8).
**Algorithm:** resample guides; build a root-domain accelerator (root UV →
scalp triangle → nearest guides); sample new roots on the scalp; K-nearest
guide blend with root-UV / barycentric weights; interpolate offsets or
resampled guide points (arc-length aligned); anchor roots through `.pgbind`
triangle weights.
**Maturity / licence:** production DCC/UE; generic.
**Data/compute:** root UV is **not** in the current PGDRAW packet (source has
it, Round 8); add it (packet version) + association table.
**Rust feasibility:** medium; needs a hash grid over root UV; `AuthoredGroom`
currently stores corners / frame / offsets / widths / tint only.
**Probe / gate:** from the 715 MessyWavy guides generate 67,290 followers;
compare with the source 68,005: go if hair-mask IoU ≥ 0.92 at the pinned
camera, root displacement 0 (barycentric by construction), mid-strand nearest
distance < 5 % of length; validate on a held-out style before claiming.

### H10 — Hierarchical clumping
**Tier P1.** *Solves:* silhouette control / lock formation for arbitrary
styles; the existing clump is index-grouped, not spatial.
**Sources:** [Houdini Hair Clump](https://www.sidefx.com/docs/houdini/nodes/sop/hairclump.html)
(clump size, blend, preserve length, accurate bundling from width);
[Blender Clump Hair Curves](https://docs.blender.org/manual/en/latest/modeling/geometry_nodes/hair/guides/clump_hair_curves.html);
[Unity DEmoTeam hair](https://github.com/Unity-Technologies/com.unity.demoteam.hair)
(hierarchical clustering); local `GroomNodeGraph::MultiLevelClump` (currently
`guide_idx = (idx / cluster_span) * cluster_span` — index based).
**Algorithm:** root-UV guide selection, per-strand weights to K clump guides,
blend each point toward the guide at the same arc fraction with
w(u) = strength · smoothstep(u), hierarchy levels, preserve length
differences, accurate bundling by width; cache.
**Maturity / licence:** production; docs/papers only.
**Data/compute:** association table, cached per edit.
**Rust feasibility:** medium — replace index grouping with spatial grouping;
reuse the node graph.
**Probe / gate:** strength sweep 0 / .5 / 1 on the H09 set: roots stay exact
(0 displacement), silhouette changes monotonically; go if at 1.0 the hair-mask
area is within ± 10 % of the source 68k at the same guide set and no hairline
gap; else tune the falloff.

### H11 — Frizz / curl / bend / noise
**Tier P1.** *Solves:* lifeless regular ribbons; natural break-up; style
variety.
**Sources:** [Houdini Guide Process](https://www.sidefx.com/docs/houdini/nodes/sop/guideprocess.html)
(Frizz, Bend, Make Wavy, Displace, Smooth); [Blender Frizz Hair Curves](https://docs.blender.org/manual/en/latest/modeling/geometry_nodes/hair/deformation/frizz_hair_curves.html),
[Curl Hair Curves](https://docs.blender.org/manual/en/latest/modeling/geometry_nodes/hair/guides/curl_hair_curves.html),
[Hair Curves Noise](https://docs.blender.org/manual/en/latest/modeling/geometry_nodes/hair/deformation/hair_curves_noise.html);
local `GroomModifierKind` (has Curl, Braid, Scatter, Interpolate — no
Frizz/Bend).
**Algorithm:** deterministic per-strand noise (hash(strand, segment, octave)),
displaced in the parallel-transport frame, amplitude ∝ u^1.5 (zero at the
root); curl = helix; bend = rotating the tip frame; low-frequency wobble +
high-frequency frizz.
**Maturity / licence:** production; docs only.
**Data/compute:** none. CPU per edit, can be GPU.
**Rust feasibility:** easy — extend `GroomModifierKind` + evaluator.
**Probe / gate:** seed 0 vs seed 1: go if high-frequency luminance energy is
within 15 % of the reference and `hairline_arc_frac` is unchanged; roots never
move. Else amplitude parameters were wrong.

### H12 — Strand → hair cards / hair meshes
**Tier P2.** *Solves:* far LOD, cost, export; authoring representation.
**Sources:** [Yuksel et al. Hair Meshes 2009](https://www.cemyuksel.com/research/hairmeshes/)
(SIGGRAPH Asia); [NVIDIA Hair Course 2010](https://developer.download.nvidia.com/presentations/2010/SIGGRAPH/HairCourse_SIGGRAPH2010.pdf);
[Strands2Cards, SIGGRAPH Asia 2025](https://doi.org/10.1145/3757377.3763864);
local `StrandToCardBaker` / `HairCardAtlas` / `HairLockCluster` (exists, not
wired); UE groom cards.
**Algorithm:** cluster strands by root proximity + shape similarity, fit ribbon
centerline/width, UV (u along, v across), rasterise alpha/colour/tangent into
an atlas, mips; or build a hair-mesh lattice (barycentric strands in a mesh
volume) for editing.
**Maturity / licence:** production (UE); research 2025; local baker MPL-2.0.
**Data/compute:** atlas e.g. 2–8 textures of 2K; build once.
**Rust feasibility:** medium; quality/popping is the risk.
**Probe / gate:** cards from the pinned 68k at 512²: go if silhouette IoU
≥ 0.92, mean hair-mask colour error ≤ 15 % of the strand-vs-UE delta and GPU
cost < 1/4 of all strands; else defer to H13.

### H13 — Aggregated elliptical thick-hair LOD
**Tier P2/P3.** *Solves:* seamless LOD without card popping; up to 3× in the
paper.
**Sources:** [Huang et al. 2024, arXiv:2405.10565](https://arxiv.org/abs/2405.10565).
**Algorithm:** per LOD: guide selection → strand clustering → ellipse
cross-section fit → interpolation weights; runtime: hair-number estimate n,
width, dynamic LOD selection, modified weighted BCSDF (R, TT, B) with
shadowing; shadow pass/shading pass/compute pass.
**Maturity / licence:** research (2024); no public code found; paper only.
**Data/compute:** clustering precompute; GPU shading.
**Rust feasibility:** hard (new BCSDF + clustering) but the long-term
replacement for cards.
**Probe / gate:** tiny A/B (64 strands → 1 ellipse) vs full strand render at 8
views: go if luminance/chroma error is below visible threshold and ≥ 2×
cheaper; else stop at research.

### H14 — Hybrid raster + volume raymarch LOD
**Tier P2.** *Solves:* cheap far LOD; smooth transition.
**Sources:** [vkhr](https://github.com/CaffeineViking/vkhr) (MIT);
[DEmoTeam hair](https://github.com/Unity-Technologies/com.unity.demoteam.hair)
(density/pressure volume); local `HairVolumeVoxelGrid`, `raymarch_vkhr_hair_volume`.
**Algorithm:** voxelise density + tangent + coherence; near = rasterized
strands, far = ray-march the volume; blend by screen coverage.
**Maturity / licence:** research/demo; Unity open package (not OSI).
**Data/compute:** 3D texture (64³ × 4 × f16 ≈ 2 MB), voxelisation.
**Rust feasibility:** medium — existing pieces.
**Probe / gate:** 64³ volume vs strands at 256² and 512²: go if colour L1
< 10 %, silhouette within 5 %, cost at 64³ < 1/2 the strand path; else no.

### H15 — Follow-the-leader (FTL) guide dynamics
**Tier P2.** *Solves:* motion/secondary motion without a full solver; cheap
crowds.
**Sources:** [TressFX](https://github.com/GPUOpen-Effects/TressFX) (MIT);
Zhang & Morishima, *Real-time Hair Simulation on Mobile Device* (MIG 2013,
DFTL); the position-based-simulation survey.
**Algorithm:** per guide chain: root pinned; each point moves by
gravity/wind/inertia then FTL-projects to segment length from the previous
point; optional local-shape constraint; sphere/SDF collisions; followers
interpolated from the guides (needs H09).
**Maturity / licence:** production (TressFX), classic mobile technique.
**Data/compute:** guides only (715 curves, 9,279 vertices).
**Rust feasibility:** medium; new but small.
**Probe / gate:** 715 guides at 120 Hz: root anchor 0 mm, segment stretch
≤ 1 %, 60 Hz step < 0.5 ms CPU, no explosion over 600 ticks; else skip to
XPBD.

### H16 — XPBD strand simulation with SDF / capsule collisions
**Tier P2.** *Solves:* full dynamics for arbitrary styles; body/cloth contact.
**Sources:** [XPBD — Macklin et al. 2016](https://mmacklin.com/xpbd.pdf);
[Houdini Vellum Hair constraints](https://www.sidefx.com/docs/houdini/nodes/sop/vellumconstraints.html)
(distance + bend incl. twist); [frostbitten-hair-webgpu](https://github.com/Scthe/frostbitten-hair-webgpu)
physics (constraints, primitives, SDF collisions, density gradient);
local `HairCurveXpbdAttrs` + `cs_persona_hair_ftl_xpbd`.
**Algorithm:** particles per curve, stretch + bend (+ twist) constraints, root
pin, per-substep XPBD with compliance, SDF/capsule collisions + friction,
guide→follower interpolation for the rest, voxel pressure for volume.
**Maturity / licence:** production (Vellum, UE, TressFX); XPBD PDF.
**Data/compute:** 715 guides ≈ 9.3k vertices is cheap CPU; 68k strands =
3.1M particles needs GPU compute + spatial hash.
**Rust feasibility:** medium-high; building blocks exist; wire + test.
**Probe / gate:** guide-only XPBD, 600 ticks: p95 collision penetration
≤ 0.5 mm, max stretch ≤ 1.05×, no NaN, < 2 ms/frame, stable at 30/60/120 Hz;
else fall back to H15.

### H17 — Discrete elastic rods (Cosserat, twist)
**Tier P3.** *Solves:* accurate bend/twist, curls, wet; physical fidelity.
**Sources:** [Bergou et al. 2008](https://www.cs.columbia.edu/cg/rods/);
[DiscreteElasticRods](https://github.com/millag/DiscreteElasticRods) (MIT);
[libWetHair](https://github.com/raymondyfei/libWetHair) (MPL-2.0).
**Algorithm:** centreline + Bishop material frames, stretch/bend/twist
energies, implicit/quasistatic solve, collisions.
**Maturity / licence:** research / offline (Pixar); MIT & MPL code.
**Data/compute:** heavy sparse solve.
**Rust feasibility:** low–medium; reference or offline.
**Probe / gate:** a single-guide twirl test; go only if real-time cost is met
or offline bake is acceptable; otherwise reference only.

### H18 — Neural hair
**Tier P3.** *Solves:* learned multiple scattering / reconstruction /
simulation from data.
**Sources:** [HairMSNN](https://github.com/facebookresearch/HairMSNN) (MIT,
EGSR 2023); [GaussianHaircut](https://github.com/eth-ait/GaussianHaircut)
(ECCV 2024; no SPDX detected); Neuralocks (arXiv:2507.05191);
[HairDeck](https://github.com/hyz317/HairDeck) (Apache-2.0).
**Algorithm:** small MLPs for high-order scattered radiance; strand-aligned
3D Gaussians; neural dynamics; image→cards.
**Maturity / licence:** research; GPU/CUDA inference; weights and datasets
have separate terms.
**Data/compute:** training + inference GPU; no ML runtime in the engine.
**Rust feasibility:** low today.
**Probe / gate:** not now. Only if a frozen small model (< 1 M params)
inference is deterministic in WebGPU and beats the rule-based lookdev on
held-out views; else skip. High risk.

### H19 — Photometric / differentiable parameter calibration
**Tier P1 (as a tool).** *Solves:* "redder/shiny" cause without guessing;
tests whether the model family can fit at all.
**Sources:** the parameter forms of Chiang 2016 / Blender manual (absorption
from colour, roughness remap); the existing renderer; inverse-rendering
practice.
**Algorithm:** fix camera + lights; choose ≤ 6 parameters (melanin, redness,
longitudinal roughness, azimuthal roughness, cuticle tilt, specular gain);
coordinate search / random search over a small grid; loss = robust mean ΔE
inside the hair mask + a hairline constraint; validate on a held-out view.
**Maturity / licence:** own harness (Python driving the binary).
**Data/compute:** 64–200 renders × 1–3 s = minutes.
**Rust feasibility:** harness only; export resulting constants.
**Probe / gate:** go if loss falls ≥ 25 % on train and ≥ 15 % on the held-out
view; else the model is wrong → H03/H04. Never tune on more than the allowed
parameters to avoid overfitting a single frame.

### H20 — Shell / SDF volumetric hair (non-strand representation)
**Tier P3 (high risk).** *Solves:* huge counts cheaply for far crowds; an
alternative to cards.
**Sources:** Porumbescu et al. shell texture functions (SIGGRAPH 2005); Lengyel
real-time fur 2001; the vkhr volume branch (H14).
**Algorithm:** stack offset shells along the scalp normal; bake density /
tangent / colour slices; ray-march; alpha coverage.
**Maturity / licence:** old production for short fur; poor for long hair;
papers.
**Data/compute:** textures; shells.
**Rust feasibility:** medium (texture + shader work).
**Probe / gate:** expected no-go for hero (no individual strands). Only
revisit for far-crowd LOD if silhouette IoU ≥ 0.85 at < 1/3 the strand cost.

---

## 5. Comparison and ranking

### 5.1 Comparison table

| ID | Approach | Targets | Cost | Risk | Evidence today | Tier |
| --- | --- | --- | ---: | ---: | --- | --- |
| H01 | baseline + metric harness | measurement | S | low | no harness yet; log line shows 20k/68k | **P0** |
| H08 | full-density draw + coverage budget | thin | S | low | 29.41 % sampled; 243.8 MB / 335.5 MB pow2 | **P0** |
| H02 | source colour + per-vertex ramp + absorption fit | red / tonal / gradient | S–M | low–med | 88.3 % ramp loss; default 0.83/0.24 | **P0** |
| H06 | real self-shadow (volume or deep opacity) | shiny / depth | M | low–med | grid never uploaded; empty 4³ grid | **P0** |
| H05 | dual scattering | thin / flat | M | med | no multiple scattering code path | P0→P1 |
| H03 | Chiang BCSDF | shiny / hue | M | med | only ad-hoc lobes | P1 |
| H19 | photometric calibration harness | red / shiny | S | low | no tuning loop; defaults untested | P1 (tool) |
| H09 | guide→follower interpolation | arbitrary density | M | med | 715 guides; root UV missing from PGDRAW | P1 |
| H10 | hierarchical clumping | silhouette / locks | M | med | clump is index-grouped | P1 |
| H11 | frizz / curl / bend | naturalness | S | low | Curl exists; Frizz/Bend missing | P1 |
| H12 | cards / hair meshes | LOD / export | M–L | med | baker exists, not wired | P2 |
| H13 | aggregated thick-hair LOD | seamless LOD | L | high | research only | P2/P3 |
| H14 | hybrid raster + volume LOD | far LOD | M | med | volume grid + raymarch shader exist | P2 |
| H07 | OIT + analytic AA | shimmer / AA | M | med | alpha cutoff 0.55 (authored path); no OIT | P2 |
| H15 | FTL guide dynamics | motion | S–M | low–med | no FTL in main path | P2 |
| H16 | XPBD + SDF collisions | motion / contact | M–L | med | XPBD shader + attrs exist | P2 |
| H04 | Huang elliptical BCSDF | shape / physical base | M | med | no ellipse/roll data | P3 |
| H17 | discrete elastic rods | twist fidelity | L | high | research/offline | P3 |
| H18 | neural hair | everything | XL | very high | research, CUDA | P3 |
| H20 | shell / SDF volume | far crowd | M | high | no strand detail | P3 |

Cost S ≈ ≤ 2 days, M ≈ 1–2 weeks, L ≈ 3+ weeks, XL = research programme.
Targets: thin = density/silhouette; shiny = specular/highlight; red = hue.

### 5.2 Ranked recommendations

**P0 — next two slices (do in this order)**

1. **H01 + H08.** Harness, then the full-68,005 pinned board (Studio budget;
   Player budget later). This is cheap, resolves the "thinner" confound and
   gives the denominators for everything else. *Do not tune shading before
   this re-shoot.*
2. **H02 + H06** (then **H05**, and the **H19** search as the fitting tool).
   Per-vertex source colour + absorption fit, then real self-occlusion. These
   are data/wiring fixes to an existing shader; the measured gate is chroma /
   spec. Dual scattering follows if the look is still flat.
3. **H03** only if H02/H19 show the lobe model cannot fit; keep the change
   behind a uniform switch with A/B evidence.

**P1 — after the lookdev pass is measured**

4. **H09 → H10 → H11 → H19 reuse.** Root-UV fidelity first (fix the PGDRAW
   packet to carry it), then spatial clump, then noise. Together with a small
   Studio surface these are "authored groom editing for arbitrary styles".
5. **H13 research spike** in parallel (1 ellipse-cluster A/B, a few days) —
   cheap enough to de-risk the LOD story before committing to cards.

**P2 — dynamics and LOD**

6. **H15 FTL guide dynamics** (fast, low risk) → **H16 XPBD + SDF** for
   collisions.
7. **H12 cards** if the H13 spike fails; **H14 hybrid volume** for far; **H07**
   OIT/AA when motion comes.
8. **H17** offline only.

**P3 — deferred moonshots**

9. **H04** (elliptical) only with the H13 path; **H18** neural, **H20** shells:
   not now.

Things **not** to do first: neural hair, shell hair, cards before the H02/H06/H08
evidence, or a full XPBD port before a guidance/children layer exists.

### 5.3 Why this ordering (against the current evidence)

- "Thinner" is confounded by a **2.4× (68k/20k) sampling difference**; any
  shading change before H08 is uninterpretable. H08 is also the cheapest.
- "Redder" and "shinier" are independent: hue is the absorption/light model
  (H02/H19), shine is occlusion + roughness + AA (H06/H02/H07). A per-vertex
  ramp loss of 0.2457 mean grey (88.3 % of strands) is a concrete known defect.
- The only things that make the engine **general** are H09–H11 + H13/H12 +
  H15/H16; none of them can be measured without H01's harness.
- Cost/risk: H01/H08/H02/H06 are all wiring/data, use existing shaders/types,
  and each has a single numeric gate. H03/H05/H07/H13 are model changes.

---

## 6. Next implementation brief

**Objective (one slice, ~1–2 days):** a decision-grade pinned hair board at the
full 68,005 curves, with a JSON of the §2 metrics and the baseline A/Bs, before
changing any lookdev constant.

### Step 1 — honest denominator (H01)
- Add one harness entry point (a new `foreplay-render` example or an option on
  the existing `persona_bound_groom` example) that takes the pinned
  `Character.glb` + `.pgbind` + `.pgdraw`, renders at the existing pinned
  front camera and 512², and **prints + writes**:
  - `rendered_curves`, `packed_curves`, `root_count`, `segments`, `segment_bytes`
  - `hair_metrics.json` with §2 keys for the groomless and groomed frames.
- Use it to reproduce the Round 9 `pinned/face-front.png` from the same
  document. Acceptance: ≤ 0.5 % changed pixels vs that file (or bit-equal).
  If not, stop and fix determinism.

### Step 2 — full density (H08)
- The budget is `STUDIO_AUTHORED_STRAND_BUDGET = 20_000`
  (`crates/foreplay-editor/src/persona_studio/source_intake.rs:40`); make it a
  parameter (e.g. `Full`/`Preview`), don't hard-code 68,005. Call
  `authored_groom.strands_at_pose(scalp, authored_groom.curve_count())` for the
  pinned capture (Round 9 records an off-screen capture that already drew all
  68,005; the Studio path is the one capped at 20,000).
- Log line must become `Authored groom · 68005 rendered curves · 68005 packed ·
  68005 pinned roots`.
- Watch the buffer: 3,047,186 segments × 80 B = 243,774,880 B; the packer's
  `next_power_of_two` capacity needs **335,544,320 B**.
  `wgpu_backend.rs::raised_limits_for` requests min(1 GiB, adapter) storage
  binding / min(2 GiB, adapter) buffer → fits on this desktop; on a 128 MiB
  WebGPU-minimum device it does not, so the pass must chunk by byte budget or
  the segment must shrink.
- Record `ms_frame`, `segments`, `segment_bytes`. Gate: renders, ≤ 2.5× the
  20k frame time, ≤ 512 MB buffer. Re-shoot the board and diff the hair mask.
  This alone answers the "thinner" question.

### Step 3 — colour A/B (H02), no new model yet
- Read the per-vertex `groom_color` ramp. The current PGDRAW builder stores one
  mean tint per curve; the fixed call is
  `with_hair_appearance([1.0; 3], 0.83, 0.24)` at `source_intake.rs:1675` and
  `melanin: 0.83, pheomelanin_redness: 0.24` at `authored_grooms.rs:111`.
- Before changing code, render the **melanin=0 / redness=0** variant via the
  existing dispatch fields (a one-line test harness parameter) and record
  `chroma_ab` + `spec_ratio`. Then add a per-endpoint tint (side buffer or
  field) and re-measure. Gate: chroma error ≥ 25 % lower, `spec_ratio` ≥ 15 %
  closer, hairline mask not > 5 % down; gradient must move ≥ 5 % of mask px.

### Step 4 — self-shadow wiring (H06)
- In `crates/foreplay-render/src/unified_pipeline/authored_grooms.rs::stage`
  the empty `HairVolumeVoxelGrid::new(.., [4,4,4], ..)` is only used for
  uniform bounds and is never uploaded. Build a real one
  (`HairVolumeVoxelGrid::from_strands(&strands, [32,32,32], padding, target,
  stiffness)` + `splat_strands`), then call `self.pass.upload_voxel_grid(...)`
  with the same light direction.
- Studio: set `hero_hair_voxel_grid = Some(volume)` instead of passing `None`
  at `source_intake.rs:1675` (or call `hp.upload_voxel_grid` after building
  it).
- Gate: `spec_ratio` ≥ 20 % closer to reference, hair mask not darker by
  > 20 %, < 2 ms at 512². If the volume path is too coarse → H06 deep opacity
  maps.

### Step 5 — record and report
- Save the board(s) + `hair_metrics.json` under ignored `port_mounts/` (new
  folder, never overwrite Round 9); write a short round-10 note next to
  [tina-hair-round9.md](../tina-hair-round9.md). The note must list which
  variants were compared and which gates passed/failed.
- Only after this slice, assign P1: root-UV in the PGDRAW packet (H09), then
  spatial clump (H10) and frizz/bend (H11). For H09 the first probe is the
  cheap one: can 715 guides reproduce the held-out 67,290 source curves?
  (Hair-mask IoU ≥ 0.92, roots exact.)

**Files this brief would touch (for the lead to assign):**
`crates/foreplay-editor/src/persona_studio/source_intake.rs` (budget, volume),
`crates/foreplay-render/src/unified_pipeline/authored_grooms.rs` (volume
upload), possibly `crates/foreplay-render/src/persona_hair_gpu.rs`
(`HeroStrandSegmentGpu` per-endpoint tint), `crates/foreplay-player/src/portable_persona/groom.rs`
(budget 8,000 later), plus a small example/script for the metrics. No source
changes were made by this research pass.

---

## 7. Source receipts

### 7.1 Local evidence

| Evidence | Path |
| --- | --- |
| Round 9 seat + pinned path + 20k log | [tina-hair-round9.md](../tina-hair-round9.md), [pinned/face-front.log](../../../port_mounts/persona-mc-tina-hair-round9/pinned/face-front.log) |
| Round 8 widths / colours / root tangents | [mhpkg-groom-attrs-round8.md](../mhpkg-groom-attrs-round8.md) |
| Full source vertex/meta manifests | [persona-mc-tina-groom-cpp-strand-manifest.json](../../../port_mounts/persona-mc-tina-groom-cpp-strand-manifest.json) |
| Authored groom packet + Studio log line | [authored-groom-documents.md](../authored-groom-documents.md) |
| Pinned comparison board | [pinned-hair-vs-ue-face-board.png](../../../port_mounts/persona-mc-tina-hair-round9/pinned-hair-vs-ue-face-board.png) |
| Shading / budget code | `source_intake.rs`, `authored_grooms.rs`, `persona_gpu.rs`, `persona_hair_gpu.rs`, `authored_groom.rs`, `portable_persona/groom.rs` (paths in §1.2–1.4) |

### 7.2 External sources (accessed 2026-12-20)

| Source | Link | Licence / note |
| --- | --- | --- |
| Marschner et al. 2003, Light Scattering from Human Hair Fibers | <https://doi.org/10.1145/882262.882345> | paper; own implementation |
| Kajiya & Kay 1989 | <https://doi.org/10.1145/74333.74358> | paper |
| Zinke et al. 2008, Dual Scattering | <https://www.cemyuksel.com/research/dualscattering/> | paper |
| Yuksel & Keyser 2008, Deep Opacity Maps | <https://www.cemyuksel.com/research/deepopacity/> | paper |
| Yuksel et al. 2009, Hair Meshes | <https://www.cemyuksel.com/research/hairmeshes/> | paper, sample models have terms |
| Chiang et al. 2016, Practical … Hair and Fur Model | <https://history.siggraph.org/wp-content/uploads/2022/10/2015-Talks-Chiang_A-Practical-and-Controllable-Hair-and-Fur-Model-for-Production-Path-Tracing.pdf> | paper (DOI 10.1145/2775280.2792559) |
| Huang, Hullin & Hanika 2022, Microfacet Hair | <https://doi.org/10.1111/cgf.14588> | paper |
| Huang et al. 2024, Real-time LOD Strand-based Hair | <https://arxiv.org/abs/2405.10565> | paper |
| Strands2Cards, SIGGRAPH Asia 2025 | <https://doi.org/10.1145/3757377.3763864> | paper |
| XPBD (Macklin et al. 2016) | <https://mmacklin.com/xpbd.pdf> | paper |
| Bergou et al. 2008, Discrete Elastic Rods | <https://www.cs.columbia.edu/cg/rods/> | paper |
| Karis 2016, Physically Based Hair Shading in Unreal | <https://blog.selfshadow.com/publications/s2016-shading-course/karis/s2016_pbs_epic_hair.pdf> | course slides |
| Frostbite s2019 hair deck | <https://advances.realtimerendering.com/s2019/hair_presentation_final.pdf> | slides |
| Every Strand Counts (Frostbite) | <https://www.youtube.com/watch?v=ool2E8SQPGU> | talk |
| NVIDIA Hair Course 2010 | <https://developer.download.nvidia.com/presentations/2010/SIGGRAPH/HairCourse_SIGGRAPH2010.pdf> | course |
| Houdini Guide Groom | <https://www.sidefx.com/docs/houdini/nodes/sop/guidegroom.html> | proprietary docs, reference only |
| Houdini Guide Process | <https://www.sidefx.com/docs/houdini/nodes/sop/guideprocess.html> | reference only |
| Houdini Hair Clump | <https://www.sidefx.com/docs/houdini/nodes/sop/hairclump.html> | reference only |
| Houdini Vellum Hair constraints | <https://www.sidefx.com/docs/houdini/nodes/sop/vellumconstraints.html> | reference only |
| Blender hair node index | <https://docs.blender.org/manual/en/latest/modeling/geometry_nodes/hair/index.html> | docs CC-BY-SA; code GPL-2.0-or-later |
| Blender Principled Hair BSDF (Chiang / Huang) | <https://docs.blender.org/manual/en/latest/render/shader_nodes/shader/hair_principled.html> | docs |
| Blender hair particle dynamics | <https://docs.blender.org/manual/en/latest/physics/particles/hair/dynamics.html> | docs |
| UE Groom LOD docs | <https://dev.epicgames.com/documentation/en-us/unreal-engine/setting-up-level-of-detail-for-grooms-in-unreal-engine> | docs |
| TressFX (MIT) @ ba0bdac | <https://github.com/GPUOpen-Effects/TressFX> | MIT |
| vkhr (MIT) @ 6d26f5b | <https://github.com/CaffeineViking/vkhr> | MIT |
| frostbitten-hair-webgpu (MIT) @ 4478dd1 | <https://github.com/Scthe/frostbitten-hair-webgpu> | MIT |
| Unity DEmoTeam hair @ 75a7f44 | <https://github.com/Unity-Technologies/com.unity.demoteam.hair> | Unity Companion License — not OSI; ideas only |
| DiscreteElasticRods (MIT) @ e28dac5 | <https://github.com/millag/DiscreteElasticRods> | MIT |
| libWetHair | <https://github.com/raymondyfei/libWetHair> | MPL-2.0 |
| HairMSNN | <https://github.com/facebookresearch/HairMSNN> | MIT |
| GaussianHaircut | <https://github.com/eth-ait/GaussianHaircut> | no SPDX detected → do not copy |
| HairDeck | <https://github.com/hyz317/HairDeck> | Apache-2.0 |
| VHair | <https://github.com/kennux/VHair> | MIT (TressFX-derived) |

*Licensing:* this engine's runtime crates are MPL-2.0. Do **not** copy
Blender (GPL) or Unity Companion code or textures into them; re-implement the
math/algorithm in original Rust. Papers/course slides are references.

> **Round 41 G5 (partial):** G5-1 counts/guides/groups authenticated by
> `scripts/verify_g5_groom_full_counts.py` (281,867 strands/3,380 guides/
> 11,475,378 verts); Studio assembled full-body capture for MessyWavy at
> 68,005 curves done. All-three source-groom full-follower clay assembly
> (extended example) **now completed in Round 42** — all three full-follower
> full-body clay renders written (`clay/g5-full-*-fullbody.png`, 640×960,
> board 1920×960; subdiv=1 after the subdiv=2 Updo buffer hit the 1 GiB
> binding limit). G5-2 still FAIL: packet has no cards/LOD/physics
> fields. See [tina-hair-round41-g5-groom.md](../tina-hair-round41-g5-groom.md).

> **Round 43 G5-2 config (partial):** `CharacterGroomReceipt.render_config` persists strand LOD subdivisions (1..=4, default 2) + explicit authored-default cards_enabled=false / physics_enabled=false; legacy defaults, serde round-trip & program reopen test added (3 passed). Studio reads persisted LOD when no CLI override. Cards/physics remain placeholders (no source data) → G5-2 still FAIL. See [tina-hair-round43-g5-2-config.md](../tina-hair-round43-g5-2-config.md).

> **Round 44 G5-2 hole metric:** fixed-camera mask vs no-hair baseline + projected root regions: mask 0.57–1.25 % of 640×960, root-pixel 3×3 hit only 15.0 / 20.9 / 25.0 % (Updo/High/MessyWavy), crown crop shows bare top/right scalp → NOT hole-free, still FAIL. Round-43 Studio persisted-LOD wiring could not be build-verified (unrelated concurrent compile errors: GPU_PARTICLES_BURST_WGSL, work_item_indices). See [tina-hair-round44-g5-2-hole-metric.md](../tina-hair-round44-g5-2-hole-metric.md).

> **Round 45 G5-2 coverage:** projected source-strand centreline geometry covers 10,440/16,926/14,555 px; 98.9–99.6 % of rendered mask lies on it but only 37–58 % of geometry has rendered mask within 3×3 → bare-crown consistent with sub-pixel strand rasterisation, not missing strands (high-res capture still pending). Persisted-LOD capture still blocked: editor Eq build error from a new VolumetricGroomClip variant (removed Eq to unblock, build compiling at wrap). No cached card buffers; probe reads only CardsRootBulkDatas count. See [tina-hair-round45-g5-2-coverage.md](../tina-hair-round45-g5-2-coverage.md).

> **Round 46 persisted-LOD verified:** editor build=0; Tina.g5-lod1.persona.json logs 'Authored groom strand LOD · 1 subdivisions (persisted render_config)' → 3,047,186 segments / 292,529,856 B (hash 6283814a… == Round-24 LOD1); default logs 2 subdivisions → 6,094,372 segments (hash d21635aa…). Persisted field reaches the Studio draw. High-res geometry coverage not run (bounded).

> **Round 49 G5-2 cards attempt:** staged /tmp/mc_tina_ue + extended GroomCppProbe card dump (CARDS_COUNT/CARD_ENTRY/CARD_TEXTURE/CARD_LOD posHash/indexHash); UBT trace hook built OK; UBT failed: missing engine precompiled rules `.../Engine/Intermediate/Build/BuildRules/UE5Rules.dll`. Probe never compiled → no card dump / no GroomCardsAsset receipt. Stopped; see [tina-hair-round49-g5-2-cards-attempt.md](../tina-hair-round49-g5-2-cards-attempt.md).

> **Round 62 G5-2 cards (derived):** StrandToCardBaker on 68,005 MessyWavy strands + 715 guide clusters → 8,564 quads, 4×4 atlas (geometry sha bc6b8610…, atlas sha 2ffe8be1…), persisted as GroomCardsReceipt on CharacterDocument copy + physics defaults (damping .1, collision .01, gravity 1), reopen verified, 4 tests passed. Env-opt-in Studio card-only capture (66d4f550…) measured: spec 41.36 vs 7.58 strands, mask 85,873 vs 35,459, L 12.79 — visibly broad dark strips over face → NOT a quality pass. See [tina-hair-round62-g5-2-cards.md](../tina-hair-round62-g5-2-cards.md).

> **Round 63 cards v2 (bounded):** followers assigned to nearest guide (67,290→715), spread p50 2.7 mm; post-bake width = 0.25×spread (0.2–2 mm, factor p50 .343) → geometry sha bbf10d6b…. Mask 85,873→66,864, L 16.75, but spec 47.16 and face-box coverage 6,627 vs 1,242 strands → still not usable; stopped. See round62 doc Round-63 section.

> **Round 64 cards Studio-seat (no-go):** dumped Studio authored-groom strands (68,005, 165MB) — order differs from C++ dump, no guide flags. Studio-seat cards: stride95 mask 13,913/hairline 4, stride32 15,306/0, longest715 6,951/0 (strands 35,459/63). Face strips gone (face-box 11–296 vs 6,627) but coverage too sparse → NO-GO; need guide-lock metadata for authored ordering. See round62 doc Round-64 section.

> **Round 65 guide mapping solved:** pgdraw source_id = identity 0..68004; guide_flag set at those indices = same 715 → real guides for Studio-authored seat. Studio seat+real guides 8,564 quads: 2mm width mask 25,607/hairline 40/97/spec 48.16 (narrow 0.25×spread 16,531/4/50.48); no broad face strips, natural hairline but spec/lightness far off → card quality still NO-GO. See round62 doc Round-65 section.

> **Round 66:** guide_source_ids (715) + basis persisted in GroomCardsReceipt (4 tests pass, reopen OK). Shading: dual_lobe_gain→0 worsens spec (100.7); FOREPLAY_G5_CARDS_MELANIN=0.55 gives spec 7.636 vs 7.583, L 23.418 vs 23.42, chroma 21.1, mask 25,591/35,459, hairline 40/97, no strips → candidate look but tuned env, not persisted/strand-derived atlas. See round62 doc Round-66 section.

> **Round 67:** persisted card_melanin 0.55 + atlas_provenance in GroomCardsReceipt (Studio applies from receipt; tests 4 pass). Built strand-derived atlas (follower lateral offsets → u,v; real points) but raw coverage 1.4% → sparse (mask 2,389); max-dilate r12 → mask 21,116/hairline 36/spec 9.56/a 9.05/chroma 22.87 (target 35,459/63/7.58/13.81/23.69); no strips. Not a pass; stopping bounded. See round62 doc Round-67 section.

> **Round 68:** strand atlas dilation r16/r20 → mask 22,786/23,915 hairline 37; +2.5mm card width → 25,682/45; 3.0mm+r20 → 26,890/47/spec 8.27/L 22.28/a 8.09/chroma 21.35 (procedural+mel .55: 25,591/40; target 35,459/63). No strips. Persisted atlas_dilation_radius 20 + card_width_mm 3.0; geometry 130d13d1…, atlas sha 8962f7d0…; tests 4 pass. Not accepted; see round62 doc Round-68 section.

> **Round 69:** strand tint constant .5, source vertex colour uniform gray → no source colour. Persisted card_redness (1.0 → a 9.51/chroma 23.79/spec 7.27 at 3mm); 5mm cards+r20: mask 30,497 hairline 67/97 spec 6.74 L 21.93 a 8.90 chroma 22.78 (target 35,459/63/7.58/23.42/13.81/23.69); no strips; geometry f2f5b33f…, tests 4 pass. Candidate; a* short → see round62 doc Round-69 section.

> **Round 70:** connected-hole metric front+profile: front cards 11 holes/689px vs strands 3/75; profile cards 36/6,145 (largest 2,959) vs strands 22/2,272 (623) → hole proof FAILS. Real GPU FTL-XPBD on 16 guide strands: 288 particles, 2 steps, finite, sha 119e9d11…→b8f02459…; persisted GroomCardsReceipt.physics_state (summary only), tests 4 pass. G5-2 still not closed. See round62 doc Round-70 section.

> **Round 71:** 6mm → front hole 1,365, profile 5,115; 7mm → mask 33,197 hairline 76 but front hole 2,347 (1,312 @125,314) and profile 4,343/largest 2,775 vs strand 2,272/623 → no candidate; reverted doc to 5mm (f2f5b33f…). XPBD re-inject not done. See round62 doc Round-71 section.

> **Round 72:** cross-card (quad + 90° rotated about tangent, 5mm, same atlas; 17,128 quads ecb9bb27…): front mask 35,008 hairline 88 but front holes 16/3,403/largest 1,189 (worse), profile 22/4,298/2,610 (still 1.9×/4.2× strand) → not comparable; reverted doc to 5mm non-cross f2f5b33f…. See round62 doc Round-72 section.

> **Round 73:** cross widths 3.5/4.0/4.5mm all worsen front holes (13–14/2.4–3.5k vs 689) → rejected; reverted 5mm non-cross f2f5b33f…. Full XPBD state file Tina.g5-cards.xpbd-state.bin (13,824B, 288 particles) persisted, sha b8f02459… verified, re-injected on reopen then one more step → 852cae03…; schema state_file/reopened_step_sha256, tests 4 pass. See round62 doc Round-73 section.
