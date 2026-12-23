# Round 62 — G5-2: StrandToCardBaker-derived cards + persisted physics defaults

**Status: real derived cards baked, persisted in the CharacterDocument groom
receipt, reopen verified, and rendered at the fixed head camera — but the card
look is NOT a quality pass** (huge dark strips over the face; spec ratio
41.36 vs 7.58 for strands; mask 2.4×). No G5-2 pass claimed. No source card
data claimed: provenance is `strand_to_card_baker_derived`. Interim LOD config
(subdivisions 1) is kept.

## 1. Bake — real cards from the full MC Tina MessyWavy strands
New example `crates/foreplay-persona/examples/persona_g5_card_bake.rs`:
reads the authenticated 68,005 MessyWavy source strands / 3,115,191 vertices
(with the MessyWavy clay seat), identifies the 715 source guides, builds
`HairLockCluster`s for those guides (clump 0, curl 0), and calls
`StrandToCardBaker::bake_cards(&strands, &clusters, 4, 4)`.

Result **8,564 quads**, atlas 4×4, all finite. Geometry JSON sha256
`bc6b86104ac08cefcc088773776c2c0ceb39c51a4381e56732f8e315a7adf030`;
texture atlas (HairCardTextureAtlas::bake_procedural_strand_atlas 1024²) sha256
`2ffe8be11940a13f4191caa39d885b169d5effe635edfacc8ff717077aecad28`.
Files: `port_mounts/persona-tina-g5-2-cards/messy-cards.geometry.json`
(~1.2 MB), `messy-cards.atlas.rgba`, `g5_cards_receipt.json`.

## 2. Persist in CharacterDocument / GroomReceipt (slice)
New `GroomCardsReceipt` on `CharacterGroomReceipt.cards` (serde default None,
legacy-compatible): quad_count, atlas_cols/rows, geometry_sha256,
atlas_sha256, atlas_width/height, provenance (must be
`strand_to_card_baker_derived`). `GroomRenderConfig` also gained authored
physics defaults: physics_damping 0.1, physics_collision_radius_m 0.01,
physics_gravity_scale 1.0 (physics_enabled stays false; no simulation claim).

Persisted into a Tina document copy
`Wardrobe Fit Study/Tina.g5-cards.persona.json` (original untouched):
cards = the receipt above, render_config: subdivisions 1, cards_enabled true,
physics defaults. Reopen verified with `cargo run -p super-persona --example
inspect_g5_cards_doc -- <doc>`: reads back quad_count=8564 atlas 4x4 sha
bc6b8610…, atlas_sha 2ffe8be1…, provenance strand_to_card_baker_derived,
physics defaults 0.1/0.01/1.0, serde round-trip equal.
Tests: `cargo test -p super-persona --test character_document_groom` → 4 passed
(new round62_cards_receipt_and_physics_defaults_survive_reopen: cards + physics
serde round-trip, legacy None, wrong provenance rejected, program save→open).
Note: GroomRenderConfig/GroomReceipt dropped Eq derive (f32 physics fields).

## 3. Fixed-camera card render — opt-in env → measured
Studio env hook (default unchanged): `FOREPLAY_G5_CARDS_GEOMETRY` (atlas JSON),
`FOREPLAY_G5_CARDS_ATLAS` (rgba), `FOREPLAY_G5_CARDS_ONLY=1` (clears hero
strands); sets dispatch.hair_cards via pack_hair_card_quads, hair_atlas_dims
4×4, hair_texture_atlas 1024².
Capture `studio-cards-only.png` (512², front head, sha 66d4f550…, log shows
"G5 derived cards attached · 8564 quads · atlas 4x4" + persisted LOD 1
subdivisions; 3,047,186 hero segments were packed but hero cleared in
cards-only mode).

| metric | strands H06 (Round 17) | **cards (Round 62)** |
| --- | ---: | ---: |
| spec ratio | 7.583 | **41.356** |
| mean L* | 23.42 | **12.79** |
| mean a* | 13.81 | 6.82 |
| chroma | 23.69 | 11.65 |
| hair_mask_px | 35,459 | **85,873** |
| hairline arc | 63/97 | 97/97 |

The cards are visually bad: broad black strips cover the left face/eye and
temple; the card geometry crosses the face substantially. This is a derived
card look (not source cards) and not a quality pass. Hole metric: cards cover
more (mask 2.4×, hairline 97/97 saturated) but that is over-coverage not
quality; no hole-free claim.

## 4. What is still missing for a G5-2 pass
- Card quality: needs proper card selection/clumping (e.g. assign followers),
  realistic card width/alpha/atlas sampling, and likely fewer/aimed cards
  (guide-only clusters gave wide strips). The procedural atlas hash is used
  but its cells are not authored hair textures.
- Physics: config fields are persisted authored defaults only; no solver and
  no simulated result.
- LOD subdivision persists and is honoured (Round 46 / kept here).

---

## Round 63 — bounded card width repair (v2)

Reworked `persona_g5_card_bake.rs`:
- **Followers assigned**: all 67,290 non-guide MessyWavy strands assigned to the
  nearest of the 715 guide roots (Euclidean root distance); counts stored in
  cluster `strand_indices`.
- **Spread measured**: mean follower-root distance per guide: min 0.0000,
  p25 .0019, p50 .0027, p75 .0046, p95 .0071, max .0091 m.
- **Narrow widths from spread**: the baker clamps every card to ≥2 mm; after
  baking each lock's quads are scaled about their centreline to
  target full width = clamp(0.25×spread, 0.2 mm, 2 mm) → factors min .10,
  p50 .343, max 1.0. New geometry sha `bbf10d6b4e3e9b4e9a13aa1eb551d5ef7894eea732d4bab15db8ff02fff45941`
  (atlas sha unchanged `2ffe8be1…`; quad count 8,564; doc receipt updated).

Same 512² front capture `studio-cards-only-v2.png` (sha 8fcf457d…), metrics:

| metric | strands H06 | cards v1 (2 mm clamp) | **cards v2 (spread width)** |
| --- | ---: | ---: | ---: |
| spec ratio | 7.583 | 41.36 | **47.16** |
| mean L* | 23.42 | 12.79 | 16.75 |
| a* / chroma | 13.81 / 23.69 | 6.82 / 11.65 | 7.48 / 13.87 |
| mask px | 35,459 | 85,873 | **66,864** |
| hairline | 63/97 | 97/97 | 95/97 |

v2 reduces the mask by ~22 % and brightens, but still **not usable**: black
stripes cover the forehead and both cheeks. Bbox 0–439×0–498 vs strands
105–408×49–431; pixels in the face box 6,627 vs 1,242 strands (5.3×). This
looks like guide strands crossing the face are rendered as solid 0.2–2 mm
quads (seat/framing relative to the Studio authored groom also differs —
these cards come from the clay source seat). **Stopped here (bounded); no
cards-quality pass claim.** Next candidates: use Studio-authored-groom strands
(pinned seat) for baking, cull face-crossing clusters, or use real source
card alpha/atlas instead of the procedural atlas.

---

## Round 64 — Studio-authored-groom seat cards (a), culling (b)

Attempt (a): dumped the exact Studio hero strand vec (`FOREPLAY_G5_DUMP_STRANDS`
env in source_intake → `port_mounts/persona-tina-g5-2-cards/studio-authored-strands.json`,
68,005 strands, 165 MB) and baked cards from it (`persona_g5_card_bake_studio.rs`,
same follower→nearest-guide assignment + 0.25×spread width rule).
Studio strand order ≠ the C++ dump order: source guide indices do not match
(nearest Studio root to source guides is 0.07–0.18 m away), and
`AuthoredGroom` does not carry guide flags / source_id is private. So guides
were picked by stride/length:

| variant | guides | quads | mask px | hairline | spec | L* | a* | face-box px |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clay seat v2 (Round 63) | 715 src guides | 8,564 | 66,864 | 95/97 | 47.16 | 16.75 | 7.48 | 6,627 |
| studio seat, stride 95 | 716 | 32,060 | 13,913 | 4/97 | 62.16 | 19.58 | 7.50 | 173 |
| studio seat, stride 32 | 2,126 | 95,235 | 15,306 | 0/97 | 70.27 | 17.70 | 6.73 | 296 |
| studio seat, longest 715 | 715 | 41,055 | 6,951 | 0/97 | 64.69 | 11.88 | 4.86 | 11 |
| **strand target** | — | — | **35,459** | **63/97** | **7.58** | 23.42 | 13.81 | 1,242 |

(face-box = x 170–350, y 190–380, >8/255 diff from baseline; the metrics
hair_mask_px counts differ slightly from the raw-diff box count above for the
same images.)

Result: (a) fixes the face strips — studio-seat card captures show no face
stripes (face-box 11–296 px vs 6,627 clay, bbox ends at y≤334 vs down to 498)
— but coverage collapses (mask 7–15 k vs 35 k, hairline 0–4 /97). Stride
sampling does not hit the dominant guide locks; the true 715-guide set is in
the source dump's order, not the authored-groom order. Also the renderer caps
active cards at `lod_budget.max_hair_strands` (68,005) so the 95,235-quad
stride-32 bake only draws 68,005.

(b) culling was not needed after the seat change (no face strips); no extra
clip was applied. **Verdict after the bounded 2 iteration: NO-GO.** Cards do
not reach a usable representation: need real guide-lock metadata for the
authored-groom curve order (e.g. persist guide flags/source ids from the
pgdraw source_id binding) or a proper card lock/width/alpha pipeline. The doc
receipt currently points at the latest (longest-715) geometry sha `fb7bc45c…`.

---

## Round 65 — guide-lock metadata recovered from pgdraw source_id

Parsed `Wardrobe Fit Study/groom/Curves.pgdraw` (54,467,444 B, 68,005 curves):
per-curve `source_id` is exactly the identity permutation 0..68004 (unique,
strictly ascending). Cross-check against the C++ dump strand-meta at
213862+i: the guide-flag-1 set at those indices is **the same 715 indices**
(overlap 715, total 715). So guide-to-strand mapping IS recoverable: pgdraw
source_id == source dump strand index → source `guide_flag` gives the real
guide indices for the Studio authored-groom strands. (Earlier mismatch was
because we compared root positions across two different seats, not because the
index order differed.)

Used `G5_STUDIO_GUIDE_MODE=real persona_g5_card_bake_studio.rs` → 715 real
guides (not stride), Studio authored-groom seat strands, 8,564 quads (same
quad count as the clay guide bake).

| variant | mask px | hairline | spec | L* | a* | chroma | face-box |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| studio seat, real guides, 0.25×spread width | 16,531 | 4/97 | 50.48 | 23.61 | 8.70 | 17.90 | 419 |
| studio seat, real guides, un-narrowed 2 mm | 25,607 | 40/97 | 48.16 | 12.10 | 6.45 | 11.26 | 1,203 |
| strand target (Round 17 H06) | 35,459 | 63/97 | 7.58 | 23.42 | 13.81 | 23.69 | 1,242 |

Visual: real guides + Studio seat at 2 mm gives a natural-looking hairline
with thin face wisps but **no broad black strips** (the Round-63 failure is
fixed). Coverage is 72 % of strand mask and hairline 40/97 (still short).
Spec ratio 48 and dark L* 12.1 remain far from the strand target →
**card quality still NO-GO**; guide mapping itself is solved. (doc receipt
points at the last geometry sha e11a5c37… = studio-seat real guides 2 mm.)

---

## Round 66 — guide ids persisted + one card shading repair (candidate)

**Guide ids persisted (real metadata).** `GroomCardsReceipt` gained
`guide_source_ids: Vec<u32>` (the 715 real ids, first 60025…) and
`guide_source_id_basis = "pgdraw_source_id_identity_cpp_guide_flag"`.
Bake receipts include them; `Tina.g5-cards.persona.json` contains them along
with the 2 mm Studio-real-guide geometry (sha e11a5c37…). Test
`cargo test -p super-persona --test character_document_groom` → 4 passed
(round62 test now also round-trips `guide_source_ids` + basis). Reopen prints
guide ids OK.

**Shading attempt.** GPU binary unchanged geometry: Studio seat, real 715
guides, 2 mm width (mask 25,607, hairline 40/97). Tried lowering the card
specular (`hair_sheen.dual_lobe_gain` env `FOREPLAY_G5_CARDS_SPEC`, needs to be
applied after H19 look override): spec 0 → spec ratio **100.7**, L* 10.3
(worse — the metric is p95/p50 luminance contrast, specular gain was not the
cause of the 48). Then lightened melanin via env (`FOREPLAY_G5_CARDS_MELANIN`):
- melanin 0.40 → spec 4.42, L* 28.78, chroma 22.0, a* 6.22.
- **melanin 0.55 → spec 7.636 (strand 7.583), L* 23.418 (23.42), chroma 21.14
  (23.69), a* 7.61 (13.81), mask 25,591 (35,459), hairline 40/97 (63/97)**.
  Image sha 442245099… (`studio-cards-realguides-2mm-mel055.png`): natural brown
  hairline, thin wisps only, no broad black face strips → a **G5-2 candidate
  look**, not a pass: mask 72 %/hairline 40 of strand target, a* (redness) is
  about half, and the melanin 0.55 is a tuned env override (not persisted, not
  strand-derived colour).
This was not the requested strand-derived alpha/color atlas — only a tuned
melanin override on the procedural atlas. A strand-derived atlas is still
unbuilt. (During this round `cargo` started failing in foreplay-ir from a
concurrent edit: `validated_radius_scale` E0308; used the already-built
editor and metrics binaries directly.)

---

## Round 67 — strand-derived atlas built; persisted shading config

**Persisted shading (not env).** `GroomCardsReceipt` gained
`card_melanin: Option<f32>` and `atlas_provenance: String`; validation
0..=1. Studio now sets `hair_look.melanin = cards.card_melanin` when no CLI
override (log: `G5 card shading · card_melanin 0.55 (persisted
GroomCardsReceipt)`). Doc receipt carries card_melanin 0.55,
atlas_provenance `strand_derived_follower_spread_v1`, atlas_sha `1fbdc27e…`
(undilated strand atlas), geometry e11a5c37…. Tests 4 passed (round-trip now
covers card_melanin + atlas_provenance). `GroomCardsReceipt` dropped Eq.

**Strand-derived atlas** (example `persona_g5_card_bake_studio.rs`,
`G5_STUDIO_STRAND_ATLAS=1`): for each of 16 cells (guide cluster c, uv cell =
cluster_idx%16) sample the real follower strands of that lock: lateral offset
to the guide in its root-normal frame / 2 mm card width → u, point index
fraction → v. R coverage = 3×3 splat of those real points, G = strand-id
hash, B = v, A = guide tangent x. Raw alpha coverage 1.4 % → too sparse
(mask 2,389); applied max-dilation of the strand atlas (still strand-derived)
to raise coverage. 1024² 4×4, no broad strips in any variant.

| atlas | alpha>128 | mask | hairline | spec | L* | a* | chroma |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| strand raw | 1.4 % | 2,389 | 0/97 | 2.12 | 40.47 | 13.28 | 28.83 |
| strand dil 5×5 (r2) | 6.8 % | 8,578 | 8/97 | 2.32 | 37.63 | 11.99 | 28.10 |
| strand dil 7×7 (r3) | 10.7 % | 11,060 | 14/97 | 6.52 | 34.79 | 11.18 | 26.66 |
| strand dil r5 | 18.4 % | 15,078 | 29/97 | 8.90 | 31.22 | 10.41 | 25.16 |
| strand dil r8 | 29.0 % | 18,393 | 35/97 | 9.68 | 27.77 | 9.57 | **23.69** |
| strand dil r12 | 40.2 % | 21,116 | 36/97 | 9.56 | 25.71 | 9.05 | 22.87 |
| procedure + melanin 0.55 (R66) | — | 25,591 | 40/97 | 7.64 | 23.42 | 7.61 | 21.14 |
| **strand target** | — | **35,459** | **63/97** | **7.58** | **23.42** | **13.81** | **23.69** |

Best strand-derived (r12, image sha 3a37217b…): chroma 22.87 ≈ target 23.69,
a* 9.05 (better than procedural 7.61), no visible strips — but mask 21,116
(60 %), hairline 36/97 (57 %) and L*/spec somewhat off. The strand atlas did
not beat the procedural+mel0.55 variant on coverage. **Bounded stop: not a
pass**; candidate look remains R66's 25,591-mask variant with a persistence
gap (R66 melanin env is now expressible in receipt). Dilated atlases were
env-supplied (not persisted in the receipt). No fake.

---

## Round 68 — larger strand-atlas dilation + wider cards (bounded)

Persisted chosen setting fields in `GroomCardsReceipt`: `atlas_dilation_radius:
u32` and `card_width_mm: f32` (serde default). Final receipt/doc:
geometry `130d13d1…` (3.0 mm width), atlas = strand atlas dilated radius 20
(sha `8962f7d0…`, file studio-seat-cards.strand.dil20.atlas.rgba),
atlas_dilation_radius 20, card_width_mm 3.0, card_melanin 0.55,
provenance strand_to_card_baker_derived. Tests: 4 passed.

| config | mask | hairline | spec | L* | a* | chroma |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| strand atlas r12 (R67) | 21,116 | 36/97 | 9.56 | 25.71 | 9.05 | 22.87 |
| strand atlas r16 | 22,786 | 37/97 | 9.25 | 24.64 | 8.79 | 22.51 |
| strand atlas r20 | 23,915 | 37/97 | 8.70 | 23.98 | 8.66 | 22.35 |
| 2.5 mm + r20 | 25,682 | 45/97 | 8.57 | 22.86 | 8.33 | 21.70 |
| **3.0 mm + r20 (chosen)** | **26,890** | **47/97** | **8.27** | 22.28 | 8.09 | 21.35 |
| procedural + melanin 0.55 (R66) | 25,591 | 40/97 | 7.64 | 23.42 | 7.61 | 21.14 |
| strand target | 35,459 | 63/97 | 7.58 | 23.42 | 13.81 | 23.69 |

Image `studio-cards-strandatlas-30mm-dilx20.png` (sha 0bc14eaf…): natural
brown hair, thin wisps, **no broad face strips**. 3.0 mm + r20 beats the
procedural+mel0.55 variant on mask (+1.3 k) and hairline (+7) with spec 8.27,
but is still well short of strand targets (mask 76 %, hairline 57 %, a* 59 %,
chroma −10 %). **Not accepted; G5-2 not closed** (bounded stop). Dilation was
computed by an external Python max-filter and the pre-dilated atlas is loaded
via the env attach path — the receipt now records the radius/width but Studio
does not yet re-dilate from that field.

---

## Round 69 — redness + wider cards (final bounded attempt)

**Source-derived colour unavailable:** Studio-authored strand `tint` is
constant (0.5, 0.5, 0.5) for all 68,005 strands, and the C++ source vertex
colour mean is uniform (~0.4805 grey) — no authored colour variation to
derive from. So the colour lever used is a persisted authored look parameter.

**Persisted `card_redness: Option<f32>`** (→ hair_look.pheomelanin_redness
when CLI has none; log `G5 card shading · card_redness 1.0 (persisted
GroomCardsReceipt)`); validated 0..=1. Tests 4 passed. Tried: 0.5 → a 7.79
(lower, default is 0.60), 0.85 → a 8.94/chroma 22.85/spec 7.64, **1.0 →
a 9.51/chroma 23.79/spec 7.27/L 23.44** at 3 mm. Then widened cards
(geometry regenerated, r20 strand atlas, redness 1.0):
- 4.0 mm: mask 29,004, hairline 58/97, spec 6.98, L 22.61, a 9.21, chroma 23.29.
- **5.0 mm (chosen): mask 30,497, hairline 67/97, spec 6.74, L 21.93, a 8.90,
  chroma 22.78**; image sha 644707e0… (`studio-cards-strandatlas-50mm-dil20-red10.png`),
  natural brown, no broad face strips.
- target: mask 35,459, hairline 63/97, spec 7.58, L 23.42, a 13.81, chroma 23.69.

Chosen receipt: geometry sha f2f5b33f… (5.0 mm), atlas sha 8962f7d0… (strand
atlas dilated r20), atlas_dilation_radius 20, card_width_mm 5.0, card_melanin
0.55, card_redness 1.0. Candidate: mask 86 % and hairline EXCEEDS target
(67/97), chroma ≈ target (22.78); but spec −11 %, L −6 %, and **a* 8.90 vs
13.81 (64 %)** stays short — redness max 1.0 cannot reach the strand a*.
Verdict: best card candidate so far; G5-2 not fully matched, so not closed.

---

## Round 70 — hole metric (front + profile) and one real XPBD state

**Connected-hole / bald-strip metric** (`scripts/g5_cards_hole_metric.py`,
out `g5_cards_hole_metric_r70.json`): mask = |pixel−no-hair baseline| > 8;
holes = non-mask components not connected to the image border (size ≥20 px).
Baselines: front round10 pinned-face-front-0k-baseline; profile round48
wardrobe-profile-baseline (same 512² profile camera). Strand front = round17
h06-fill30; strand profile = studio-strands-front-profile.png (new capture).

| view / look | mask px | holes ≥20px | hole px | largest hole |
| --- | ---: | ---: | ---: | ---: |
| front cards | 28,951 | **11** | **689** | 238 @(175,207) |
| front strands | 29,852 | 3 | 75 | 31 @(371,265) |
| profile cards | 93,713 | **36** | **6,145** | 2,959 @(267,297) |
| profile strands | 100,003 | 22 | 2,272 | 623 @(159,350) |

Cards have ~2.8× the strand hole area in front and 2.7× in profile (largest
profile hole 4.7×). Profile card capture (`studio-cards-front-profile.png`,
sha f5499604…) visibly has bald strips through the ponytail → **hole proof
FAILS** (formal connected-hole metric confirms).

**Real XPBD state** (`crates/foreplay-editor/examples/persona_g5_card_xpbd_state.rs`;
needs added editor dev-dep `wgpu`): ran the existing GPU FTL-XPBD compute
`PersonaHairGpuPipeline::dispatch_ftl_xpbd_step` on 16 real Studio guide
strands (attrs `HairCurveXpbdAttrs::ponytail(i+1,0.4,0.8)`, voxel grid
`from_strands([8,8,8],0.08,0.02,8.0)`, default uniforms with grid bounds).
Result: **288 particles, 2 steps, finite, state changed**: initial sha
119e9d11… → after step1 6f34635e… → after step2 **b8f02459…**.
Persisted in `GroomCardsReceipt.physics_state: GroomCardsPhysicsState
{solver persona_hair_ftl_xpbd_gpu, steps 2, dt 1/60, strand_count 16,
particle_count 288, state_sha256, initial_state_sha256, finite, state_changed}`
(validate: solver non-empty, steps>0, sha length 64). Tests 4 pass (round62
test round-trips physics_state); inspect example prints it after reopen.
Limits: only the state summary/hash is persisted (not particle positions; not
re-injected into the solver on reopen) and it covers 16 guide strands only. No
claimed consumer yet → **physics gate not closed**.

Verdict Round 70: G5-2 still **not** passable (holes fail; physics only a
hash-summary record; a* 8.90 vs 13.81 residual unchanged).

---

## Round 71 — wider 6/7 mm cards do NOT fix profile holes

Same strand atlas (r20), redness 1.0, melanin 0.55, only width changed
(geometry regenerated each time); front+profile captures + hole metric rerun.

| width | front mask | front holes / px / largest | profile holes / px / largest | hairline | spec | L* | a* | chroma |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 5.0 mm (chosen R69) | 29,004* | 11 / 689 / 238 | 36 / 6,145 / 2,959 | 47* | 6.74* | 21.93 | 8.90 | 22.78 |
| 6.0 mm | 31,890 | 12 / 1,945 / 1,365 @(125,315) | 30 / 5,115 / 2,806 | 67 | 6.47 | 21.61 | 8.76 | 22.52 |
| 7.0 mm | 33,197 | 12 / 2,347 / 1,312 @(125,314) | 23 / 4,343 / 2,775 | 76 | 6.28 | 21.42 | 8.68 | 22.36 |
| strand target | 35,459 | 3 / 75 / 31 | 22 / 2,272 / 623 | 63 | 7.58 | 23.42 | 13.81 | 23.69 |

(*5 mm row = R69 metrics; raw-diff hole mask counts differ slightly.)
Wider cards do bring mask to 33.2 k and hairline 76, but front gets a NEW
large hole (~1,312 px at (125,314)) and profile hole AREA stays 4.3 k vs 2.3 k
strand (largest 2,775 vs 623, 4.5×). Profile hole COUNT reaches 23≈22 but area
and largest are not comparable → **no candidate shipped**. Reverted document to
the 5 mm chosen state (geometry f2f5b33f…, card_width_mm 5.0).
XPBD re-injectable/positions **not done** (still summary hash only) — out of
time this round.

---

## Round 72 — cross-card variant (one bounded try)

5 mm, strand atlas r20, redness 1.0, melanin 0.55 geometry duplicated: every
quad + the same quad rotated 90° about its own tangent (Rodrigues v' =
t×v + t(t·v)), same UVs/atlas/lock (`G5_STUDIO_CROSS=1`). 17,128 quads
(8564×2), geometry sha ecb9bb27….

| | front mask | front holes/px/largest | profile holes/px/largest | hairline | spec | L* | a* | chroma |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 5 mm non-cross (chosen) | 29,004* | 11 / 689 / 238 | 36 / 6,145 / 2,959 | 47* | 6.74* | 21.93 | 8.90 | 22.78 |
| **5 mm cross** | **35,008** | **16 / 3,403 / 1,189** (124,318) | **22 / 4,298 / 2,610** | **88** | 6.03 | 21.25 | 8.97 | 22.42 |
| strand target | 35,459 | 3 / 75 / 31 | 22 / 2,272 / 623 | 63 | 7.58 | 23.42 | 13.81 | 23.69 |

Cross-cards hit the mask and hairline targets (35,008 / 88) and reduce profile
hole AREA slightly, but front holes got much worse (16 holes, 3,403 px,
largest 1,189; incl. new 846 hole @391,303) → not "front not worse", profile
area 1.9× strand and largest 4.2× strand → **not comparable; no candidate
shipped**. Reverted doc/geometry to the 5 mm non-cross chosen state
(f2f5b33f…). XPBD re-inject still not done.

---

## Round 73 — smaller cross widths (rejected) + full XPBD state persisted & re-injected

Cross-card width sweep (same atlas r20, red 1.0, mel 0.55, each rotated 90°):

| cross width | front mask | front holes/px/largest | profile holes/px/largest | hairline | spec | L* | a* | chroma |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 3.5 mm | 32,398 | 13 / 2,361 / 1,365 | 48 / 6,290 / 2,770 | 85 | 6.36 | 22.31 | 9.46 | 23.24 |
| 4.0 mm | 33,353 | 14 / 3,124 / 1,308 | 30 / 5,350 / 2,807 | 85 | 6.18 | 21.90 | 9.30 | 22.97 |
| 4.5 mm | 34,220 | 14 / 3,532 / 1,242 | 27 / 4,780 / 2,707 | 87 | 6.16 | 21.53 | 9.10 | 22.65 |
| 5 mm non-cross (chosen) | 29,004 | 11 / 689 / 238 | 36 / 6,145 / 2,959 | 47 | 6.74 | 21.93 | 8.90 | 22.78 |
| strand target | 35,459 | 3 / 75 / 31 | 22 / 2,272 / 623 | 63 | 7.58 | 23.42 | 13.81 | 23.69 |

Every cross width makes front holes worse (13–14 holes / 2,361–3,532 px vs
689; largest 1.24–1.37 k vs 238) → all rejected; reverted to 5 mm non-cross
(geometry f2f5b33f…).

**Full XPBD state + re-injection (physics gap closed in evidence terms):**
`persona_g5_card_xpbd_state.rs` now writes the full particle state of the
16-guide-strand XPBD run: `Tina.g5-cards.xpbd-state.bin` next to the document,
13,824 B = 288 HairParticleGpu × 48 B (pos_inv_mass, prev_pos_rest_len,
rest_dir_u). Receipt `physics_state.state_file` binds it; state_sha256
b8f02459… equals sha256(bytes). Reopen path (`G5_XPBD_REOPEN=1`) reads the doc,
verifies the file sha, rebuilds a fresh upload, re-injects the 288 particles
(hash equals state_sha256), runs one more real GPU FTL-XPBD step →
**852cae03…** (changed=true; `g5_card_xpbd_reopen.json`).
Schema adds `state_file` + `reopened_step_sha256` (persisted in doc); tests 4
pass. This is a real persistence/re-injection round-trip for the 16 guide
strands; consumer is still only the example (not the Studio render path).
