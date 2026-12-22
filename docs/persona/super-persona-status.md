# Super Persona status

**Snapshot:** 2026-12-21 **17:49 CST**, round-41 status refresh (after the
round-40 G5 audit and round-40 G4-4 missing-data work). [super-persona.md](super-persona.md) is the target specification; [super-persona-gap-audit.md](super-persona-gap-audit.md)
is the gap register. Counts are reported evidence; this docs-only refresh did
not re-run suites. Gate receipts were not modified. “Verified” is component
evidence, not a signed gate.

## Bottom line

**G0–G3 candidate PASS, unsigned. G4 round-39 re-audit remains FAIL — 3 PASS /
1 FAIL: G4-1 PASS, G4-2 PASS, G4-3 PASS, G4-4 FAIL. No G4 candidate. G5
round-40 audit: FAIL — 0 PASS / 4 FAIL (partial evidence only), no candidate.**
No G6–G8 receipt; no signed gate, parity or release-clearance claim. **Keep
current gate states; no G4 or G5 pass claim.**

**G4-4 blocker is now characterized as primarily missing source data.** Round40
channel inventory (`MC_TINA_SURFACE_CHANNEL_COVERAGE` 16 rows;
`mhpkg_material` **11 tests pass**) finds **no authored face SRMF, face
Scatter, teeth SRMF, teeth Scatter, eyes normal, eyes SRMF or eyes Scatter**
in the real MC Tina package (7 explicit warnings; never fabricated). Face
basecolor/normal overrides and all body channels exist; gray default teeth
`T_Gray_Teeth_D`, teeth `T_Gray_N` and eye `T_Gray_Eyes_D` exist as material
defaults (not authored beauty data; not yet sampled by the textured
diagnostic). The gate should record these channels explicitly unavailable and
accept the documented fallback or narrow the clause; code cannot manufacture
them. Smaller code slice: sample existing gray teeth/eye default maps and
produce the final signed per-surface channel receipt. **G4 remains 3/4; no G4
pass.**

**Round-40 G4-4 authored iris is partial:** `v40-authored-iris` carries 19
numeric iris components + pattern_id6/Radial and WGSL consumes17/19 numeric
fields with the v38-cal sclera/pupil; eye-band-v2 stays 140/29/18.3/1.00/606
(pass), band39.0, v38cal→v40 795px>6 (iris regions only), face_refinement
**13 tests pass**. But two U palette coordinates are undecoded and the actual
`Iris006` pattern atlas/palette is absent; this is an owned procedural
interpretation, **not authored-pattern parity**. No G4-4 pass. No eye
normal/SRMF/limbus/cornea maps.

**Round-40 G4-1 Studio control:** opt-in `super_persona_preview_use_runtime_look`
(default false) applies the 12/158 active fields, shows 146 unsupported; its
headless test **1 passed,0 failed (241 filtered,26.81 s)**, enabling >500px
change, disabling byte-identical legacy. Default path unchanged; this does not
close G4-4.

## G5 round-40 audit receipt — FAIL 0/4

[G5-groom-cloth-receipt.md](gates/G5-groom-cloth-receipt.md) / [JSON](gates/G5-groom-cloth-receipt.json):
**FAIL — 0 PASS / 4 FAIL, partial evidence only. No candidate; no G6.**
Attempted 2026-12-21T23:16:13Z; recorded 23:22:00Z. Snapshot HEAD
`0afa961…` (clean-tree digest `33b10a12…` at23:21:17Z, 4,809 files /
859,582,001 B); eight unrelated dirty files excluded. No heavy cloth/groom
fixtures or renders were re-run; evidence is existing checked-in UE C++ probe
findings/docs/receipts/code reads.

- **G5-1 FAIL:** full counts exist (all three grooms: **281,867 strands**
  incl **3,380 guides**, **11,475,378 vertices**; per-strand counts/guide
  flags/groups authenticated). All3,380 guides shown for three alternative
  styles; a later diagnostic rendered all68,005 MessyWavy strands. But there is
  **no assembled-character render of all three full-count grooms**; full
  follower rendering is MessyWavy-only; guide-only combined board shows
  right-scalp see-through/cheek curves. No single checked test authenticates
  all per-strand counts. Smallest gap: render all three full-count grooms
  assembled and record count/guide/group authentication.
- **G5-2 FAIL:** Round8 mapping covers source Width/Color/root-normal
  (zero-width/zero-colour fallbacks documented). No reopen evidence for cards,
  strand LODs, physics and authored colour; guide boards exclude cards,
  textures, clumping/collision/physics/dynamic deformation and show
  right-scalp see-through/cheek crossers. No fixed-camera all-three
  no-hole/bald-strip validation. Smallest: persist/reopen one groom packet with
  cards/LOD/physics/authored colour and capture fixed-camera assembled views.
- **G5-3 FAIL:** cloth probe verifies **60,196 render vertices / 106,891
  triangles**,18 render patterns, geometry/material references, per-LOD
  hasSim; `CA_Casual_M_Outfit` all4 LODs report simPatterns=0 (missing sim
  data, not simulated). Accepted top passes original121-frame one-shape gate
  and gravity-on121/121; independent synthetic shoulder clip still fails
  (best strain33/121 fail,33 flips; round22 35/121 fail). No two-body-shape
  settlement; recorded thresholds (0.20mm clearance,area[0.80,1.35]) not
  satisfied by any run. Smallest: settle accepted garment on a second body
  shape with predeclared thresholds (+ missing-sim LOD note).
- **G5-4 FAIL:** only isolated pieces: one groom root anchor moved7.092mm in a
  neck pose and returned; Studio hair LOD1 compact halves segments with
  near-lossless front-view metrics (both68,005 curves), Studio-only. No
  combined head/body cloth+hair pose-change stability test; no agreed
  tolerance for garment/hair-card intersections with body; no silhouette-pop/
  identity LOD continuity evidence across views/poses. Smallest: fixed pose/LOD
  sweep on one assembled character, intersections vs predeclared tolerance,
  silhouette continuity across LOD transitions.

## G4 round-39 receipt (current G4 gate record)

[G4-look-receipt.md](gates/G4-look-receipt.md)/JSON: **FAIL 3 PASS /1 FAIL:
G4-1 PASS,G4-2 PASS,G4-3 PASS,G4-4 FAIL; no candidate; no G5.**
Attempted22:51:16Z, recorded23:13:00Z; snapshot HEAD`169b2b3…` (round38
commits included), digest`32eb10d7…` at23:10:20Z (4,790 files/858,698,452 B).
Round39 test attempt blocked by another agent's cargo lock; no round39 test
result from that attempt. Evidence accepted: v38-cal140/29/18.3/1.00/606,
jaw-open teeth8,872px>6, channel shading metallic/fuzz/MFP, preview
consumer12/158, runtime_look2. **No round40 G4 re-audit receipt**; G4 remains
3/4.

### Round-40 G4-4 missing-data and authored-iris detail

- **Channel coverage** — [gates/G4-look-r40-channel-coverage.md](gates/G4-look-r40-channel-coverage.md)
  and [mhpkg-material-contract §12](mhpkg-material-contract.md#12-round-40-faceteetheye-channel-availability-real-assets).
  Foundation: 97 texture assets/87 unique source ids,28 materials/168
  bindings. Face basecolor override `Head.png`+normal `2__5a7ff111.png` wired
  (green inverted); all body channels exist (basecolor,flat normal override,
  T_Body_SRMF,T_Body_Scatter). Missing authored: **face SRMF, face Scatter,
  teeth SRMF, teeth Scatter, eyes normal, eyes SRMF, eyes Scatter** (7
  warnings). Face SRMF instance is T_Flat_Black_M all-zero placeholder, face
  Scatter T_Flat_White_C all255 placeholder — not authored data. Gray
  T_Gray_Teeth_D/T_Gray_N/T_Gray_Eyes_D are material defaults, not authored
  beauty maps. Round38 removed has_metallic/has_fuzz data-consumption blocker
  for body. `mhpkg_material` **11 tests pass** (new coverage test).
- **Authored iris** — [research/face-skin-round40-authored-iris.md](research/face-skin-round40-authored-iris.md):
  `PersonaEyeIrisAuthored` 19 numeric components + pattern_id6 `Iris006` +
  radial_blend; personau uniforms384→464 bytes; WGSL consumes17/19 numerics
  (rotation/pattern phase,tint/value,secondary blend,softness,blend method,
  shadow,limbal ring/size/softness,saturation). Two `_color_u` palette coords
  are not decoded (no LUT). v40 keeps v38-cal eye-band-v2 gates green:
  140/29/18.3/1.00/606,band39.0; v38cal→v40 795px>6 (iris only),
  v18→v40 2,513px>6. `face_refinement` **13 passed**; WGSL default1,
  alignment1. Actual Iris006 pattern/palette missing → procedural fallback,
  no authored-pattern parity.
- **Studio runtime-look control** — [research/g4-1-runtime-look.md Round40](research/g4-1-runtime-look.md#round-40--bounded-studio-opt-in-control-consumer-proof):
  `super_persona_preview_use_runtime_look` default false; enabled only with
  attached look + skin look; summary12 applied source fields/158 active/
  146 unsupported; headless test
  `studio_runtime_look_preview_is_opt_in_and_renders_with_authored_params`
  **1 passed,0 failed(241 filtered,26.81s)**, enable>500px, disable
  byte-identical legacy. Clay ignores flag; default path unchanged.

## Evidence and test counts (reported round 41)

| Check | Result | Scope |
| --- | ---: | --- |
| G5 round40 audit | **FAIL 0 PASS / 4 FAIL** | no candidate; no G6; partial evidence only |
| G5 round40 snapshot | HEAD`0afa961…`; digest`33b10a12…` at23:21:17Z | 4,809 files/859,582,001 B; 8 unrelated dirty files excluded |
| G5 grooms | 281,867 strands incl3,380 guides; 11,475,378 vertices | counts exist; no all-three assembled render |
| G5 cloth | 60,196 verts/106,891 tris; one-shape121/121; synthetic33/121 fail | CA_Casual_M_Outfit simPatterns=0; no two-shape settlement |
| G4 round39 receipt | **FAIL3/4, no candidate** | G4-1,G4-2,G4-3 PASS;G4-4 FAIL |
| G4 round39 snapshot | HEAD`169b2b3…`; digest`32eb10d7…` at23:10:20Z | 4,790 files/858,698,452 B |
| Round40 G4 coverage | `mhpkg_material` **11 passed** | 16-row coverage;7 missing authored channels |
| Round40 authored iris | `face_refinement` **13 passed** |17/19 numerics; Iris006 atlas/palette missing |
| Round40 Studio runtime-look | **1 passed** (241 filtered,26.81s) | default false; >500px enable; byte-identical disable |
| G3 round35 | **candidate PASS4/4, signed:false** | snapshot0b386904…; Player9,assets5,Studio5 |
| G2 round32 | **candidate PASS4/4, signed:false** | snapshot232bcd89…; focused56,Studio41,harness20 |
| exposure | CLI28 / harness30 tools / Studio25/25 | all25 commands |

The one ignored super-persona test is fixture-gated Humanoit handoff. No full
all-targets run. G0 snapshot counts remain persona all-targets274/0/7
(library252/7),super62/1,assets86,licence-boundary1,Python rights18.

## Gate state

- **G0/G1/G2/G3:** candidate PASS, unsigned. G3 round35 candidate PASS4/4
  (`0b386904…`); G2 round32 candidate PASS4/4 (`232bcd89…`).
- **G4:** **FAIL — 3 PASS / 1 FAIL** (round39 receipt): G4-1,G4-2,G4-3 PASS;
  G4-4 FAIL. No candidate.
- **G5:** **FAIL — 0 PASS / 4 FAIL** (round40 audit, `0afa961…`): no candidate.
- **G6–G8:** no receipt. No G6 claim; no signed gate/release clearance.

## Top remaining gates / latest priorities

1. **G4-4 is the only remaining G4 clause and is missing source data.**
   Missing authored face SRMF/Scatter and teeth/eye SRMF/normal cannot be
   manufactured; record explicitly unavailable + documented fallback or narrow
   the clause. Code slice: sample existing gray T_Gray_Teeth_D/T_Gray_N/
   T_Gray_Eyes_D maps; produce final signed per-surface channel receipt. The
   actual Iris006 pattern/palette is absent; v40 numeric iris is procedural
   interpretation only. Do not promote G4-4 until this is resolved per the
   gate wording. Owner signatures G0–G3 remain required.
2. **G5 after 0/4:** render all three full-count grooms assembled with
   per-strand/guide/group authentication; persist/reopen cards/LOD/physics/
   authored colour and fixed-camera views; settle one garment on a second body
   shape with predeclared thresholds; fixed pose/LOD sweep for cloth+hair
   intersections and silhouette continuity. No G5 candidate.
3. **G0/G1/G2/G3 candidate PASS await owner signatures.** G2/G3 4/4 candidate,
   signed:false; all25 commands exposed CLI28/harness30/Studio25.
4. **Deeper capabilities beyond G2 minimal standard:** source/import plans;
   anatomy measurement/locks/sculpt/asymmetry/blend; look layers; groom
   editing; garment layer/seams/grading/fit/cloth simulation; animation
   retarget/face curves/playback; notice/export policy/generic publish.
5. **Cloth generality / MHR-ANSUR / hair / face:** cloth best35/121
   fail/35flips, no adopted solver; ANSUR A3 fails; H06 opt-in; LOD1
   Studio-only; iris opt-in/procedural; no authored maps/parity.
6. **Release:** no G6–G8 receipt; no legal clearance.

## Stale claims still in other docs (not rewritten here)

- Pre-round41 G5 text says “audit starting, no receipt”; the round40 G5
  receipt is now **FAIL0/4** (no candidate; no G6).
- Pre-round41 G4-4 text says no authored iris at all; round40 wires 17/19
  numeric iris fields but the Iris006 pattern/palette and authored eye/teeth
  SRMF/normal etc remain missing source data. G4 stays FAIL3/4.
- Pre-round39 G4-4 text says raw authored eyes fail372/166; round38 v38-cal
  passes prior eye gates, but gating is unchanged. Older snapshots historical.
- Pre-round35 G3 text says round34 FAIL3/4; round35 candidate PASS4/4
  supersedes it. Pre-round38 G4 text says “G4 in progress”/round36 FAIL0/4.
- Studio doc old “no cross-process file freshness/lock check” stale (round22
  lock/CAS, round32 revalidation); body-controls docs old limits.

See [super-persona-gap-audit.md](super-persona-gap-audit.md) for the evidence register.
