# Super Persona status

**Snapshot:** 2026-12-21 **15:43 CST**, round-38 status refresh (after the
round-38 G4 re-audit). [super-persona.md](super-persona.md) is the target
specification; [super-persona-gap-audit.md](super-persona-gap-audit.md) is the
gap register. Counts are reported evidence; this docs-only refresh did not
re-run suites. Gate receipts were not modified. “Verified” is component
evidence, not a signed gate.

## Bottom line

**G0, G1, G2 and G3 are candidate PASS, unsigned. G4 round-38 re-audit: still
FAIL — 3 PASS / 1 FAIL: G4-1 PASS, G4-2 PASS, G4-3 PASS, G4-4 FAIL. No G4
candidate.** No G5–G8 receipt; no signed gate, parity or release-clearance
claim.

**The only failing G4 clause is G4-4 (authored optics):** raw authored eye
values regress eye-band-v2 — lit-right **372 > 300 gate**, shadow-left
**166 > 40 gate** (old v18 remained passing), 3,117 changed pixels authored-eye
vs v18; no authored iris pattern/albedo map, no eye normal/SRMF, no per-texel
face SRMF/normal/Scatter shading (MFP carried only), teeth/freckle change not
visible on the closed-mouth board (2 px), gum colour not separated, and many
eye/cornea/freckle/accent fields remain unmapped and warn. Smallest next step:
add a jaw-open authored-teeth board/receipt (or teeth-only surface check)
proving the bound `T_Gray_Teeth_D` albedo+tint appear; then authored iris/
eye-map shading and per-texel skin SRMF/Scatter shading. Do not promote raw
authored eye values until eye-band-v2 gates are re-based against matched UE
evidence.

**G4-1, G4-2, G4-3 PASS** as their respective data/document/channel-data/
resolver clauses: G4-1 typed RuntimeLookDocument is enough for the data-only
clause (shading remains G4-4); G4-2 carries the exact channel arrays (the
coverage table explicitly notes metallic/fuzz/MFP/micro masks are
carried-not-shaded, which belongs to G4-4); G4-3 resolver/emission is complete
(actual renderer consumption remains G4-4).

## G4 round-38 re-audit receipt

[G4-look-receipt.md](gates/G4-look-receipt.md) / [JSON](gates/G4-look-receipt.json):
**G4 still FAIL — 3 PASS / 1 FAIL.** G4-1 PASS, G4-2 PASS, G4-3 PASS,
**G4-4 FAIL**. No candidate. Attempted 2026-12-21T21:38:16Z; recorded
21:43:00Z. Snapshot commit `c9ac820…` ("Round 37: G4 look layer document,
channel consumption, logical-key resolver, authored optics") — clean tree at
start; content digest `e134a162…` at 21:41:34Z (4,684 files / 832,342,619 B,
git archive of commit tree). Concurrent uncommitted round-38 edits landed
during the audit (21:40–21:41Z) and are excluded. Prior:
[round36](gates/G4-look-receipt-round36.md) archived.

### G4-1 — PASS (data-only)

`foreplay-persona/src/runtime_look.rs`: `MhpkgLookSpec::to_runtime_look() ->
RuntimeLookDocument`. MC Tina fixture: 359 authored leaves → 158 active +201
inactive/context, exact disjoint partition; 26 layers over 11 families (skin1,
nails2, freckles1, accents8, makeup4, iris/pupil/cornea/sclera each2,
eyelashes1, teeth1); 13 texture roles (8 requested-resolution +5 explicit
overrides); typed Scalar/Integer/Bool/Text/Color values; masks for freckle,
accent region, makeup type, eye side/iris pattern, eyelash type. `tears` and
`wetness` explicitly unavailable (no authored field; no default invented).
Legacy to_skin_complexion_params remains compatibility-only and is not called.
`runtime_look` **2 tests pass**. Data-only is enough for this clause.

### G4-2 — PASS (channel data contract)

`mhpkg_material.rs` carries exact per-texel channel arrays: SRMF rgba.r
specular/rgba.g roughness; `metallic[]` = authored B, `fuzz[]` = authored A,
per-channel stats; `T_Body_SRMF.B=0` gives all-zero metallic plane via
metallic_is_zero (no bool). Scatter RGB→mfp_rgb (linear,no sRGB), stats,
anisotropy0.0. Micro-mask order MaskA..D, body strengths[1,1,0,0], head
[0,0,0,1]; head-mask 10-entry slice order0..9; separate UI setter and baked
family name tables. `mhpkg_material` **10 tests pass**. Coverage table
explicitly records metallic/fuzz/MFP/micro masks as carried-not-shaded; those
visual gaps are G4-4, not this clause.

### G4-3 — PASS (resolver/emission)

`super-persona/src/look_import.rs` + `tests/look_texture_keys.rs` (**3 tests
pass**): `resolve_look_texture_keys(look,plan)` always emits exactly 9 face /
11 body logical keys in canonical order, matching MC Tina fixture maps.
Enabled non-empty overrides final (2 face +3 body=5), remaining7+8
HighResolution; missing high-res info → UnresolvedHighResolution + explicit
warning (never placeholder); disabling overrides yields all HighResolution;
missing plan asset keeps final override and warns. Exactly one unsupported VT:
`Chest_Cavity` → supported `Cavity_Chest` runtime param plus
`Unsupported("Cavity_Chest VT")`. Resolver/emission complete; actual renderer
consumption remains G4-4.

### G4-4 — FAIL (authored optics attempt still partial)

Round37 `persona_face_refinement.rs` adds authored eye transport (pupil
dilation .955, limbal ring .775, sclera tint .878/.837/.817, iris fibre
contrast .9998), freckle density .12000015, bound `T_Gray_Teeth_D` albedo
atlas + teeth_color tint, and 8 `authored-optics WARN` lines via
authored_channel_warnings. But the checked-in numeric receipt says:

- eye-band-v2 lit-right **372 > 300 gate**; shadow-left **166 > 40 gate**
  (raw authored look; old v18 stayed passing);
- 3,117 changed pixels authored-eye vs v18;
- no authored iris pattern/albedo map (Iris006 is a picker; generic
  T_Gray_Eyes_D not bound), no eye normal/SRMF;
- no per-texel face SRMF/normal/Scatter shading; MFP carried only;
- teeth/freckle change not visible on closed-mouth board (2 px) — needs
  jaw-open; gum colour not separated;
- many eye/cornea/freckle/accent fields stay unmapped and warn.

**Round37 module test counts:** `runtime_look` 2, `mhpkg_material` 10,
`look_texture_keys` 3, `persona_face_refinement` 10 + existing eye-override
1+1 passed. The round38 audit reran only runtime_look/mhpkg_material and
look_texture_keys; G4-4 numeric receipt is carried from the round37 doc, and
its suite was not rerun.

**Smallest next step:** add a jaw-open authored-teeth board/receipt (or
teeth-only surface check) proving bound T_Gray_Teeth_D albedo and tint appear.
Then authored iris/eye-map shading and per-texel skin SRMF/Scatter shading
remain; do not promote raw authored eye values until eye-band-v2 gates are
re-based against matched UE evidence.

### Round-38 test runs

[runtime_look + mhpkg_material](gates/logs/G4-look-r38-persona-tests-20261221T2140Z.log)
**2+10 passed**; [look_texture_keys](gates/logs/G4-look-r38-texture-key-tests-20261221T2140Z.log)
**3 passed**. No slow all-targets/re-render was run. G4-4 numeric receipt is
carried from the checked-in round37 research doc; the example suite was not
re-run here. Digest:
[G4-look-r38-tree-digest.txt](gates/logs/G4-look-r38-tree-digest.txt).

## Evidence and test counts (reported round 38)

| Check | Result | Scope |
| --- | ---: | --- |
| G4 round38 audit | **FAIL 3 PASS / 1 FAIL** | G4-1,G4-2,G4-3 PASS; G4-4 FAIL; no candidate |
| G4 round38 snapshot | `c9ac820…` commit; digest`e134a162…` at21:41:34Z | 4,684 files/832,342,619 B; git archive commit tree |
| G4 round38 tests | runtime_look **2** + mhpkg_material **10**; look_texture_keys **3** | no all-targets/re-render |
| G4 round36 prior | **FAIL 0/4 archived** | [round36 receipt](gates/G4-look-receipt-round36.md) |
| G3 round35 | **candidate PASS 4/4, signed:false** | snapshot0b386904…; Player9,assets5,Studio5 |
| G2 round32 | **candidate PASS 4/4, signed:false** | snapshot232bcd89…; focused56,Studio41,harness20 |
| exposure | CLI28 / harness30 tools / Studio25/25 | all25 commands |
| last full super-persona all-targets | **83 passed,0 failed,1 ignored** | round25; no full run round32+ |

The one ignored super-persona test is fixture-gated Humanoit handoff. No full
all-targets run round38. G0 snapshot counts remain persona all-targets274/0/7
(library252/7), super62/1, assets86, licence-boundary1, Python rights18.

## Gate state

- **G0/G1/G2/G3:** candidate PASS, unsigned. G3 round35 candidate PASS4/4
  (`0b386904…`); G2 round32 candidate PASS4/4 (`232bcd89…`).
- **G4:** **FAIL — 3 PASS / 1 FAIL** (round38, commit`c9ac820…`, digest
  `e134a162…`): G4-1,G4-2,G4-3 PASS; G4-4 FAIL. No candidate.
- **G5–G8:** no receipt. No G5–G8 claim; no signed gate/release clearance.

## Top remaining gates / latest priorities

1. **G4-4 is the only remaining G4 clause:** add jaw-open authored-teeth
   board/receipt (or teeth-only check) proving bound T_Gray_Teeth_D albedo and
   tint appear; then authored iris/eye-map shading and per-texel skin
   SRMF/normal/Scatter shading; do not promote raw authored eye values until
   eye-band-v2 gates are re-based against matched UE evidence. Then re-audit
   G4; owner signatures for G0–G3 remain required.
2. **G0/G1/G2/G3 candidate PASS await owner signatures.** G2/G3 4/4 candidate,
   signed:false; all25 commands exposed CLI28/harness30/Studio25.
3. **Deeper capabilities beyond G2 minimal standard:** source/import plans;
   anatomy measurements/locks/regional sculpt/asymmetry/blend; look layers;
   groom editing; garment layer/seams/grading/fit/cloth simulation; animation
   retarget/face curves/playback; notice/export policy/generic publish.
4. **Cloth generality:** round22 best35/121 fail/35flips; no adopted solver;
   no true gait clip; structural solver/contact work; no self-collision/layers/
   CCD/runtime sim; top material bake/UV.
5. **MHR/ANSUR body, hair, face:** macro preview rest-only/no correctives;
   ANSUR A3 fails; H06 opt-in; LOD1 Studio-only; iris opt-in/procedural; no
   authored maps/parity.
6. **Release:** no G5–G8 receipt; no legal clearance.

## Stale claims still in other docs (not rewritten here)

- Pre-round38 G4 text says “G4 in progress” or “round36 FAIL0/4 with no
  re-audit”; the round38 receipt now records **FAIL3/4** (G4-1,G4-2,G4-3 PASS;
  G4-4 FAIL). Older round36 snapshot `5fb12a6d…` and round37 module-only
  statements are historical.
- Pre-round35 G3 text says round34 FAIL3/4; round35 candidate PASS4/4
  supersedes it. Round32–34 snapshots are historical only.
- Studio doc old line “no cross-process file freshness/lock check” is stale;
  round22 G2-1 added lock/CAS (revalidated round32).
- [body-controls.md](body-controls.md) etc stale program-integration wording;
  [player-body-controls.md](player-body-controls.md) old limits; see prior
  snapshot notes.

See [super-persona-gap-audit.md](super-persona-gap-audit.md) for the evidence register.
