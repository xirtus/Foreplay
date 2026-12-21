# Super Persona gap audit

**Snapshot:** 2026-12-21 **13:48 CST**, round-35 status refresh (after the
round-34 G3 re-audit, the f666e05 Studio DNA v2.8 preview follow-up, and the
round-35 Studio opt-in preview change). This is the gap register for
[super-persona.md](super-persona.md); [super-persona-status.md](super-persona-status.md)
is the one-page state. Counts are reported evidence; this docs-only refresh
did not re-run suites. Gate receipts were not modified.

**Status words:** **Verified** = checked-in code/tests or a recorded
measurement; **Partial** = runnable but incomplete/standalone/source-specific;
**Missing** = no implementation or gate evidence. “Verified” is component
evidence, not a signed G0–G8 gate receipt.

## Verdict

**G0, G1 and G2 are candidate PASS, unsigned. G3 round-34 re-audit remains
FAIL — 3 PASS / 1 FAIL: G3-1 PASS, G3-2 PASS, G3-4 PASS, G3-3 FAIL (partial:
new opt-in Player consumer exists, default runtime still legacy).** No signed
G3 candidate; **no G4 claim**. **G3 remains 3/4.**

**G3-1 body oracle gap is closed:** full body LOD0 skinned-position comparison
now exists — 30,455 vertices /91,365 floats /max abs error4.76837158203125e-7 m
/42,884 differing floats /tolerance≤1.0e-6 m (one neutral full-mesh neutral
comparison, not four body expressions). Explicit non-envelope caveat:
deterministic body raw input gives evaluator joint max diff
0.013106346130371094 and skinned position max0.09169268608093262 m vs oracle
(upstream RBF FMA contraction; 3.05e-5 joint with upstream RBF); not claimed
as face-envelope parity.

**G3-3 is the only failing bullet in the round34 audit; round35 uncommitted
work now addresses its default-path gap.** At the audit `from_pack` /
`from_fernbank_or_synthetic` set `dna_v28: None`; round35 current tree adds
optional `pack.dna_v28` and `from_pack` delegates to `try_from_pack`,
auto-attaching it when present. No-DNA packs keep legacy
`pack.rig_solver.evaluate_into`; invalid embedded DNA returns Err in
`try_from_pack` (from_pack panics) with no silent fallback. This is uncommitted
and not re-audited; **G3 remains 3/4** until re-audit. At the round34 audit
snapshot there were no `DnaV28` refs in foreplay-render/src,foreplay-editor/src
or foreplay-core/src; f666e05 adds an editor preview module after that snapshot.

**Round-34 follow-up f666e05** added a bounded Studio library preview module:
4 tests passed; not a full G3-3 close. **Round-35 current uncommitted tree**
adds the interactive opt-in Studio preview checkbox and one test, an optional
FPPERS01 v3 DNA 2.8 payload to `PersonaCookedPack`, and Player `from_pack`
auto-attach via `try_from_pack`; no recorded result yet, not audited. G2 stays
candidate PASS4/4, signed:false; 25 commands on CLI28/harness30/Studio25. No
G4–G8 receipt; no parity or legal clearance.

## Evidence run (reported round 35)

```text
round34 G3: attempted 2026-12-21T17:15:03Z; recorded 18:04:00Z
snapshot 5cf1dc58… at17:58:44Z (4,207 files/0 missing/766,218,398 B)
HEAD e4114fd + dirty tree (includes Player opt-in DnaV28 route17:32Z)
RESULT: G3 FAIL — 3 PASS / 1 FAIL: G3-1,G3-2,G3-4 PASS; G3-3 FAIL partial
G3-1 body: vertices30,455, floats91,365, max abs error4.76837158203125e-7 m,
  42,884 differing, tolerance≤1.0e-6 m; oracle preview hash0x83ab9bfcc51277fa,
  Rust preview hash0x40e08708e5b43881 (float rounding)
G3-1 deterministic caveat: joint max diff0.013106346130371094,
  skinned position max0.09169268608093262 m vs oracle (outside face envelope)
foreplay-persona --lib dna_v28            36 passed
foreplay-player --lib persona_runtime    8 passed (doc; not audit re-run;3 new parity)
f666e05 foreplay-editor --lib dna_v28_preview 4 passed,0 failed (235 filtered)
round33 prior counts: dna_v28 36, rig_eval6, mhr_static_parity2,
  mhpkg_mc_tina_reference1, g3_native_mhr_lod1_starter1, mhr_identity3,
  mhr_static_document_cli1
NO full all-targets run round34; worktree dirty/unfrozen
G2 round32 candidate PASS4/4 signed:false; snapshot232bcd89…;
  focused56,Studio41,harness20; 25 variants CLI28/harness30/Studio25
last full super-persona all-targets83 passed/1 ignored (round25)
```

The one ignored super-persona test is fixture-gated Humanoit handoff. G0
snapshot counts: persona all-targets274/0/7(library252/7),super62/1,assets86,
licence-boundary1,Python rights18. No full all-targets run.

## 1. Gates and evidence

| Gate / slice | Current evidence | Gap / next step |
| --- | --- | --- |
| **G0/G1 candidate PASS — unsigned** | G0 [receipt](gates/G0-baseline-receipt.md) `17eeb21f…`; G1 [receipt](gates/G1-import-receipt.md) `803d2ed1…`. | Both signedfalse, trees not frozen; G1 thin second fixtures/no general-format; source_assets/canonical_units absent; owner signatures; no legal clearance. |
| **G2 — candidate PASS4/4, signed:false (round32)** | [G2-edit-receipt.md](gates/G2-edit-receipt.md): snapshot `232bcd89…`; G2-1,G2-2(minimal-example standard),G2-3,G2-4 PASS;25 variants on CLI28/harness30/Studio25; focused56,Studio41,harness20. | Owner signature required; candidate only. Deeper features beyond minimal standard remain partial. |
| **G3 — FAIL 3 PASS /1 FAIL (round34)** | [G3-rig-receipt.md](gates/G3-rig-receipt.md)/JSON: attempted17:15:03Z, recorded18:04:00Z; snapshot `5cf1dc58…` at17:58:44Z (4,207 files/0 missing/766,218,398 B), HEAD e4114fd + dirty tree; prior [round33](gates/G3-rig-receipt-round33.md). G3-1,G3-2,G3-4 PASS; G3-3 FAIL partial. | G3-3 default-runtime gap; re-audit G3; then G4–G8. No signed candidate. |
| **G3-1 — PASS (body oracle gap closed)** | Face unchanged:33,845 vertices/9meshes; neutral/blink/jaw-open4.76837158203125e-7m, smile5.9604644775390625e-7m. Body new comparison: same OpenRigLogic oracle on `SKM_NewMetaHumanCharacter_BodyMesh_DNA.dna` vs `skin_dna_v28` neutral dump (f32 preview basis): LOD0 meshes1,vertices30,455,floats91,365,max abs4.76837158203125e-7m,differing42,884,tolerance≤1.0e-6m,oracle hash0x83ab9bfcc51277fa,Rust hash0x40e08708e5b43881. Oracle blink/smile/jaw presets produce same body input — one neutral body full-mesh comparison, not four expressions. Body evaluator stats:3,078 joints,nonzero1232,named29/39,RBF prefix<5e-5. | Explicit non-envelope caveat: deterministic raw input joint max0.013106346130371094,skinned max0.09169268608093262m vs oracle (upstream RBF FMA;3.05e-5 joint with upstream RBF); not claimed face-envelope parity. Evidence [G3-r34-body-oracle-compare.txt](gates/logs/G3-r34-body-oracle-compare.txt). |
| **G3-2 — PASS (unchanged)** | `DnaV28Character::evaluate/skin` equals direct calls; dirty ECS equals direct; clean sentinel untouched; failed tier keeps old output and dirty flag. 36 `dna_v28` library tests. | Preserve. |
| **G3-3 — round34 FAIL partial; round35 uncommitted auto-attach addresses gap** | Round34 receipt: opt-in Player route `PersonaResidentSlot.dna_v28:Option<DnaV28Rig>` line98, `from_pack_with_dna_v28`131, `attach_dna_v28`149, `PersonaPlayerManager::attach_dna_v28`208; `update_resident`244–258 `DnaV28Rig::evaluate_for_tier` if Some else legacy `pack.rig_solver.evaluate_into`; `player-dna-v28-runtime.md`:8 docs/3 new parity tests not audit rerun; six Euler orders/blend-shape/ML PASS. **Round35 uncommitted:** `persona_runtime.rs` `from_pack` delegates to new `try_from_pack`; `pack.dna_v28` Some → `attach_dna_v28` initial canonical eval; None → legacy; invalid DNA → Err from try_from_pack/from_pack panic, no silent fallback; from_pack_with_dna_v28 still exists. | Round34 audit still FAIL, G3 remains3/4 pending re-audit. Round35 focused tests recorded: `foreplay-player --lib persona_runtime` 9 passed, `foreplay-assets --lib persona_pack` 5 passed; uncommitted, not audited. At audit snapshot no DnaV28 refs in render/editor/core src; f666e05 adds editor preview module after snapshot. Legacy rig_eval6 labelled. |
| **G3-4 — PASS (unchanged)** | Round33 `g3_native_mhr_lod1_starter` passes with real starter: neutral1.091e-6m,pose4.773e-6m,3 morph checks,18,439→19,455 vertices/36,874 tris/126 joints, raw+receipt SHA pinned and reopened position/index digests identical;pose_correctives=false. | Preserve; legacy263→808 labelled and tested. |
| **Round34 follow-up f666e05 — Studio preview** | [g3-3-dna-v28-preview-consumer.md](research/g3-3-dna-v28-preview-consumer.md): bounded production editor library `dna_v28_preview.rs` — loads official MC Tina DNA2.8 face, `DnaV28Character` evaluate+skin, assembles LOD0 layout mesh, renders via existing Persona offscreen wgpu Clay path. Face LOD0 33,845 positions/9 meshes/263 raw controls/7,830 joint outputs; body30,455/176 controls/3,078 joint outputs; direct v2.8 parity delta0; legacy PersonaRigOutput projection808 PSD/870 joint deltas/0 blendshape weights. `foreplay-editor --lib dna_v28_preview` **4 passed,0 failed (235 filtered)**; without fixture same4 print skip/pass. | Bounded preview only, not full G3-3 close; no default-runtime wiring; LOD0/Clay only; no fixture docs for legacy-v2.8 parity because DnaReader rejects MC Tina2.8/2.5 streams (LayerOutOfBounds) — fixture/decode blocker. Doc's "Player still legacy" wording predates round34 opt-in route. |
| **Round35 Studio opt-in checkbox (uncommitted current tree)** | `persona_studio.rs` uncommitted diff adds `super_persona_dna_v28_preview:bool` default false, `DnaV28PreviewUi`, `set_super_persona_dna_v28_preview()`, `draw_dna_v28_preview()`, headless test `studio_dna_v28_preview_is_opt_in_and_renders_via_checkbox_path`. Enables locate MC Tina face DNA2.8, neutral raw0 LOD0, 9 meshes/33,845 positions, RGBA via existing wgpu path, readout. | Round35 headless test: 1 passed (`studio_dna_v28_preview_is_opt_in_and_renders_via_checkbox_path`), four module tests pass (combined `--lib dna_v28_preview` → 5 passed, 235 filtered), wider `--lib super_persona` → 41 passed; uncommitted, not audited. Disabled default leaves existing MHR body-controls/macro preview unchanged. Editor opt-in preview, not default Player runtime; G3 remains3/4. |
| **Round35 pack DNA 2.8 carrier + Player auto-attach (uncommitted current tree)** | `foreplay-assets/src/persona_pack.rs` adds optional canonical DNA2.8 payload: FPPERS01 v3 (`PERSONA_PACK_VERSION=3`, reader accepts v2..v3), `PersonaCookedPack.dna_v28:Option<Vec<u8>>` serde default,64MiB cap, `cook_persona_pack_from_dna_v28(name,dna_bytes)` validates via DnaV28Document::parse and embeds, `with_dna_v28`; v2 reads dna_v28None. **Player `from_pack` now delegates to try_from_pack and auto-attaches Some payload via attach_dna_v28; None keeps legacy; invalid embedded DNA → Err (from_pack panics), no silent fallback.** | Addresses round34 default-path gap in uncommitted tree; round35 focused tests recorded: `foreplay-player --lib persona_runtime` 9 passed, `foreplay-assets --lib persona_pack` 5 passed; not audited. **G3 remains3/4** pending re-audit. |
| **Deeper scope beyond G2 minimal standard** | G2 candidate PASS4/4 (round32) at minimal-example standard; all25 exposed. | Partial: source/import plans; anatomy measurements/locks/regional sculpt/asymmetry/blend; look layers; groom editing; garment layer/seams/grading/fit/cloth params/simulation/render binding; animation retarget/face curves/keyframe playback; notice/export policy/generic publish. |
| **Cloth / ANSUR / hair / face / release** | Cloth round22 best35/121 fail/35flips;strain-only33;area-only none;defaults unchanged. ANSUR refit median2.482,P904.270,statureP90.001 but A3 fails. v16 gates188/36/18.6;v18 iris opt-in;mhr_static69/69 rest parity9.537e-7m,.732ms,unwired. Hair LOD1 Studio-only; H06 opt-in. | No true gait clip/self-collision/layers/CCD/runtime sim; A3 8-name unmeasurable; no pose correctives/main runtime; no authored maps/parity; G4–G8 not attempted/no receipt; no legal clearance. |

## 2. Top remaining gates / latest priorities

1. **Close G3-3 then re-audit G3.** Round35 uncommitted work carries optional
   `dna_v28` in the pack and wires Player `from_pack` auto-attach via
   `try_from_pack`. Record tests and re-audit this default-path behavior
   (including a pack-carried-DNA consumer test); preserve G3-1 body oracle,
   G3-2, G3-4 and existing opt-in route. Only after G3 passes move to G4–G8.
2. **G0/G1/G2 candidate PASS await owner signatures.** G2 4/4 candidate,
   signed:false; all25 commands exposed CLI28/harness30/Studio25.
3. **Validate round-35 uncommitted changes:** Studio opt-in checkbox/test,
   pack optional `dna_v28` (FPPERS01 v3), and Player `from_pack` auto-attach
   via `try_from_pack`. Record tests and audit; G3 remains3/4. f666e05 preview4
   tests are component evidence, not G3-3 close.
4. **Deeper capabilities beyond G2 minimal standard:** source/import plans;
   anatomy measurements/locks/regional sculpt/asymmetry/blend; look layers;
   groom editing; garment layer/seams/grading/fit/cloth simulation; animation
   retarget/face curves/playback; notice/export policy/generic publish.
5. **Cloth generality / MHR-ANSUR / hair / face:** cloth best35/121 fail/35flips,
   no adopted solver; macro preview rest-only; ANSUR A3 fails; H06 opt-in;
   LOD1 Studio-only; iris opt-in/procedural; no authored maps/parity.
6. **Release:** no G4–G8 receipt; no legal clearance.

## 3. Stale lines in other docs (not rewritten here)

- Round34 statements that PersonaCookedPack stores only source_dna_sha256
  are superseded by the uncommitted round35 optional dna_v28 field.
- Round34 receipt/statements that from_pack always sets dna_v28 None are
  superseded in the uncommitted round35 tree by try_from_pack auto-attach; not
  re-audited.
- Round33 G3 material says G3-1 partial/body oracle unrecorded; round34
  receipt now records G3-1 PASS and the body oracle comparison. Its earlier
  "no opt-in Player consumer" wording is superseded; default runtime still
  legacy. f666e05 preview doc says Player still calls legacy always —
  superseded by round34 opt-in Player route (round35 checkbox later).
- Studio doc old line “no cross-process file freshness/lock check” is stale;
  round22 G2-1 added lock/CAS (revalidated round32).
- [body-controls.md](body-controls.md): program integration “not wired”, no
  Studio body tab, not persisted.
- [character-document-body-controls.md](character-document-body-controls.md)
  intro: no Player geometry/Studio body tab.
- [player-body-controls.md](player-body-controls.md) old limits: not
  synchronized, no Studio tab, private editor loader.
- [super-persona-adoption.md](super-persona-adoption.md): Editor/Player need
  portable groom playback; Player draws pinned authored groom.
- [research-plan.md](research-plan.md): “8/9 commands, ReplaceLook UI pending”;
  round11 exposes all9, round15 exposes13.
- Round-8 hair placement,675-overlap strap,round-13 105/121/old sclera claims
  superseded.

## 4. Evidence links

- [Status](super-persona-status.md) · [Spec §2](super-persona.md#2-current-capability-baseline-what-exists-on-2026-12-20)
- [G0](gates/G0-baseline-receipt.md) · [G1](gates/G1-import-receipt.md) · [G2 round32](gates/G2-edit-receipt.md) · [G3 round34](gates/G3-rig-receipt.md) · [G3 round33 prior](gates/G3-rig-receipt-round33.md)
- [G3-r34 inventory](gates/logs/G3-r34-inventory.txt) · [G3-r34 body oracle comparison](gates/logs/G3-r34-body-oracle-compare.txt) · [G3-r34 tree digest](gates/logs/G3-r34-tree-digest.txt)
- [Studio preview follow-up f666e05](research/g3-3-dna-v28-preview-consumer.md) · [Player opt-in runtime](player-dna-v28-runtime.md) · [MHR native starter](mhr-native-starter.md)
- [Animation round31](super-persona-g2-2-round31.md) · [CharacterDocument](character-document.md) · [Harness](harness-super-persona.md) · [Studio](studio-super-persona-adoption.md)
- [MHR macro preview](research/mhr-static-macro-preview.md) · [Hair round24](tina-hair-round24.md) · [Cloth §22](research/cloth-research.md#22-round-22-strain-limiter-orderingiterations--light-area-cap--still-no-pass)
- [ANSUR refit](research/ansur-ii-learned-prior-refit.md) · [Face](face-refinement.md)

[Back to the Super Persona spec](super-persona.md)
