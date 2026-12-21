# Super Persona status

**Snapshot:** 2026-12-21 **08:21 CST**, round-27 status refresh (after round-26
groom family and round-27 CLI/harness exposure). [super-persona.md](super-persona.md)
is the target specification; [super-persona-gap-audit.md](super-persona-gap-audit.md)
is the gap register. Counts are reported evidence; this docs-only refresh did
not re-run suites. Gate receipts were not modified. “Verified” is component
evidence, not a signed gate.

## Bottom line

**G0 and G1 remain candidate PASS, unsigned. The audited G2 result is still
round 25’s FAIL at 2/4: G2-1 PASS, G2-4 PASS, G2-2 FAIL but moved, G2-3 FAIL
partial moved.** There is no G2 re-audit after the round-26/27 additions.

Round 26 adds the **two-command groom family** (Set/ClearCharacterAuthoredGroom):
**19 `SuperPersonaCommand` variants in core**. **Studio now exposes 17 of 19**
(round-26 added face-pose/rights-ledger UI; the two groom commands remain
unexposed there). At round26 the harness had **22 tools / 17 of 19** commands.
**Round 27 then closed the surfaces:** harness **24 tools** covering **all 19**,
and the CLI **22 `program-*` subcommands** covering all 19 (round26 had 16 /
13). CLI/harness additions and Studio's 17/19 are component evidence; no new
G2 receipt.

No G3–G8 receipt; no signed gate, parity, or release-clearance claim.

## Evidence and test counts (reported round 27)

| Check | Result | Scope |
| --- | ---: | --- |
| `super-persona` last full recorded | **83 passed, 0 failed, 1 ignored** | round-25 G2; round26 added 2 groom tests (no updated full-suite total recorded) |
| groom tests | **2 new tests** (`character_document_groom.rs`) | receipt pin/source validation + program set/clear undo/redo/reopen |
| `foreplay-editor --lib super_persona_session` | **16 passed** | round-26 Studio run |
| `foreplay-editor --lib persona_studio` | **37 passed, 3 ignored** | round-26 Studio run |
| `foreplay-editor --lib persona` | **70 passed, 7 ignored** | round-26 Studio run |
| `foreplay-harness` tests | **100 full / 15 `super_persona`** | round-27 |
| `foreplay-harness` tools | **24** | round-27: all 19 commands exposed |
| CLI `program-*` | **22 subcommands** | round-27: all 19 commands exposed (+show/undo/convenience) |
| Studio command coverage | **17 of 19** | round-26: face-pose/rights UI; groom commands unexposed |
| G2 round-25 verification | program/CLI/new tests/probe **42**; `character_document_rights` **2**; cross-surface **1**; audit exit 0 | audited round-25 tree before round26 additions |
| `foreplay-editor --lib super_persona` | **33 passed** | last round-25 G2 count |
| `foreplay-persona --lib` | **257 passed, 7 ignored** | last recorded; not rerun |
| `foreplay-render --lib persona` | **35 passed** | last recorded |
| `foreplay-player` | **20 passed** | last recorded |

The one ignored super-persona test is the fixture-gated Humanoit handoff case.
G0 snapshot counts remain persona all-targets 274/0/7 (library252/7),
super-persona62/1, assets86, licence-boundary1, Python rights18. No new full
super-persona count is claimed after the two groom tests. Round-26 Studio did
not complete a full super-persona run; its last recorded full run was 83/1.

## Gate state

### G0/G1 — candidate PASS, both unsigned

- **G0:** [G0-baseline-receipt.md](gates/G0-baseline-receipt.md) / [JSON](gates/G0-baseline-receipt.json):
  candidate PASS on `17eeb21f…`; `signed:false`, owner signature required,
  tree not frozen.
- **G1:** [G1-import-receipt.md](gates/G1-import-receipt.md) / [JSON](gates/G1-import-receipt.json):
  candidate PASS on `803d2ed1…`; all four bullets; `signed:false`, tree not
  frozen. Limits: thin second fixtures/no general-format, only freckle density
  active, `source_assets`/`canonical_units` absent.

### G2 — FAIL 2/4 (round-25 re-audit; no later audit)

[G2-edit-receipt.md](gates/G2-edit-receipt.md) / [JSON](gates/G2-edit-receipt.json):
round 25, snapshot `afc07bc0…` (3,993 files,0 missing,13:35:57Z,not frozen),
FAIL signed false; round23/22/21 receipts preserved.

- **G2-1 PASS:** publication lock + on-disk revision CAS + freshness
  rechecked; cross-surface stale apply/save rejected, no file mutation.
- **G2-4 PASS:** EditorCommand::InsertNode scene placement re-audited round23;
  pins doc+revision, execute_command journal, undo/redo, invariant tests;
  attach path session-memory only, InsertNode only, legacy path separate.
- **G2-2 FAIL but moved:** 17 variants at audit time; PASS subchecks:
  save/reopen, undo restores prior editable_digest, redo/undo chain replayable
  across reopen/branches, preview non-leak. FAIL: “every §4.3 family” —
  **groom, garments, animation absent at that audit**; source/anatomy/look/
  provenance partial. **Round26 adds the groom family (now 19 variants), so
  that absence is superseded once re-audited; garments/animation remain
  absent. No fresh G2 audit.**
- **G2-3 FAIL partial moved:** all six typed variants exist. UnresolvedRefs
  on ReplaceLook and UnsupportedCapability on attach/look are command-level.
  RightsViolation is a state-backed export gate with
  Set/ClearCharacterRightsLedger and `gate_character_redistributable_export`
  but no export command to reject atomically. TopologyMismatch,
  DeterminismMismatch and JobNotApproved remain helper-only.
- No G2 candidate pass; no G3–G8 receipt.

## Verified now (round-26/27 delta)

- **Authored-groom family (round26, not re-audited):**
  [super-persona-g2-2-round26.md](super-persona-g2-2-round26.md).
  `CharacterGroomReceipt` is public; optional `source_sha256`/`source_bytes`
  pins source GLB (legacy documents without them still open). New
  `CharacterDocument::validated_authored_groom` checks sidecar bounds,
  folder scope, source hash and decodes PGDRAW01/PGBIND01 with real codec;
  `authored_groom()` getter, `with_revised_authored_groom(Option<...>)`.
  Commands `SetCharacterAuthoredGroom` / `ClearCharacterAuthoredGroom` require
  an attached document; forged source pin → typed DeterminismMismatch;
  malformed → Validation; atomic no-mutation; real change `["character"]`,
  doc revision+1; request id replay, stale, undo/redo, digest, save/reopen all
  tested. Limits: embedded snapshot only; no standalone publish/sidecar copy,
  no per-revision copy_history, no groom editing, no garment/animation family.
- **Round-27 CLI + harness exposure:** CLI now **22 `program-*` subcommands**
  covering all19 (added program-set/clear-character-face-pose, rights-ledger
  and authored-groom); harness **24 `super_persona_*` tools** covering all19.
  This supersedes the round26 state (CLI16 covering13; harness22 tools17/19).
  All six previously unexposed character commands are now in both surfaces.
  **Studio remains 17/19** — round26 added face-pose/rights-ledger UI only;
  the two groom commands are not in Studio. No new G2 audit.
- **Editable digest / program redo / face-pose / rights ledger (round24/25):**
  editable_digest excludes only revision,parent_revision,edit_log; persistent
  program undo/redo with CAS/freshness and replay across reopen; CharacterFacePose
  four presets to existing 263 weights; document rights_ledger validation,
  publish, set/clear commands and typed export gate. These are covered by the
  round25 audit where noted.
- **Studio**: round26 exposes the four face-pose/rights-ledger commands
  (17/19), session16, persona_studio37/3 ignored, persona70/7 ignored.
- **Studio wgpu macro preview wired:** persisted29-control macro→MhrStaticModel
  18,439→GLB-order19,455 validated vs36,874 triangles (8.57e-7m max rest
  error)→Clay/Skin768²;33 super_persona tests; env NPZ; rest-only, no pose
  correctives/skinning/animation; independent of body_controls; no macro
  document agreement line; derived preview only.
- **Hair LOD1 compact tier:** `--hair-look subdiv=1` keeps68,005 curves,
  halves segments to3,047,186 and memory292,529,856 exact/cap402,653,184,
  ~6.09M tris; spec8.2516→8.2122,mask−0.29%,hairline63/97; hash6283814a…,
  default unchanged. Studio-only; Player already1 subdivision. H06 opt-in.
- **Carried:** cloth round22 best35/121 fail/35flips; strain-only33; area-only
  no candidate; ANSUR A3 fails despite refit; v16 gates green; v18 iris
  opt-in; mhr_static69/69 rest parity9.537e-7m,.732ms, unwired. Release
  records only.

## Top remaining gates / latest priorities

1. **G0/G1 owner signatures.** **G2 is audited FAIL 2/4 and needs a re-audit
   after the groom/face/rights additions and exposure updates.** For G2-2:
   add minimal typed commands for **garments, animation** and complete the
   partial source/anatomy/look/provenance families; include the new exposed
   commands in audit. For G2-3: command-level RightsViolation refusal via an
   actual export command; wire topology/determinism/provider-job through
   owning command families with atomic reject→unchanged→reopen tests.
   Then G3–G8. Release P0 open.
2. **Cloth generality:** round22 best35/121 fail/35 flips; no adopted solver;
   no true gait clip; structural solver/contact work; no self-collision/layers/
   CCD/runtime sim; top material bake/UV.
3. **MHR/ANSUR body:** macro CLI + Studio macro preview wired; rest-only/no
   pose correctives/no body-controls agreement; ANSUR A3 fails; need
   correctives, landmark operators/wider data.
4. **Hair look-dev:** H06 opt-in decision stands; LOD1 compact tier
   Studio-only; no cards/physics/groom editor/broad styles/UE parity.
5. **Face/eye and coverage:** iris opt-in/procedural, no authored maps/parity;
   tone/HF/eyelid geometry; universal runtime, full command families, rights
   ledger, broad coverage.
6. **Release:** no G3–G8 receipt, no legal clearance.

## Stale claims still in other docs (not rewritten here)

- Studio doc old line “no cross-process file freshness/lock check” is stale;
  round22 G2-1 added lock/CAS (revalidated round25).
- [body-controls.md](body-controls.md): program integration “not wired”, no
  Studio body tab, not persisted.
- [character-document-body-controls.md](character-document-body-controls.md)
  intro: no Player geometry/Studio body tab.
- [player-body-controls.md](player-body-controls.md) old limits: not
  synchronized, no Studio tab, private editor loader.
- [super-persona-adoption.md](super-persona-adoption.md): Editor/Player need
  portable groom playback; Player draws pinned authored groom.
- [research-plan.md](research-plan.md): “8/9 commands, ReplaceLook UI pending”;
  round11 exposed all9, round15 exposes13.
- Round-8 hair placement,675-overlap strap,round-13 105/121/old sclera claims
  superseded. Not current.

See [super-persona-gap-audit.md](super-persona-gap-audit.md) for the evidence register.
