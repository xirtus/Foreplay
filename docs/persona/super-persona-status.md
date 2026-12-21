# Super Persona status

> **Round 28 quota-recovery addendum:** `CharacterDocument.garments` + core `SetCharacterGarment`/`ClearCharacterGarment` now exist (validated self-contained GLB sidecar receipts; 2 tests pass; 21 core variants). No fresh G2 audit; animation family remains absent, and the 2 garment commands are not yet exposed in CLI/harness/Studio. See [round 28](super-persona-g2-2-round28.md).

**Snapshot:** 2026-12-21 **08:55 CST**, round-28 status refresh (after the
round-27 G2 re-audit). [super-persona.md](super-persona.md) is the target
specification; [super-persona-gap-audit.md](super-persona-gap-audit.md) is the
gap register. Counts are reported evidence; this docs-only refresh did not
re-run suites. Gate receipts were not modified. “Verified” is component
evidence, not a signed gate.

## Bottom line

**G0 and G1 remain candidate PASS, unsigned. G2 was re-audited in round 27 and
is still FAIL, 2 of 4 PASS:** **G2-1 PASS**, **G2-4 PASS**, **G2-2 FAIL but
moved further**, **G2-3 FAIL (partial, moved)**. No G3 attempt because G2 did
not pass.

All **19** `SuperPersonaCommand` variants are now reachable in **Studio
(19/19)**, the **CLI (22 `program-*`)** and the **harness (24 tools)**. The
round-26 groom family is included in the audit; garment and animation command
families are the two named **G2-2** gaps left. **G2-3** still needs a
command-level TopologyMismatch and JobNotApproved owner plus an actual
export-command refusal for RightsViolation. No G3–G8 receipt; no signed gate,
parity, or release-clearance claim.

## Evidence and test counts (reported round 28)

| Check | Result | Scope |
| --- | ---: | --- |
| focused `super-persona` suite | **47 passed, 0 failed** | round-27 G2 audit, 11 binaries |
| `foreplay-editor --lib super_persona` | **37 passed** | round-27 G2 audit |
| `foreplay-editor --lib super_persona_session` | **17 passed** | round-27 Studio run |
| `foreplay-editor --lib persona_studio` | **38 passed, 3 ignored** | round-27 Studio run |
| `foreplay-editor --lib persona` | **72 passed, 7 ignored** | round-27 Studio run |
| `foreplay-harness --lib super_persona` | **15 passed** | round-27 G2 audit |
| `foreplay-harness` | **100 full / 15 `super_persona` / 24 tools** | full suite last recorded round-26; tools round-27 |
| CLI `program-*` subcommands | **22** | round-27: all 19 commands covered |
| Studio command coverage | **19 of 19** | round-27: groom UI added |
| cross-surface probe | **1 passed** | round-27 G2 audit |
| `super-persona` last full all-targets | **83 passed, 0 failed, 1 ignored** | round-25; **no full all-target run round-27** |
| `foreplay-persona --lib` | **257 passed, 7 ignored** | last recorded |
| `foreplay-render --lib persona` | **35 passed** | last recorded |
| `foreplay-player` | **20 passed** | last recorded |

The one ignored super-persona test is the fixture-gated Humanoit handoff case.
Round-27 G2 audit ran focused suites only — **no full super-persona
all-targets run this round**. The focused count includes 2 groom, 2 face-pose,
2 rights, 3 editable-digest/redo, 10 g2_edit_probe and program_cli tests
across 11 binaries. The dependency-audit refresh **failed for an unrelated
concurrent reason**: foreplay-polyamour added an uncached `foil-core` git dep
so `cargo metadata --offline` failed; this is not a G2 bullet result.

G0 snapshot counts remain persona all-targets 274/0/7 (library252/7),
super-persona62/1, assets86, licence-boundary1, Python rights18.

## Gate state

### G0/G1 — candidate PASS, both unsigned

- **G0:** [G0-baseline-receipt.md](gates/G0-baseline-receipt.md) / [JSON](gates/G0-baseline-receipt.json):
  candidate PASS on `17eeb21f…`; `signed:false`, owner signature required,
  tree not frozen.
- **G1:** [G1-import-receipt.md](gates/G1-import-receipt.md) / [JSON](gates/G1-import-receipt.json):
  candidate PASS on `803d2ed1…`; all four bullets; `signed:false`, tree not
  frozen. Limits: thin second fixtures/no general-format, only freckle density
  active, `source_assets`/`canonical_units` absent.

### G2 — FAIL 2/4 (round-27 re-audit)

[G2-edit-receipt.md](gates/G2-edit-receipt.md) / [JSON](gates/G2-edit-receipt.json):
round 27, snapshot `dbcb0875…` (4,013 files / 0 missing / 673,407,232 B;
14:44:11Z; worktree not frozen), FAIL, signed false. No source code changed by
the audit; round25/23/22/21 receipts preserved.

- **G2-1 PASS:** round-27 cross-surface probe: Studio rev0 → CLI rev1 → harness
  sees rev1 → open Studio stale apply/save get typed StaleRevision with no
  state/file mutation → fresh Studio reads rev1. Two opens and concurrent
  saves have one winner.
- **G2-4 PASS:** EditorCommand::InsertNode scene placement; pins
  persona_document+revision, `app.execute_command` journal, undo/redo,
  invariant tests, outside-folder/unpublished rejected; attach path
  session-memory only, InsertNode only, legacy live Studio separate.
- **G2-2 FAIL (moved further):** **19 variants**; PASS all-19 surface
  exposure (harness24/CLI22/Studio19), save/reopen (focused47), undo restores
  prior editable_digest, redo/undo chain replayable, uncommitted preview
  no-leak. **FAIL: garment and animation command families absent.** Still
  partial: source/import (only AttachCharacterDocument), anatomy/identity
  (body controls+Humanoit macro), look (whole ReplaceLook), groom (validated
  attach/clear only, no guide/strand/width/color/group/LOD/collision/cards),
  provenance/export (rights ledger only, no notice/export policy/generic
  publish).
- **G2-3 FAIL partial moved:** UnresolvedRefs on ReplaceLook, UnsupportedCapability
  on attach/look, **DeterminismMismatch now command-level atomic via
  SetCharacterAuthoredGroom forged-source-pin; snapshot/revision/history
  unchanged, request id reusable**. RightsViolation is a state-backed export
  gate (Set/ClearCharacterRightsLedger + gate_character_redistributable_export)
  but still no export command to refuse atomically. **TopologyMismatch and
  JobNotApproved are helper-only** (no command owners).
- No G2 candidate pass; no G3–G8 receipt.

## Verified now (round-27 delta)

- **All 19 commands exposed on all three main surfaces:** round27 adds Studio
  groom UI (`.pgbind`/`.pgdraw` relative paths, set/clear), with headless UI
  tests — Studio **19/19**. Harness **24** tools and CLI **22** `program-*`
  subcommands cover all 19. Round26 state was Studio17/19, harness22 tools/
  17of19, CLI16/13; this round closes all three gaps.
- **Authored-groom family audited (round26):** public `CharacterGroomReceipt`
  with optional source SHA256/bytes; validated_authored_groom checks sidecars,
  bounds, folder, source GLB, PGDRAW01/PGBIND01; authored_groom getter and
  with_revised_authored_groom(Option); Set/ClearCharacterAuthoredGroom; forged
  source pin → typed DeterminismMismatch; malformed → Validation; atomic,
  digest, undo/redo, replay, stale, save/reopen covered. Limit: embedded
  snapshot only; no standalone publish/sidecar copy/per-revision history copy,
  no groom editing; garment/animation families absent.
- **Editable digest / program redo / face-pose / rights ledger (round24/25):**
  editable_digest excludes only revision,parent_revision,edit_log; persistent
  program undo/redo with CAS/freshness; CharacterFacePose four named presets to
  263 weights; document rights ledger validation/publish/set-clear and typed
  export gate. All covered by the round27 audit where applicable.
- **Studio wgpu macro preview / Hair LOD1:** persisted29-control macro→
  MhrStaticModel18,439→GLB-order19,455 validated vs36,874 triangles
  (8.57e-7m rest error)→Clay/Skin768²;33 super_persona tests (round24);
  rest-only, no pose correctives/skinning/animation, independent of
  body_controls. Hair LOD1 `subdiv=1` keeps68,005 curves, halves segments to
  3,047,186/memory292,529,856 exact, ~6.09M tris, spec8.2516→8.2122,
  mask−0.29%,hairline63/97; Studio-only; H06 opt-in.
- **Carried:** cloth round22 best35/121 fail/35flips; strain-only33; area-only
  no candidate; ANSUR refit improves P90/stature but A3 fails; v16 gates
  green, v18 iris opt-in; mhr_static69/69 rest parity9.537e-7m,.732ms, unwired.
  Release records only.

## Top remaining gates / latest priorities

1. **G0/G1 owner signatures.** **G2 audited FAIL 2/4; no G3 attempt.** For
   G2-2: add garment and animation families; complete partial source/anatomy/
   look/groom/provenance families. For G2-3: command-level TopologyMismatch
   and JobNotApproved owners; actual export command that refuses
   RightsViolation atomically; atomic reject→unchanged→reopen tests. Then
   re-audit G2; then G3–G8. Preserve G2-1/G2-4 evidence.
2. **Cloth generality:** round22 best35/121 fail/35 flips; no adopted solver;
   no true gait clip; structural solver/contact work; no self-collision/layers/
   CCD/runtime sim; top material bake/UV.
3. **MHR/ANSUR body:** macro CLI + Studio macro preview wired; rest-only/no
   pose correctives/no body-controls agreement; ANSUR A3 fails; need
   correctives, landmark operators/wider data.
4. **Hair look-dev:** H06 opt-in decision; LOD1 compact tier Studio-only; no
   cards/physics/groom editor/broad styles/UE parity.
5. **Face/eye and coverage:** iris opt-in/procedural, no authored maps/parity;
   tone/HF/eyelid geometry; universal runtime, full command families, rights
   ledger, broad coverage.
6. **Release:** no G3–G8 receipt, no legal clearance.

## Stale claims still in other docs (not rewritten here)

- Studio doc old line “no cross-process file freshness/lock check” is stale;
  round22 G2-1 added lock/CAS (revalidated round25/27).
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
