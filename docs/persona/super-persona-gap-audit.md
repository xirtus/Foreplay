# Super Persona gap audit

> **Round 28 quota-recovery addendum:** Core now has 21 variants with validated garment attachment receipts (`SetCharacterGarment` / `ClearCharacterGarment`). Round-27 G2 audit still says garment family absent; this is later component evidence, not a re-audit. Animation remains absent and the new commands are not surface-exposed. [Round 28](super-persona-g2-2-round28.md)

**Snapshot:** 2026-12-21 **08:55 CST**, round-28 status refresh (after the
round-27 G2 re-audit). This is the gap register for [super-persona.md](super-persona.md);
[super-persona-status.md](super-persona-status.md) is the one-page state.
Counts are reported evidence; this docs-only refresh did not re-run suites.
Gate receipts were not modified.

**Status words:** **Verified** = checked-in code/tests or a recorded
measurement; **Partial** = runnable but incomplete/standalone/source-specific;
**Missing** = no implementation or gate evidence. “Verified” is component
evidence, not a signed G0–G8 gate receipt.

## Verdict

**G0 and G1 remain candidate PASS, unsigned. G2 round-27 re-audit is still
FAIL at 2/4 PASS:** **G2-1 PASS**, **G2-4 PASS**, **G2-2 FAIL but moved
further**, **G2-3 FAIL (partial, moved)**. No G3 attempt because G2 did not
pass.

All **19** commands are now reachable on all three main surfaces: **Studio
19/19**, harness **24 tools**, CLI **22 `program-*`** subcommands. The round-26
groom family is now inside the audit. **G2-2 still needs only the garment and
animation command families** (the rest of the families remain partial at
deeper level). **G2-3 still needs command-level TopologyMismatch and
JobNotApproved plus an actual export command for RightsViolation.** No G3–G8
receipt; no signed gate, parity, or release-clearance claim.

## Evidence run (reported round 28)

```text
focused super-persona suite (11 binaries) 47 passed, 0 failed
foreplay-editor --lib super_persona       37 passed
foreplay-editor --lib super_persona_session 17 passed
foreplay-editor --lib persona_studio      38 passed, 3 ignored
foreplay-editor --lib persona              72 passed, 7 ignored
foreplay-harness --lib super_persona       15 passed
foreplay-harness                           100 full / 15 super_persona / 24 tools
CLI program-* subcommands                  22 (all 19 commands)
Studio command coverage                    19 of 19
cross-surface probe                        1 passed
super-persona last full all-targets         83 passed, 0 failed, 1 ignored (round25;
   NO full all-target run round27)
foreplay-persona --lib                      257 passed, 7 ignored (last recorded)
foreplay-render --lib persona               35 passed (last recorded)
foreplay-player                             20 passed (last recorded)
```

The one ignored super-persona test is the fixture-gated Humanoit handoff.
Round27 G2 ran focused suites only (`super-persona`47 across11 binaries,
Studio super_persona37, harness15, cross-surface1). The dependency-audit
refresh failed for an unrelated concurrent reason: foreplay-polyamour added an
uncached `foil-core` git dep so `cargo metadata --offline` failed. G0 snapshot
counts: persona all-targets274/0/7 (library252/7), super62/1,assets86,
licence-boundary1,Python rights18.

## 1. Gates and current evidence

| Gate / slice | Current evidence | Gap |
| --- | --- | --- |
| **G0/G1 candidate PASS — unsigned** | [G0](gates/G0-baseline-receipt.md) on `17eeb21f…`; [G1](gates/G1-import-receipt.md) on `803d2ed1…` (all four bullets). | Both signedfalse, trees not frozen; G1 thin second fixtures/no general-format, only freckle density active, full source_assets/canonical_units absent; no legal clearance. |
| **G2 — FAIL 2/4 (round27 re-audit)** | [G2-edit-receipt.md](gates/G2-edit-receipt.md), snapshot `dbcb0875…` (4,013 files,0 missing,14:44:11Z,not frozen), FAIL signedfalse; no source changed by audit; prior receipts preserved. **G2-1 PASS** cross-surface CAS/lock; **G2-4 PASS** EditorCommand placement. **G2-2 FAIL moved further:**19 variants; PASS all-19 surface exposure (24/22/19), save/reopen (focused47), undo restores editable_digest, redo chain replayable, preview no-leak; FAIL garment and animation absent; partial source/import,anatomy/identity,look,groom,provenance/export. **G2-3 FAIL partial:** UnresolvedRefs & UnsupportedCapability command-level; DeterminismMismatch now command-level via forged-groom-source pin; RightsViolation state-backed export gate no export command; TopologyMismatch/JobNotApproved helpers only. | G2-2: garment+animation families; complete partial families. G2-3: command owners for TopologyMismatch and JobNotApproved; actual export-command refusal for RightsViolation. Re-audit G2; then G3–G8. No G3 attempt. |
| **Authored-groom family (round26, audited round27)** | [super-persona-g2-2-round26.md](super-persona-g2-2-round26.md): CharacterGroomReceipt public; optional source SHA256/bytes; validated_authored_groom validates sidecars,bounds,folder,source,PGDRAW01/PGBIND01; getter/with_revised_authored_groom; Set/ClearCharacterAuthoredGroom; source pin forged→DeterminismMismatch; malformed→Validation; atomic/digest/undo/redo/replay/stale/save-reopen tested (2). Studio groom UI added round27. | Embedded snapshot only; no standalone publish/sidecar copy; no per-revision history copy; no groom editing beyond set/clear; garment/animation absent. |
| **Command surface (round27 audit)** | Core19 (13+2 facepose+2 rights+2 groom). **Harness24 tools all19; CLI22 program-* all19; Studio19/19** (round27 adds last two groom commands). Round26 was22/17of19,16/13,17/19. G2 focused tests47,Studio37,harness15. | All main surfaces now cover19; audit still FAIL because families/command-level preconditions, not exposure. Studio request-id idempotency from UI absent; no export command for rights gate. |
| **Editable digest / redo / facepose / rights** | Round27 audit covers editable_digest (minus revision,parent_revision,edit_log), persistent program undo/redo, CharacterFacePose (4 presets→263 weights), rights_ledger validation/publish/set-clear+gate_character_redistributable_export. | Named presets not skeletal; rights structural only (consent/notice meaning not validated); export gate not auto-called; no generic publish/notice policy. |
| **Studio macro preview / Hair LOD1 / Studio** | Macro preview wired (29-control macro→18,439→19,455→Clay/Skin768²;33 tests; env NPZ; rest-only). Hair LOD1 subdiv1:68,005 curves,3,047,186 segments,292,529,856 exact/cap402,653,184,~6.09M tris,spec8.2516→8.2122,mask−0.29%,hairline63/97; Studio-only. | Macro rest-only/no pose correctives/no body_controls agreement/map tied to starter; Hair LOD1 doesn't cut curve vertices,no cards/no parity; H06 opt-in. |
| **Cloth / ANSUR / face** | Cloth round22 best35/121 fail/35flips;strain-only33;area-only none;defaults unchanged. ANSUR refit median2.482,P904.270,statureP90.001 but A3 fails. v16 gates188/36/18.6;v18 iris opt-in;mhr_static69/69 rest parity9.537e-7m,.732ms,unwired. | No true gait clip/self-collision/layers/CCD/runtime sim; A3 8-name unmeasurable; no pose correctives/main runtime; no authored maps/parity. |
| **Release** | Round10 licence/allowlist/audit/SBOM; G0/G1 candidate receipts. | Unsigned candidates; G2 fail; no G3–G8; no legal clearance/P0. |

## 2. Top remaining gates / latest priorities

1. **G0/G1 owner signatures.** **G2 audited FAIL 2/4; no G3 attempt.** G2-2:
   add garment and animation command families, deepen partial source/anatomy/
   look/groom/provenance. G2-3: command-level TopologyMismatch and
   JobNotApproved owners; actual export-command refusal for RightsViolation;
   atomic reject→unchanged→reopen tests. Then re-audit G2; then G3–G8.
2. **Cloth generality:** round22 best35/121 fail/35flips; no adopted solver;
   no true gait clip; structural solver/contact work; no self-collision/layers/
   CCD/runtime sim; top material bake/UV.
3. **MHR/ANSUR body:** macro CLI+Studio macro preview wired; rest-only/no pose
   correctives/no body_controls agreement; ANSUR A3 fails; need correctives,
   landmark operators/wider data.
4. **Hair look-dev:** H06 opt-in decision stands; LOD1 compact tier
   Studio-only; no cards/physics/groom editor/broad styles/parity.
5. **Face/eye and coverage:** iris opt-in/procedural, no authored maps/parity;
   tone/HF/eyelid geometry; universal runtime, full commands, rights ledger,
   broad coverage.
6. **Release:** no G3–G8 receipt, no legal clearance.

## 3. Stale lines in other docs (not rewritten here)

- Studio doc old line “no cross-process file freshness/lock check” is stale;
  round22 G2-1 added lock/CAS (revalidated round27).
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
  superseded.

## 4. Evidence links

- [Status](super-persona-status.md) · [Spec §2](super-persona.md#2-current-capability-baseline-what-exists-on-2026-12-20)
- [G0](gates/G0-baseline-receipt.md) · [G1](gates/G1-import-receipt.md) · [G2 round27](gates/G2-edit-receipt.md)
- [Groom round26](super-persona-g2-2-round26.md) · [Harness round27](harness-super-persona.md) · [Studio round27](studio-super-persona-adoption.md)
- [G2-2 round24](super-persona-g2-2-round24.md) · [G2-2 round25](super-persona-g2-2-round25.md) · [G2-2 round26](super-persona-g2-2-round26.md)
- [MHR macro preview](research/mhr-static-macro-preview.md) · [Hair round24](tina-hair-round24.md) · [Cloth §22](research/cloth-research.md#22-round-22-strain-limiter-orderingiterations--light-area-cap--still-no-pass)
- [ANSUR refit](research/ansur-ii-learned-prior-refit.md) · [Face](face-refinement.md)

[Back to the Super Persona spec](super-persona.md)
