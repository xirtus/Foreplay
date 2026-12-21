# Super Persona status

**Snapshot:** 2026-12-21 **09:45 CST**, round-30 status refresh (after the
round-28/29 quota-recovery garment work and the round-30 exposure update).
[super-persona.md](super-persona.md) is the target specification;
[super-persona-gap-audit.md](super-persona-gap-audit.md) is the gap register.
Counts are reported evidence; this docs-only refresh did not re-run suites.
Gate receipts were not modified. “Verified” is component evidence, not a
signed gate.

## Bottom line

**G0 and G1 remain candidate PASS, unsigned. The latest G2 audit is still
round 27’s FAIL at 2/4: G2-1 PASS, G2-4 PASS, G2-2 FAIL but moved further,
G2-3 FAIL partial moved; no G3 attempt.** No new G2 receipt exists for the
round-28/29 garment work.

**Round-28/29 quota-recovery added the garment family**:
`CharacterDocument.garments` plus core `SetCharacterGarment` /
`ClearCharacterGarment` (validated self-contained skinned-GLB sidecar receipts)
→ **21 SuperPersonaCommand variants** in core. The garment test file gives
**2 passed**. **The later current-tree exposure update (09:43) wires those two
commands into CLI, harness and Studio:** CLI **24 `program-*`** subcommands,
harness **26 tools**, Studio **21/21**. The round-28 addendum’s “core-only”
state is superseded by this exposure; no new G2 audit has happened.

**Round-27 audit’s “garment absent” is now superseded in code pending
re-audit. Animation is the remaining named G2-2 command family.** Source/
anatomy/look/groom/provenance stay partial. G2-3 still needs TopologyMismatch
and JobNotApproved command owners and an actual export-command RightsViolation
refusal. No G3–G8 receipt; no signed gate, parity or release-clearance claim.

## Evidence and test counts (reported round 30)

| Check | Result | Scope |
| --- | ---: | --- |
| garment recovery tests | **2 passed** (`character_document_garment`) | round-28/29 recovery |
| `super-persona --lib` | **1 passed** | recovery check |
| `super-persona --test program_cli` | **8 passed** | round-30 garment exposure |
| core command count | **21** | 19 + Set/ClearCharacterGarment |
| current exposure | **CLI 24 `program-*`; harness 26 tools; Studio 21/21** | source check at 09:43; previous docs still show 22/24/19 |
| round-27 G2 focused suites | **47 passed** (11 binaries), Studio super_persona **37**, harness super_persona **15**, cross-surface **1** | last audit |
| round-27 Studio suite | session **17**, persona_studio **38/3 ignored**, persona **72/7 ignored** | last recorded |
| round-30 harness | **102 full / 17 `super_persona`** | current round-30 run |
| last full `super-persona --all-targets` | **83 passed, 0 failed, 1 ignored** | round25; no full all-targets round27/28 |
| `foreplay-persona --lib` | **257 passed, 7 ignored** | last recorded |
| `foreplay-render --lib persona` | **35 passed** | last recorded |
| `foreplay-player` | **20 passed** | last recorded |

No full all-targets suite was run for the round-28 recovery; the quoted garment
tests are the recorded verification. The one ignored super-persona test is the
fixture-gated Humanoit handoff. G0 snapshot counts remain persona all-targets
274/0/7 (library252/7), super-persona62/1, assets86, licence-boundary1,
Python rights18. Round-27’s dependency-audit refresh failed for an unrelated
concurrent `foil-core` git dependency (`cargo metadata --offline`); no G2
bullet result.

## Gate state

### G0/G1 — candidate PASS, both unsigned

- **G0:** [G0-baseline-receipt.md](gates/G0-baseline-receipt.md) / [JSON](gates/G0-baseline-receipt.json):
  candidate PASS on `17eeb21f…`; `signed:false`, owner signature required,
  tree not frozen.
- **G1:** [G1-import-receipt.md](gates/G1-import-receipt.md) / [JSON](gates/G1-import-receipt.json):
  candidate PASS on `803d2ed1…`; all four bullets; `signed:false`, tree not
  frozen. Limits: thin second fixtures/no general-format, only freckle density
  active, `source_assets`/`canonical_units` absent.

### G2 — FAIL 2/4 (round-27 re-audit; no later audit)

[G2-edit-receipt.md](gates/G2-edit-receipt.md) / [JSON](gates/G2-edit-receipt.json):
round 27, snapshot `dbcb0875…` (4,013 files,0 missing,14:44:11Z, not frozen),
FAIL signed false. **G2-1 PASS** (CAS/lock/freshness), **G2-4 PASS**
(EditorCommand placement). **G2-2 FAIL but moved further:** at that audit 19
variants; PASS all-19 surfaces (24/22/19), save/reopen (focused47), undo
restores prior editable_digest, redo chain replayable, preview no-leak; FAIL
garment, animation absent; partial source/anatomy/look/groom/provenance.
**G2-3 FAIL partial moved:** UnresolvedRefs and UnsupportedCapability
command-level; DeterminismMismatch now command-level via forged groom source
pin; RightsViolation is a state-backed export gate but no export command
rejects atomically; TopologyMismatch and JobNotApproved helper-only. No G2
candidate pass, no G3 attempt.

## Verified now (round-28/29 recovery and round-30 exposure)

- **Garment family (round28/29, component; not audited):**
  [super-persona-g2-2-round28.md](super-persona-g2-2-round28.md).
  Optional `CharacterDocument.garments: BTreeMap<String,
  CharacterGarmentAttachment>`; each receipt pins garment id, portable relative
  `.glb` path, SHA-256 and bytes. `validated_garment_attachment` reads bounded
  bytes (64 MiB), validates GLB 2.0 single embedded buffer/BIN, no external
  image URIs, non-empty skins, skinned triangle POSITION/JOINTS_0/WEIGHTS_0 +
  indices. `with_revised_garment_attachment` / removal validate id, 64-entry
  cap, identity as no-change, unknown id error, key/id mismatch on read;
  `verify_garment_attachment` re-checks stored bytes/digest.
  `SetCharacterGarment { garment }` / `ClearCharacterGarment { garment_id }`
  require an attached document; invalid receipts reject atomically (request id
  not consumed); undo/redo, editable digest, save/reopen, stale, retry and
  replay tested.
  **Limits:** receipt attaches/validates a GLB sidecar only; does not skin,
  simulate, render or bind into Player preview; animation family absent; no new
  G2 audit.
- **Round-30 exposure after the recovery addendum:** the source tree now has
  both garment commands in `program_cli.rs` (CLI **24 program-** = previous22
  +2), `super_persona_mcp.rs` (harness **26 tools** =24+2), and
  `super_persona_session.rs`/`persona_studio.rs` (Studio **21/21**). Current
  surface counts therefore all 21 core commands; this supersedes the round28
  "core-only" note and the round27 22/24/19 state. No fresh G2 audit yet.
- **`editable_digest` / program redo / face-pose / rights ledger / groom:**
  covered by round27 audit: editable digest excludes only top-level revision,
  parent_revision and edit_log; persistent program undo/redo with CAS/freshness;
  face-pose four named presets (263 weights); rights ledger validation/publish/
  set-clear + typed export gate; groom receipt validated/pinned and set/clear.
- **Round24 Studio macro preview / Hair LOD1** retained: macro preview
  (18,439→19,455 GLB order, 768² Clay/Skin, 33 super_persona tests, env NPZ,
  rest-only); Hair LOD1 subdiv1 halves segments/memory near-losslessly,
  Studio-only; H06 stays opt-in.
- **Carried:** cloth round22 best35/121 fail/35flips; strain-only33; area-only
  no candidate; ANSUR refit median2.482,P904.270,statureP90.001 but A3 fails;
  v16 gates188/36/18.6; v18 iris opt-in; mhr_static69/69 rest parity9.537e-7m,
  .732ms, unwired. Release records only.

## Top remaining gates / latest priorities

1. **G0/G1 owner signatures.** **G2 audited FAIL 2/4; no re-audit after the
   garment family.** G2-2: now **animation family only** is named absent;
   re-audit garment, and complete deeper partial source/anatomy/look/groom/
   provenance. G2-3: command-level TopologyMismatch and JobNotApproved owners;
   actual export-command refusal for RightsViolation; atomic
   reject→unchanged→reopen tests. Then re-audit G2; then G3–G8. Preserve
   G2-1/G2-4 evidence.
2. **Cloth generality:** round22 best35/121 fail/35flips; no adopted solver;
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

- Round-27 audit still says garment absent; the round-28 recovery adds it in
  code (awaiting re-audit). The round-28 recovery doc says the garment commands
  are core-only; source now exposes both on CLI/harness/Studio.
- Round-28 addendum says “no garment exposure” — superseded by the 09:43
  source update; docs for harness/Studio were not updated at this snapshot.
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
  superseded. Not current.

See [super-persona-gap-audit.md](super-persona-gap-audit.md) for the evidence register.
