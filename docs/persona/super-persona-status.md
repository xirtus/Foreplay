# Super Persona status

**Snapshot:** 2026-12-21 **09:59 CST**, round-31 status refresh (after the
round-30 G2 re-audit and garment exposure). [super-persona.md](super-persona.md)
is the target specification; [super-persona-gap-audit.md](super-persona-gap-audit.md)
is the gap register. Counts are reported evidence; this docs-only refresh did
not re-run suites. Gate receipts were not modified. “Verified” is component
evidence, not a signed gate.

## Bottom line

**G0 and G1 remain candidate PASS, unsigned. The round-30 G2 re-audit is
still FAIL 2/4: G2-1 PASS, G2-4 PASS, G2-2 FAIL but moved further, G2-3 FAIL
(unchanged from round 27). No signed:false candidate pass was issued and G3
was not attempted.**

**21 `SuperPersonaCommand` variants are now reachable on all surfaces:**
**Studio 21/21, harness 26 tools, CLI 24 `program-*`** — this is the round-30
exposure of the round-28/29 garment family. **Animation is the only named
G2-2 family still absent.** Other families remain partial (source/import,
anatomy/identity, look, groom, garment depth, provenance/export). **G2-3 is
unchanged:** a command-level TopologyMismatch and JobNotApproved owner and an
actual export command for RightsViolation are still needed. No G3–G8 receipt;
no signed gate, parity, or release-clearance claim.

## Evidence and test counts (reported round 31)

| Check | Result | Scope |
| --- | ---: | --- |
| round-30 focused `super-persona` | **50 passed, 0 failed** | G2 audit, 12 binaries |
| round-30 Studio `--lib super_persona` | **39 passed** | G2 audit |
| round-30 harness `--lib super_persona` | **17 passed** | G2 audit |
| cross-surface probe | **1 passed** | ten G2 probe tests |
| `super-persona --test program_cli` | **8 passed** | round-30 exposure |
| `super-persona` garment tests | **2 passed** | round-28 recovery |
| `super-persona --lib` | **1 passed** | round-28 recovery |
| `foreplay-editor --lib super_persona_session` | **18 passed** | round-30 Studio run |
| `foreplay-editor --lib persona_studio` | **39 passed, 3 ignored** | round-30 Studio run |
| `foreplay-editor --lib persona` | **74 passed, 7 ignored** | round-30 Studio run |
| `foreplay-harness` | **102 full / 17 `super_persona` / 26 tools** | round-30 |
| CLI `program-*` | **24**, covering all 21 commands | round-30 |
| Studio command coverage | **21/21** | round-30; garment added |
| last full `super-persona --all-targets` | **83 passed, 0 failed, 1 ignored** | round-25; **no full all-targets run round-30** |
| `foreplay-persona --lib` | **257 passed, 7 ignored** | last recorded |
| `foreplay-render --lib persona` | **35 passed** | last recorded |
| `foreplay-player` | **20 passed** | last recorded |

The round-30 audit ran focused suites only (no full super-persona all-targets).
The one ignored super-persona test is the fixture-gated Humanoit handoff.
The round-30 audit refresh wrote 3 files and `--check` exited 0. G0 snapshot
counts remain persona all-targets274/0/7 (library252/7), super62/1, assets86,
licence-boundary1, Python rights18. No source code was changed by the audit.

## Gate state

### G0/G1 — candidate PASS, both unsigned

- **G0:** [G0-baseline-receipt.md](gates/G0-baseline-receipt.md) / [JSON](gates/G0-baseline-receipt.json):
  candidate PASS on `17eeb21f…`; `signed:false`, owner signature required,
  tree not frozen.
- **G1:** [G1-import-receipt.md](gates/G1-import-receipt.md) / [JSON](gates/G1-import-receipt.json):
  candidate PASS on `803d2ed1…`; all four bullets; `signed:false`, tree not
  frozen. Limits: thin second fixtures/no general-format, only freckle density
  active, `source_assets`/`canonical_units` absent.

### G2 — FAIL 2/4 (round-30 re-audit)

[G2-edit-receipt.md](gates/G2-edit-receipt.md) / [JSON](gates/G2-edit-receipt.json):
attempted 2026-12-21T15:42:54Z, recorded 15:57:00Z; snapshot
`607b762b…` (4,057 files / 0 missing / 722,257,928 B at 15:55:59Z), HEAD
`d73c360` plus uncommitted round-30 exposure; worktree not frozen. FAIL,
no signed:false candidate pass; G3 not attempted; prior receipts preserved.

- **G2-1 PASS:** cross-surface probe Studio rev0 → CLI rev1 → harness sees
  rev1 → open Studio stale apply/save get typed StaleRevision with no
  state/file mutation → fresh Studio reads rev1; ten G2 probe tests,
  independent opens and concurrent save one winner.
- **G2-4 PASS:** EditorCommand::InsertNode placement; program/document
  unchanged, scene undo/redo only, outside-folder/unpublished refused;
  Studio suite 39 passed.
- **G2-2 FAIL but moved further:** **21 variants**; round-27 “garment absent”
  is superseded (minimal validated set/clear now exists) — **only animation
  family has no command**. PASS surface exposure all21 (harness26 tools, CLI24,
  Studio21/21, harness17, Studio39), save/reopen (focused50), undo restores
  prior editable_digest, redo chain replayable, uncommitted preview no-leak.
  Remaining partial depth: source/import (only AttachCharacterDocument),
  anatomy/identity (body controls+Humanoit macro), look (whole ReplaceLook),
  groom (validated attach/clear only), garment (attachment receipt only —
  receipt has no layer order/seams/grading/fit/cloth params/sim/render
  binding), provenance/export (rights ledger only; no notice/consent,
  export policy or generic publish).
- **G2-3 FAIL (partial; unchanged from round27):** UnresolvedRefs and
  UnsupportedCapability at command level; DeterminismMismatch command-level
  via forged groom source pin; RightsViolation is a state-backed export gate
  but no export command refuses atomically; **TopologyMismatch and
  JobNotApproved remain helper-only**. Exact remaining: command owners for
  those two, export-command RightsViolation, and reject→unchanged→reopen
  tests; out-of-range remains BodyControlError/Validation.
- No G2 candidate pass; no G3–G8 receipt.

## Verified now (round-30 delta)

- **All 21 commands exposed on all surfaces:** Studio **21/21** (adds
  Set/ClearCharacterGarment and groom/set-clear UI), harness **26
  `super_persona_*` tools**, CLI **24 `program-*` subcommands**. Round-27
  state was 19/24/22; garment recovery made 21 core variants and round-30
  closes CLI/harness/Studio.
- **Garment family (round28/29 recovery; audit says attachment only):**
  `CharacterDocument.garments: BTreeMap<String,
  CharacterGarmentAttachment>`; each receipt pins garment id, portable
  relative `.glb`, SHA-256 and bytes. `validated_garment_attachment` reads
  bounded bytes (64 MiB), validates GLB2.0 single embedded buffer/BIN, no
  external image URIs, non-empty skins, skinned triangle POSITION/JOINTS_0/
  WEIGHTS_0+indices; `with_revised_garment_attachment`/removal validate id,
  64-entry cap, identity no-change, unknown-id error, key/id mismatch on
  read; `verify_garment_attachment` rechecks stored bytes/digest.
  `SetCharacterGarment{garment}` / `ClearCharacterGarment{garment_id}`
  require a document; invalid receipts reject atomically (request id not
  consumed); undo/redo, editable digest, save/reopen, stale/retry/replay
  tested (2 tests). **Limits:** attachment only — no layer order/seams/
  grading/fit/cloth params, no skin/simulate/render/Player binding; animation
  absent; audited round30 as a minimal attachment family only.
- **Round24/25/26/27 retained:** editable_digest excludes only top-level
  revision,parent_revision,edit_log; persistent program undo/redo with
  CAS/freshness; CharacterFacePose four named presets (263 weights);
  rights ledger validation/publish/set-clear + typed export gate; groom
  validated receipt and set/clear; prior all-19 surfaces and 21-command
  helper coverage. All remain under the latest G2 audit.
- **Round24 Studio macro preview / Hair LOD1:** macro preview persists
  29-control macro→MhrStaticModel18,439→GLB-order19,455→Clay/Skin768²
  (33 super_persona tests, env NPZ, rest-only); Hair LOD1 subdiv1 halves
  segments/memory near-losslessly, Studio-only; H06 stays opt-in.
- **Carried:** cloth round22 best35/121 fail/35flips; strain-only33; area-only
  no candidate; ANSUR refit median2.482,P904.270,statureP90.001 but A3 fails;
  v16 gates188/36/18.6; v18 iris opt-in; mhr_static69/69 rest parity9.537e-7m,
  .732ms, unwired. Release records only.

## Top remaining gates / latest priorities

1. **G0/G1 owner signatures.** **G2 round30 FAIL 2/4; no G3 attempt.** G2-2:
   add the **animation family** (only named absent family), retain all21
   exposure; deepen partial source/anatomy/look/groom/garment/provenance.
   G2-3: command-level TopologyMismatch and JobNotApproved owners, actual
   export-command RightsViolation refusal, atomically-tested
   reject→unchanged→reopen. Then re-audit G2; then G3–G8. Preserve
   G2-1/G2-4 evidence.
2. **Cloth generality:** round22 best35/121 fail/35flips; no adopted solver;
   no true gait clip; structural solver/contact work; no self-collision/layers/
   CCD/runtime sim; top material bake/UV.
3. **MHR/ANSUR body:** macro CLI + Studio macro preview wired; rest-only/no
   pose correctives/no body-controls agreement; ANSUR A3 fails; need
   correctives, landmark operators/wider data.
4. **Hair look-dev:** H06 opt-in; LOD1 compact Studio-only; no cards/physics/
   groom editor/broad styles/UE parity.
5. **Face/eye and coverage:** iris opt-in/procedural, no authored maps/parity;
   tone/HF/eyelid geometry; universal runtime, full command families, rights
   ledger, broad coverage.
6. **Release:** no G3–G8 receipt, no legal clearance.

## Stale claims still in other docs (not rewritten here)

- Round-27 audit text still says garment absent; round-30 re-audit supersedes
  it. The round-28 recovery doc still says the garment commands are core-only;
  round-30 exposes them on CLI/harness/Studio (24/26/21).
- Studio doc old line “no cross-process file freshness/lock check” is stale;
  round22 G2-1 added lock/CAS (revalidated round30).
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

See [super-persona-gap-audit.md](super-persona-gap-audit.md) for the evidence register.
