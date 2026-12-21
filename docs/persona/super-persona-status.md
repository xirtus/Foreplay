# Super Persona status

**Snapshot:** 2026-12-21 **14:25 CST**, round-36 status refresh (after the
round-35 G3 candidate PASS). [super-persona.md](super-persona.md) is the target
specification; [super-persona-gap-audit.md](super-persona-gap-audit.md) is the
gap register. Counts are reported evidence; this docs-only refresh did not
re-run suites. Gate receipts were not modified. “Verified” is component
evidence, not a signed gate.

## Bottom line

**G0, G1, G2 and G3 are candidate PASS, unsigned. G3 round-35 re-audit:
PASS 4/4 bullets, signed:false, snapshot `0b386904…`; owner signature is
required.** G2 remains candidate PASS 4/4, signed:false. **G4 is in progress**
(lead-reported; no G4 receipt or gate-log artifact appears in
`docs/persona/gates` at this snapshot). No G5–G8 receipt; no signed gate,
parity or release-clearance claim.

**G3 round-35 candidate PASS closes the round-34 G3-3 default-runtime gap:**
`cook_persona_pack_from_dna` auto-routes v2.8 DNA to
`cook_persona_pack_from_dna_v28`; FPPERS01 v3 carries optional `dna_v28`;
`PersonaResidentSlot::from_pack` → `try_from_pack` auto-attaches `DnaV28Rig`;
`update_resident` uses `DnaV28Rig::evaluate_for_tier` for DNA packs and legacy
only for no-DNA packs; invalid embedded DNA returns Err (no silent legacy
downgrade). Studio adds the opt-in DNA 2.8 preview checkbox (default false).

## G3 round-35 candidate PASS receipt

[G3-rig-receipt.md](gates/G3-rig-receipt.md) / [JSON](gates/G3-rig-receipt.json):
**PASS (candidate), signed:false — all four bullets PASS.** G3-1 PASS,
G3-2 PASS, G3-3 PASS, G3-4 PASS. Attempted 2026-12-21T19:21:15Z; recorded
20:19:00Z. Snapshot `0b386904…` at 20:15:59Z (4,621 files / 0 missing /
805,649,787 B); HEAD `4ebd99e8…` (clean tree at commit); not frozen. Owner
signature still required; no G4 claim in the receipt. Previous:
[round34](gates/G3-rig-receipt-round34.md) (3 PASS / 1 FAIL).

### What changed in round 35

- **Default Player path:** `cook_persona_pack_from_dna` now detects a v2.8 DNA
  stream and delegates to `cook_persona_pack_from_dna_v28`; FPPERS01 v3
  carries optional canonical `dna_v28` (v2 packs still read with None, 64 MiB
  cap, `with_dna_v28`). `from_pack` → `try_from_pack` reads `pack.dna_v28` and
  calls `attach_dna_v28`; invalid embedded payload returns Err (no silent
  legacy downgrade). `update_resident` routes `Some(rig)` through
  `DnaV28Rig::evaluate_for_tier`; only no-DNA packs use legacy
  `pack.rig_solver.evaluate_into`.
- **Studio:** `dna_v28_preview` production module + opt-in
  `super_persona_dna_v28_preview` checkbox (default false) loads MC Tina DNA
  2.8 into `DnaV28Character`, evaluate/skin, LOD0 layout + existing wgpu Clay
  path. Additional production consumer, not default path.
- New test `cooked_v28_pack_auto_attaches_dna_default_and_survives_restart`:
  cook→auto-attach→update_resident equals DnaV28Rig→FPPERS v3 reopen
  re-attaches→corrupt DNA returns Err not legacy fallback. Player
  `persona_runtime` **9 passed**; assets `persona_pack` **5 passed**; Studio
  `dna_v28_preview` filter **5 passed** (4 module + 1 checkbox test).

### G3 bullets

- **G3-1 PASS:** Face LOD0 33,845 vertices/9 meshes: direct OpenRigLogic oracle
  neutral/blink/jaw-open 4.76837158203125e-7 m, smile 5.9604644775390625e-7 m.
  Body LOD0: 30,455 vertices/91,365 floats, max abs
  4.76837158203125e-7 m, 42,884 differing floats, tolerance ≤1.0e-6 m (one
  neutral body full-mesh case; oracle face presets give same body input).
  Body evaluator stats pass (3,078 joints, nonzero1232, named29/39, RBF
  prefix<5e-5). **Non-envelope caveat recorded:** deterministic raw body gives
  joint max0.013106346130371094 and skinned max0.09169268608093262 m vs oracle
  (upstream RBF FMA contraction; documented3.05e-5 joint with upstream RBF).
- **G3-2 PASS:** direct DnaV28Character evaluate/skin equals direct evaluator/
  skin; dirty ECS equals direct; clean sentinel untouched; out-of-range tier
  keeps old output and dirty flag (36 dna_v28 library tests, round34 unchanged).
- **G3-3 PASS:** main Player production consumer (cook→v3 pack→auto-attach→
  update_resident) and Studio opt-in consumer exist; six Euler orders and
  blend-shape copy pass; ML explicit (`ML layers are not evaluated`, refs
  ml_controls0). **Residual scope:** legacy 263→808 fallback remains for
  no-DNA packs (labelled); synthetic/most current packs have dna_v28=None until
  cooked from v2.8 or `with_dna_v28` — labelled fallback, not a v2.8 path.
- **G3-4 PASS (unchanged):** MHR starter neutral1.091e-6 m, pose4.773e-6 m,
  three morphs; 18,439→19,455 verts/36,874 tris/126 joints; raw+receipt SHA and
  reopened position/index digests identical; pose_correctives=false. Legacy
  rig_eval 6 tests pass separately.

**Round-35 verification:** Player `--lib persona_runtime` **9 passed**;
assets `--lib persona_pack` **5 passed**; Studio `--lib dna_v28_preview`
**5 passed** (4 module+1 checkbox). No full all-targets run. Candidate is
unsigned; no legal clearance; no G4 claim in the receipt. Inventory/digest:
[G3-r35-inventory.txt](gates/logs/G3-r35-inventory.txt),
[G3-r35-tree-digest.txt](gates/logs/G3-r35-tree-digest.txt).

## Evidence and test counts (reported round 36)

| Check | Result | Scope |
| --- | ---: | --- |
| G3 round35 | **candidate PASS 4/4, signed:false** | G3-1,G3-2,G3-3,G3-4 PASS |
| G3 round35 Player runtime | **9 passed, 0 failed** | `foreplay-player --lib persona_runtime` |
| G3 round35 assets | **5 passed, 0 failed** | `foreplay-assets --lib persona_pack` |
| G3 round35 Studio preview | **5 passed, 0 failed** | `foreplay-editor --lib dna_v28_preview` (4+1) |
| G3 round35 snapshot | `0b386904…` at20:15:59Z | 4,621 files/0 missing/805,649,787 B; HEAD4ebd99e8 clean at commit |
| G2 round32 | **candidate PASS 4/4, signed:false** | snapshot232bcd89…; focused56,Studio41,harness20 |
| G2 exposure | CLI28 / harness30 tools / Studio25/25 | all25 commands |
| last full super-persona all-targets | **83 passed, 0 failed, 1 ignored** | round25; no full run round32+ |
| round34 G3 other tests | dna_v28 36, rig_eval6, mhr_static_parity2, mhpkg_mc_tina_reference1, native starter1, identity3, static_document_cli1 | no full all-targets |
| G4 | **in progress (lead-reported)** | no G4 receipt/log artifact in docs/persona/gates at snapshot |

The one ignored super-persona test is fixture-gated Humanoit handoff. No full
all-targets run round35. G0 snapshot counts remain persona all-targets
274/0/7 (library252/7), super62/1, assets86, licence-boundary1, Python
rights18.

## Gate state

- **G0/G1:** candidate PASS, unsigned (`17eeb21f…`, `803d2ed1…`).
- **G2:** candidate PASS 4/4, signed:false (round32, `232bcd89…`).
- **G3:** **candidate PASS 4/4, signed:false** (round35, `0b386904…`).
- **G4:** in progress (lead-reported; no G4 receipt/log artifact seen yet).
- **G5–G8:** no receipt. No G5–G8 claim; no signed gate or release clearance.

## Top remaining gates / latest priorities

1. **G4 in progress:** the look/material compiler gate is next. No G4 receipt
   or gate log artifact is present yet. Continue there only on its own
   evidence; owner signatures for G0/G1/G2/G3 remain required.
2. **Residual G3 scope:** default v2.8 consumption covers v2.8 packs; no-DNA
   packs stay on labelled legacy263→808 (synthetic/most current packs None
   until cooked from v2.8 or with_dna_v28). Keep legacy labelled and preserve
   G3 evidence.
3. **Deeper capabilities beyond G2 minimal standard:** source/import plans;
   anatomy measurements/locks/regional sculpt/asymmetry/blend; look layers;
   groom editing; garment layer/seams/grading/fit/cloth simulation; animation
   retarget/face curves/playback; notice/export policy/generic publish.
4. **Cloth generality / MHR-ANSUR / hair / face:** cloth round22 best35/121
   fail/35flips, no adopted solver; macro preview rest-only/no correctives;
   ANSUR A3 fails; H06 opt-in; LOD1 Studio-only; iris opt-in/procedural; no
   authored maps/parity.
5. **Release:** no G5–G8 receipt; no legal clearance.

## Stale claims still in other docs (not rewritten here)

- Pre-round35 G3 text says round34 FAIL3/4 or default runtime legacy; the
  round35 candidate PASS receipt supersedes it, with G3-1..G3-4 all PASS.
  Round34 snapshot numbers (`5cf1dc58…`) and old round33 material are
  historical only.
- Studio doc old line “no cross-process file freshness/lock check” is stale;
  round22 G2-1 added lock/CAS (revalidated round32).
- [body-controls.md](body-controls.md) etc stale program-integration wording;
  [player-body-controls.md](player-body-controls.md) old limits; see prior
  snapshot notes.

See [super-persona-gap-audit.md](super-persona-gap-audit.md) for the evidence register.

## Round 37 — G4-1 typed runtime look document (uncommitted, not audited)

`crates/foreplay-persona/src/runtime_look.rs` (new module) adds
`MhpkgLookSpec::to_runtime_look() -> RuntimeLookDocument`: typed layers
(`RuntimeLookLayer` with `RuntimeLookValue` scalars/ints/bools/text/colors,
plus masks), 13 texture roles (8 requested-resolution + 5 MC Tina explicit
overrides), and a lossless active report. MC Tina fixture: **359 authored leaf
fields → 158 active / 201 inactive-context**, **26 layers**, **11 families**
(skin 9, nails 8, freckles 5, accents 24, makeup 21, eye iris 30, pupil 4,
cornea 6, sclera 14, eyelashes 8, teeth 16 = 145 layer fields + 13 texture-role
fields), `tears` and `wetness` reported unavailable (no authored field; no
default invented). The old `to_skin_complexion_params` freckle-only shortcut
remains compatibility-only and is not called. Tests:
`cargo test -p foreplay-persona --lib runtime_look` → **2 passed, 0 failed**
(270 filtered). Data/document layer only — no shader/render consumer is wired
by this change; no G4/G4-1 claim; [G4-look-receipt.md](gates/G4-look-receipt.md)
still says FAIL. See [research/g4-1-runtime-look.md](research/g4-1-runtime-look.md).

