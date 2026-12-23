# G6 — Render / export — round 47 audit receipt

- **Spec:** [super-persona.md §5 G6](../super-persona.md#g6--render--export).
- **Attempted:** 2026-12-22T05:07:24Z; recorded 05:15:00Z.
- **Result:** **G6 still FAIL — 2 PASS / 2 FAIL.** G6-3 PASS, G6-4 PASS; G6-1 FAIL, G6-2 FAIL. No candidate; no G7.
- **Snapshot:** HEAD `9b986d02043257709e65ce00a84692617a9b29ed`, clean-tree digest `1cec84a55b1a0f8af73a340e938414a042a2bd91017642dc01490f9bb9cf7d1f` at 05:09:01Z (5,169 files / 905,198,125 B). Seven unrelated dirty files excluded. Receipt: [G6-render-export-receipt.json](G6-render-export-receipt.json).
- **G6-4 source table:** [G6-not-matched-reaudit.md](G6-not-matched-reaudit.md)

## G6-1 — FAIL: no complete fixed-rig board matrix or truthful readout

Partial boards exist in [mhpkg-visual-board.md](../mhpkg-visual-board.md):
clay/textured head portraits, neutral full-character assembly, guide-only and
all-MessyWavy follower diagnostics, textured head/body diagnostics,
eye-refinement, and the G5 full-follower clay boards. There is **no single
fixed camera/light rig** matrix of the complete assembled character
(head+body+eyes+teeth+groom+outfit+material) at **front, three-quarter and
profile × neutral/blink/jaw/turn** with a truthful surface readout for every
channel/texture/groom/cloth. G4-4 is still FAIL and G5 is only 1/3; earlier
boards say clay-only / missing textures / partial groom. Fallbacks are
documented but the required final readout/matrix is absent.

**Smallest gap:** render the fixed-rig 3-view × 4-state matrix for one complete
assembled character with a per-channel/texture/groom/cloth readout; mark
unresolved/partial and do not call it final until resolved.

## G6-2 — FAIL (self-contained package load works; native provenance/material digest still missing)

Round-46 `export_revision_package` writes a self-contained directory package
(manifest + saved project + CharacterDocument + source GLB + groom/garment
sidecars) and a package-only loader. Partially moved: the tests delete the
original fixture source tree and a fresh child process loads the package only.
But this is **not a PersonaCookedPack/FPPERS01 native cook** (no cook from DNA,
no FPPERS01 bytes) and there is **no zero-UE-EULA/reference-byte audit** and
**no material digest** in the manifest/package (only the evaluation summary
and geometry digest). The round-46 report itself lists these limits.
`PersonaCookedPack` metadata provenance check remains separate/unproven for
this export. G6-2 therefore remains FAIL.

**Smallest gap:** add `PersonaCookedPack` provenance or produce a real FPPERS01
pack from the saved revision with byte-level zero-UE-EULA/reference audit,
plus a material digest comparison.

## G6-3 — PASS (export → fresh-import evaluated summary parity)

New `crates/super-persona/src/export_package.rs` + `tests/export_package.rs`
(**2 tests passed**, 05:08Z): export a saved revision; **delete the complete
source fixture tree**; spawn a fresh child process with only the package path;
`load_revision_package` returns the same revision, canonical_digest,
editable_digest, `evaluated_digest`, exact evaluation counts/capabilities,
cleared asset ids and file roles. Loader re-verifies manifest/file hashes,
evaluation summary, rights gate and package-local source/groom/garment refs.
Tampered source byte, evaluation digest, changed rights policy, `../escape`
path entry and missing groom sidecar are all rejected. **Caveat:** the
`evaluated_digest` is the digest of the stored evaluation summary
(counts/geometry fingerprint/capabilities), not a new DnaV28Evaluator run.

**Smallest gap:** none for G6-3.

## G6-4 — PASS (line-by-line re-audit complete; no G6 final claim)

[G6-not-matched-reaudit.md](G6-not-matched-reaudit.md) re-audits every claim in
the [mhpkg-visual-board.md](../mhpkg-visual-board.md) lines 1241–1265 block
(original commit `1ef2b16ea`, 2026-12-21 06:56 CST): **15 rows — 4 CLOSED, 11
explicit ACCEPTED LIMITATION, 0 unclassified**. CLOSED: raw bind-pose geometry
(superseded by G3 pass), no body (full-body boards now), guide-only groom
(G5-1 full-follower PASS), no authored colour (round-8 tint mapping). Accepted
limitations (carried, not waived): clay-only material/SRMF placeholder,
teeth/eyes texture gaps, no eye optics/occlusion, no cards/physics/textures,
Messy seat, library tile provenance, all-parts overlap, no direct `.mhpkg`
render, shape differences, optional missing content.

**Root cause:** the list was written before G3/G4/G5 evidence and never
re-audited. This closes the G6-4 recordkeeping requirement only; **G4-4 and
G5-2/G5-3/G5-4 remain FAIL, and G6-1/G6-2/G6-3 remain FAIL.** No final G6 claim.

## Limits

Focused export test was attempted but blocked behind a shared cargo build lock
(>5 min) and cancelled; no round-45 test result from that attempt. Evidence is
checked-in code/docs/tests review; no heavy render/export suite re-run.
Digest: [G6-render-export-r47-tree-digest.txt](logs/G6-render-export-r47-tree-digest.txt).
