# G6 — Render / export — round 46 audit receipt

- **Spec:** [super-persona.md §5 G6](../super-persona.md#g6--render--export).
- **Attempted:** 2026-12-22T04:31:50Z; recorded 04:40:00Z.
- **Result:** **G6 still FAIL — 1 PASS / 3 FAIL.** G6-4 PASS (line-by-line re-audit); G6-1, G6-2, G6-3 FAIL. No candidate; no G7.
- **Snapshot:** HEAD `9881e8d3f6371ff88b81dd490902a03c5d8b0847`
  ("Round 45: G6 audit 0/4; hair geometry coverage and clip-pose evaluator"),
  clean-tree digest
  `a50458d11726af5cb9c918a7a6cce463a52a21835070b78baa6bd8a9544d13b2`
  at 04:35:52Z (5,137 files / 902,715,046 B). Receipt: [G6-render-export-receipt.json](G6-render-export-receipt.json).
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

## G6-2 — FAIL: export is an in-memory receipt, not a self-contained package

`crates/super-persona/src/program.rs` `export_character_document` returns only
`SuperPersonaExportReceipt { revision, canonical_digest, asset_ids }` after
the rights gate; tests assert pure/no-byte-side-effect. No exporter materializes
a package. The `g1_import_probe` fresh-process test only reopens a saved
project JSON and reserializes it; it is not a source-tree-free exported
package. `PersonaCookedPack::verify_zero_ue_eula_provenance` validates
metadata/tokens (clean_room_verified/zero_ue_eula flags, license strings,
64-hex digest, forbidden names), not a byte-level zero-UE-EULA/reference-byte
proof.

**Smallest gap:** implement a real export from a saved revision to a
self-contained package; reopen in a new empty process with the source tree
unavailable and compare geometry/evaluation/material digests; add byte-level
reference-content audit and pack provenance.

## G6-3 — FAIL: no export→fresh-import evaluated parity roundtrip

No test compares export→fresh-import evaluated hash, counts and capability
report. Existing `CharacterDocument::copy_history_to` /
`resolve_scene_reference` relocation tests prove local document sidecars are
hash-pinned and refuse missing/tampered files, but they are document-folder
relocations, not a complete export package roundtrip, and they do not compare
evaluated hash/count/capability. There is also no full external-reference
embedding/rejection proof for a distributable package.

**Smallest gap:** add export→fresh-import roundtrip asserting equal evaluated
hash, counts and capability report (and embedding/rejection of every external
reference).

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
Digest: [G6-render-export-r46-tree-digest.txt](logs/G6-render-export-r46-tree-digest.txt).
