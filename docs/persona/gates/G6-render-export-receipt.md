# G6 — Render / export — round 45 audit receipt

- **Spec:** [super-persona.md §5 G6](../super-persona.md#g6--render--export).
- **Attempted:** 2026-12-22T04:02:42Z; recorded 04:16:00Z.
- **Result:** **FAIL — 0 PASS / 4 FAIL (partial evidence only).** No candidate; no G7.
- **Snapshot:** HEAD `1237d72ef806827ca8da584178144ac4ae514ca7`
  ("Round 44: G5-2 hole metric negative; pose27 LOD; seam .36 boundary"),
  clean-tree digest
  `017b756721dabbf804b68a2fb3e280fb07e55b0c5760e62a047444a2d6ed4cd5`
  at 04:07:28Z (5,074 files / 900,604,234 B). Twenty unrelated dirty files
  excluded. Receipt: [G6-render-export-receipt.json](G6-render-export-receipt.json).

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

## G6-4 — FAIL: not-matched list not re-audited

`docs/persona/mhpkg-visual-board.md` "Not matched / not claimed" block
(around line 1241) is unchanged and no round-45 re-audit list exists. It still
carries open limitations: raw bind-pose geometry; clay/textured-with-placeholder
SRMF; teeth/eyes clay or no iris/sclera/teeth textures; guide-only groom (no
followers/cards/physics); no body/corneal/dental occlusion; no `.mhpkg`
direct-render claim.

**Smallest gap:** re-audit the not-matched list line by line and mark each
item closed or explicitly accepted limitation in the G6 receipt before any
final claim.

## Limits

Focused export test was attempted but blocked behind a shared cargo build lock
(>5 min) and cancelled; no round-45 test result from that attempt. Evidence is
checked-in code/docs/tests review; no heavy render/export suite re-run.
Digest: [G6-render-export-r45-tree-digest.txt](logs/G6-render-export-r45-tree-digest.txt).
