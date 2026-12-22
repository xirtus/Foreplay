# G6 — Render / export — round 48 re-audit receipt

- **Spec:** [super-persona.md §5 G6](../super-persona.md#g6--render--export).
- **Attempted:** 2026-12-22T05:26:20Z; recorded 05:39:00Z.
- **Result:** **G6 still FAIL — 2 PASS / 2 FAIL.** G6-3 PASS, G6-4 PASS; G6-1 FAIL, G6-2 FAIL. No candidate; no G7.
- **Snapshot:** HEAD `a1903e9614a620536163380d72dd19a9006b418f` plus 23
  dirty files (worktree digest
  `bdb2a1551fc3d9f77c97087c84996352af3ad00badf8373919e584e729f44121` at
  05:38:48Z, 5,194 files / 931,417,518 B). Includes uncommitted round-48 G6-2
  follow-up (dependency fix, cooked FPPERS01 pack, material digest).
  Prior: [round 47](G6-render-export-receipt-round47.md).

## G6-1 — FAIL

Round47 added profile and studio-view (three-quarter-like) **hair-only** LOD
captures; still not a complete assembled-character fixed-rig matrix
(head+body+eyes+teeth+groom+outfit+material) at front/three-quarter/profile ×
neutral/blink/jaw/turn with truthful per-channel/texture/groom/cloth readout.
G4-4 and G5 remain FAIL. **Smallest gap:** render that complete 3-view ×
4-state matrix with explicit resolved/partial readout.

## G6-2 — FAIL (ledger + cooked-pack/material-digest moved, byte proof still absent)

Round47 added a deterministic **2,009-digest whole-file reference-byte deny
ledger** (370,787 B, sha `0dda6770…`) that audits export staging and load,
rejects exact whole-file matches/symlinks/traversal, and records its digest.
Round47 reference_bytes tests pass **6/6** after an uncommitted dependency fix.

The uncommitted round48 follow-up adds `foreplay-assets` and:
cooked FPPERS01 packs for face+body with metadata `PersonaCookedPack`
provenance check, plus a material digest over runtime-look/preview/final 9+11
texture keys. `export_package` tests pass **3/3** including
`round48_export_material_digest_and_cooked_fppers01_fresh_load`.

**Still FAIL:** the test asserts **`byte_level_zero_ue_eula_verified=false`**.
The deny ledger only matches whole-file SHA-256; it cannot detect re-encoded,
resampled, combined or derived reference content and the report explicitly says
it is not proof of zero UE/reference content or a legal clearance. Therefore
the zero-UE-EULA/reference-byte requirement is not established.

**Smallest gap:** add provenance evidence that covers reference-derived/partial
bytes (not only exact whole-file hashes), resolve
`byte_level_zero_ue_eula_verified=false`, and obtain owner/legal acceptance of
the ledger scope.

## G6-3 — PASS (retained, now also after ledger/cooked-pack update)

Round46 export package + fresh-process roundtrip passed; round48 export_package
3 tests pass after the dependency fix (includes round46 2 + round48 cooked
pack/material digest fresh load). Source fixture tree deleted, child process
loads package only; same revision/canonical/editable/evaluation digests,
counts and capabilities; tamper/rights/path escape/missing sidecar rejected.
Caveat: evaluated digest is from stored evaluation summary, not a fresh
DnaV28Evaluator run.

## G6-4 — PASS (retained)

[G6-not-matched-reaudit.md](G6-not-matched-reaudit.md) classifies all 15 rows
from the old `mhpkg-visual-board.md` not-matched block: 4 CLOSED, 11 explicit
ACCEPTED LIMITATION, 0 unclassified. No final G6 claim.

## Verification / limits

Committed HEAD `a1903e96` alone fails to compile super-persona tests
(unresolved `foreplay_assets`); the uncommitted round48 follow-up fixes this.
After it: `reference_bytes` **6 passed**; `export_package` **3 passed**.
No G6-1 renders rerun; round47 hair-only profile/studio evidence only.
Digital snapshot is dirty and includes unrelated concurrent files.
Digest: [G6-render-export-r48-tree-digest.txt](logs/G6-render-export-r48-tree-digest.txt).
