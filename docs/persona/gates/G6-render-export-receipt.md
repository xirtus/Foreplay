# G6 — Render / export — round 49 re-audit receipt

- **Spec:** [super-persona.md §5 G6](../super-persona.md#g6--render--export).
- **Attempted:** 2026-12-22T05:52:04Z; recorded 05:56:00Z.
- **Result:** **G6 still FAIL — 2 PASS / 2 FAIL.** G6-3 PASS, G6-4 PASS; G6-1 FAIL, G6-2 FAIL. No candidate; no G7.
- **Snapshot:** HEAD `363617bcbe5fbe235c6cc7414d8c659b7136fc1d`
  ("Round 48: G6-2 material digest and FPPERS01 cooked provenance; wardrobe clip pose LOD"),
  clean-tree digest `9bb5466090c5dcf79c8fbdd98e4e8b2de70d438ae3ddd839e1dad428317a5813`
  at 05:52:59Z (5,216 files / 932,341,911 B). Two unrelated dirty files
  excluded. Prior: [round 48](G6-render-export-receipt-round48.md).

## G6-1 — FAIL

Round47 added profile/studio-view hair-only LOD captures and round48 adds
wardrobe clip-pose LOD metrics (g5-4). Still **no single fixed camera/light rig
matrix** of the complete assembled character (head+body+eyes+teeth+groom+
outfit+material) at **front/three-quarter/profile × neutral/blink/jaw/turn**
with a truthful per-channel/texture/groom/cloth readout. G4-4 and G5 remain
FAIL. **Smallest gap:** render the fixed-rig 3-view × 4-state matrix with
resolved/partial readout.

## G6-2 — FAIL (material digest + native FPPERS01 provenance added; byte proof still explicit false)

Round48 adds a real **evaluated logical material digest**: sub-digests for
`MhpkgLookSpec`, `RuntimeLookDocument`, preview params, preview summary and
G4-3 texture-key resolution; counts 26 layers / 13 texture roles / 158 active /
201 inactive / 9 face + 11 body keys / 5 explicit overrides / 15 high-res /
1 unsupported. It also adds `export_revision_package_with_cook`: SHA-checked
DNA inputs → existing `cook_persona_pack_from_dna_v28` → **native FPPERS01**
face/body packs, with per-pack SHA/bytes/format/identity/counts/DNA source
hash. The loader verifies the pack, re-cooks from embedded DNA and requires
byte-identical output, and re-checks metadata provenance.

**Still FAIL — explicit flags:** `metadata_provenance_check_passed=true`,
`pack_metadata_clean_room_verified=true`, `pack_metadata_zero_ue_eula=true`
(the existing metadata-token check), **but
`manifest.cooked.byte_level_zero_ue_eula_verified` is always false** and the
loader rejects a manifest that sets it true. Round47's whole-file SHA-256
deny ledger only catches exact reference files; it cannot detect re-encoded,
resampled, combined or derived content. The round-48 report explicitly states
this is **not an independent byte-level zero-UE-EULA proof or legal
clearance**. The zero-UE-EULA/reference-byte requirement remains unmet.

**Smallest gap:** replace the admitted non-proof with independent provenance
evidence covering derived/re-encoded reference bytes, resolve the always-false
`byte_level_zero_ue_eula_verified` flag, and record owner/legal acceptance of
the ledger scope.

## G6-3 / G6-4 — PASS (retained)

G6-3: export → fresh-process load evaluated-summary equality (2 tests + round48
cooked roundtrip; source tree deleted, tamper/path/missing sidecar rejected).
Evaluated digest is from stored evaluation summary, not a fresh evaluator run.
G6-4: all 15 not-matched rows classified (4 CLOSED, 11 accepted limitations)
in [G6-not-matched-reaudit.md](G6-not-matched-reaudit.md). No final G6 claim.

## Limits

Round49 evidence is docs/tests review of commit `363617bc`; no G6-1 render
rerun. Round48 export_package 3 tests passed in the round48 worktree run.
Digest: [G6-render-export-r49-tree-digest.txt](logs/G6-render-export-r49-tree-digest.txt).
