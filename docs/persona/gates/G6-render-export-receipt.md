# G6 — Render / export — round 74 re-audit receipt

- **Spec:** [super-persona.md §5 G6](../super-persona.md#g6--render--export).
- **Attempted:** 2026-12-22T11:35:10Z; recorded 11:45:00Z.
- **Result:** **G6 still FAIL — 2 PASS / 2 FAIL.** G6-3 PASS, G6-4 PASS; G6-1 FAIL, G6-2 FAIL. No G6 candidate; G7 is a separate round-59 candidate PASS.
- **Snapshot:** HEAD `da4469d04ce23e82ed78b60baaa909079d1f9d7a`
  ("Round 73: all cross widths worsen front holes; full XPBD state persisted/re-injected on reopen"),
  clean-tree digest
  `09a8eb88037a5d2dc9d65ea318235d1ca8715b0d335bece4b20df90d0ebe82aa`
  at 11:39:27Z (5,602 files / 960,122,065 B). Prior:
  [round 49](G6-render-export-receipt-round49.md).

## G6-1 — FAIL (truthful matrix/readout now exists, but it is explicitly PARTIAL)

The round-49 [g6-1-PARTIAL-matrix-board.png](../../../port_mounts/persona-g6-1-matrix-round49/g6-1-PARTIAL-matrix-board.png)
is 1536×2048, sha `28e54db3…`: 12×512² cells, rows neutral/blink/jaw/turn,
columns front/studio (18° yaw/4° pitch)/profile. It is a **head-focused
preview** (captured with the `head` option), not a full-body/outfit view.
[g6-1-surface-readout.md](../research/g6-1-surface-readout.md) is now the
truthful declaration-level readout; it says **G6-1 still FAIL**:

- 8 materials / 12 textures / 12 images, 7 head primitives;
  **`teeth_lod0_mesh` and `cartilage_lod0_mesh` have no material assignment**
  → fallback preview material.
- head/skin and body: baseColor only; no normal/MR/AO/emissive texture
  (metal 0, roughness .65 constant). Eye left/right baseColor only, constant
  roughness .22; eyeshell no normal; top has baseColorFactor only (no
  baseColorTexture); shorts partial; no occlusion/emissive on any material.
- Groom is a separate authored pipeline; no texture-channel audit. G4-4 is
  still FAIL: **round55 local-authored DCC eye maps (v55) cover basecolour
  plus approximate normal only**, not eye SRMF/teeth SRMF/face SRMF/Scatter/
  micro masks; those local-only maps are not in this older round49 board.
- No cloth simulation/stability/intersection receipt (G5-3/G5-4 fail), no
  independent fixed-rig light validation, and only the Studio 18°/4° view
  (no separately accepted 45° three-quarter). The readout states partial/
  unresolved explicitly — exactly what disqualifies a “final” board.

**Smallest remaining:** produce a post-v55 full-assembled fixed-rig 3-view ×
4-state board with material assignment for teeth/cartilage and a complete
per-channel readout (SRMF/normal/Scatter/micro masks), current lighting, and
close G4-4/G5 blockers. Do not call the partial board final.

## G6-2 — FAIL (unchanged byte-provenance gap; new local materials not portable)

No export/provenance change since round 49. `manifest.cooked.byte_level_zero_ue_eula_verified`
is still always false and the loader rejects true; metadata flags
(`metadata_provenance_check_passed`, `pack_metadata_clean_room_verified`,
`pack_metadata_zero_ue_eula`) are metadata-token checks only. Round47's whole-
file SHA deny ledger catches only exact files, not re-encoded/derived bytes;
the report explicitly denies independent zero-UE-EULA/legal proof. Round55
DCC eye maps are licensed local-only and not in the portable package;
round48's logical material digest covers look/preview/9+11 keys, not those
DCC pixels or G5 card atlas/XPBD state. Round62–73 card/physics receipts add
document fields but `export_package` has no card embedding. **G6-2 FAIL.**

**Smallest remaining:** auditable provenance for derived/re-encoded bytes
and an explicit resolved zero-UE-EULA/legal status; do not ship the local-only
DCC maps or card assets without that.

## G6-3 — PASS (retained; export_package tests rerun)

Ran `cargo test --offline --locked -q -p super-persona --test export_package`
at round74: **3 passed; 0 failed** (110.30 s). Round46/48 evidence of
export→fresh-process evaluated-summary equality, source-tree deletion and
tamper/rights/path/sidecar rejection remains. Caveat: tests do not cover new
G5 derived card geometry/atlas; export_package has no card support.

## G6-4 — PASS (retained)

[G6-not-matched-reaudit.md](G6-not-matched-reaudit.md): all 15 old not-matched
rows classified, 4 CLOSED, 11 explicit ACCEPTED LIMITATION, 0 unclassified.
Bookkeeping pass only; G6-1 still fails and no new not-matched list was added.

## Limits

Round74 evidence is checked docs/probe; viewed the 1536×2048 board and
confirmed it is bust/head-focused rather than full-body. G6-1 was not
re-rendered. G6-3 test run passed; G6-4 retained. G7 remains a separate
round59 candidate PASS 4/4. No G6 candidate; no signed gate.
Digest: [G6-render-export-r74-tree-digest.txt](logs/G6-render-export-r74-tree-digest.txt).
