# G7 — Scene / Player / Agent — round 59 re-audit receipt

- **Spec:** [super-persona.md §5 G7](../super-persona.md#g7--scene--player--agent).
- **Attempted:** 2026-12-22T08:59:06Z; recorded 09:05:00Z.
- **Result:** **G7 candidate PASS — 4 PASS / 0 FAIL, unsigned.** Gate-level candidate only; see gate-order note below. No G8.
- **Snapshot:** HEAD `7bd19e50bf86e0abec7fd88318fe0997f96b2a22`
  ("Round 59: G7-2 smooth ladder passes predeclared Player contract"),
  clean-tree digest
  `42fd8371480bb990924b92ec85c93cfa5b7a1f8e6279ff3af712dd8b1dd76d4f`
  at 09:01:11Z (5,438 files / 944,989,415 B). Six unrelated dirty files
  excluded. Prior: [round 57](G7-scene-player-agent-receipt-round57.md).

## G7-1 — PASS (unchanged)

Studio placement via real `ForeplayEditorApp::execute_command`; scene
save/reopen; RemoveNode+undo exact; exact document digest/revision1/control
state; NearLod1 preserved through generic Player load.

## G7-2 — PASS (round59 predeclared contract, L2)

[G7-2-tolerance-contract-round59.json](G7-2-tolerance-contract-round59.json):
thresholds **identical to round57** — silhouette IoU≥0.99, gap bbox≤2×2,
interior hole≤0.05 % character mask, outside-hair/LOD Δ≤8/255, boundary-pop
cluster bbox≤2×2, 1 px AA band. Only the budget ladder is superseded after
round58's boundary-pop failure; L1/L2/L3 candidates and "first all-pass"
decision rule were committed before round59 captures.

- **L1** 68005/66005/64005/62005 failed only 6 m pop 3×4 (area 6).
- **L2** **68005/67005/66005/65005 PASSES all three boundaries** (19 captures per candidate; actual Player `unified_scene_input`, 1280×720, FOV60, hardware **Apple M5 Metal**, all `used_hardware_gpu=true`, 13 distances incl 5.9/6.0/6.1, 17.9/18.0/18.1, 44.9/45.0/45.1 plus 3 previous-tier and 3 groomless baselines).
  - 6 m Hero→Near: IoU **0.999769**, symdiff 1 px, gap 0, hole 1 px (**0.0231 %**), pop **1×2**, outside-hair Δ **1**.
  - 18 m Near→Crowd: IoU **1.0**, symdiff 0, gap 0, hole 0, pop **1×1**, Δ **0**.
  - 45 m Crowd→Impostor: IoU **1.0**, symdiff 0, gap 0, hole 0, pop **0**, Δ **0**.
- All three ascending/descending tier assignments match actual thresholds; state in every capture: rev0, source_skins2, source_clips3, controls {}, no body control, cloth playback covered by the retained round51 preservation test.
- Real LOD delta: groom budgets 68005→67005→66005→65005; triangles 12,328,232→12,148,976→11,969,860→11,790,576 (1,000 curves/tier). Shared body/skin/cloth draws allowed and explicitly invariant; no alternate mesh required.
- Boundary pop measured same-distance tier-switch (isolates LOD change); 0.1 m camera-step perspective change reported only descriptively, not as tier pop.

**G7-2 PASS.** Residual: small groom-only LOD, no alternate body/cloth LOD; capture receipt metadata says round58/contract-round57 while metrics references round59 (thresholds identical; validated against round59 contract). Contract+probes are in one commit, so ordering rests on committed contract/commit note.

## G7-3 — PASS (unchanged)

SuperPersona OSC loopback endpoint using shared selection token/CAS for
set_title/undo; stale/old-token rejects; Studio-visible undo proof; MCP 36
tools; default selection target; staged export package.

## G7-4 — PASS (unchanged)

Provider capability grant/revoke enforced before transport; fresh-process
mid-job restart blocks duplicate cost, logs no token; 14 provider_http tests
reported.

## Gate-order note (re-read)

The spec does **not** say an individual gate candidate is forbidden while a
prior gate is open; G0–G3 candidate passes already exist with G4–G6 open. So
G7 may be a **gate-level candidate PASS (unsigned)**. But §8: a program/release
candidate exists only when **G0–G7 pass**, and **G8 runs only after G0–G7
pass**. G6 is still round49 FAIL 2/4 (G4 3/4, G5 1/3 too), so this is NOT an
overall release candidate and **no G8 attempt**. No signed gate.

Digest: [G7-scene-player-agent-r59-tree-digest.txt](logs/G7-scene-player-agent-r59-tree-digest.txt).
