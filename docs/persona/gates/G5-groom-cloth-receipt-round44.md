# G5 — Groom / garment / cloth / material — round 44 re-audit receipt

- **Spec:** [super-persona.md §5 G5](../super-persona.md#g5--groom--garment--cloth--material).
- **Attempted:** 2026-12-22T03:31:42Z; recorded 03:35:00Z.
- **Result:** **G5 still FAIL — 1 PASS / 3 FAIL.** G5-1 PASS; G5-2, G5-3,
  G5-4 FAIL. No candidate; no G6.
- **Snapshot:** HEAD `8b0c1cfa355089cd6e1a319bb4a0afa8354bab91` (includes
  round-43 G5 work `349ca9c9` and follow-up), clean-tree digest
  `5f46545cb786556590aeb02235ef387c5b994f458cd660f6954f2acd1d78c495`
  at 03:34:56Z (5,050 files / 893,961,461 B). Eight unrelated dirty files
  excluded. Prior: [round 43](G5-groom-cloth-receipt-round43.md).

## G5-1 — PASS (retained)

Count authentication and all-three full-follower assembled renders remain as
accepted in round 43: 281,867 strands / 3,380 guides / 11,475,378 vertices,
per-group auth, full-body clay boards for Updo 112,791, High 101,071,
MessyWavy 68,005.

## G5-2 — FAIL (persisted GroomRenderConfig, but only placeholder cards/physics)

New persisted `GroomRenderConfig` on `CharacterGroomReceipt`:
`strand_lod_subdivisions` (1..4, default 2), `cards_enabled=false`,
`physics_enabled=false` `#[serde(default)]`. Studio reads persisted
subdivisions if no CLI override. `round43_groom_render_config_persists_and_survives_reopen`
passes plus existing grooms tests. Still FAIL: cards/physics are explicit
authored-default placeholders with **no effect**; no actual card
geometry/atlas, no actual groom simulation state, no source-recovered
card/physics data; no fixed-camera hole validation. (Widths, tint, geometry
already persisted.)

**Smallest gap:** persist a real card geometry/atlas path and actual physics
state, reopen-test, and record a fixed-camera hole metric.

## G5-3 — FAIL (second-shape static 121/121, seam + gravity fail)

Round-43 second shape (`build.muscle_mass=1.0`, thresholds predeclared):

- **Static G1 gate PASS 121/121** — worst signed **+0.544269 mm**, area ratio
  **0.876207–1.199507**, min dot **0.979515**, 0 flips, 0/0 overlap pairs, top
  changed 121/121, non-top same 363/363, 677.4 s.
- **Seam FAIL:** max residual 2.757 mm before / **1.516 mm** after the 0.55
  scale vs predeclared **1.0 mm** threshold.
- **Gravity-on FAIL/partial:** 1800 s timeout after **114/121** frames —
  **14 frames fail** from label 750 (worst **0.196 mm < 0.20**, area
  0.820–1.199, stretch 1.0761, **13 flips**, 0/0 pairs); last 7 labels
  unmeasured, no final receipt.

Synthetic shoulder still 33/121 fail; cloth arrays verified (60,196 v /
106,891 tris; Casual all 4 LODs simPatterns=0). See
`port_mounts/persona-tina-g5-3-second-shape/RESULTS.md`.

**Smallest gap:** fix seam residual ≤1.0 mm and complete gravity-on to 121/121
with zero flips under thresholds on shape2.

## G5-4 — FAIL (new pose9 head-turn LOD IoU; still hair-only one pose)

Round-43 pose9 (head-turn frame 9, ~0.56 rad yaw, 36-frame cycle), hair only:
groomless pose9 differs from neutral baseline 116,686 px; LOD0 masks 22,187 /
LOD1 22,134; intersection 21,941 / union 22,380; diff 439; IoU **0.980384**;
area ratio 0.997611; bbox shift [0,0,0,0]; all 68,005 curves (LOD0/1 segments
6,094,372 / 3,047,186). Neutral front IoU was 0.976214.

Still FAIL: only one non-neutral head-turn pose, hair-only (no cloth/assembled),
no hair/cloth-body intersection or tolerance, no three-quarter/profile, no
Player LOD continuity, no temporal pop threshold. Test compilation had not
returned at wrap.

**Smallest gap:** combined hair+cloth+body articulated pose sweep with
predeclared intersection tolerance, multi-view/Player LOD continuity and
temporal pop threshold.

## Limits

No heavy fixtures/renders re-run; evidence is from the round-43 commits,
`port_mounts/persona-tina-g5-3-second-shape/RESULTS.md`, and the checked-in
round-43 LOD/groom config reports. Digest:
[G5-groom-cloth-r44-tree-digest.txt](logs/G5-groom-cloth-r44-tree-digest.txt).
