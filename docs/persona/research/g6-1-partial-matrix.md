# G6-1 — partial fixed-view / state matrix (round 49)

**Status: PARTIAL only — explicitly not a G6-1 final board; G6-1 remains FAIL
and there is no G6 candidate.** This is a 3-view × 4-state bounded board from
the existing source preview path for the MC Tina assembled GLB, with the
unresolved/partial items marked.

## Board

`port_mounts/persona-g6-1-matrix-round49/g6-1-PARTIAL-matrix-board.png`
(1536×2048, sha256 `28e54db3…`). Rows = **neutral, blink, jaw, turn**;
columns = **front, studio (three-quarter 18° yaw/4° pitch), profile**.
Each cell 512². Authoritative per-cell hashes are in
[g6-1-partial-matrix-probe.json](g6-1-partial-matrix-probe.json).

Capture path: existing `foreplay-editor --persona-source <Tina.persona.json>
<view> head [state] --strand-budget 68005` (68,005 authored groom curves,
subdiv2). `blink` = temporary persona JSON copy with controls
`{"face/blink_both": 1.0}`; `jaw` = `{"face/jaw_open": 0.8}` (GLB morph targets
"Blink both"/"Jaw open"); `turn` = `groom:9` (TurnRig head frame 9, ~32.1° yaw
+ 3.4° roll). `perform:15` could not be used — this source lacks the
performance target set (`Facial performance preview requires the source body,
gaze and lash blink targets`).

Changed px vs neutral (sanity check that the state is real): front
blink 66,577 / jaw 64,964 / turn 136,692; studio 48,376 / 43,979 / 93,956;
profile 80,321 / 63,560 / 99,609.

## Truthful surface readout (from the source GLB JSON)

- GLB: 4 meshes, 1,190 nodes, 2 skins (870 / 342 joints), **8 materials**,
  **12 textures**, **12 embedded images**, 3 animation clips.
- Meshes: `Head` (7 primitives: head, **teeth**, eyeLeft, eyeRight,
  cartilage, eyeEdge, eyeshell), `body_lod0_mesh`, `Tina • vivi tt101` (top,
  ChaosClothAsset_0), `Tina • ARCJ Shorts Black Denim` (shorts,
  ChaosClothAsset_1).
- Groom: **68,005 rendered curves / 68,005 packed / 68,005 pinned roots**;
  subdiv 2; 6,094,372 packed segments, 585,059,712 bytes.
- **Unresolved / partial (disqualifies a final board):**
  - `teeth_lod0_mesh` and `cartilage_lod0_mesh` primitives have **no material
    assignment** in the GLB → default/fallback preview material. No final
    material readout.
  - G4-4 is still FAIL: skin/eye/teeth authored channels are not complete;
    this is not a channel-complete final surface.
  - Outfit geometry is present (top + shorts), but there is **no cloth
    simulation/stability/intersection receipt** (G5-2/G5-3/G5-4 FAIL).
  - No per-channel/texture completeness audit; the 8 materials / 12 textures /
    12 embedded images are listed, not resolved channel by channel.
  - "three-quarter" is Studio **18° yaw / 4° pitch** — the only CLI angle;
    there is no 45° three-quarter token.
  - Uses the existing preview light path; no independent fixed-rig light
    validation.

## Exact missing pieces for a G6-1 final

1. Complete channel-level material readout (G4-4), including material
   assignment for teeth/cartilage.
2. Cloth simulation/stability evidence (G5) and any hair/cloth/body
   intersection tolerance.
3. A truly fixed camera/light rig with an audited per-channel/texture/groom/
   cloth resolution readout — this matrix is a partial preview board only.
4. An accepted three-quarter angle (45°) and an independent truth source for
   what is resolved.
5. G6-2/G6-3 remain separate open clauses (no G6 candidate).

Board cells are all 12 present but **labeled PARTIAL**; no "final" claim.
